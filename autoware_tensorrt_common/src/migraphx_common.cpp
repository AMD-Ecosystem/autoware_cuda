// Copyright 2026 The Autoware Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// cspell: ignore asan, migraphx, sqdiff, sramecc, xnack

// TrtCommon on AMD GPUs: the ONNX model is compiled and run with MIGraphX. A compiled program
// takes the place of the TensorRT engine and is cached on disk next to the engine path. Every
// output must have a shape in the model with at least one dimension: MIGraphX gives a scalar one
// element in one dimension and does not always give an output the rank the model computes, so the
// constructor refuses a model with a scalar output or an output with no shape, and, when every
// input is static and MIGraphX gives the model as many outputs as it declares, an output that
// MIGraphX reads with a dynamic shape or with another rank, naming the output. The rank is also
// checked against each compiled program, the only check when an input is dynamic, so an output
// whose rank MIGraphX changes at some input shapes fails setup() or enqueueV3() at those shapes.
// Outputs reach the caller row-major, as TensorRT writes them, also those that MIGraphX compiles in
// another memory order.

#include "autoware/tensorrt_common/logger.hpp"
#include "autoware/tensorrt_common/tensorrt_common.hpp"
#include "autoware/tensorrt_common/utils.hpp"
#include "onnx_model_io.hpp"

#include <migraphx/migraphx.hpp>

#include <NvInfer.h>
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <migraphx/version.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace autoware
{
namespace tensorrt_common
{
namespace
{
using Lens = std::vector<std::size_t>;

constexpr const char * kOutputParameterTag = "#output_";

/**
 * The output index that the name of a compiled program's parameter carries after "#output_", or
 * nullopt if it carries none. MIGraphX names outputs "main:#output_0" to "main:#output_9", then
 * "main:#output_:00010" and on: from the eleventh, a colon and the index padded to five digits.
 */
std::optional<std::size_t> outputIndex(const std::string & parameter)
{
  const auto tag = parameter.find(kOutputParameterTag);
  if (tag == std::string::npos) {
    return std::nullopt;
  }
  auto digits = parameter.substr(tag + std::strlen(kOutputParameterTag));
  if (!digits.empty() && digits.front() == ':') {
    digits.erase(0, 1);
  }
  if (
    digits.empty() || digits.size() > 9 ||
    !std::all_of(digits.begin(), digits.end(), [](unsigned char c) { return std::isdigit(c); })) {
    return std::nullopt;
  }
  return std::stoul(digits);
}

/// Whether `shape` lays its elements out row-major with no gaps, as TensorRT writes an output. The
/// stride of a dimension of length 1 does not matter.
bool isRowMajor(const migraphx::shape & shape)
{
  if (shape.elements() == 0) {
    return true;
  }
  const auto lens = shape.lengths();
  const auto strides = shape.strides();
  std::size_t expected = 1;
  for (std::size_t i = lens.size(); i-- > 0;) {
    if (lens[i] != 1 && strides[i] != expected) {
      return false;
    }
    expected *= lens[i];
  }
  return true;
}

/// The type in which the caller has a tensor that a program has as `type`: float for a double.
migraphx_shape_datatype_t callerType(const migraphx_shape_datatype_t type)
{
  return type == migraphx_shape_double_type ? migraphx_shape_float_type : type;
}

std::optional<nvinfer1::DataType> toDataType(const int32_t onnx_elem_type)
{
  // ONNX TensorProto.DataType values.
  switch (onnx_elem_type) {
    case 1:
      return nvinfer1::DataType::kFLOAT;
    case 2:
      return nvinfer1::DataType::kUINT8;
    case 3:
      return nvinfer1::DataType::kINT8;
    case 6:
      return nvinfer1::DataType::kINT32;
    case 7:
      return nvinfer1::DataType::kINT64;
    case 9:
      return nvinfer1::DataType::kBOOL;
    case 10:
      return nvinfer1::DataType::kHALF;
    // As with TensorRT, whose ONNX parser makes a double a float: a run converts between the
    // caller's float and the program's double (addCopies).
    case 11:
      return nvinfer1::DataType::kFLOAT;
    case 16:
      return nvinfer1::DataType::kBF16;
    case 17:
      return nvinfer1::DataType::kFP8;
    default:
      return std::nullopt;
  }
}

nvinfer1::Dims toDims(const std::vector<int64_t> & values)
{
  nvinfer1::Dims dims{};
  dims.nbDims =
    static_cast<int32_t>(std::min<std::size_t>(values.size(), nvinfer1::Dims::MAX_DIMS));
  std::copy_n(values.begin(), dims.nbDims, dims.d);
  return dims;
}

nvinfer1::Dims toDims(const Lens & lens)
{
  return toDims(std::vector<int64_t>(lens.begin(), lens.end()));
}

std::string lensRepr(const Lens & lens)
{
  return TensorInfo::dimsRepr(toDims(lens));
}

std::string rankRepr(std::size_t rank)
{
  return std::to_string(rank) + (rank == 1 ? " dimension" : " dimensions");
}

std::string migraphxVersion()
{
  return std::to_string(MIGRAPHX_VERSION_MAJOR) + "." + std::to_string(MIGRAPHX_VERSION_MINOR) +
         "." + std::to_string(MIGRAPHX_VERSION_PATCH) + "." + MIGRAPHX_VERSION_TWEAK;
}

/// The current device's architecture with its target features, e.g. "gfx942:sramecc+:xnack-".
std::optional<std::string> deviceArch()
{
  int device = 0;
  hipDeviceProp_t properties{};
  if (
    hipGetDevice(&device) != hipSuccess ||
    hipGetDeviceProperties(&properties, device) != hipSuccess) {
    return std::nullopt;
  }
  return std::string(properties.gcnArchName);
}

/// Size and FNV-1a hash of a file, which identify the model a program was compiled from.
std::optional<std::string> fileFingerprint(const fs::path & path)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return std::nullopt;
  }
  uint64_t hash = 14695981039346656037ULL;
  uint64_t size = 0;
  std::vector<char> buffer(1U << 20U);
  while (in) {
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto count = in.gcount();
    for (std::streamsize i = 0; i < count; ++i) {
      hash = (hash ^ static_cast<unsigned char>(buffer[i])) * 1099511628211ULL;
    }
    size += static_cast<uint64_t>(count);
  }
  if (!in.eof()) {
    return std::nullopt;
  }
  std::ostringstream fingerprint;
  fingerprint << size << ' ' << std::hex << std::setw(16) << std::setfill('0') << hash;
  return fingerprint.str();
}

/// The key a cached program must match to be loaded instead of rebuilt: what it was compiled
/// with and from. `fp16_excluded` is the operations an fp16 program keeps in fp32.
std::vector<std::string> cacheKey(
  const std::string & arch, const TrtCommonConfig & config, const std::string & model,
  const std::set<std::string> & fp16_excluded)
{
  std::vector<std::string> key{
    "migraphx " + migraphxVersion(), "target " + arch, "precision " + config.precision,
    "model " + model};
  if (config.precision == "fp16" && !fp16_excluded.empty()) {
    std::string line = "fp16-excluded";
    for (const auto & op : fp16_excluded) {
      line += " " + op;
    }
    key.push_back(line);
  }
  return key;
}

/// Output lengths of a parsed program, or nullopt if any of them is dynamic.
std::optional<std::vector<Lens>> outputLens(const migraphx::program & program)
{
  const auto shapes = program.get_output_shapes();
  std::vector<Lens> lens;
  for (std::size_t i = 0; i < shapes.size(); ++i) {
    if (shapes[i].dynamic()) {
      return std::nullopt;
    }
    lens.push_back(shapes[i].lengths());
  }
  return lens;
}

/// Lengths, after MIGraphX's default of 1, at which construction parses a model with dynamic
/// inputs to check that MIGraphX can read it: a pooling window, for example, does not fit at 1.
constexpr std::array<unsigned int, 2> kFallbackParseLengths{64U, 256U};

bool isStatic(const OnnxTensor & tensor)
{
  return tensor.dims &&
         std::all_of(tensor.dims->begin(), tensor.dims->end(), [](auto d) { return d >= 0; });
}

/**
 * Why the backend does not support an output, or nullopt when it does, judged from the model
 * alone. The rank of an output is taken from the shape the model declares for it: MIGraphX gives
 * a scalar one element in one dimension, and the rank it gives an output is not always the
 * model's (the Unsqueeze of a scalar, for example, keeps one dimension), so neither a scalar
 * output nor an output with no shape in the model could be reported with its real rank.
 */
std::optional<std::string> unsupportedOutput(const OnnxTensor & output)
{
  if (!output.dims) {
    return "the model gives it no shape";
  }
  if (output.dims->empty()) {
    return "it is a scalar (rank 0)";
  }
  return std::nullopt;
}

/**
 * Output dimensions as reported: as the model declares them. When every input is static, the
 * dimensions the model leaves symbolic are taken from `parsed`, the model as construction parsed
 * it: those are then the only lengths there are. With a dynamic input every such dimension is -1,
 * including any that TensorRT would find to be constant.
 */
std::vector<std::vector<int64_t>> outputDims(
  const OnnxModelIO & model, const migraphx::program & parsed, const bool has_dynamic_input)
{
  std::vector<std::vector<int64_t>> dims;
  for (const auto & output : model.outputs) {
    dims.push_back(*output.dims);
  }
  const auto shapes = parsed.get_output_shapes();
  if (has_dynamic_input || shapes.size() != dims.size()) {
    return dims;
  }
  for (std::size_t o = 0; o < dims.size(); ++o) {
    if (shapes[o].dynamic()) {
      continue;
    }
    const auto lens = shapes[o].lengths();
    for (std::size_t i = 0; i < lens.size(); ++i) {
      if (dims[o][i] < 0) {
        dims[o][i] = static_cast<int64_t>(lens[i]);
      }
    }
  }
  return dims;
}

/**
 * Which outputs are empty when the inputs have the lengths `input_lens`, some of them zero, or
 * nullopt if that cannot be told. Parsed at those lengths, MIGraphX gives an empty output no
 * elements. Some models do not parse there (a broadcast refuses a zero length); then each zero
 * length is set to 2, 3 and 5 instead, and an output is taken as empty when one of its dimensions
 * is proportional to it. That cannot tell such a dimension from one that is 1 at zero, like
 * max(rows, 1).
 */
std::optional<std::vector<bool>> emptyOutputs(
  const OnnxModelIO & model, const std::vector<Lens> & input_lens, const fs::path & onnx_path)
{
  const auto parse_with = [&](const std::optional<std::size_t> zero_as) {
    migraphx::onnx_options options;
    for (std::size_t i = 0; i < model.inputs.size(); ++i) {
      if (input_lens[i].empty()) {
        continue;
      }
      auto lens = input_lens[i];
      if (zero_as) {
        std::replace(lens.begin(), lens.end(), std::size_t{0}, *zero_as);
      }
      options.set_input_parameter_shape(model.inputs[i].name, lens);
    }
    return migraphx::parse_onnx(onnx_path.c_str(), options);
  };

  std::vector<bool> empty(model.outputs.size(), false);
  try {
    const auto shapes = parse_with(std::nullopt).get_output_shapes();
    if (shapes.size() != model.outputs.size()) {
      return std::nullopt;
    }
    for (std::size_t o = 0; o < shapes.size(); ++o) {
      if (shapes[o].dynamic()) {
        return std::nullopt;
      }
      empty[o] = shapes[o].elements() == 0;
    }
    return empty;
  } catch (const std::exception &) {
    // Told from other lengths below.
  }

  std::vector<std::vector<Lens>> samples;
  for (const std::size_t value : {2U, 3U, 5U}) {
    try {
      auto sample = outputLens(parse_with(value));
      if (!sample || sample->size() != model.outputs.size()) {
        return std::nullopt;
      }
      samples.push_back(std::move(*sample));
    } catch (const std::exception &) {
      return std::nullopt;
    }
  }
  for (std::size_t o = 0; o < model.outputs.size(); ++o) {
    const auto & at_two = samples[0][o];
    const auto & at_three = samples[1][o];
    const auto & at_five = samples[2][o];
    if (at_two.size() != at_three.size() || at_two.size() != at_five.size()) {
      return std::nullopt;
    }
    for (std::size_t i = 0; i < at_two.size(); ++i) {
      empty[o] = empty[o] || (at_two[i] > 0 && at_two[i] * 3 == at_three[i] * 2 &&
                              at_two[i] * 5 == at_five[i] * 2);
    }
  }
  return empty;
}

/**
 * Names of the operations in `program`, read from its printed form: the MIGraphX API lists them
 * nowhere else. Printing shows any constant of more than ten elements as "{ ... }", so the text
 * grows with the graph and not with the weights. MIGraphX prints to std::cout, whose buffer is
 * swapped meanwhile under the mutex that the logger holds for each write. Anything else that uses
 * std::cout in another thread during the call is a data race on the stream. It is called only from
 * setup().
 */
std::set<std::string> operationNames(const migraphx::program & program)
{
  std::ostringstream text;
  {
    const std::lock_guard<std::mutex> lock(consoleMutex());
    std::cout.flush();
    auto * const previous = std::cout.rdbuf(text.rdbuf());
    try {
      program.print();
    } catch (...) {
      std::cout.rdbuf(previous);
      throw;
    }
    std::cout.rdbuf(previous);
  }
  const auto printed = text.str();
  if (printed.find("@return") == std::string::npos) {
    throw std::runtime_error("Fail to list the operations of the model");
  }

  // Instructions print as "<result> = <operation>[<attributes>](<arguments>) -> <shape>";
  // operations starting with '@' are parameters, constants and the like.
  std::set<std::string> names;
  std::istringstream lines(printed);
  for (std::string line; std::getline(lines, line);) {
    const auto start = line.find(" = ");
    if (start == std::string::npos) {
      continue;
    }
    auto name = line.substr(start + 3);
    name.resize(std::min(name.size(), name.find_first_of("[({ ")));
    if (!name.empty() && name.front() != '@') {
      names.insert(name);
    }
  }
  return names;
}

/// An operation name no MIGraphX operation has.
constexpr const char * kNoOperation = "autoware_tensorrt_common_no_operation";

/// The operations that compute normalization statistics (mean, variance, reciprocal standard
/// deviation), which fp16 keeps in fp32 in a model with a `kNormalizationOnnxOps` node, as
/// TensorRT's `INormalizationLayer` does by default: in fp16 a variance can overflow.
const std::set<std::string> kNormalizationStatistics{"reduce_mean", "rsqrt", "sqdiff"};

/// ONNX operators from which MIGraphX makes `kNormalizationStatistics` operations, in any domain
/// (ONNX Runtime's contrib operators included), in the main graph or a subgraph.
const std::set<std::string> kNormalizationOnnxOps{
  "GroupNormalization",
  "InstanceNormalization",
  "LayerNormalization",
  "MeanVarianceNormalization",
  "ReduceMean",
  "SimplifiedLayerNormalization",
  "SkipLayerNormalization",
  "SkipSimplifiedLayerNormalization"};

bool mayComputeNormalizationStatistics(const OnnxModelIO & model)
{
  return std::any_of(
    kNormalizationOnnxOps.begin(), kNormalizationOnnxOps.end(),
    [&model](const std::string & op) { return model.op_types.count(op) > 0; });
}

/// Parse options that give the inputs the shapes `input_lens`, in model input order. An input
/// with no shape in the model keeps the one MIGraphX gives it.
migraphx::onnx_options inputShapeOptions(
  const OnnxModelIO & model, const std::vector<Lens> & input_lens)
{
  migraphx::onnx_options options;
  for (std::size_t i = 0; i < model.inputs.size(); ++i) {
    if (!input_lens[i].empty()) {
      options.set_input_parameter_shape(model.inputs[i].name, input_lens[i]);
    }
  }
  return options;
}

/**
 * The operations `quantize_fp16` is to convert so that those in `fp16_excluded_ops` and in
 * `kNormalizationStatistics` stay fp32: every other operation of the model parsed at
 * `input_lens`. MIGraphX converts them after normalizing and optimizing the program, which can
 * bring in operations the parsed model does not have (a division by a constant becomes a
 * multiplication), so the names come from a parse put through the same passes by a quantization
 * that matches no operation. When the model has a `kNormalizationOnnxOps` node, the
 * `kNormalizationStatistics` operations it has are added to `excluded`.
 */
std::set<std::string> fp16OperationNames(
  const TrtCommonConfig & config, const OnnxModelIO & model, const std::vector<Lens> & input_lens,
  std::set<std::string> & excluded, Logger & logger)
{
  auto optimized =
    migraphx::parse_onnx(config.onnx_path.c_str(), inputShapeOptions(model, input_lens));
  migraphx::quantize_op_names no_operation;
  no_operation.add(kNoOperation);
  migraphx::quantize_fp16(optimized, no_operation);
  auto operations = operationNames(optimized);
  for (const auto & op : config.fp16_excluded_ops) {
    if (operations.erase(op) == 0) {
      logger.log(
        nvinfer1::ILogger::Severity::kWARNING,
        "fp16_excluded_ops names %s, which is not an operation of this model in MIGraphX",
        op.c_str());
    }
  }
  if (mayComputeNormalizationStatistics(model)) {
    for (const auto & op : kNormalizationStatistics) {
      if (operations.erase(op) > 0) {
        excluded.insert(op);
      }
    }
  }
  return operations;
}

constexpr const char * kProfilePrefix = "profile ";

/// Where the compiled program is cached: next to the engine path, named for the GPU and the
/// precision, so that it never replaces a TensorRT engine file.
fs::path migraphxProgramPath(const TrtCommonConfig & config, const std::string & arch)
{
  const auto gfx = arch.substr(0, arch.find(':'));
  auto path = config.engine_path;
  return path.replace_filename(path.stem().string() + "." + gfx + "." + config.precision + ".mxr");
}
}  // namespace

std::mutex & consoleMutex()
{
  static std::mutex mutex;
  return mutex;
}

/**
 * @brief A compiled MIGraphX program and how its parameters bind to the model's IO tensors.
 */
struct CompiledProgram
{
  migraphx::program program;
  //!< Input shapes the program was compiled for, in model input order.
  std::vector<Lens> input_lens;
  //!< Parameter name, IO tensor index, and parameter shape.
  struct Binding
  {
    std::string name;
    int32_t index;
    migraphx::shape shape;
    //!< For a tensor that the caller does not have as the program does (a double, which the caller
    //!< has as float, or an output that the program does not lay out row-major): the device buffer
    //!< the program uses instead of the caller's, and the parameters of `input_copy` or
    //!< `output_copy` that take that buffer and the caller's, with the shape of each. The copy of
    //!< an input may see the buffer in another shape than the program: a scalar input is one
    //!< element with stride 0 to the program, and row-major to the copy.
    std::shared_ptr<void> staging;
    std::string staging_parameter;
    migraphx::shape staging_shape;
    std::string caller_parameter;
    migraphx::shape caller_shape;
  };
  std::vector<Binding> bindings;
  //!< Copies the caller's buffers of the inputs that have a `staging` buffer to it.
  std::optional<migraphx::program> input_copy;
  //!< Copies the outputs that have a `staging` buffer, and the held outputs that are doubles, to
  //!< the caller's buffers.
  std::optional<migraphx::program> output_copy;
  //!< Outputs the program returns from memory of its own instead of a parameter, a constant for
  //!< one: IO tensor index and shape. A run copies them to the caller's buffers, a double through
  //!< `output_copy`, whose parameters for it are given as for a binding.
  struct HeldOutput
  {
    int32_t index;
    migraphx::shape shape;
    std::string staging_parameter;
    std::string caller_parameter;
    migraphx::shape caller_shape;
  };
  std::vector<HeldOutput> held_outputs;
};

struct TrtCommon::MigraphxState
{
  //!< Inputs and outputs the ONNX model declares, in its order: the IO tensor indices.
  OnnxModelIO model;
  //!< Output dimensions as reported (`outputDims`). Every compiled program is checked against
  //!< them, rank included, so a buffer sized from a reported dimension is never written past.
  std::vector<std::vector<int64_t>> output_dims;
  //!< Size and hash of the ONNX file, recorded with a cached program.
  std::string model_fingerprint;
  //!< Device architecture the programs are compiled for.
  std::string arch;
  //!< Program compiled by `setup()`, for the optimal profile shapes.
  std::shared_ptr<CompiledProgram> engine;
  //!< Every compiled program by input shapes, `engine` included.
  std::map<std::vector<Lens>, std::shared_ptr<CompiledProgram>> programs;
  //!< Input shapes that failed to compile, so that they are not compiled again on every run.
  std::set<std::vector<Lens>> failed_shapes;
  //!< Input shapes with a zero length that MIGraphX cannot compile and that leave every output
  //!< empty: a run has nothing to compute.
  std::set<std::vector<Lens>> empty_shapes;
  //!< Profile the cached `engine` was built for, as `ProfileDims::toString()` lines.
  std::set<std::string> engine_profile;
  //!< Tensor addresses by IO tensor index.
  std::vector<void *> addresses;
  //!< Input shapes set by `setInputShape()`, by input index.
  std::vector<std::optional<Lens>> input_shapes;
  //!< With fp16, the operations kept in fp32: `fp16_excluded_ops` and the
  //!< `kNormalizationStatistics` operations of the model. Set by `setup()`.
  std::set<std::string> fp16_excluded;
  //!< With fp16 and operations kept in fp32, the operations to convert, listed by `setup()` and
  //!< used by every compile.
  std::optional<std::set<std::string>> fp16_operations;

  [[nodiscard]] int32_t numInputs() const { return static_cast<int32_t>(model.inputs.size()); }
  [[nodiscard]] int32_t numTensors() const
  {
    return static_cast<int32_t>(model.inputs.size() + model.outputs.size());
  }
  [[nodiscard]] const OnnxTensor & tensor(const int32_t index) const
  {
    return index < numInputs() ? model.inputs.at(index) : model.outputs.at(index - numInputs());
  }
  [[nodiscard]] std::optional<std::vector<int64_t>> reportedDims(const int32_t index) const
  {
    return index < numInputs() ? model.inputs.at(index).dims : output_dims.at(index - numInputs());
  }
  [[nodiscard]] std::optional<int32_t> indexOf(const char * name) const
  {
    if (name == nullptr) {
      return std::nullopt;
    }
    for (int32_t index = 0; index < numTensors(); ++index) {
      if (tensor(index).name == name) {
        return index;
      }
    }
    return std::nullopt;
  }
};

TrtCommon::TrtCommon(
  const TrtCommonConfig & trt_config, const std::shared_ptr<Profiler> & profiler,
  const std::vector<std::string> & plugin_paths)
: trt_config_(std::make_shared<TrtCommonConfig>(trt_config)),
  host_profiler_(profiler),
  model_profiler_(profiler)
{
  logger_ = std::make_shared<Logger>();

  // Unlike the TensorRT backend, leave the device flags alone: the caller's streams usually exist
  // by now, and changing the scheduling mode under them makes HIP lose their completion callbacks,
  // so later waits never return.

  // A plugin library registers its MIGraphX custom operators when it is loaded.
  for (const auto & plugin_path : plugin_paths) {
    int32_t flags{RTLD_LAZY};
#if ENABLE_ASAN
    flags |= RTLD_NODELETE;
#endif  // ENABLE_ASAN
    void * handle = dlopen(plugin_path.c_str(), flags);
    if (!handle) {
      logger_->log(
        nvinfer1::ILogger::Severity::kERROR, "Could not load plugin library %s. error %s",
        plugin_path.c_str(), dlerror());
    } else {
      logger_->log(
        nvinfer1::ILogger::Severity::kINFO, "Loaded plugin library: %s", plugin_path.c_str());
    }
  }

  if (!initialize()) {
    throw std::runtime_error("Failed to initialize MIGraphX");
  }
}

TrtCommon::~TrtCommon() = default;

bool TrtCommon::initialize()
{
  if (!fs::exists(trt_config_->onnx_path) || trt_config_->onnx_path.extension() != ".onnx") {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Invalid ONNX file path or extension");
    return false;
  }
  if (trt_config_->dla_core_id != -1) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR, "DLA core %d requested, but MIGraphX has no DLA",
      trt_config_->dla_core_id);
    return false;
  }

  auto arch = deviceArch();
  if (!arch) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Fail to query the GPU");
    return false;
  }

  auto model = readOnnxModelIO(trt_config_->onnx_path.string());
  const auto fingerprint = fileFingerprint(trt_config_->onnx_path);
  if (!model || !fingerprint) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR, "Fail to read the inputs and outputs of %s",
      trt_config_->onnx_path.c_str());
    return false;
  }

  for (const auto & output : model->outputs) {
    if (const auto reason = unsupportedOutput(output)) {
      logger_->log(
        nvinfer1::ILogger::Severity::kERROR,
        "Output %s is not supported by the MIGraphX backend: %s. The MIGraphX backend supports "
        "only outputs whose shape the model declares, with at least one dimension",
        output.name.c_str(), reason->c_str());
      return false;
    }
  }

  // Parse once so that a model MIGraphX cannot read fails here, as it does with TensorRT. MIGraphX
  // gives dynamic dimensions the length 1, which not every model accepts, so other lengths are
  // tried for a model with dynamic inputs.
  const auto has_dynamic_input = !std::all_of(model->inputs.begin(), model->inputs.end(), isStatic);
  std::optional<migraphx::program> parsed;
  std::string parse_error;
  for (std::size_t attempt = 0; !parsed && attempt <= kFallbackParseLengths.size(); ++attempt) {
    try {
      migraphx::onnx_options options;
      if (attempt > 0) {
        logger_->log(
          nvinfer1::ILogger::Severity::kINFO,
          "MIGraphX cannot parse %s with dynamic dimensions of length %u (it may have printed the "
          "error); trying length %u",
          trt_config_->onnx_path.c_str(), attempt == 1 ? 1U : kFallbackParseLengths[attempt - 2],
          kFallbackParseLengths[attempt - 1]);
        options.set_default_dim_value(kFallbackParseLengths[attempt - 1]);
      }
      parsed = migraphx::parse_onnx(trt_config_->onnx_path.c_str(), options);
    } catch (const std::exception & e) {
      if (attempt == 0) {
        parse_error = e.what();
      }
      if (!has_dynamic_input) {
        break;
      }
    }
  }
  if (!parsed) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR, "Fail to parse %s: %s", trt_config_->onnx_path.c_str(),
      parse_error.c_str());
    return false;
  }
  // With every input static, the parse used the model's own lengths, so an output that MIGraphX
  // gives a dynamic shape or another rank than the model could not be run. With a dynamic input
  // the parse used lengths of its own choosing, so the rank is left to the check of each compiled
  // program.
  const auto parsed_shapes = parsed->get_output_shapes();
  if (!has_dynamic_input && parsed_shapes.size() == model->outputs.size()) {
    for (std::size_t o = 0; o < parsed_shapes.size(); ++o) {
      const auto & output = model->outputs[o];
      const auto & shape = parsed_shapes[o];
      std::string read_as;
      if (shape.dynamic()) {
        read_as = "a dynamic shape with " + rankRepr(shape.dyn_dims().size());
      } else if (shape.lengths().size() != output.dims->size()) {
        read_as = lensRepr(shape.lengths());
      } else {
        continue;
      }
      logger_->log(
        nvinfer1::ILogger::Severity::kERROR,
        "Output %s is not supported by the MIGraphX backend: it has %s in the model, but MIGraphX "
        "reads it as %s",
        output.name.c_str(), rankRepr(output.dims->size()).c_str(), read_as.c_str());
      return false;
    }
  }
  auto output_dims = outputDims(*model, *parsed, has_dynamic_input);

  if (isStronglyTyped()) {
    logger_->log(
      nvinfer1::ILogger::Severity::kINFO,
      "Building a strongly typed network; tensor precisions are taken from the model itself");
  }
  if (trt_config_->profile_per_layer) {
    logger_->log(
      nvinfer1::ILogger::Severity::kWARNING,
      "MIGraphX reports no per-layer timing; only the host profiler is filled");
  }

  migraphx_ = std::make_unique<MigraphxState>();
  migraphx_->model = std::move(*model);
  migraphx_->output_dims = std::move(output_dims);
  migraphx_->model_fingerprint = *fingerprint;
  migraphx_->arch = *arch;
  migraphx_->addresses.assign(migraphx_->numTensors(), nullptr);
  migraphx_->input_shapes.assign(migraphx_->numInputs(), std::nullopt);
  return true;
}

namespace
{
/// Compile-side helpers that need the model and configuration but not the TrtCommon object.
struct ProgramBuilder
{
  const TrtCommonConfig & config;
  const OnnxModelIO & model;
  nvinfer1::IInt8Calibrator * calibrator;
  //!< With fp16, the operations kept in fp32, and the operations to convert when there are any
  //!< (`fp16OperationNames`).
  const std::set<std::string> & fp16_excluded;
  const std::optional<std::set<std::string>> & fp16_operations;
  Logger & logger;

  /// Parse the model with `input_lens` as the input shapes, quantize and compile it.
  [[nodiscard]] migraphx::program compile(const std::vector<Lens> & input_lens) const
  {
    auto program =
      migraphx::parse_onnx(config.onnx_path.c_str(), inputShapeOptions(model, input_lens));
    const migraphx::target gpu("gpu");

    if (config.precision == "fp16") {
      quantizeFp16(program);
    } else if (config.precision == "int8") {
      quantizeInt8(program, gpu);
    }

    migraphx::compile_options compile_options;
    // Inputs and outputs live in the caller's device buffers.
    compile_options.set_offload_copy(false);
#if MIGRAPHX_VERSION_MAJOR > 2 || (MIGRAPHX_VERSION_MAJOR == 2 && MIGRAPHX_VERSION_MINOR >= 16)
    // Have the program write its outputs row-major, as TensorRT does. MIGraphX reads this option
    // from 2.19 on and ignores it before; describeProgram() copies any output still laid out
    // otherwise.
    compile_options.set_advance_backend_option("standardize_outputs", true);
#endif
    program.compile(gpu, compile_options);
    return program;
  }

  void quantizeFp16(migraphx::program & program) const
  {
    if (fp16_excluded.empty()) {
      migraphx::quantize_fp16(program);
      return;
    }
    if (!fp16_operations) {
      throw std::runtime_error("The operations to convert to fp16 are not known");
    }
    // MIGraphX reads an empty list as every operation, so the list is never empty.
    migraphx::quantize_op_names names;
    names.add(kNoOperation);
    for (const auto & op : *fp16_operations) {
      names.add(op);
    }
    migraphx::quantize_fp16(program, names);
  }

  void quantizeInt8(migraphx::program & program, const migraphx::target & gpu) const
  {
    if (!calibrator) {
      logger.log(
        nvinfer1::ILogger::Severity::kWARNING,
        "int8 requested without a calibrator: compiling the model's own precisions, which keeps "
        "any explicit quantization in it");
      return;
    }

    // The calibrator fills device buffers shaped like the inputs being compiled; MIGraphX reads
    // its calibration data from host memory.
    const auto parameter_shapes = program.get_parameter_shapes();
    const auto num_inputs = model.inputs.size();
    std::vector<void *> bindings(num_inputs, nullptr);
    std::vector<const char *> names(num_inputs);
    for (std::size_t i = 0; i < num_inputs; ++i) {
      names[i] = model.inputs[i].name.c_str();
    }

    migraphx::quantize_int8_options options;
    std::vector<std::vector<char>> host_batches;
    int32_t num_batches = 0;
    while (calibrator->getBatch(bindings.data(), names.data(), static_cast<int32_t>(num_inputs))) {
      migraphx::program_parameters batch;
      for (std::size_t i = 0; i < num_inputs; ++i) {
        const auto shape = parameter_shapes[names[i]];
        auto & host = host_batches.emplace_back(shape.bytes());
        // The caller has a double input as float.
        const auto is_double = callerType(shape.type()) != shape.type();
        std::vector<float> floats(is_double ? shape.elements() : 0);
        void * read_to = is_double ? static_cast<void *>(floats.data()) : host.data();
        const auto read_bytes = is_double ? floats.size() * sizeof(float) : host.size();
        if (
          bindings[i] == nullptr ||
          hipMemcpy(read_to, bindings[i], read_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
          throw std::runtime_error(
            std::string("Fail to read calibration batch for input ") + names[i]);
        }
        for (std::size_t n = 0; n < floats.size(); ++n) {
          const double value = floats[n];
          std::memcpy(host.data() + n * sizeof(double), &value, sizeof(double));
        }
        batch.add(names[i], migraphx::argument(shape, host.data()));
      }
      options.add_calibration_data(batch);
      ++num_batches;
    }
    if (num_batches == 0) {
      logger.log(
        nvinfer1::ILogger::Severity::kWARNING,
        "The calibrator returned no batches, so the model is compiled without int8 quantization. "
        "MIGraphX cannot use a TensorRT calibration cache.");
      return;
    }
    logger.log(
      nvinfer1::ILogger::Severity::kINFO, "Quantizing to int8 with %d calibration batches",
      num_batches);
    migraphx::quantize_int8(program, gpu, options);
  }
};

/// Whether compiled lengths agree with the dimensions of a tensor, -1 for any length. MIGraphX
/// gives a scalar input one element in one dimension.
bool matchesDims(const Lens & lens, const std::optional<std::vector<int64_t>> & expected)
{
  if (!expected) {
    return true;
  }
  const auto & dims = *expected;
  if (dims.empty()) {
    return lens.empty() || lens == Lens{1};
  }
  if (dims.size() != lens.size()) {
    return false;
  }
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] >= 0 && static_cast<std::size_t>(dims[i]) != lens[i]) {
      return false;
    }
  }
  return true;
}

/// The parameters of one copy in a program from `compileCopies()`, and the shape of the second.
struct Copy
{
  std::string from_parameter;
  std::string to_parameter;
  migraphx::shape to_shape;
};

/**
 * Compile a program that copies each buffer of shape `copies[i].first` to one of the same lengths,
 * row-major and of type `copies[i].second`: a double converted to float or back, and an output
 * laid out row-major, between a program and the caller. Copy i of the result names its parameters.
 * @throw std::runtime_error If the program cannot be set up.
 */
std::pair<migraphx::program, std::vector<Copy>> compileCopies(
  const std::vector<std::pair<migraphx::shape, migraphx_shape_datatype_t>> & copies)
{
  migraphx::program program;
  auto main = program.get_main_module();
  std::vector<Copy> result(copies.size());
  std::vector<const_migraphx_instruction_t> handles;
  std::vector<migraphx::instruction> instructions;
  for (std::size_t i = 0; i < copies.size(); ++i) {
    const auto & [from, type] = copies[i];
    result[i].from_parameter = "copy_" + std::to_string(i);
    auto value = main.add_parameter(result[i].from_parameter, from);
    if (from.type() != type) {
      // The operation takes MIGraphX's own number for the type: its place in the list of types,
      // which the API's numbering follows from `bool_type` on.
      value = main.add_instruction(
        migraphx::operation(
          "convert", "{target_type: %i}", static_cast<int>(type - migraphx_shape_bool_type)),
        value);
    }
    instructions.push_back(main.add_instruction(migraphx::operation("contiguous"), value));
    handles.push_back(instructions.back().get_handle_ptr());
  }
  migraphx_instructions_t list = nullptr;
  if (
    migraphx_instructions_create(&list, handles.data(), handles.size()) !=
    migraphx_status_success) {
    throw std::runtime_error("Fail to set up the copy of the inputs or outputs");
  }
  main.add_return(migraphx::instructions(list, migraphx::own{}));
  migraphx::compile_options compile_options;
  compile_options.set_offload_copy(false);
  program.compile(migraphx::target("gpu"), compile_options);

  // The program returns the copies in the order they were added.
  const auto shapes = program.get_parameter_shapes();
  for (const char * name : shapes.names()) {
    const std::string parameter(name);
    const auto output = outputIndex(parameter);
    if (!output) {
      continue;
    }
    const auto shape = shapes[name];
    if (
      *output >= copies.size() || !isRowMajor(shape) ||
      shape.lengths() != copies[*output].first.lengths() ||
      shape.type() != copies[*output].second) {
      throw std::runtime_error("The copy of the inputs or outputs has an unexpected parameter");
    }
    result[*output].to_parameter = parameter;
    result[*output].to_shape = shape;
  }
  for (const auto & copy : result) {
    if (copy.to_parameter.empty()) {
      throw std::runtime_error("The copy of the inputs or outputs does not return every copy");
    }
  }
  return {std::move(program), std::move(result)};
}

/**
 * Have every tensor of `compiled` that the caller does not have as the program does pass through a
 * buffer of its own, from which or to which a second program, compiled here, copies it. A double
 * is a float to the caller, as TensorRT gives it, so the copy converts it. An output that the
 * program does not lay out row-major is laid out so, as TensorRT writes outputs: MIGraphX keeps the
 * memory order an output has where the model computes it, so a Transpose at the end of the model
 * can leave it in another order (when MIGraphX lays the convolutions out channels-last, for one).
 * ProgramBuilder::compile() asks MIGraphX for row-major outputs, but a MIGraphX before 2.19 ignores
 * that, and a program cached before it was asked keeps its layout. A held output needs no buffer:
 * the copy reads it from the program's memory.
 * @throw std::runtime_error If a copy cannot be set up.
 */
void addCopies(CompiledProgram & compiled, const std::size_t num_inputs)
{
  std::vector<CompiledProgram::Binding *> inputs;
  std::vector<std::pair<migraphx::shape, migraphx_shape_datatype_t>> input_copies;
  std::vector<CompiledProgram::Binding *> outputs;
  std::vector<std::pair<migraphx::shape, migraphx_shape_datatype_t>> output_copies;
  for (auto & binding : compiled.bindings) {
    const auto type = binding.shape.type();
    if (binding.index < static_cast<int32_t>(num_inputs)) {
      if (callerType(type) != type) {
        input_copies.emplace_back(migraphx::shape(callerType(type), binding.shape.lengths()), type);
        inputs.push_back(&binding);
      }
    } else if (callerType(type) != type || !isRowMajor(binding.shape)) {
      output_copies.emplace_back(binding.shape, callerType(type));
      outputs.push_back(&binding);
    }
  }
  std::vector<CompiledProgram::HeldOutput *> held;
  for (auto & output : compiled.held_outputs) {
    if (callerType(output.shape.type()) != output.shape.type()) {
      output_copies.emplace_back(output.shape, callerType(output.shape.type()));
      held.push_back(&output);
    }
  }

  if (!input_copies.empty()) {
    auto [program, copies] = compileCopies(input_copies);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      inputs[i]->caller_parameter = copies[i].from_parameter;
      inputs[i]->caller_shape = input_copies[i].first;
      inputs[i]->staging_parameter = copies[i].to_parameter;
      inputs[i]->staging_shape = copies[i].to_shape;
    }
    compiled.input_copy = std::move(program);
  }
  if (!output_copies.empty()) {
    auto [program, copies] = compileCopies(output_copies);
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      outputs[i]->staging_parameter = copies[i].from_parameter;
      outputs[i]->staging_shape = outputs[i]->shape;
      outputs[i]->caller_parameter = copies[i].to_parameter;
      outputs[i]->caller_shape = copies[i].to_shape;
    }
    for (std::size_t i = 0; i < held.size(); ++i) {
      const auto & copy = copies[outputs.size() + i];
      held[i]->staging_parameter = copy.from_parameter;
      held[i]->caller_parameter = copy.to_parameter;
      held[i]->caller_shape = copy.to_shape;
    }
    compiled.output_copy = std::move(program);
  }
  for (const auto & staged : {inputs, outputs}) {
    for (auto * binding : staged) {
      void * buffer = nullptr;
      const auto bytes = std::max(binding->shape.bytes(), binding->staging_shape.bytes());
      if (hipMalloc(&buffer, bytes) != hipSuccess) {
        throw std::runtime_error("Fail to allocate the staging buffer of tensor " + binding->name);
      }
      binding->staging = std::shared_ptr<void>(buffer, [](void * p) { (void)hipFree(p); });
    }
  }
}

/// Map each parameter of a compiled program to the IO tensor it binds, checking inputs against
/// the dimensions the model declares and outputs against those reported, `output_dims`. Outputs
/// flagged in `empty_outputs` may have no parameter: MIGraphX leaves out an output with no
/// elements. So it does an output that it computes as a constant, which a run returns from the
/// program's own memory.
/// @throw std::runtime_error If the program does not fit the model's inputs and outputs.
std::shared_ptr<CompiledProgram> describeProgram(
  migraphx::program program, const OnnxModelIO & model,
  const std::vector<std::vector<int64_t>> & output_dims,
  const std::vector<bool> & empty_outputs = {})
{
  auto compiled = std::make_shared<CompiledProgram>();
  const auto num_inputs = model.inputs.size();
  compiled->input_lens.resize(num_inputs);
  const auto parameter_shapes = program.get_parameter_shapes();
  for (const char * name : parameter_shapes.names()) {
    const std::string parameter(name);
    const auto shape = parameter_shapes[name];
    int32_t index = -1;
    if (parameter.find(kOutputParameterTag) != std::string::npos) {
      if (const auto output = outputIndex(parameter); output && *output < model.outputs.size()) {
        index = static_cast<int32_t>(num_inputs + *output);
      }
    } else {
      for (std::size_t i = 0; i < num_inputs; ++i) {
        if (model.inputs[i].name == parameter) {
          index = static_cast<int32_t>(i);
          // A scalar input's shape is set with no dimensions.
          const auto & dims = model.inputs[i].dims;
          compiled->input_lens[i] = dims && dims->empty() ? Lens{} : shape.lengths();
        }
      }
    }
    if (index < 0) {
      throw std::runtime_error("Compiled program has an unexpected parameter: " + parameter);
    }
    const auto is_input = index < static_cast<int32_t>(num_inputs);
    const auto & tensor = is_input ? model.inputs[index] : model.outputs[index - num_inputs];
    const auto expected = is_input ? tensor.dims : output_dims.at(index - num_inputs);
    if (!matchesDims(shape.lengths(), expected)) {
      throw std::runtime_error(
        "Compiled program has shape " + lensRepr(shape.lengths()) + " for " +
        (is_input ? "input " : "output ") + tensor.name + ", which does not match its dimensions " +
        TensorInfo::dimsRepr(toDims(*expected)) +
        (is_input ? " in the model" : " as reported for the model"));
    }
    compiled->bindings.push_back({parameter, index, shape, nullptr, {}, {}, {}, {}});
  }
  std::set<int32_t> outputs;
  for (const auto & binding : compiled->bindings) {
    if (
      binding.index >= static_cast<int32_t>(num_inputs) && !outputs.insert(binding.index).second) {
      throw std::runtime_error("Compiled program binds an output twice: " + binding.name);
    }
  }
  const auto returned = program.get_output_shapes();
  for (std::size_t o = 0; o < model.outputs.size(); ++o) {
    const auto empty = o < empty_outputs.size() && empty_outputs[o];
    const auto index = static_cast<int32_t>(num_inputs + o);
    if (empty || outputs.count(index) > 0) {
      continue;
    }
    // The program returns its outputs in model order.
    if (returned.size() != model.outputs.size() || returned[o].dynamic()) {
      throw std::runtime_error("Compiled program does not return every output of the model");
    }
    const auto shape = returned[o];
    if (!matchesDims(shape.lengths(), output_dims.at(o)) || !isRowMajor(shape)) {
      throw std::runtime_error(
        "Compiled program returns output " + model.outputs[o].name + " with shape " +
        lensRepr(shape.lengths()) + " from its own memory, which does not match its dimensions " +
        TensorInfo::dimsRepr(toDims(output_dims.at(o))) + " row-major");
    }
    compiled->held_outputs.push_back({index, shape, {}, {}, {}});
  }
  addCopies(*compiled, num_inputs);
  compiled->program = std::move(program);
  return compiled;
}

/// The input shapes `setup()` compiles for: the optimal dimensions of each input's profile, and
/// for an input without one the model's shape, with any dynamic dimension set to 1.
std::vector<Lens> optimalInputLens(
  const OnnxModelIO & model, const std::vector<ProfileDims> * profile_dims)
{
  std::vector<Lens> input_lens;
  for (const auto & input : model.inputs) {
    const ProfileDims * profile = nullptr;
    if (profile_dims) {
      for (const auto & profile_dim : *profile_dims) {
        if (profile_dim.tensor_name == input.name) {
          profile = &profile_dim;
        }
      }
    }
    Lens lens;
    if (profile) {
      lens.assign(profile->opt_dims.d, profile->opt_dims.d + profile->opt_dims.nbDims);
    } else {
      for (const auto d : input.dims.value_or(std::vector<int64_t>{})) {
        lens.push_back(d > 0 ? static_cast<std::size_t>(d) : 1U);
      }
    }
    input_lens.push_back(std::move(lens));
  }
  return input_lens;
}
}  // namespace

bool TrtCommon::setup(ProfileDimsPtr profile_dims, NetworkIOPtr network_io)
{
  if (!acceptOfferedIO(std::move(profile_dims), std::move(network_io))) {
    return false;
  }

  if (network_io_ && isStronglyTyped()) {
    logger_->log(
      nvinfer1::ILogger::Severity::kINFO,
      "Strongly typed network: NetworkIO dtype overrides are not applied");
  } else if (network_io_) {
    for (const auto & io : *network_io_) {
      if (io.dtype && getTensorDataType(io.tensor_name.c_str()) != io.dtype) {
        logger_->log(
          nvinfer1::ILogger::Severity::kWARNING,
          "MIGraphX cannot change the dtype of tensor '%s' to %s; it keeps the model's",
          io.tensor_name.c_str(), dtype_name(*io.dtype));
      }
    }
  }

  // Listed here, before inference starts, because listing them redirects std::cout; this reads
  // the model also when the cached program is loaded. A model with no `fp16_excluded_ops` is
  // listed only when it may have normalization statistics to keep in fp32. Operations MIGraphX
  // brings in only at other input shapes stay fp32 in the programs compiled for those. Without the
  // list only `fp16_excluded_ops` are known to be kept in fp32, so a cached program keeping
  // normalization statistics in fp32 does not match its key and is rebuilt: with
  // `fp16_excluded_ops` nothing can be compiled, and without them the model is quantized whole.
  migraphx_->fp16_excluded.clear();
  migraphx_->fp16_operations.reset();
  if (trt_config_->precision == "fp16") {
    const auto & package_excluded = trt_config_->fp16_excluded_ops;
    migraphx_->fp16_excluded.insert(package_excluded.begin(), package_excluded.end());
    if (!package_excluded.empty() || mayComputeNormalizationStatistics(migraphx_->model)) {
      try {
        migraphx_->fp16_operations = fp16OperationNames(
          *trt_config_, migraphx_->model, optimalInputLens(migraphx_->model, profile_dims_.get()),
          migraphx_->fp16_excluded, *logger_);
      } catch (const std::exception & e) {
        logger_->log(
          nvinfer1::ILogger::Severity::kWARNING,
          "Fail to list the operations of the model, so %s: %s",
          package_excluded.empty()
            ? "it is compiled with every operation in fp16, normalization statistics included"
            : "it cannot be compiled with fp16_excluded_ops",
          e.what());
      }
    }
  }

  auto build_engine_with_log = [this]() -> bool {
    logger_->log(nvinfer1::ILogger::Severity::kINFO, "Starting to build engine");
    auto log_thread = logger_->log_throttle(
      nvinfer1::ILogger::Severity::kINFO,
      "Applying optimizations and compiling the MIGraphX program. Please wait for a few "
      "minutes...",
      5);
    auto success = buildEngineFromOnnx();
    logger_->stop_throttle(log_thread);
    logger_->log(nvinfer1::ILogger::Severity::kINFO, "Engine build completed");
    return success;
  };

  // Load the cached program if it exists and was compiled from this model
  const auto program_path = migraphxProgramPath(*trt_config_, migraphx_->arch);
  if (fs::exists(program_path)) {
    logger_->log(nvinfer1::ILogger::Severity::kINFO, "Loading engine");
    if (!validateEngine() || !loadEngine()) {
      logger_->log(
        nvinfer1::ILogger::Severity::kWARNING,
        "Validation failed for the existing engine file. Rebuilding");
      if (!build_engine_with_log()) {
        return false;
      }
    }
    logger_->log(nvinfer1::ILogger::Severity::kINFO, "Network validation");
    if (!validateNetworkIO() || !validateProfileDims()) {
      logger_->log(
        nvinfer1::ILogger::Severity::kWARNING,
        "Network validation failed for loaded engine from file. Rebuilding engine");
      if (!build_engine_with_log()) {
        return false;
      }
    }
  } else {
    if (!build_engine_with_log()) {
      return false;
    }
  }

  if (!validateNetworkIO() || !validateProfileDims()) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR,
      "Final network validation failed. Possibly the input / output of the currently "
      "deployed model has changed. Check your configuration file with the current model.");
    return false;
  }

  logger_->log(nvinfer1::ILogger::Severity::kINFO, "Engine setup completed");
  return true;
}

std::string TrtCommon::getPrecision() const
{
  return trt_config_->precision;
}

const char * TrtCommon::getIOTensorName(const int32_t index) const
{
  if (!migraphx_) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Network is not initialized");
    return nullptr;
  }
  if (index < 0 || index >= migraphx_->numTensors()) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR,
      "Invalid index for I/O tensor: %d. Total I/O tensors: %d", index, migraphx_->numTensors());
    return nullptr;
  }
  return migraphx_->tensor(index).name.c_str();
}

int32_t TrtCommon::getNbIOTensors() const
{
  if (!migraphx_) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Network is not initialized");
    return 0;
  }
  return migraphx_->numTensors();
}

nvinfer1::Dims TrtCommon::getTensorShape(const int32_t index) const
{
  if (!migraphx_) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Network is not initialized");
    return nvinfer1::Dims{};
  }
  if (migraphx_->engine) {
    return getTensorShape(getIOTensorName(index));
  }
  if (index < 0 || index >= migraphx_->numTensors()) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR,
      "Invalid index for I/O tensor: %d. Total I/O tensors: %d", index, migraphx_->numTensors());
    return nvinfer1::Dims{};
  }
  return toDims(migraphx_->reportedDims(index).value_or(std::vector<int64_t>{}));
}

nvinfer1::Dims TrtCommon::getTensorShape(const char * tensor_name) const
{
  if (!migraphx_ || !migraphx_->engine) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Engine is not initialized");
    return nvinfer1::Dims{};
  }
  const auto index = migraphx_->indexOf(tensor_name);
  if (!index) {
    return nvinfer1::Dims{-1, {}};
  }
  // Dynamic dimensions stay -1, as in a TensorRT engine. An input the model gives no shape is
  // dynamic and takes the rank of the compiled program.
  if (const auto & dims = migraphx_->reportedDims(*index)) {
    return toDims(*dims);
  }
  for (const auto & binding : migraphx_->engine->bindings) {
    if (binding.index == *index) {
      return toDims(std::vector<int64_t>(binding.shape.lengths().size(), -1));
    }
  }
  return nvinfer1::Dims{-1, {}};
}

nvinfer1::TensorIOMode TrtCommon::getTensorIOMode(const char * tensor_name) const
{
  if (!migraphx_ || !migraphx_->engine) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Engine is not initialized");
    return nvinfer1::TensorIOMode::kNONE;
  }
  const auto index = migraphx_->indexOf(tensor_name);
  if (!index) {
    return nvinfer1::TensorIOMode::kNONE;
  }
  return *index < migraphx_->numInputs() ? nvinfer1::TensorIOMode::kINPUT
                                         : nvinfer1::TensorIOMode::kOUTPUT;
}

std::optional<nvinfer1::DataType> TrtCommon::getTensorDataType(const char * tensor_name) const
{
  if (!migraphx_ || !migraphx_->engine) {
    return std::nullopt;
  }
  const auto index = migraphx_->indexOf(tensor_name);
  if (!index) {
    return std::nullopt;
  }
  return toDataType(migraphx_->tensor(*index).elem_type);
}

nvinfer1::Dims TrtCommon::getInputDims(const int32_t index) const
{
  if (!migraphx_) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Network is not initialized");
    return {};
  }
  if (index < 0 || index >= migraphx_->numInputs()) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Invalid index for input tensor: %d", index);
    return {};
  }
  return toDims(migraphx_->model.inputs[index].dims.value_or(std::vector<int64_t>{}));
}

nvinfer1::Dims TrtCommon::getOutputDims(const int32_t index) const
{
  if (!migraphx_) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Network is not initialized");
    return {};
  }
  if (index < 0 || index >= static_cast<int32_t>(migraphx_->model.outputs.size())) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Invalid index for output tensor: %d", index);
    return {};
  }
  return toDims(migraphx_->output_dims[index]);
}

bool TrtCommon::setTensorAddress(const char * tensor_name, void * data)
{
  if (!migraphx_ || !migraphx_->engine) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Context is not initialized");
    return false;
  }
  if (tensor_name != nullptr && skipped_io_.count(tensor_name) > 0) {
    return true;
  }
  const auto index = migraphx_->indexOf(tensor_name);
  if (!index) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR, "Failed to set tensor address for tensor: %s",
      tensor_name ? tensor_name : "(null)");
    return false;
  }
  migraphx_->addresses[*index] = data;
  return true;
}

bool TrtCommon::setInputShape(const char * tensor_name, const nvinfer1::Dims & dimensions)
{
  if (!migraphx_ || !migraphx_->engine) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Context is not initialized");
    return false;
  }
  if (tensor_name != nullptr && skipped_io_.count(tensor_name) > 0) {
    return true;
  }
  const auto index = migraphx_->indexOf(tensor_name);
  auto valid = index && *index < migraphx_->numInputs() && dimensions.nbDims >= 0 &&
               dimensions.nbDims <= nvinfer1::Dims::MAX_DIMS;
  if (valid) {
    // As TensorRT does, accept only shapes the model and the optimization profile allow.
    const auto & declared = migraphx_->model.inputs[*index].dims;
    const ProfileDims * profile = nullptr;
    if (profile_dims_) {
      for (const auto & profile_dim : *profile_dims_) {
        if (profile_dim.tensor_name == tensor_name) {
          profile = &profile_dim;
        }
      }
    }
    valid = !declared || static_cast<int32_t>(declared->size()) == dimensions.nbDims;
    for (int32_t i = 0; valid && i < dimensions.nbDims; ++i) {
      const auto d = dimensions.d[i];
      valid = d >= 0 && (!declared || (*declared)[i] < 0 || (*declared)[i] == d);
      if (valid && profile && i < profile->min_dims.nbDims && i < profile->max_dims.nbDims) {
        valid = profile->min_dims.d[i] <= d && d <= profile->max_dims.d[i];
      }
    }
  }
  if (!valid) {
    auto shown = dimensions;
    shown.nbDims = std::clamp(shown.nbDims, 0, nvinfer1::Dims::MAX_DIMS);
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR, "Failed to set input shape %s for tensor: %s",
      TensorInfo::dimsRepr(shown).c_str(), tensor_name ? tensor_name : "(null)");
    return false;
  }
  migraphx_->input_shapes[*index] = Lens(dimensions.d, dimensions.d + dimensions.nbDims);
  return true;
}

std::shared_ptr<Profiler> TrtCommon::getModelProfiler()
{
  return model_profiler_;
}

std::shared_ptr<Profiler> TrtCommon::getHostProfiler()
{
  return host_profiler_;
}

std::shared_ptr<TrtCommonConfig> TrtCommon::getTrtCommonConfig()
{
  return trt_config_;
}

std::shared_ptr<nvinfer1::IBuilderConfig> TrtCommon::getBuilderConfig()
{
  logger_->log(
    nvinfer1::ILogger::Severity::kERROR,
    "MIGraphX has no TensorRT builder configuration; getBuilderConfig() returns null");
  return nullptr;
}

std::shared_ptr<nvinfer1::INetworkDefinition> TrtCommon::getNetwork()
{
  logger_->log(
    nvinfer1::ILogger::Severity::kERROR,
    "MIGraphX has no TensorRT network definition; getNetwork() returns null");
  return nullptr;
}

std::shared_ptr<Logger> TrtCommon::getLogger()
{
  return logger_;
}

bool TrtCommon::enqueueV3(cudaStream_t stream)
{
  if (!migraphx_ || !migraphx_->engine) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Context is not initialized");
    return false;
  }
  auto & state = *migraphx_;

  // The input shapes of this run; an input that was never given one keeps the shape `setup()`
  // compiled for.
  std::vector<Lens> input_lens(state.numInputs());
  for (int32_t i = 0; i < state.numInputs(); ++i) {
    input_lens[i] = state.input_shapes[i].value_or(state.engine->input_lens[i]);
  }

  if (state.empty_shapes.count(input_lens) > 0) {
    return true;
  }
  if (state.failed_shapes.count(input_lens) > 0) {
    logger_->log(
      nvinfer1::ILogger::Severity::kERROR,
      "The model failed to compile for these input shapes before; not compiling it again");
    return false;
  }
  auto & compiled = state.programs[input_lens];
  if (!compiled) {
    if (trt_config_->precision == "int8" && int8_calibrator_) {
      logger_->log(
        nvinfer1::ILogger::Severity::kERROR,
        "The int8 program is calibrated for the input shapes setup() compiled; run it with those");
      state.programs.erase(input_lens);
      return false;
    }
    std::string shapes;
    for (int32_t i = 0; i < state.numInputs(); ++i) {
      shapes += (i ? ", " : "") + state.model.inputs[i].name + " " + lensRepr(input_lens[i]);
    }
    logger_->log(
      nvinfer1::ILogger::Severity::kINFO,
      "Compiling the model for new input shapes (%s); each new shape is compiled once",
      shapes.c_str());
    const auto has_zero_length = std::any_of(input_lens.begin(), input_lens.end(), [](auto & l) {
      return std::find(l.begin(), l.end(), std::size_t{0}) != l.end();
    });
    // Outputs that are empty at these shapes need no memory, and MIGraphX leaves them out.
    std::vector<bool> empty_outputs(state.model.outputs.size(), false);
    if (has_zero_length) {
      if (auto empty = emptyOutputs(state.model, input_lens, trt_config_->onnx_path)) {
        empty_outputs = std::move(*empty);
      }
    }
    try {
      const ProgramBuilder builder{*trt_config_,        state.model,           nullptr,
                                   state.fp16_excluded, state.fp16_operations, *logger_};
      compiled =
        describeProgram(builder.compile(input_lens), state.model, state.output_dims, empty_outputs);
    } catch (const std::exception & e) {
      state.programs.erase(input_lens);
      // Every output empty: TensorRT computes nothing for such a run either.
      if (has_zero_length && std::all_of(empty_outputs.begin(), empty_outputs.end(), [](bool b) {
            return b;
          })) {
        logger_->log(
          nvinfer1::ILogger::Severity::kINFO,
          "Every output is empty for these input shapes; nothing is run for them");
        state.empty_shapes.insert(input_lens);
        return true;
      }
      logger_->log(
        nvinfer1::ILogger::Severity::kERROR, "Fail to compile for new input shapes: %s%s", e.what(),
        has_zero_length ? " (MIGraphX cannot compile this model for an empty input, and not "
                          "every output is empty then)"
                        : "");
      state.failed_shapes.insert(input_lens);
      return false;
    }
  }

  migraphx::program_parameters parameters;
  migraphx::program_parameters input_copy_parameters;
  migraphx::program_parameters output_copy_parameters;
  for (const auto & binding : compiled->bindings) {
    void * address = state.addresses[binding.index];
    // An empty tensor needs no memory.
    if (address == nullptr && binding.shape.elements() > 0) {
      logger_->log(
        nvinfer1::ILogger::Severity::kERROR, "Tensor address is not set for tensor: %s",
        state.tensor(binding.index).name.c_str());
      return false;
    }
    if (binding.staging) {
      parameters.add(
        binding.name.c_str(), migraphx::argument(binding.shape, binding.staging.get()));
      auto & copy_parameters =
        binding.index < state.numInputs() ? input_copy_parameters : output_copy_parameters;
      copy_parameters.add(
        binding.staging_parameter.c_str(),
        migraphx::argument(binding.staging_shape, binding.staging.get()));
      copy_parameters.add(
        binding.caller_parameter.c_str(), migraphx::argument(binding.caller_shape, address));
    } else {
      parameters.add(binding.name.c_str(), migraphx::argument(binding.shape, address));
    }
  }

  for (const auto & held : compiled->held_outputs) {
    if (state.addresses[held.index] == nullptr && held.shape.elements() > 0) {
      logger_->log(
        nvinfer1::ILogger::Severity::kERROR, "Tensor address is not set for tensor: %s",
        state.tensor(held.index).name.c_str());
      return false;
    }
  }

  const auto run = [&]() -> bool {
    try {
      if (compiled->input_copy) {
        compiled->input_copy->run_async(input_copy_parameters, stream);
      }
      const auto results = compiled->program.run_async(parameters, stream);
      for (const auto & held : compiled->held_outputs) {
        const auto output = static_cast<std::size_t>(held.index - state.numInputs());
        if (output >= results.size()) {
          throw std::runtime_error("the program returned fewer outputs than the model has");
        }
        if (!held.staging_parameter.empty()) {
          output_copy_parameters.add(held.staging_parameter.c_str(), results[output]);
          output_copy_parameters.add(
            held.caller_parameter.c_str(),
            migraphx::argument(held.caller_shape, state.addresses[held.index]));
        } else if (
          held.shape.elements() > 0 &&
          hipMemcpyAsync(
            state.addresses[held.index], results[output].data(), held.shape.bytes(),
            hipMemcpyDefault, stream) != hipSuccess) {
          throw std::runtime_error("cannot copy output " + state.tensor(held.index).name);
        }
      }
      if (compiled->output_copy) {
        compiled->output_copy->run_async(output_copy_parameters, stream);
      }
    } catch (const std::exception & e) {
      logger_->log(nvinfer1::ILogger::Severity::kERROR, "Inference failed: %s", e.what());
      return false;
    }
    return true;
  };
  if (trt_config_->profile_per_layer) {
    auto inference_start = std::chrono::high_resolution_clock::now();
    auto success = run();
    auto inference_end = std::chrono::high_resolution_clock::now();
    host_profiler_->reportLayerTime(
      "inference_host",
      std::chrono::duration<float, std::milli>(inference_end - inference_start).count());
    return success;
  }
  return run();
}

void TrtCommon::printProfiling() const
{
  logger_->log(
    nvinfer1::ILogger::Severity::kINFO, "Host Profiling\n%s", host_profiler_->toString().c_str());
  logger_->log(
    nvinfer1::ILogger::Severity::kINFO, "Model Profiling\n%s", model_profiler_->toString().c_str());
}

std::string TrtCommon::getLayerInformation(nvinfer1::LayerInformationFormat format)
{
  (void)format;
  logger_->log(
    nvinfer1::ILogger::Severity::kWARNING, "MIGraphX provides no per-layer engine information");
  return {};
}

bool TrtCommon::isStronglyTyped() const
{
  return trt_config_->precision == "strongly-typed";
}

bool TrtCommon::buildEngineFromOnnx()
{
  auto & state = *migraphx_;

  // Compile for the optimal profile shapes.
  std::vector<std::string> profile_lines;
  if (profile_dims_) {
    for (const auto & profile_dim : *profile_dims_) {
      logger_->log(
        nvinfer1::ILogger::Severity::kINFO, "Setting optimization profile for tensor: %s",
        profile_dim.toString().c_str());
      profile_lines.push_back(profile_dim.toString());
    }
  }
  const auto input_lens = optimalInputLens(state.model, profile_dims_.get());

  std::shared_ptr<CompiledProgram> compiled;
  try {
    const ProgramBuilder builder{*trt_config_,        state.model,           int8_calibrator_,
                                 state.fp16_excluded, state.fp16_operations, *logger_};
    compiled = describeProgram(builder.compile(input_lens), state.model, state.output_dims);
  } catch (const std::exception & e) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Fail to build engine: %s", e.what());
    return false;
  }

  // Save the program and the key it is valid for
  const auto program_path = migraphxProgramPath(*trt_config_, state.arch);
  std::ofstream key_file(program_path.string() + ".key", std::ios::trunc);
  if (!key_file.is_open()) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Fail to open engine file");
    return false;
  }
  try {
    migraphx::save(compiled->program, program_path.c_str());
  } catch (const std::exception & e) {
    logger_->log(nvinfer1::ILogger::Severity::kERROR, "Fail to save engine: %s", e.what());
    return false;
  }
  for (const auto & line :
       cacheKey(state.arch, *trt_config_, state.model_fingerprint, state.fp16_excluded)) {
    key_file << line << '\n';
  }
  for (const auto & line : profile_lines) {
    key_file << kProfilePrefix << line << '\n';
  }

  state.programs.clear();
  state.failed_shapes.clear();
  state.empty_shapes.clear();
  state.programs[compiled->input_lens] = compiled;
  state.engine = compiled;
  state.engine_profile = std::set<std::string>(profile_lines.begin(), profile_lines.end());
  return true;
}

bool TrtCommon::validateEngine()
{
  const auto program_path = migraphxProgramPath(*trt_config_, migraphx_->arch);
  std::ifstream key_file(program_path.string() + ".key");
  std::vector<std::string> key;
  for (std::string line; std::getline(key_file, line) && line.rfind(kProfilePrefix, 0) != 0;) {
    key.push_back(line);
  }
  const auto expected =
    cacheKey(migraphx_->arch, *trt_config_, migraphx_->model_fingerprint, migraphx_->fp16_excluded);
  logger_->log(
    nvinfer1::ILogger::Severity::kINFO, "Program was compiled for: %s",
    key.empty() ? "(no key)" : key.front().c_str());
  if (key != expected) {
    std::string current;
    for (const auto & line : expected) {
      current += (current.empty() ? "" : ", ") + line;
    }
    logger_->log(
      nvinfer1::ILogger::Severity::kWARNING,
      "Program was compiled with a different MIGraphX, GPU, precision or model! Current: %s",
      current.c_str());
    return false;
  }
  return true;
}

bool TrtCommon::loadEngine()
{
  auto & state = *migraphx_;
  const auto program_path = migraphxProgramPath(*trt_config_, state.arch);
  std::shared_ptr<CompiledProgram> compiled;
  try {
    compiled =
      describeProgram(migraphx::load(program_path.c_str()), state.model, state.output_dims);
  } catch (const std::exception & e) {
    logger_->log(nvinfer1::ILogger::Severity::kWARNING, "Fail to load engine: %s", e.what());
    return false;
  }

  std::set<std::string> profile;
  std::ifstream key_file(program_path.string() + ".key");
  for (std::string line; std::getline(key_file, line);) {
    if (line.rfind(kProfilePrefix, 0) == 0) {
      profile.insert(line.substr(std::strlen(kProfilePrefix)));
    }
  }

  state.programs.clear();
  state.failed_shapes.clear();
  state.empty_shapes.clear();
  state.programs[compiled->input_lens] = compiled;
  state.engine = compiled;
  state.engine_profile = std::move(profile);
  return true;
}

bool TrtCommon::validateProfileDims()
{
  auto success = true;
  if (!profile_dims_ || profile_dims_->empty()) {
    logger_->log(
      nvinfer1::ILogger::Severity::kWARNING,
      "Input profile is empty, skipping validation. If network has dynamic shapes, it might lead "
      "to undefined behavior.");
    return success;
  }
  for (const auto & profile_dim : *profile_dims_) {
    if (migraphx_->engine_profile.count(profile_dim.toString()) == 0) {
      logger_->log(
        nvinfer1::ILogger::Severity::kWARNING,
        "Invalid profile. Current configuration: %s. Not the profile of the cached engine.",
        profile_dim.toString().c_str());
      success = false;
    }
  }
  return success;
}

}  // namespace tensorrt_common
}  // namespace autoware
