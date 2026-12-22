# autoware_tensorrt_common

This package provides a high-level API to work with TensorRT. This library simplifies the process of loading, building, and executing TensorRT inference engines using ONNX models. It also includes utilities for profiling and managing TensorRT execution contexts, making it easier to integrate TensorRT-based packages in Autoware.

## Usage

Here is an example usage of the library. For the full API documentation, please refer to the doxygen documentation (see header [file](include/autoware/tensorrt_common/tensorrt_common.hpp)).

```c++
#include <autoware/tensorrt_common/tensorrt_common.hpp>

#include <memory>
#include <utility>
#include <vector>

using autoware::tensorrt_common::TrtCommon;
using autoware::tensorrt_common::TrtCommonConfig;
using autoware::tensorrt_common::TensorInfo;
using autoware::tensorrt_common::NetworkIO;
using autoware::tensorrt_common::ProfileDims;

std::unique_ptr<TrtCommon> trt_common_;
```

### Create a tensorrt common instance and setup engine

- With minimal configuration.

```c++
trt_common_ = std::make_unique<TrtCommon>(TrtCommonConfig("/path/to/onnx/model.onnx"));
trt_common_->setup();
```

- With full configuration.

```c++
trt_common_ = std::make_unique<TrtCommon>(TrtCommonConfig("/path/to/onnx/model.onnx", "fp16", "/path/to/engine/model.engine", (1ULL << 30U), -1, false));

std::vector<NetworkIO> network_io{
  NetworkIO("sample_input", {3, {-1, 64, 512}}), NetworkIO("sample_output", {1, {50}})};
std::vector<ProfileDims> profile_dims{
  ProfileDims("sample_input", {3, {1, 64, 512}}, {3, {3, 64, 512}}, {3, {9, 64, 512}})};

auto network_io_ptr = std::make_unique<std::vector<NetworkIO>>(network_io);
auto profile_dims_ptr = std::make_unique<std::vector<ProfileDims>>(profile_dims);

trt_common_->setup(std::move(profile_dims_ptr), std::move(network_io_ptr));
```

By defining network IO names and dimensions, an extra shapes validation will be performed after building / loading engine. This is useful to ensure the model is compatible with current code for preprocessing as it might consists of operations dependent on tensor shapes.

Profile dimension is used to specify the min, opt, and max dimensions for dynamic shapes.

Network IO or / and profile dimensions can be omitted if not needed.

### Setting input and output tensors

```c++
bool success = true;
success &= trt_common_->setTensor("sample_input", sample_input_d_.get(), nvinfer1::Dims{3, {var_size, 64, 512}});
success &= trt_common_->setTensor("sample_output", sample_output_d_.get());
return success;
```

### Execute inference

```c++
auto success = trt_common_->enqueueV3(stream_);
return success;
```

## AMD GPUs (ROCm)

<!-- cspell: ignore dautoware, migraphx, rocm, sqdiff -->

When CUDA is not found, the package builds against [MIGraphX](https://github.com/ROCm/AMDMIGraphX) on ROCm instead, with the same classes and headers. The ROCm build puts `NvInfer.h`, `NvInferRuntime.h`, `NvInferRuntimeBase.h` and `NvOnnxParser.h` headers on the include path of every package that links `autoware_tensorrt_common`; they declare only the TensorRT types this API uses (`nvinfer1::Dims`, `DataType`, `TensorIOMode`, the logger, profiler and INT8 calibrator interfaces, and the network, layer and builder configuration interfaces that `getNetwork()` and `getBuilderConfig()` return), so code written against `TrtCommon` compiles unchanged. They define `NV_TENSORRT_MAJOR`, `NV_TENSORRT_MINOR` and `NV_TENSORRT_PATCH` as 10, 0 and 0, the TensorRT API level they follow; that is not a TensorRT version. A package that links the `autoware_tensorrt_common` target and includes any header of this package after reaching the real TensorRT headers stops with a compile error, since it would compile declarations that do not match the library. One that uses only the exported include directories, not the target, and puts the real TensorRT headers ahead of them is not caught, so such a package must not have TensorRT headers on its include path.

```bash
colcon build --packages-up-to autoware_tensorrt_common \
  --cmake-args -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx942
```

Pass `-DAUTOWARE_HIP=ON` to build with MIGraphX on a machine that also has CUDA, and to every package that links `autoware_tensorrt_common` there. The installed package records the backend it was built with in `autoware_tensorrt_common_BACKEND` (`tensorrt` or `migraphx`) and `autoware_tensorrt_common_USE_HIP`, and stops the configuration of a package that links it with the other one. ROCm or MIGraphX installed outside `/opt/rocm` needs its prefix in `CMAKE_PREFIX_PATH`.

What differs from TensorRT:

- The compiled program is cached next to the engine path as `<engine name>.<gfx target>.<precision>.mxr`, with a `.mxr.key` file recording the MIGraphX version, GPU, precision, the size and hash of the ONNX file, and the optimization profile; a program that differs in any of them, or that does not fit the model, is rebuilt. The `.engine` file itself is not written, nor the `<engine name>.json` layer information that a TensorRT build writes next to it: MIGraphX gives no per-layer engine information, so `getLayerInformation()` returns an empty string.
- Every output must have a shape in the model with at least one dimension, and MIGraphX must give it that many dimensions. MIGraphX gives a scalar one element in one dimension, and the rank it gives an output is not always the one the model computes (the Unsqueeze of a scalar keeps one dimension), so the constructor refuses a model with a scalar output or an output with no shape, and, when every input is static and MIGraphX gives the model as many outputs as it declares, an output that MIGraphX reads with a dynamic shape or with another rank, logging `Output <name> is not supported by the MIGraphX backend` with the reason. The rank is also checked against each compiled program, the only check when an input is dynamic: an output whose rank MIGraphX changes at some input shapes (Squeeze with no axes drops a dynamic dimension when it is 1) makes `setup()` fail when that happens at the input shapes it compiles for, and `enqueueV3()` fail at the other shapes where it happens.
- Output dimensions the model leaves symbolic are reported as -1 by `getTensorShape()` and `getOutputDims()` whenever any input is dynamic, also where TensorRT would find the dimension to be constant; a `NetworkIO` entry must then give -1 for them. When every input is static they are reported with their lengths, as with TensorRT. As with TensorRT, `getTensorShape()` does not report the output shape of the current input shapes; a buffer for a dimension reported as -1 is sized from what the caller knows of the model. A program whose output rank or shape differs from a reported one is not run.
- Outputs are written row-major, as with TensorRT. MIGraphX keeps the memory order an output has where the model computes it, so an output that ends in a Transpose can be compiled in another order (when MIGraphX lays the convolutions out channels-last, for example). The model is compiled with MIGraphX's `standardize_outputs` option, with which MIGraphX 2.19 and later write every output row-major. An output that a program still lays out otherwise (with an older MIGraphX, which ignores the option, or from a program cached before it was set) is written to a buffer of the backend's, as large as the output, and copied from there to the caller's buffer, row-major, after each run.
- A DOUBLE input or output is a float to the caller, as with TensorRT, whose ONNX parser makes it one: `getTensorDataType()` reports `kFLOAT`, and each run converts the caller's float input to a double in a buffer of the backend's before the model runs, and a double output to float in the caller's buffer after it.
- Dynamic shapes: `setup()` compiles for the `opt` dimensions of each optimization profile, and `enqueueV3()` compiles once more for every other input shape it meets (within the profile), which takes as long as the first build. Compiled programs are kept for the life of the object, and a shape that fails to compile is not tried again.
- An input with a zero-length dimension (allowed when the profile's `min` is 0) runs when MIGraphX can compile the model for it, and tensors that are then empty need no address. Otherwise, when every output is then empty, `enqueueV3()` succeeds without running anything; when not, it fails.
- `fp16` quantizes the model with MIGraphX and, when the model has a `LayerNormalization`, `InstanceNormalization`, `GroupNormalization`, `MeanVarianceNormalization`, `ReduceMean`, `SimplifiedLayerNormalization`, `SkipLayerNormalization` or `SkipSimplifiedLayerNormalization` node (in any domain, in the main graph or in a subgraph such as an `If` branch or a `Loop` or `Scan` body), keeps normalization statistics in fp32 (the MIGraphX operations `reduce_mean`, `sqdiff` and `rsqrt`), as TensorRT does for an ONNX `LayerNormalization`, whose `INormalizationLayer` computes in fp32 by default also in an fp16 engine. `TrtCommonConfig::fp16_excluded_ops`, a field of the ROCm build only, names further MIGraphX operations (for example `sigmoid` or `softmax`) to keep in fp32, as they appear after MIGraphX has normalized and optimized the model (a division by a constant, for example, becomes `mul`). The operations are listed once, in `setup()` at the input shapes it compiles for (an operation MIGraphX brings in only at other shapes stays fp32), when `fp16_excluded_ops` is set or the model has one of those nodes. Listing reads the model also when the cached program is loaded and redirects `std::cout` while MIGraphX prints the model. The log messages of `TrtCommon` wait for that, so those of other `TrtCommon` objects, set up or run in other threads meanwhile, are not lost and do not get into the listing. Other writes do not wait: code outside `TrtCommon` must not write to `std::cout` in another thread during such a `setup()`, nor to the C++ standard error stream, which flushes `std::cout`, and MIGraphX's own messages, such as its warning about a symbolic dimension, are not held back either. If the listing fails, `setup()` logs a warning and only `fp16_excluded_ops` count as kept in fp32: a cached program that keeps no other operation in fp32 still loads and runs, and any other is rebuilt, which fails with `fp16_excluded_ops` and otherwise converts every operation, normalization statistics included, to fp16. `int8` with `TrtConvCalib` calibrates from the batches of the given calibrator and runs only at the shapes `setup()` compiled; the per-layer settings of `CalibrationConfig` and TensorRT calibration caches are not used.
- `getNetwork()` and `getBuilderConfig()` return null, per-layer profiling reports nothing, and DLA (`dla_core_id`) and TensorRT's built-in plugins are not available.
- Libraries passed as `plugin_paths` are loaded before the model is read, as before, so they can register MIGraphX custom operators. The MIGraphX ONNX parser does not resolve those operators, though, so a model that uses a custom operator fails to load.
