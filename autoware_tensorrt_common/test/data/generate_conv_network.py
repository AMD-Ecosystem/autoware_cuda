#!/usr/bin/env python3
"""Regenerate the models and references used by migraphx_common_test.

conv_network.onnx is a small classifier with a dynamic batch: a 3x3 convolution, ReLU, global
average pooling and a fully connected layer. It returns two outputs, `logits` and then `features`,
so the order of the outputs is observable. Variants of it check that a cached program is rebuilt
when the model changes (other weights, a renamed input, another input size) and that output
dimensions the model leaves symbolic are filled in when every input is static; the program of the
variant with three classes stands in for a foreign program cached under the key of
conv_network.onnx.
pool_network.onnx has output dimensions that follow a dynamic one through a floor division.
rows_relu.onnx and row_sums.onnx return outputs whose shapes follow the rows of the input, and the
program of rows_reshaped.onnx stands in for one with another output rank cached under the key of
rows_relu.onnx. squeezed_relu.onnx has the rank it declares at every number of rows but one,
squeezed_declared.onnx only at one row. rows_argmax.onnx returns an INT64 output and a static one.
The scalar_sum models return a scalar, which the model declares or gives no shape;
shapeless_output.onnx, squeezed.onnx and unsqueezed_scalar.onnx return an output the model gives no
shape, unsqueezed_scalar_declared.onnx one whose rank MIGraphX does not keep, and nonzero.onnx,
nonzero_squeezed.onnx and nonzero_squeezed_1d.onnx ones MIGraphX gives a dynamic shape though the
input is static: the backend refuses all of these. scalar_scale.onnx takes a scalar input.
activations.onnx and scaled_sigmoid.onnx check that operations can be kept out of fp16, and
layer_norm.onnx, decomposed_layer_norm.onnx, nested_if_layer_norm.onnx (a LayerNormalization in If
branches two levels down), simplified_layer_norm.onnx and skip_simplified_layer_norm.onnx (ONNX
Runtime's contrib operators) that fp16 keeps normalization statistics in fp32, and
reciprocal_root_sigmoid.onnx, whose reciprocal square root is in no normalization, that it does not;
rows_scaled.onnx and rows.onnx take inputs with no rows, and custom_op_network.onnx calls an
operator that a plugin library registers. transposed_conv.onnx returns an output that MIGraphX lays
out row-major only when asked to, and many_outputs.onnx returns twelve, which MIGraphX names
differently from the eleventh on; constant_output.onnx returns a constant between two computed
outputs. double_output.onnx returns a computed DOUBLE output and a DOUBLE constant, and
double_input.onnx takes a DOUBLE input and a DOUBLE scalar, which the caller has as float. Each
reference file holds the float32 outputs for the input the test builds (see `inputValue` in the
test), computed here with numpy.

Writes the files next to this script, so it can be run from anywhere.

Usage: python3 generate_conv_network.py
"""

# cspell:ignore keepdims, migraphx, nfhw, opset, opsetid, tofile, unsqueezed

import pathlib

import numpy as np
import onnx
from onnx import TensorProto
from onnx import helper
from onnx import numpy_helper

BATCH = "batch"
CHANNELS = 3
SIZE = 8
FILTERS = 4
CLASSES = 2
REFERENCE_BATCH = 16

here = pathlib.Path(__file__)


def test_input(shape):
    """The test input: element i of the flattened tensor is ((i * 37) % 101) / 101 - 0.5."""
    count = int(np.prod(shape))
    return (((np.arange(count) * 37) % 101) / 101.0 - 0.5).astype(np.float32).reshape(shape)


def save(model, name, check=True):
    if check:
        onnx.checker.check_model(model)
    onnx.save(model, str(here.with_name(name)))


def save_reference(outputs, name):
    reference = np.concatenate([o.ravel() for o in outputs]).astype("<f4")
    reference.tofile(str(here.with_name(name)))


def conv_weights(seed, classes=CLASSES):
    rng = np.random.default_rng(seed)
    weight = rng.uniform(-0.5, 0.5, (FILTERS, CHANNELS, 3, 3)).astype(np.float32)
    bias = rng.uniform(-0.1, 0.1, (FILTERS,)).astype(np.float32)
    fc_weight = rng.uniform(-1.0, 1.0, (FILTERS, classes)).astype(np.float32)
    fc_bias = rng.uniform(-0.1, 0.1, (classes,)).astype(np.float32)
    return weight, bias, fc_weight, fc_bias


def conv_network(
    name,
    seed=0,
    input_name="image",
    size=SIZE,
    batch=BATCH,
    logits_dims=(BATCH, CLASSES),
    features_dims=(BATCH, FILTERS),
    classes=CLASSES,
):
    weight, bias, fc_weight, fc_bias = conv_weights(seed, classes)
    graph = helper.make_graph(
        nodes=[
            helper.make_node("Conv", [input_name, "weight", "bias"], ["conv"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["conv"], ["relu"]),
            helper.make_node("GlobalAveragePool", ["relu"], ["pool"]),
            helper.make_node("Flatten", ["pool"], ["features"]),
            helper.make_node("Gemm", ["features", "fc_weight", "fc_bias"], ["logits"]),
        ],
        name="conv_network",
        inputs=[
            helper.make_tensor_value_info(
                input_name, TensorProto.FLOAT, [batch, CHANNELS, size, size]
            )
        ],
        outputs=[
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, list(logits_dims)),
            helper.make_tensor_value_info("features", TensorProto.FLOAT, list(features_dims)),
        ],
        initializer=[
            numpy_helper.from_array(weight, "weight"),
            numpy_helper.from_array(bias, "bias"),
            numpy_helper.from_array(fc_weight, "fc_weight"),
            numpy_helper.from_array(fc_bias, "fc_bias"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    save(model, name)


def conv_reference(name, seed=0, size=SIZE):
    weight, bias, fc_weight, fc_bias = conv_weights(seed)
    image = test_input((REFERENCE_BATCH, CHANNELS, size, size))
    padded = np.pad(image, ((0, 0), (0, 0), (1, 1), (1, 1)))
    conv = np.zeros((REFERENCE_BATCH, FILTERS, size, size), np.float64)
    for y in range(3):
        for x in range(3):
            window = padded[:, :, y : y + size, x : x + size]
            conv += np.einsum("nchw,fc->nfhw", window, weight[:, :, y, x])
    conv += bias[None, :, None, None]
    features = np.maximum(conv, 0).mean(axis=(2, 3))
    logits = features @ fc_weight + fc_bias
    save_reference([logits, features], name)


conv_network("conv_network.onnx")
conv_reference("conv_network_reference.bin")

# The same inputs and outputs with other weights.
conv_network("conv_network_retrained.onnx", seed=1)
conv_reference("conv_network_retrained_reference.bin", seed=1)
# The input renamed; outputs as conv_network.onnx.
conv_network("conv_network_renamed.onnx", input_name="pixels")
# A 16x16 input.
conv_network("conv_network_resized.onnx", size=16)
conv_reference("conv_network_resized_reference.bin", size=16)
# Three classes.
conv_network("conv_network_three_classes.onnx", logits_dims=(BATCH, 3), classes=3)
# Output dimensions left symbolic, with a static input and with a dynamic batch.
conv_network(
    "conv_network_static_symbolic.onnx",
    batch=2,
    logits_dims=("unk__0", "unk__1"),
    features_dims=("unk__2", FILTERS),
)
conv_network(
    "conv_network_dynamic_symbolic.onnx",
    logits_dims=(BATCH, "classes"),
    features_dims=("unk__0", "unk__1"),
)

# Sigmoid and softmax of a matrix product, which MIGraphX computes in fp16 unless told otherwise.
ACTIVATION_ROWS = 4
ACTIVATION_COLUMNS = 64
activation_weight = (
    np.random.default_rng(2)
    .uniform(-0.5, 0.5, (ACTIVATION_COLUMNS, ACTIVATION_COLUMNS))
    .astype(np.float32)
)
activations = helper.make_graph(
    nodes=[
        helper.make_node("MatMul", ["x", "weight"], ["product"]),
        helper.make_node("Sigmoid", ["product"], ["sigmoid"]),
        helper.make_node("Softmax", ["product"], ["softmax"], axis=1),
    ],
    name="activations",
    inputs=[
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [ACTIVATION_ROWS, ACTIVATION_COLUMNS])
    ],
    outputs=[
        helper.make_tensor_value_info(
            "sigmoid", TensorProto.FLOAT, [ACTIVATION_ROWS, ACTIVATION_COLUMNS]
        ),
        helper.make_tensor_value_info(
            "softmax", TensorProto.FLOAT, [ACTIVATION_ROWS, ACTIVATION_COLUMNS]
        ),
    ],
    initializer=[numpy_helper.from_array(activation_weight, "weight")],
)
model = helper.make_model(activations, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "activations.onnx")
product = test_input((ACTIVATION_ROWS, ACTIVATION_COLUMNS)).astype(np.float64) @ activation_weight
sigmoid = 1.0 / (1.0 + np.exp(-product))
softmax = np.exp(product - product.max(axis=1, keepdims=True))
softmax /= softmax.sum(axis=1, keepdims=True)
save_reference([sigmoid, softmax], "activations_reference.bin")

# A division by a constant before a sigmoid. MIGraphX turns the division into a multiplication
# before it converts operations to fp16.
SCALED_COLUMNS = 64
scaled = helper.make_graph(
    nodes=[
        helper.make_node("Div", ["x", "divisor"], ["quotient"]),
        helper.make_node("Sigmoid", ["quotient"], ["y"]),
    ],
    name="scaled_sigmoid",
    inputs=[
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [ACTIVATION_ROWS, SCALED_COLUMNS])
    ],
    outputs=[
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [ACTIVATION_ROWS, SCALED_COLUMNS])
    ],
    initializer=[numpy_helper.from_array(np.full((SCALED_COLUMNS,), 0.3, np.float32), "divisor")],
)
model = helper.make_model(scaled, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "scaled_sigmoid.onnx")
quotient = test_input((ACTIVATION_ROWS, SCALED_COLUMNS)).astype(np.float64) / np.float32(0.3)
save_reference([1.0 / (1.0 + np.exp(-quotient))], "scaled_sigmoid_reference.bin")

# Layer normalization of activations in the hundreds, whose variance overflows in fp16: an ONNX
# LayerNormalization, and the same computed from ReduceMean, Sub, Pow, ReduceMean, Sqrt and Div.
NORMALIZED_COLUMNS = 64
NORMALIZED_SCALE = 1000.0
normalized_info = helper.make_tensor_value_info(
    "x", TensorProto.FLOAT, [ACTIVATION_ROWS, NORMALIZED_COLUMNS]
)
normalized_output = helper.make_tensor_value_info(
    "y", TensorProto.FLOAT, [ACTIVATION_ROWS, NORMALIZED_COLUMNS]
)
layer_norm = helper.make_graph(
    nodes=[helper.make_node("LayerNormalization", ["x", "scale", "bias"], ["y"], axis=-1)],
    name="layer_norm",
    inputs=[normalized_info],
    outputs=[normalized_output],
    initializer=[
        numpy_helper.from_array(np.ones((NORMALIZED_COLUMNS,), np.float32), "scale"),
        numpy_helper.from_array(np.zeros((NORMALIZED_COLUMNS,), np.float32), "bias"),
    ],
)
model = helper.make_model(layer_norm, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
save(model, "layer_norm.onnx")
decomposed = helper.make_graph(
    nodes=[
        helper.make_node("ReduceMean", ["x"], ["mean"], axes=[-1]),
        helper.make_node("Sub", ["x", "mean"], ["deviation"]),
        helper.make_node("Pow", ["deviation", "two"], ["square"]),
        helper.make_node("ReduceMean", ["square"], ["variance"], axes=[-1]),
        helper.make_node("Sqrt", ["variance"], ["deviation_scale"]),
        helper.make_node("Div", ["deviation", "deviation_scale"], ["y"]),
    ],
    name="decomposed_layer_norm",
    inputs=[normalized_info],
    outputs=[normalized_output],
    initializer=[numpy_helper.from_array(np.array(2.0, np.float32), "two")],
)
model = helper.make_model(decomposed, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "decomposed_layer_norm.onnx")
normalized_input = NORMALIZED_SCALE * test_input((ACTIVATION_ROWS, NORMALIZED_COLUMNS)).astype(
    np.float64
)
deviation = normalized_input - normalized_input.mean(axis=1, keepdims=True)
variance = (deviation**2).mean(axis=1, keepdims=True)
save_reference([deviation / np.sqrt(variance + 1e-5)], "layer_norm_reference.bin")
save_reference([deviation / np.sqrt(variance)], "decomposed_layer_norm_reference.bin")


def layer_norm_branches(name, depth):
    """An If on `condition` whose branches hold a LayerNormalization `depth` levels down."""
    branch_outputs = []
    for branch in ("then", "else"):
        branch_name = f"{name}_{branch}"
        if depth == 1:
            node = helper.make_node(
                "LayerNormalization", ["x", "scale", "bias"], [branch_name], axis=-1
            )
        else:
            node = layer_norm_branches(branch_name, depth - 1)
            node.output[0] = branch_name
        branch_outputs.append(
            helper.make_graph(
                nodes=[node],
                name=branch_name,
                inputs=[],
                outputs=[
                    helper.make_tensor_value_info(
                        branch_name, TensorProto.FLOAT, [ACTIVATION_ROWS, NORMALIZED_COLUMNS]
                    )
                ],
            )
        )
    return helper.make_node(
        "If", ["condition"], [name], then_branch=branch_outputs[0], else_branch=branch_outputs[1]
    )


nested_if = layer_norm_branches("y", 2)
nested_if = helper.make_graph(
    nodes=[nested_if],
    name="nested_if_layer_norm",
    inputs=[normalized_info],
    outputs=[normalized_output],
    initializer=[
        numpy_helper.from_array(np.ones((NORMALIZED_COLUMNS,), np.float32), "scale"),
        numpy_helper.from_array(np.zeros((NORMALIZED_COLUMNS,), np.float32), "bias"),
        numpy_helper.from_array(np.array(True), "condition"),
    ],
)
model = helper.make_model(nested_if, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
save(model, "nested_if_layer_norm.onnx")

# SimplifiedLayerNormalization is in ONNX Runtime's default domain, which the checker does not
# know, and SkipSimplifiedLayerNormalization in com.microsoft (the skip input is zero here).
simplified = helper.make_graph(
    nodes=[
        helper.make_node(
            "SimplifiedLayerNormalization", ["x", "scale"], ["y"], axis=-1, epsilon=1e-5
        )
    ],
    name="simplified_layer_norm",
    inputs=[normalized_info],
    outputs=[normalized_output],
    initializer=[numpy_helper.from_array(np.ones((NORMALIZED_COLUMNS,), np.float32), "scale")],
)
model = helper.make_model(simplified, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
save(model, "simplified_layer_norm.onnx", check=False)
skip_simplified = helper.make_graph(
    nodes=[
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            ["x", "skip", "scale"],
            ["y"],
            domain="com.microsoft",
            epsilon=1e-5,
        )
    ],
    name="skip_simplified_layer_norm",
    inputs=[normalized_info],
    outputs=[normalized_output],
    initializer=[
        numpy_helper.from_array(
            np.zeros((ACTIVATION_ROWS, NORMALIZED_COLUMNS), np.float32), "skip"
        ),
        numpy_helper.from_array(np.ones((NORMALIZED_COLUMNS,), np.float32), "scale"),
    ],
)
model = helper.make_model(
    skip_simplified,
    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
)
model.ir_version = 9
save(model, "skip_simplified_layer_norm.onnx")
mean_square = (normalized_input**2).mean(axis=1, keepdims=True)
save_reference(
    [normalized_input / np.sqrt(mean_square + 1e-5)], "simplified_layer_norm_reference.bin"
)

# A reciprocal square root with no normalization node, which MIGraphX makes `rsqrt`.
reciprocal_root = helper.make_graph(
    nodes=[
        helper.make_node("Abs", ["x"], ["magnitude"]),
        helper.make_node("Sqrt", ["magnitude"], ["root"]),
        helper.make_node("Reciprocal", ["root"], ["reciprocal_root"]),
        helper.make_node("Sigmoid", ["reciprocal_root"], ["y"]),
    ],
    name="reciprocal_root_sigmoid",
    inputs=[normalized_info],
    outputs=[normalized_output],
)
model = helper.make_model(reciprocal_root, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 9
save(model, "reciprocal_root_sigmoid.onnx")

# Max pooling of x [1, 2, height, 8] over 2x2 windows with stride 2, and over 1x1 windows with a
# stride of 300 rows: the output heights are floor divisions of the dynamic height.
pool = helper.make_graph(
    nodes=[
        helper.make_node("MaxPool", ["x"], ["halved"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("MaxPool", ["x"], ["sparse"], kernel_shape=[1, 1], strides=[300, 1]),
    ],
    name="pool_network",
    inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, "height", 8])],
    outputs=[
        helper.make_tensor_value_info("halved", TensorProto.FLOAT, [1, 2, "halved_height", 4]),
        helper.make_tensor_value_info("sparse", TensorProto.FLOAT, [1, 2, "sparse_height", 8]),
    ],
)
model = helper.make_model(pool, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "pool_network.onnx")

# Per-row ReLU of x [rows, 4]. rows_scaled.onnx also returns b * 2 for a second input b [4], and
# rows.onnx the column sums of x: outputs that are not empty when there are no rows.
ROWS = "rows"
row_input = helper.make_tensor_value_info("x", TensorProto.FLOAT, [ROWS, 4])
relu_output = helper.make_tensor_value_info("relu", TensorProto.FLOAT, [ROWS, 4])
for name, nodes, inputs, outputs, initializers in (
    (
        "rows_scaled.onnx",
        [
            helper.make_node("Relu", ["x"], ["relu"]),
            helper.make_node("Mul", ["b", "two"], ["scaled"]),
        ],
        [row_input, helper.make_tensor_value_info("b", TensorProto.FLOAT, [4])],
        [relu_output, helper.make_tensor_value_info("scaled", TensorProto.FLOAT, [4])],
        [numpy_helper.from_array(np.array([2.0], np.float32), "two")],
    ),
    (
        "rows.onnx",
        [
            helper.make_node("Relu", ["x"], ["relu"]),
            helper.make_node("ReduceSum", ["x", "axes"], ["column_sum"], keepdims=0),
        ],
        [row_input],
        [relu_output, helper.make_tensor_value_info("column_sum", TensorProto.FLOAT, [4])],
        [numpy_helper.from_array(np.array([0], np.int64), "axes")],
    ),
):
    graph = helper.make_graph(nodes, "rows", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    save(model, name)

# Outputs of x [rows, 4] with a shape in the model: its ReLU, x reshaped to [rows * 4], the row
# sums [rows], which have one element when there is one row, as a scalar does, and the ReLU of x
# after Squeeze with no axes, which drops the rows dimension only when there is one row.
for name, nodes, y_dims, initializers in (
    ("rows_relu.onnx", [helper.make_node("Relu", ["x"], ["y"])], [ROWS, 4], []),
    (
        "squeezed_relu.onnx",
        [
            helper.make_node("Squeeze", ["x"], ["squeezed"]),
            helper.make_node("Relu", ["squeezed"], ["y"]),
        ],
        [ROWS, 4],
        [],
    ),
    (
        "rows_reshaped.onnx",
        [helper.make_node("Reshape", ["x", "flat"], ["y"])],
        ["flat_rows"],
        [numpy_helper.from_array(np.array([-1], np.int64), "flat")],
    ),
    (
        "row_sums.onnx",
        [helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
        [ROWS],
        [numpy_helper.from_array(np.array([1], np.int64), "axes")],
    ),
):
    graph = helper.make_graph(
        nodes,
        "rows",
        [row_input],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, y_dims)],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    save(model, name)

# Squeeze of x [rows, 4] with no axes, declared [4]: what it computes with one row. With more rows
# it keeps both dimensions.
graph = helper.make_graph(
    [helper.make_node("Squeeze", ["x"], ["y"])],
    "squeezed_declared",
    [row_input],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "squeezed_declared.onnx")

# Of x [rows, 4]: the index of the largest element of each row, an INT64 output [rows], and the
# column sums kept as [1, 4], a static output of a model with a dynamic input.
graph = helper.make_graph(
    [
        helper.make_node("ArgMax", ["x"], ["index"], axis=1, keepdims=0),
        helper.make_node("ReduceSum", ["x", "axes"], ["column_sums"], keepdims=1),
    ],
    "rows_argmax",
    [row_input],
    [
        helper.make_tensor_value_info("index", TensorProto.INT64, [ROWS]),
        helper.make_tensor_value_info("column_sums", TensorProto.FLOAT, [1, 4]),
    ],
    initializer=[numpy_helper.from_array(np.array([0], np.int64), "axes")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "rows_argmax.onnx")

# Outputs the model gives no shape, of x [rows, 4]: its ReLU, and Squeeze with no axes, which drops
# the rows dimension only when there is one row. The ONNX checker requires a shape for graph
# outputs, so these are saved unchecked.
for name, nodes in (
    ("shapeless_output.onnx", [helper.make_node("Relu", ["x"], ["y"])]),
    ("squeezed.onnx", [helper.make_node("Squeeze", ["x"], ["y"])]),
):
    graph = helper.make_graph(
        nodes,
        "shapeless_output",
        [row_input],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.save(model, str(here.with_name(name)))

# The sum of every element of x [rows, 4] or [3, 4], a scalar, which the model declares as one
# or gives no shape.
for name, rows, y_dims in (
    ("scalar_sum.onnx", ROWS, []),
    ("scalar_sum_static.onnx", 3, []),
    ("scalar_sum_shapeless.onnx", ROWS, None),
    ("scalar_sum_shapeless_static.onnx", 3, None),
):
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
        "scalar_sum",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [rows, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, y_dims)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    if y_dims is None:
        onnx.save(model, str(here.with_name(name)))
    else:
        save(model, name)

# The product of a [4] and b [4], a scalar, unsqueezed to [1, 1], which the model gives no shape or
# declares. MIGraphX reads it with one dimension.
for name, y_dims in (
    ("unsqueezed_scalar.onnx", None),
    ("unsqueezed_scalar_declared.onnx", [1, 1]),
):
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["a", "b"], ["product"]),
            helper.make_node("Unsqueeze", ["product", "axes"], ["y"]),
        ],
        "unsqueezed_scalar",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, y_dims)],
        initializer=[numpy_helper.from_array(np.array([0, 1], np.int64), "axes")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    if y_dims is None:
        onnx.save(model, str(here.with_name(name)))
    else:
        save(model, name)

# The indices of the nonzero elements of x [4], [1, n], and those squeezed, declared [1, n] or [n].
# The input is static, but MIGraphX gives these outputs a dynamic shape, of one dimension when
# squeezed.
squeezed_nonzero = [
    helper.make_node("NonZero", ["x"], ["indices"]),
    helper.make_node("Squeeze", ["indices"], ["y"]),
]
for name, nodes, y_dims in (
    ("nonzero.onnx", [helper.make_node("NonZero", ["x"], ["y"])], [1, "n"]),
    ("nonzero_squeezed.onnx", squeezed_nonzero, [1, "n"]),
    ("nonzero_squeezed_1d.onnx", squeezed_nonzero, ["n"]),
):
    graph = helper.make_graph(
        nodes,
        "nonzero",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("y", TensorProto.INT64, y_dims)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    save(model, name)

# y = x * s for x [rows, 4] and a scalar s.
graph = helper.make_graph(
    [helper.make_node("Mul", ["x", "s"], ["y"])],
    "scalar_scale",
    [row_input, helper.make_tensor_value_info("s", TensorProto.FLOAT, [])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [ROWS, 4])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "scalar_scale.onnx")

# A 3x3 convolution of image [batch, 3, 8, 8] with 4 filters, transposed to y [batch, 8, 8, 4].
# MIGraphX lays the convolution out channels-last and gives y the memory order of the transposed
# convolution, which is not row-major.
rng = np.random.default_rng(3)
layout_weight = rng.uniform(-0.5, 0.5, (FILTERS, CHANNELS, 3, 3)).astype(np.float32)
layout_bias = rng.uniform(-0.1, 0.1, (FILTERS,)).astype(np.float32)
graph = helper.make_graph(
    nodes=[
        helper.make_node("Conv", ["image", "weight", "bias"], ["conv"], pads=[1, 1, 1, 1]),
        helper.make_node("Transpose", ["conv"], ["y"], perm=[0, 2, 3, 1]),
    ],
    name="transposed_conv",
    inputs=[
        helper.make_tensor_value_info("image", TensorProto.FLOAT, [BATCH, CHANNELS, SIZE, SIZE])
    ],
    outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [BATCH, SIZE, SIZE, FILTERS])],
    initializer=[
        numpy_helper.from_array(layout_weight, "weight"),
        numpy_helper.from_array(layout_bias, "bias"),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "transposed_conv.onnx")
image = test_input((REFERENCE_BATCH, CHANNELS, SIZE, SIZE))
padded = np.pad(image, ((0, 0), (0, 0), (1, 1), (1, 1)))
conv = np.zeros((REFERENCE_BATCH, FILTERS, SIZE, SIZE), np.float64)
for y in range(3):
    for x in range(3):
        window = padded[:, :, y : y + SIZE, x : x + SIZE]
        conv += np.einsum("nchw,fc->nfhw", window, layout_weight[:, :, y, x])
conv += layout_bias[None, :, None, None]
save_reference([conv.transpose(0, 2, 3, 1)], "transposed_conv_reference.bin")

# Twelve outputs of x [3, 4], y0 to y11, where yk = x + k: MIGraphX names outputs from the eleventh
# differently.
MANY_OUTPUTS = 12
graph = helper.make_graph(
    nodes=[helper.make_node("Add", ["x", f"c{k}"], [f"y{k}"]) for k in range(MANY_OUTPUTS)],
    name="many_outputs",
    inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 4])],
    outputs=[
        helper.make_tensor_value_info(f"y{k}", TensorProto.FLOAT, [3, 4])
        for k in range(MANY_OUTPUTS)
    ],
    initializer=[
        numpy_helper.from_array(np.array([k], np.float32), f"c{k}") for k in range(MANY_OUTPUTS)
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "many_outputs.onnx")
x = test_input((3, 4))
save_reference([x + np.float32(k) for k in range(MANY_OUTPUTS)], "many_outputs_reference.bin")

# Of x [3, 4]: y = ReLU(x), c = a constant [2, 3] and z = x + 1, in that order. MIGraphX returns c
# from memory of its own rather than an output buffer.
constant = np.arange(6, dtype=np.float32).reshape(2, 3)
graph = helper.make_graph(
    nodes=[
        helper.make_node("Relu", ["x"], ["y"]),
        helper.make_node("Constant", [], ["c"], value=numpy_helper.from_array(constant, "value")),
        helper.make_node("Add", ["x", "one"], ["z"]),
    ],
    name="constant_output",
    inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 4])],
    outputs=[
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 4]),
        helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 3]),
        helper.make_tensor_value_info("z", TensorProto.FLOAT, [3, 4]),
    ],
    initializer=[numpy_helper.from_array(np.array([1.0], np.float32), "one")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "constant_output.onnx")
save_reference([np.maximum(x, 0), constant, x + np.float32(1)], "constant_output_reference.bin")

# Of x [3, 4]: y = x * 3 as a DOUBLE, c = a DOUBLE constant [2, 3] and z = x + 1, in that order.
double_constant = np.arange(6, dtype=np.float64).reshape(2, 3) / 8 - 0.25
graph = helper.make_graph(
    nodes=[
        helper.make_node("Cast", ["x"], ["x_double"], to=TensorProto.DOUBLE),
        helper.make_node("Mul", ["x_double", "three"], ["y"]),
        helper.make_node(
            "Constant", [], ["c"], value=numpy_helper.from_array(double_constant, "value")
        ),
        helper.make_node("Add", ["x", "one"], ["z"]),
    ],
    name="double_output",
    inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 4])],
    outputs=[
        helper.make_tensor_value_info("y", TensorProto.DOUBLE, [3, 4]),
        helper.make_tensor_value_info("c", TensorProto.DOUBLE, [2, 3]),
        helper.make_tensor_value_info("z", TensorProto.FLOAT, [3, 4]),
    ],
    initializer=[
        numpy_helper.from_array(np.array([3.0], np.float64), "three"),
        numpy_helper.from_array(np.array([1.0], np.float32), "one"),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "double_output.onnx")
save_reference(
    [x.astype(np.float64) * 3, double_constant, x + np.float32(1)], "double_output_reference.bin"
)

# Of t, a DOUBLE [2, 3], x [2, 3] and s, a DOUBLE scalar: y = t as a FLOAT + x, and u = t * s as a
# DOUBLE.
graph = helper.make_graph(
    nodes=[
        helper.make_node("Cast", ["t"], ["t_float"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["t_float", "x"], ["y"]),
        helper.make_node("Mul", ["t", "s"], ["u"]),
    ],
    name="double_input",
    inputs=[
        helper.make_tensor_value_info("t", TensorProto.DOUBLE, [2, 3]),
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3]),
        helper.make_tensor_value_info("s", TensorProto.DOUBLE, []),
    ],
    outputs=[
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3]),
        helper.make_tensor_value_info("u", TensorProto.DOUBLE, [2, 3]),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
save(model, "double_input.onnx")
t = test_input((2, 3))
x_six = test_input((12,))[6:].reshape(2, 3)
save_reference([t + x_six, t.astype(np.float64) * 2.5], "double_input_reference.bin")

# y = AutowareTestFillSeven(x, buffer) + x = x + 7, where the test plugin library registers the
# operator. As a MIGraphX custom operator that runs on the GPU must, it writes its result into
# one of its inputs, here the buffer passed last. The `buffer` graph input exists only because
# nothing in an ONNX graph can supply that allocation; a model written for a TensorRT plugin has no
# such input.
custom = helper.make_graph(
    nodes=[
        helper.make_node("AutowareTestFillSeven", ["x", "buffer"], ["sevens"]),
        helper.make_node("Add", ["sevens", "x"], ["y"]),
    ],
    name="custom_op_network",
    inputs=[
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [16]),
        helper.make_tensor_value_info("buffer", TensorProto.FLOAT, [16]),
    ],
    outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [16])],
)
model = helper.make_model(custom, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
onnx.save(model, str(here.with_name("custom_op_network.onnx")))

print("wrote the test models and references")
