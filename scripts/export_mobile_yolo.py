"""Export the convolutional YOLO heads as NHWC LiteRT graphs for Android delegates.

Use TF 2.18, ONNX, NumPy and Pillow. We keep the original trained weights, remove
only the distribution-to-box decoder, and return 3 spatial grids of 64+6 logits.
"""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
import tensorflow as tf


def convert(source, output):
    graph = onnx.load(source).graph
    size = graph.input[0].type.tensor_type.shape.dim[-1].dim_value
    weights = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    heads = [[f"/model.22/cv{branch}.{i}/cv{branch}.{i}.2/Conv_output_0"
              for branch in (2, 3)] for i in range(3)]
    needed = {key for pair in heads for key in pair}
    nodes = []
    for n in reversed(graph.node):
        if needed.intersection(n.output):
            nodes.append(n)
            needed.update(n.input)
    nodes.reverse()

    @tf.function(input_signature=[tf.TensorSpec([1, size, size, 3], tf.float32)])
    def inference(image):
        data = {"images": image, **weights}
        for n in nodes:
            a = {v.name: helper.get_attribute_value(v) for v in n.attribute}
            args = [data[key] for key in n.input if key]
            op = n.op_type
            if op == "Conv":
                x, filt, bias = args
                assert a.get("group", 1) == 1 and a.get("dilations", [1,1]) == [1,1]
                top, left, bottom, right = a.get("pads", [0]*4)
                sy, sx = a["strides"]
                # SAME uses a different leading pad for even inputs at stride 2.
                padding = "VALID"
                if any((top, left, bottom, right)):
                    if (sy,sx)==(1,1) and top==bottom and left==right:
                        padding = "SAME"
                    else:
                        x = tf.pad(x, [[0,0],[top,bottom],[left,right],[0,0]])
                result = tf.nn.bias_add(tf.nn.conv2d(x, filt.transpose(2,3,1,0), [1,sy,sx,1], padding), bias)
            elif op == "Constant":
                result = numpy_helper.to_array(a["value"])
            elif op == "Sigmoid":
                result = tf.sigmoid(args[0])
            elif op == "Mul":
                result = args[0] * args[1]
            elif op == "Add":
                result = args[0] + args[1]
            elif op == "Split":
                assert a["axis"] == 1
                data.update(zip(n.output, tf.split(args[0], list(args[1]), axis=-1)))
                continue
            elif op == "Concat":
                assert a["axis"] == 1
                result = tf.concat(args, -1)
            elif op == "Resize":
                assert a["mode"] == b"nearest" and list(args[-1]) == [1,1,2,2]
                h, w = args[0].shape[1:3]
                result = tf.image.resize(args[0], [2*h, 2*w], method="nearest")
            elif op == "MaxPool":
                assert a["strides"] == [1,1] and a["pads"] == [2,2,2,2]
                result = tf.nn.max_pool2d(args[0], 5, 1, "SAME")
            else:
                raise ValueError(f"Unsupported backbone operation {op}")
            data[n.output[0]] = result
        return tuple(tf.concat([data[b],data[c]], -1) for b,c in heads)

    converter = tf.lite.TFLiteConverter.from_concrete_functions([inference.get_concrete_function()])
    output.write_bytes(converter.convert())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    convert(args.source, args.output)
