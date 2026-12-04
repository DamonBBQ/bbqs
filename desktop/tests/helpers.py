"""Shared test helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def make_dummy_onnx(path: Path, size: int = 64, classes: int = 80) -> Path:
    """Create a constant-output YOLOv8-style ONNX model for pipeline tests."""
    import onnx
    from onnx import TensorProto, helper

    channels = 4 + classes
    values = np.zeros((1, channels, 4), dtype=np.float32)
    values[0, 0, 0] = size / 2.0
    values[0, 1, 0] = size / 2.0
    values[0, 2, 0] = size / 5.0
    values[0, 3, 0] = size / 5.0
    values[0, 4, 0] = 0.9
    tensor = helper.make_tensor(
        "detections", TensorProto.FLOAT, [1, channels, 4], values.flatten().tolist()
    )
    graph = helper.make_graph(
        nodes=[helper.make_node("Constant", [], ["output0"], value=tensor)],
        name="dummy-yolov8",
        inputs=[
            helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])
        ],
        outputs=[
            helper.make_tensor_value_info(
                "output0", TensorProto.FLOAT, [1, channels, 4]
            )
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="bbqs-vision-tests",
        opset_imports=[helper.make_opsetid("", 12)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path
