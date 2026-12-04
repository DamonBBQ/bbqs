from __future__ import annotations

import numpy as np
import pytest

from models.classes import COCO_CLASSES
from models.postprocess import PostprocessError, Postprocessor
from models.preprocess import LetterboxMeta


def make_v8_output(score=0.9, cx=320.0, cy=320.0, w=100.0, h=100.0):
    output = np.zeros((1, 84, 10), dtype=np.float32)
    output[0, 0, 0] = cx
    output[0, 1, 0] = cy
    output[0, 2, 0] = w
    output[0, 3, 0] = h
    output[0, 4, 0] = score
    return output


def test_decode_yolov8_layout():
    post = Postprocessor(conf_threshold=0.5, class_names=COCO_CLASSES)
    detections = post.decode(
        make_v8_output(), LetterboxMeta(1.0, 0.0, 0.0), (640, 640)
    )
    assert len(detections) == 1
    detection = detections[0]
    assert detection.name == "person"
    assert detection.class_id == 0
    assert detection.score == pytest.approx(0.9)
    assert detection.bbox == pytest.approx((270.0, 270.0, 370.0, 370.0))


def test_decode_yolov5_layout_uses_objectness():
    output = np.zeros((1, 85, 10), dtype=np.float32)
    output[0, 0, 0], output[0, 1, 0] = 100.0, 100.0
    output[0, 2, 0], output[0, 3, 0] = 40.0, 40.0
    output[0, 4, 0] = 0.8  # objectness
    output[0, 5, 0] = 0.9  # person
    post = Postprocessor(conf_threshold=0.5, class_names=COCO_CLASSES)
    detections = post.decode(output, LetterboxMeta(1.0, 0.0, 0.0), (640, 640))
    assert len(detections) == 1
    assert detections[0].score == pytest.approx(0.72)
    assert detections[0].name == "person"


def test_decode_decoded_layout():
    output = np.zeros((1, 30, 6), dtype=np.float32)
    output[0, 0] = [320.0, 320.0, 100.0, 100.0, 0.9, 2.0]
    post = Postprocessor(conf_threshold=0.5, class_names=COCO_CLASSES)
    detections = post.decode(output, LetterboxMeta(1.0, 0.0, 0.0), (640, 640))
    assert len(detections) == 1
    assert detections[0].name == "car"
    assert detections[0].class_id == 2


def test_conf_filter_and_empty():
    post = Postprocessor(conf_threshold=0.95, class_names=COCO_CLASSES)
    assert post.decode(make_v8_output(score=0.9), LetterboxMeta(1.0, 0, 0), (640, 640)) == []


def test_nms_suppresses_same_class_but_keeps_other_classes():
    output = make_v8_output(score=0.9)
    output[0, 0, 1] = output[0, 0, 0]
    output[0, 1, 1] = output[0, 1, 0]
    output[0, 2, 1] = output[0, 2, 0]
    output[0, 3, 1] = output[0, 3, 0]
    output[0, 4, 1] = 0.8
    output[0, 6, 1] = 0.85  # overlapping class 2
    post = Postprocessor(conf_threshold=0.5, class_names=COCO_CLASSES)
    detections = post.decode(output, LetterboxMeta(1.0, 0, 0), (640, 640))
    assert len(detections) == 2
    assert {detection.class_id for detection in detections} == {0, 2}


def test_scale_back_to_original_frame():
    post = Postprocessor(conf_threshold=0.5, class_names=COCO_CLASSES)
    detections = post.decode(
        make_v8_output(), LetterboxMeta(ratio=0.5, pad_x=0.0, pad_y=0.0), (1280, 1280)
    )
    assert len(detections) == 1
    assert detections[0].bbox == pytest.approx((540.0, 540.0, 740.0, 740.0))


def test_boxes_are_clipped_to_frame():
    post = Postprocessor(conf_threshold=0.5, class_names=COCO_CLASSES)
    detections = post.decode(
        make_v8_output(cx=10, cy=10, w=100, h=100),
        LetterboxMeta(1.0, 0, 0),
        (640, 640),
    )
    x1, y1, x2, y2 = detections[0].bbox
    assert (x1, y1) == (0.0, 0.0)
    assert x2 <= 640 and y2 <= 640


def test_unknown_layout_raises():
    post = Postprocessor(class_names=("a", "b", "c"))
    with pytest.raises(PostprocessError):
        post.decode(np.zeros((1, 10, 9), dtype=np.float32), LetterboxMeta(1, 0, 0), (10, 10))


def test_invalid_layout_name_rejected():
    with pytest.raises(ValueError):
        Postprocessor(layout="rtdetr")
