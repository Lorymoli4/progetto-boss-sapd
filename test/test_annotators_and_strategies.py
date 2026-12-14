from typing import List, Dict, Any
from src.annotators.base_annotator import BaseAnnotator
from src.annotators.composite_annotator import CompositeAnnotator
from src.active_learning.strategies import ActiveLearningStrategies
from unittest.mock import patch
from src.annotators.annotator_factory import AnnotatorFactory
import pytest

class _StubAnnotator(BaseAnnotator):
    def __init__(self, outputs: List[Dict[str, Any]]):
        self._outputs = outputs

    def predict(self, image_path: str, text_prompts: List[str]) -> List[Dict[str, Any]]:
        return list(self._outputs)


def test_composite_annotator_merges_and_suppresses_duplicates():
    # Box quasi identiche (IoU > 0.5) da due modelli diversi + una box distinta
    teacher = _StubAnnotator([
        {"cls": "curb", "score": 0.90, "bbox_xyxy": [10.0, 10.0, 110.0, 110.0]},
    ])
    student = _StubAnnotator([
        {"cls": "obstacle", "score": 0.65, "bbox_xyxy": [12.0, 12.0, 112.0, 112.0]},
        {"cls": "chair", "score": 0.80, "bbox_xyxy": [200.0, 200.0, 300.0, 300.0]},
    ])

    composite = CompositeAnnotator(annotators=[teacher, student], iou_threshold=0.50)
    merged = composite.predict("dummy.jpg", ["curb"])

    assert len(merged) == 2
    assert merged[0]["score"] == 0.90
    assert merged[0]["cls"] == "curb"
    assert merged[1]["score"] == 0.80
    assert "fusion_strategy" in merged[0]


def test_uncertainty_sampling_selects_lowest_confidence():
    pool = [
        {"image_id": 1, "detections": [{"score": 0.95}]},
        {"image_id": 2, "detections": [{"score": 0.56}, {"score": 0.60}]},
        {"image_id": 3, "detections": [{"score": 0.82}]},
    ]
    selected = ActiveLearningStrategies.uncertainty_sampling(pool, batch_size=2)
    selected_ids = [item["image_id"] for item in selected]
    assert selected_ids == [2, 3]


def test_diversity_sampling_maximizes_embedding_distance():
    pool = [
        {"image_id": 1, "embedding": [1.0, 0.0, 0.0]},
        {"image_id": 2, "embedding": [0.99, 0.01, 0.0]},
        {"image_id": 3, "embedding": [0.0, 1.0, 0.0]},
    ]
    selected = ActiveLearningStrategies.diversity_sampling(list(pool), batch_size=2)
    selected_ids = [item["image_id"] for item in selected]
    assert selected_ids == [1, 3]




def test_annotator_factory_creates_composite_and_rejects_unknown():
    with patch("src.annotators.annotator_factory.YOLOWorldAnnotator") as mock_yw, \
         patch("src.annotators.annotator_factory.TraditionalYOLOAnnotator") as mock_trad:

        annotator = AnnotatorFactory.create_annotator(
            "composite",
            {
                "yolo_world_weights": "weights/yolov8s-world.pt",
                "traditional_weights": "weights/yolov8n.pt",
                "confidence_threshold": 0.55,
                "iou_threshold": 0.50,
            },
        )

        assert isinstance(annotator, CompositeAnnotator)
        assert len(annotator.annotators) == 2
        mock_yw.assert_called_once()
        mock_trad.assert_called_once()

    with pytest.raises(ValueError):
        AnnotatorFactory.create_annotator("modello_inesistente", {})