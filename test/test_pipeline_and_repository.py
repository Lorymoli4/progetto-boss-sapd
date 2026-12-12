import os
import cv2
import numpy as np
from typing import List, Dict, Any
from src.annotators.base_annotator import BaseAnnotator
from src.repository.dataset_repository import DatasetRepository
from src.pipeline.cycle_observer import ExperimentLoggerObserver
from src.pipeline.active_learning_pipeline import ActiveLearningPipeline
from src.evaluation.metrics import calculate_iou, evaluate_pre_labels


class _MockTeacher(BaseAnnotator):
    def predict(self, image_path: str, text_prompts: List[str]) -> List[Dict[str, Any]]:
        # Restituisce 1 TP (match esatto con GT) e 1 FP (fuori bersaglio)
        return [
            {"cls": "pothole", "score": 0.85, "bbox_xyxy": [10.0, 10.0, 60.0, 60.0]},
            {"cls": "noise", "score": 0.60, "bbox_xyxy": [300.0, 300.0, 350.0, 350.0]},
        ]


class _MockALPipeline(ActiveLearningPipeline):
    def select_batch(self, candidates: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        return candidates[:k]

    def train_and_evaluate_student(
        self,
        cycle_idx: int,
        export_paths: Dict[str, str],
        test_records: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        return {"precision": 0.5 + 0.1 * cycle_idx, "recall": 0.6, "map50": 0.4 + 0.15 * cycle_idx}


def test_iou_and_prelabel_metrics():
    assert calculate_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert calculate_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    batch = [
        {
            "image_id": 1,
            "detections": [{"bbox": [10, 10, 50, 50], "score": 0.8}],
        }
    ]
    hidden_gt = [
        {"image_id": 1, "bbox": [10, 10, 40, 40]},  # x1=10,y1=10,x2=50,y2=50 -> TP
        {"image_id": 1, "bbox": [100, 100, 20, 20]},  # FN
    ]
    metrics = evaluate_pre_labels(batch, hidden_gt, iou_threshold=0.5)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


def test_end_to_end_template_method_repository_and_observer(tmp_path):
    images_dir = tmp_path / "imgs"
    images_dir.mkdir()
    full_pool = []

    for img_id in [1, 2]:
        p = images_dir / f"img_{img_id}.jpg"
        cv2.imwrite(str(p), np.zeros((400, 400, 3), dtype=np.uint8))
        full_pool.append({"image_id": img_id, "full_path": str(p)})

    # Ogni immagine ha 2 GT: una verrà trovata dal MockTeacher (TP), una mancata (FN)
    hidden_gt = [
        {"image_id": 1, "category_id": 2, "bbox": [10.0, 10.0, 50.0, 50.0]},
        {"image_id": 1, "category_id": 2, "bbox": [150.0, 150.0, 40.0, 40.0]},
        {"image_id": 2, "category_id": 2, "bbox": [10.0, 10.0, 50.0, 50.0]},
        {"image_id": 2, "category_id": 2, "bbox": [150.0, 150.0, 40.0, 40.0]},
    ]

    repo = DatasetRepository(
        base_dir=str(tmp_path / "repo"),
        strategy_name="Uncertainty",
        images_dir=str(images_dir),
    )
    observer = ExperimentLoggerObserver(
        output_dir=str(tmp_path / "logs"),
        strategy_name="uncertainty",
    )

    pipeline = _MockALPipeline(
        teacher_annotator=_MockTeacher(),
        annotator_name="MockTeacher",
        repository=repo,
        text_prompts=["pothole"],
        hidden_gt=hidden_gt,
        budget_k=1,
        observers=[observer],
    )

    reports = pipeline.run(full_pool=full_pool, test_records=[], num_cycles=2)

    assert len(reports) == 2
    assert repo.current_version == 2
    assert repo.count() == 2
    # Nel ciclo 1 (1 immagine): 1 TP confermato, 1 FP rimosso, 1 FN aggiunto
    assert reports[0]["oracle_validation"]["confirmed_tp"] == 1
    assert reports[0]["oracle_validation"]["removed_fp"] == 1
    assert reports[0]["oracle_validation"]["added_fn"] == 1
    assert os.path.exists(reports[0]["artifacts"]["snapshot_path"])
    assert len(observer.history) == 2