import json
import os
import cv2
import numpy as np
from src.adapters.dataset_adapter import COCODatasetAdapter
from src.adapters.dataset_exporter import DatasetExporter


def _create_mock_coco_and_vocab(tmp_path):
    coco_path = tmp_path / "labels.json"
    vocab_path = tmp_path / "vocabulary.json"

    coco_payload = {
        "categories": [
            {"id": 1, "name": "chair"},
            {"id": 2, "name": "pothole"},
            {"id": 3, "name": "curb"},
        ],
        "images": [
            {"id": 10, "file_name": "img_010.jpg", "width": 640, "height": 480},
            {"id": 20, "file_name": "img_020.jpg", "width": 640, "height": 480},
        ],
        "annotations": [
            {"id": 101, "image_id": 10, "category_id": 1, "bbox": [10, 10, 50, 50]},
            {"id": 102, "image_id": 10, "category_id": 2, "bbox": [100, 120, 80, 40]},
            {"id": 103, "image_id": 20, "category_id": 3, "bbox": [200, 300, 120, 60]},
        ],
    }

    vocab_payload = {
        "target_classes": {
            "pothole": ["pothole", "road hole"],
            "curb": ["curb", "sidewalk edge"],
        }
    }

    coco_path.write_text(json.dumps(coco_payload), encoding="utf-8")
    vocab_path.write_text(json.dumps(vocab_payload), encoding="utf-8")
    return str(coco_path), str(vocab_path)


def test_coco_adapter_splits_visible_and_hidden_gt(tmp_path):
    coco_path, vocab_path = _create_mock_coco_and_vocab(tmp_path)
    adapter = COCODatasetAdapter(annotation_path=coco_path, config_vocab_path=vocab_path)

    images, visible_anns, hidden_gt = adapter.get_unlabeled_pool_and_ground_truth()
    prompts = adapter.get_all_text_prompts()

    assert len(images) == 2
    assert len(visible_anns) == 1
    assert visible_anns[0]["category_id"] == 1
    assert len(hidden_gt) == 2
    assert {ann["category_id"] for ann in hidden_gt} == {2, 3}
    assert prompts == ["pothole", "road hole", "curb", "sidewalk edge"]


def test_boss_perception_schema_export(tmp_path):
    coco_path, vocab_path = _create_mock_coco_and_vocab(tmp_path)
    adapter = COCODatasetAdapter(annotation_path=coco_path, config_vocab_path=vocab_path)

    frame = adapter.export_to_boss_perception_format(
        image_info={"id": 10},
        detections=[{"bbox_xyxy": [10.0, 20.0, 50.0, 60.0], "cls": "curb", "score": 0.88}],
    )

    assert frame["schema"] == "boss.perception/0.1"
    assert frame["frame_idx"] == 10
    assert len(frame["detections"]) == 1
    assert frame["detections"][0]["cls"] == "curb"


def test_dataset_exporter_coco_and_yolo_formats(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    img_path = images_dir / "sample.jpg"
    dummy_img = np.zeros((400, 800, 3), dtype=np.uint8)
    cv2.imwrite(str(img_path), dummy_img)

    records = [
        {
            "image_id": 1,
            "file_name": "sample.jpg",
            "provenance": {"annotator_model": "test-model", "strategy": "Random"},
            "verified_annotations": [
                {"category_id": 2, "bbox": [200.0, 100.0, 400.0, 200.0]}
            ],
        }
    ]

    exporter = DatasetExporter(output_base_dir=str(tmp_path / "exports"))
    coco_out = exporter.export_to_coco(
        dataset_records=records,
        version_tag="v1_test",
        categories=[{"id": 1, "name": "obstacle"}],
        images_dir=str(images_dir),
    )
    yolo_dir = exporter.export_to_yolo(
        dataset_records=records,
        version_tag="v1_test",
        category_mapping={2: 0},
        images_dir=str(images_dir),
    )

    assert os.path.exists(coco_out)
    txt_file = os.path.join(yolo_dir, "sample.txt")
    assert os.path.exists(txt_file)

    parts = open(txt_file, encoding="utf-8").read().strip().split()
    assert parts[0] == "0"
    assert abs(float(parts[1]) - 0.500000) < 1e-5  # xc = (200 + 200) / 800 = 0.5
    assert abs(float(parts[2]) - 0.500000) < 1e-5  # yc = (100 + 100) / 400 = 0.5
    assert abs(float(parts[3]) - 0.500000) < 1e-5  # w  = 400 / 800 = 0.5
    assert abs(float(parts[4]) - 0.500000) < 1e-5  # h  = 200 / 400 = 0.5