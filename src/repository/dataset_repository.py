import json
import os
from datetime import datetime, timezone
from typing import List, Dict, Any, Set
from src.adapters.dataset_exporter import DatasetExporter


class DatasetRepository:
    """
    Repository Pattern (RF6, RNF1): gestisce la persistenza versionata del dataset
    incrementale attraverso i cicli di Active Learning, garantendo integrità e provenance.
    """

    def __init__(self, base_dir: str, strategy_name: str, images_dir: str):
        self.base_dir = base_dir
        self.strategy_name = strategy_name
        self.images_dir = images_dir
        self.versions_dir = os.path.join(base_dir, "versions")
        self.exports_dir = os.path.join(base_dir, "standard_exports")
        os.makedirs(self.versions_dir, exist_ok=True)
        os.makedirs(self.exports_dir, exist_ok=True)

        self._records: Dict[Any, Dict[str, Any]] = {}
        self._current_version: int = 0
        self.exporter = DatasetExporter(output_base_dir=self.exports_dir)
        self.target_categories = [{"id": 1, "name": "obstacle"}]
        self.category_mapping = {1: 0}

    @property
    def current_version(self) -> int:
        return self._current_version

    def get_labeled_image_ids(self) -> Set[Any]:
        return set(self._records.keys())

    def get_all_records(self) -> List[Dict[str, Any]]:
        return list(self._records.values())

    def count(self) -> int:
        return len(self._records)

    def commit_batch(
        self,
        validated_batch: List[Dict[str, Any]],
        cycle_idx: int,
        annotator_name: str,
    ) -> Dict[str, str]:
        """
        Salva un batch verificato dall'Oracolo nel repository incrementale (v1, v2, ...)
        e genera gli export standard MS-COCO e YOLO pronti per il fine-tuning dello Student.
        """
        for record in validated_batch:
            img_id = record["image_id"]
            enriched = dict(record)
            enriched["cycle_added"] = cycle_idx
            self._records[img_id] = enriched

        self._current_version = cycle_idx
        version_tag = f"v{self._current_version}_{self.strategy_name.lower()}"

        snapshot = {
            "schema_version": "boss.perception/0.1",
            "dataset_version": f"v{self._current_version}",
            "strategy": self.strategy_name,
            "annotator": annotator_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_images": len(self._records),
            "images": self.get_all_records(),
        }

        snapshot_path = os.path.join(
            self.versions_dir, f"dataset_{version_tag}.json"
        )
        with open(snapshot_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, ensure_ascii=False)

        all_records = self.get_all_records()
        coco_path = self.exporter.export_to_coco(
            dataset_records=all_records,
            version_tag=version_tag,
            categories=self.target_categories,
            images_dir=self.images_dir,
        )
        yolo_labels_dir = self.exporter.export_to_yolo(
            dataset_records=all_records,
            version_tag=version_tag,
            category_mapping=self.category_mapping,
            images_dir=self.images_dir,
        )

        return {
            "snapshot_path": snapshot_path,
            "coco_path": coco_path,
            "yolo_labels_dir": yolo_labels_dir,
            "version_tag": version_tag,
        }

    def load_version(self, version_idx: int) -> List[Dict[str, Any]]:
        version_tag = f"v{version_idx}_{self.strategy_name.lower()}"
        snapshot_path = os.path.join(
            self.versions_dir, f"dataset_{version_tag}.json"
        )
        if not os.path.exists(snapshot_path):
            raise FileNotFoundError(f"Versione dataset non trovata: {snapshot_path}")

        with open(snapshot_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._records = {rec["image_id"]: rec for rec in data.get("images", [])}
        self._current_version = version_idx
        return self.get_all_records()