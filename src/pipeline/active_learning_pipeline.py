import os
import time
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from src.annotators.base_annotator import BaseAnnotator
from src.repository.dataset_repository import DatasetRepository
from src.pipeline.cycle_observer import CycleObserver
from src.evaluation.metrics import calculate_iou


class ActiveLearningPipeline(ABC):
    """
    Template Method Pattern (RF2, RF4, RF5, RF6): definisce lo scheletro invariante
    del ciclo di Active Learning multi-classe con paradigma Teacher-Student e Human-in-the-Loop.
    """

    def __init__(
        self,
        teacher_annotator: BaseAnnotator,
        annotator_name: str,
        repository: DatasetRepository,
        text_prompts: List[str],
        hidden_gt: List[Dict[str, Any]],
        budget_k: int = 5,
        conf_threshold: float = 0.55,
        iou_threshold: float = 0.50,
        observers: Optional[List[CycleObserver]] = None,
        prompt_to_canonical: Optional[Dict[str, str]] = None,
        cat_id_to_name: Optional[Dict[int, str]] = None,
    ):
        self.teacher_annotator = teacher_annotator
        self.annotator_name = annotator_name
        self.repository = repository
        self.text_prompts = text_prompts
        self.hidden_gt = hidden_gt
        self.budget_k = budget_k
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.observers: List[CycleObserver] = observers or []
        self.prompt_to_canonical: Dict[str, str] = prompt_to_canonical or {}
        self.cat_id_to_name: Dict[int, str] = cat_id_to_name or {}

    def _normalize_class_name(self, raw_name: str) -> str:
        key = str(raw_name).strip().lower()
        return self.prompt_to_canonical.get(key, key)

    def attach_observer(self, observer: CycleObserver) -> None:
        self.observers.append(observer)

    def _notify_cycle_start(self, cycle_idx: int, pool_size: int) -> None:
        for obs in self.observers:
            obs.on_cycle_start(cycle_idx, self.repository.strategy_name, pool_size)

    def _notify_oracle_validation(self, cycle_idx: int, oracle_stats: Dict[str, Any]) -> None:
        for obs in self.observers:
            obs.on_oracle_validation(cycle_idx, self.repository.strategy_name, oracle_stats)

    def _notify_cycle_end(self, cycle_idx: int, cycle_report: Dict[str, Any]) -> None:
        for obs in self.observers:
            obs.on_cycle_end(cycle_idx, self.repository.strategy_name, cycle_report)

    @abstractmethod
    def select_batch(self, candidates: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        """Step variabile (Hook): strategia di selezione attiva."""
        pass

    @abstractmethod
    def train_and_evaluate_student(
        self,
        cycle_idx: int,
        export_paths: Dict[str, str],
        test_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Step variabile (Hook): fine-tuning dello Student detector e valutazione sul Test Set."""
        pass

    def _infer_on_unlabeled_pool(self, unlabeled_pool: List[Dict[str, Any]]) -> Dict[str, Any]:
        candidates: List[Dict[str, Any]] = []
        total_latency_ms = 0.0

        for item in unlabeled_pool:
            t0 = time.perf_counter()
            raw_preds = self.teacher_annotator.predict(
                image_path=item["full_path"], text_prompts=self.text_prompts
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_latency_ms += elapsed_ms

            formatted_dets = []
            for p in raw_preds:
                score = float(p.get("score", 0.0))
                if score >= self.conf_threshold:
                    raw_cls = str(p["cls"])
                    canonical_cls = self._normalize_class_name(raw_cls)
                    formatted_dets.append({
                        "class_name": canonical_cls,
                        "raw_prompt": raw_cls,
                        "score": score,
                        "bbox": p["bbox_xyxy"],
                    })

            candidate = dict(item)
            candidate["detections"] = formatted_dets
            candidates.append(candidate)

        avg_latency = total_latency_ms / len(unlabeled_pool) if unlabeled_pool else 0.0
        return {
            "candidates": candidates,
            "avg_latency_ms": round(avg_latency, 2),
        }

    def _simulate_oracle_and_count_edits(
        self, selected_batch: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        confirmed_tp = 0
        removed_fp = 0
        added_fn = 0
        total_gt_boxes = 0
        validated_records: List[Dict[str, Any]] = []

        for item in selected_batch:
            img_id = item["image_id"]
            preds = item.get("detections", [])
            true_anns = [gt for gt in self.hidden_gt if gt.get("image_id") == img_id]

            gt_entries = []
            for ann in true_anns:
                bbox = ann.get("bbox")
                if bbox and len(bbox) == 4:
                    x, y, w, h = bbox
                    raw_gt_name = ann.get("category_name") or self.cat_id_to_name.get(
                        ann.get("category_id", -1), ""
                    )
                    gt_entries.append({
                        "box_xyxy": [x, y, x + w, y + h],
                        "cls": self._normalize_class_name(raw_gt_name),
                    })

            total_gt_boxes += len(gt_entries)
            matched_gt_indices = set()

            for pred in preds:
                pred_cls = self._normalize_class_name(pred.get("class_name", ""))
                best_iou = 0.0
                best_gt_idx = -1

                for idx, g_entry in enumerate(gt_entries):
                    if idx in matched_gt_indices:
                        continue
                    # Match valido solo se la classe canonica coincide (o se la GT non ha nome classe nei mock test)
                    if g_entry["cls"] and pred_cls and g_entry["cls"] != pred_cls:
                        continue
                    iou = calculate_iou(pred["bbox"], g_entry["box_xyxy"])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = idx

                if best_iou >= self.iou_threshold and best_gt_idx != -1:
                    confirmed_tp += 1
                    matched_gt_indices.add(best_gt_idx)
                else:
                    removed_fp += 1

            added_fn += len(gt_entries) - len(matched_gt_indices)

            # Preserva category_id e category_name canonici nelle annotazioni verificate dall'Oracolo
            verified_anns = []
            for ann in true_anns:
                clean_ann = dict(ann)
                raw_gt_name = clean_ann.get("category_name") or self.cat_id_to_name.get(
                    clean_ann.get("category_id", -1), ""
                )
                if raw_gt_name:
                    clean_ann["category_name"] = self._normalize_class_name(raw_gt_name)
                verified_anns.append(clean_ann)

            validated_records.append({
                "image_id": img_id,
                "file_name": os.path.basename(item["full_path"]),
                "full_path": item["full_path"],
                "provenance": {
                    "annotator_model": self.annotator_name,
                    "strategy": self.repository.strategy_name,
                    "confidence_threshold": self.conf_threshold,
                    "source": "oracle_verified",
                },
                "pre_labels": preds,
                "verified_annotations": verified_anns,
            })

        precision = (
            confirmed_tp / (confirmed_tp + removed_fp)
            if (confirmed_tp + removed_fp) > 0
            else 0.0
        )
        recall = (
            confirmed_tp / (confirmed_tp + added_fn)
            if (confirmed_tp + added_fn) > 0
            else 0.0
        )
        total_edits = removed_fp + added_fn
        num_imgs = len(selected_batch)
        edits_per_image = total_edits / num_imgs if num_imgs > 0 else 0.0
        scratch_edits_per_image = total_gt_boxes / num_imgs if num_imgs > 0 else 0.0

        return {
            "validated_records": validated_records,
            "stats": {
                "confirmed_tp": confirmed_tp,
                "removed_fp": removed_fp,
                "added_fn": added_fn,
                "total_oracle_edits": total_edits,
                "edits_per_image": round(edits_per_image, 2),
                "from_scratch_edits_per_image": round(scratch_edits_per_image, 2),
                "prelabel_precision": round(precision, 4),
                "prelabel_recall": round(recall, 4),
            },
        }

    def run(
        self,
        full_pool: List[Dict[str, Any]],
        test_records: List[Dict[str, Any]],
        num_cycles: int = 2,
    ) -> List[Dict[str, Any]]:
        all_cycle_reports: List[Dict[str, Any]] = []

        for cycle_idx in range(1, num_cycles + 1):
            labeled_ids = self.repository.get_labeled_image_ids()
            unlabeled_pool = [r for r in full_pool if r["image_id"] not in labeled_ids]

            if not unlabeled_pool:
                break

            self._notify_cycle_start(cycle_idx, len(unlabeled_pool))

            # 1. Inferenza del Teacher sul pool residuo
            infer_res = self._infer_on_unlabeled_pool(unlabeled_pool)
            candidates = infer_res["candidates"]

            # Preferisce campioni con almeno una rilevazione valida per le strategie informative
            active_candidates = [c for c in candidates if len(c["detections"]) > 0]
            selection_pool = active_candidates if len(active_candidates) >= self.budget_k else candidates

            # 2. Selezione del batch K
            selected_batch = self.select_batch(selection_pool, self.budget_k)

            # 3. Revisione dell'Oracolo e conteggio modifiche
            oracle_res = self._simulate_oracle_and_count_edits(selected_batch)
            self._notify_oracle_validation(cycle_idx, oracle_res["stats"])

            # 4. Commit incrementale nel DatasetRepository (v1, v2, ...)
            export_paths = self.repository.commit_batch(
                validated_batch=oracle_res["validated_records"],
                cycle_idx=cycle_idx,
                annotator_name=self.annotator_name,
            )

            # 5. Fine-tuning dello Student detector e valutazione sul Test Set indipendente
            t_train = time.perf_counter()
            student_metrics = self.train_and_evaluate_student(
                cycle_idx=cycle_idx,
                export_paths=export_paths,
                test_records=test_records,
            )
            train_time_sec = round(time.perf_counter() - t_train, 2)

            cycle_report = {
                "cycle": cycle_idx,
                "strategy": self.repository.strategy_name,
                "dataset_version": f"v{cycle_idx}",
                "cumulative_labeled_images": self.repository.count(),
                "teacher_avg_latency_ms": infer_res["avg_latency_ms"],
                "oracle_validation": oracle_res["stats"],
                "student_test_metrics": student_metrics,
                "train_and_eval_time_sec": train_time_sec,
                "artifacts": export_paths,
            }

            all_cycle_reports.append(cycle_report)
            self._notify_cycle_end(cycle_idx, cycle_report)

        return all_cycle_reports