from typing import List, Dict, Any
from src.annotators.base_annotator import BaseAnnotator
from src.evaluation.metrics import calculate_iou


class CompositeAnnotator(BaseAnnotator):
    """
    Composite Pattern (RF2): aggrega più etichettatori concreti (es. Teacher open-vocabulary
    e Student/Baseline closed-set) e fonde le predizioni sovrapposte tramite NMS.
    """

    def __init__(self, annotators: List[BaseAnnotator], iou_threshold: float = 0.50):
        if not annotators:
            raise ValueError("CompositeAnnotator richiede almeno un annotatore figlio.")
        self.annotators = annotators
        self.iou_threshold = iou_threshold

    def add(self, annotator: BaseAnnotator) -> None:
        self.annotators.append(annotator)

    def remove(self, annotator: BaseAnnotator) -> None:
        self.annotators.remove(annotator)

    def _apply_nms(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not detections:
            return []

        sorted_dets = sorted(detections, key=lambda d: d.get("score", 0.0), reverse=True)
        kept: List[Dict[str, Any]] = []

        while sorted_dets:
            best = sorted_dets.pop(0)
            kept.append(best)

            filtered = []
            for det in sorted_dets:
                iou = calculate_iou(best["bbox_xyxy"], det["bbox_xyxy"])
                if iou < self.iou_threshold:
                    filtered.append(det)
            sorted_dets = filtered

        return kept

    def predict(self, image_path: str, text_prompts: List[str]) -> List[Dict[str, Any]]:
        aggregated: List[Dict[str, Any]] = []

        for annotator in self.annotators:
            child_preds = annotator.predict(image_path, text_prompts)
            for pred in child_preds:
                enriched = dict(pred)
                enriched.setdefault("source_annotator", annotator.__class__.__name__)
                aggregated.append(enriched)

        merged = self._apply_nms(aggregated)
        for item in merged:
            item["fusion_strategy"] = f"composite_nms_{self.iou_threshold}"

        return merged