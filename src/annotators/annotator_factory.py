from typing import Any, Dict, List, Optional
from src.annotators.base_annotator import BaseAnnotator
from src.annotators.yolo_world_annotator import YOLOWorldAnnotator
from src.annotators.traditional_yolo_annotator import TraditionalYOLOAnnotator
from src.annotators.composite_annotator import CompositeAnnotator


class AnnotatorFactory:
    """
    Creational Pattern: Factory Method.
    Incapsula la creazione dei rilevatori (singoli o composti),
    disaccoppiando il client (main.py) dalle classi concrete.
    """

    @staticmethod
    def create_annotator(
        annotator_type: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> BaseAnnotator:
        cfg = config or {}
        kind = annotator_type.strip().lower()
        conf = cfg.get("confidence_threshold", 0.55)

        if kind == "yolo_world":
            return YOLOWorldAnnotator(
                model_path=cfg.get("yolo_world_weights", "weights/yolov8s-world.pt"),
                confidence_threshold=conf,
            )

        if kind == "traditional":
            return TraditionalYOLOAnnotator(
                model_path=cfg.get("traditional_weights", "weights/yolov8n.pt"),
                confidence_threshold=conf,
            )

        if kind == "composite":
            children: List[BaseAnnotator] = [
                AnnotatorFactory.create_annotator("yolo_world", cfg),
                AnnotatorFactory.create_annotator("traditional", cfg),
            ]
            return CompositeAnnotator(
                annotators=children,
                iou_threshold=cfg.get("nms_iou_threshold", 0.50),
            )

        raise ValueError(f"Tipo di annotatore non supportato: '{annotator_type}'")