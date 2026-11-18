import os
from typing import List, Dict, Any, Optional
from ultralytics import YOLO
from src.annotators.base_annotator import BaseAnnotator


class YOLOWorldAnnotator(BaseAnnotator):
    """
    Annotatore a vocabolario aperto basato su YOLO-World (RF2).
    Sfrutta i prompt testuali del vocabolario (RF3) per rilevare oggetti.
    """

    def __init__(self, model_path: str = "weights/yolov8s-world.pt", confidence_threshold: float = 0.3):
        super().__init__(confidence_threshold=confidence_threshold)
        print(f"-> Inizializzazione YOLO-World: {model_path}")
        self.model = YOLO(model_path)
        self.current_prompts: List[str] = []

    def set_vocabulary(self, class_names: List[str]):
        """Imposta dinamicamente i prompt testuali target per YOLO-World."""
        self.current_prompts = class_names
        self.model.set_classes(class_names)

    def predict(self, image_path: str, text_prompts: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Immagine non trovata: {image_path}")

        if text_prompts is not None and text_prompts != self.current_prompts:
            self.set_vocabulary(text_prompts)

        results = self.model.predict(image_path, conf=self.confidence_threshold, verbose=False)

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                conf = round(float(box.conf[0]), 4)
                cls_id = int(box.cls[0])
                cls_name = self.model.names.get(cls_id, str(cls_id))

                detections.append({
                    "bbox_xyxy": xyxy,
                    "cls": cls_name,
                    "score": conf
                })

        return detections