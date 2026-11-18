import os
from typing import List, Dict, Any, Optional
from ultralytics import YOLO
from src.annotators.base_annotator import BaseAnnotator


class TraditionalYOLOAnnotator(BaseAnnotator):
    """
    Rilevatore tradizionale di riferimento a vocabolario chiuso (COCO standard) (RF2).
    Utilizzato come baseline chiusa per valutare la capacità di rilevare classi nuove.
    """

    def __init__(self, model_path: str = "weights/yolov8n.pt", confidence_threshold: float = 0.3):
        super().__init__(confidence_threshold=confidence_threshold)
        print(f"-> Inizializzazione Rilevatore Tradizionale: {model_path}")
        self.model = YOLO(model_path)
        self.classes_map = self.model.names

    def predict(self, image_path: str, text_prompts: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Immagine non trovata: {image_path}")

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
                cls_name = self.classes_map.get(cls_id, str(cls_id))

                # Opzionale: se sono forniti text_prompts, consideriamo solo le classi compatibili
                if text_prompts and cls_name not in text_prompts:
                    continue

                detections.append({
                    "bbox_xyxy": xyxy,
                    "cls": cls_name,
                    "score": conf
                })

        return detections