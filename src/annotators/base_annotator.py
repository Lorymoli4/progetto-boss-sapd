from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseAnnotator(ABC):
    """
    Interfaccia Strategy per gli etichettatori (RF2).
    Permette di scambiare il modello (YOLO-World, YOLOv8 tradizionale, ecc.)
    senza modificare la pipeline di active learning.
    """

    def __init__(self, confidence_threshold: float = 0.3):
        self.confidence_threshold = confidence_threshold

    @abstractmethod
    def predict(self, image_path: str, text_prompts: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Esegue l'inferenza su un'immagine.

        Se il modello supporta l'open-vocabulary (RF3), usa i prompt testuali forniti.
        Se è un rilevatore tradizionale, opera sul proprio vocabolario predefinito.

        Ritorna una lista di rilevamenti standardizzata:
        [
            {
                "bbox_xyxy": [x1, y1, x2, y2],
                "cls": "door",
                "score": 0.85
            },
            ...
        ]
        """
        pass