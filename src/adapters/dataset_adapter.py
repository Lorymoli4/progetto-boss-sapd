import json
import os
from typing import List, Dict, Tuple, Any


class COCODatasetAdapter:
    """
    Adapter per caricare dataset in formato COCO (es. HomeObjects-3K e dataset unificati)
    e gestire il ciclo di etichettatura assistita per il progetto BOSS (RF1, RF3).
    """

    def __init__(self, annotation_path: str, config_vocab_path: str):
        self.annotation_path = annotation_path
        self.config_vocab_path = config_vocab_path
        self.vocabulary = self._load_vocabulary()
        self.target_class_names = list(self.vocabulary.keys())
        self.coco_data = self._load_coco_json()

    def _load_json(self, path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File non trovato: {path}")
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _load_vocabulary(self) -> Dict[str, List[str]]:
        """
        Carica il vocabolario e i prompt testuali da configurazione (RF3).
        Se presente 'active_target_classes', filtra le sole classi attive per l'esperimento.
        """
        data = self._load_json(self.config_vocab_path)
        all_targets = data.get("target_classes", {})
        active_classes = data.get("active_target_classes")

        if isinstance(active_classes, list) and len(active_classes) > 0:
            return {
                cls_name: all_targets[cls_name]
                for cls_name in active_classes
                if cls_name in all_targets
            }
        return all_targets

    def _load_coco_json(self) -> Dict[str, Any]:
        return self._load_json(self.annotation_path)

    def get_unlabeled_pool_and_ground_truth(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Separa il dataset in:
        1. Immagini totali (unlabeled pool per i modelli a vocabolario aperto).
        2. Annotazioni visibili (classi tradizionali già note).
        3. Annotazioni nascoste delle nuove classi (per simulare l'active learning - RF1).
        """
        images = self.coco_data.get("images", [])
        annotations = self.coco_data.get("annotations", [])
        categories = self.coco_data.get("categories", [])

        # Mappa degli ID COCO relativi alle nostre classi target (case-insensitive)
        target_names_lower = {name.lower(): name for name in self.target_class_names}
        target_cat_ids = {
            cat["id"]: target_names_lower[cat["name"].lower()]
            for cat in categories
            if cat["name"].lower() in target_names_lower
        }

        visible_annotations = []
        hidden_ground_truth = []

        for ann in annotations:
            cat_id = ann["category_id"]
            if cat_id in target_cat_ids:
                # Etichetta della classe nuova da nascondere al modello, arricchita con il nome canonico
                hidden_ann = dict(ann)
                hidden_ann["category_name"] = target_cat_ids[cat_id]
                hidden_ground_truth.append(hidden_ann)
            else:
                # Etichetta tradizionale già nota
                visible_annotations.append(ann)

        return images, visible_annotations, hidden_ground_truth

    def export_to_boss_perception_format(self, image_info: Dict[str, Any], detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Converte i rilevamenti nel formato standard comune boss.perception/0.1 (specificato nella traccia).
        """
        boss_frame = {
            "schema": "boss.perception/0.1",
            "source_id": str(image_info.get("id", "source_0")),
            "frame_idx": image_info.get("id", 0),
            "ts_ms": 0.0,
            "models": {"det": "open-vocab-model@1.0"},
            "detections": []
        }

        for det in detections:
            boss_frame["detections"].append({
                "bbox_xyxy": det["bbox_xyxy"],  # Coordinate [x1, y1, x2, y2]
                "cls": det["cls"],
                "score": float(det["score"])
            })

        return boss_frame

    def get_all_text_prompts(self) -> List[str]:
        """
        Estrae e appiattisce tutti i sinonimi e descrittori dal vocabolario
        nidificato per passarli a YOLO-World (RF3).
        """
        flat_prompts = []
        for main_class, synonyms in self.vocabulary.items():
            if isinstance(synonyms, list):
                flat_prompts.extend(synonyms)
            else:
                flat_prompts.append(str(main_class))
        return flat_prompts

    def get_prompt_to_canonical_map(self) -> Dict[str, str]:
        """
        Restituisce la mappa inversa prompt_testuale (lowercase) -> classe_canonica.
        """
        mapping: Dict[str, str] = {}
        for main_class, synonyms in self.vocabulary.items():
            mapping[main_class.lower()] = main_class
            if isinstance(synonyms, list):
                for prompt in synonyms:
                    mapping[prompt.lower()] = main_class
        return mapping