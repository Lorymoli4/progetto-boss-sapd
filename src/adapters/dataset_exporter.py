import os
import json
import cv2
from typing import List, Dict, Any


class DatasetExporter:
    """
    Gestisce l'esportazione dei dataset verificati (RF6) nei formati standard:
    - COCO format (.json) con metadati di provenienza.
    - YOLO format (.txt con coordinate normalizzate).
    """

    def __init__(self, output_base_dir: str = "output/exported_datasets"):
        self.output_base_dir = output_base_dir
        os.makedirs(self.output_base_dir, exist_ok=True)

    def export_to_coco(
        self,
        dataset_records: List[Dict[str, Any]],
        version_tag: str,
        categories: List[Dict[str, Any]],
        images_dir: str
    ) -> str:
        """
        Esporta il dataset incrementale nel formato COCO standard (.json),
        includendo la tracciabilità della provenienza (RF6).
        """
        coco_dir = os.path.join(self.output_base_dir, "coco", version_tag)
        os.makedirs(coco_dir, exist_ok=True)
        coco_file_path = os.path.join(coco_dir, f"annotations_{version_tag}.json")

        coco_data = {
            "info": {
                "description": f"Dataset incrementale BOSS SAPD - Versione {version_tag}",
                "version": version_tag,
                "year": 2026,
                "contributor": "Active Learning & Simulated Oracle Pipeline",
                "provenance": dataset_records[0].get("provenance", {}) if dataset_records else {}
            },
            "licenses": [{"id": 1, "name": "Research Only", "url": ""}],
            "categories": categories,
            "images": [],
            "annotations": []
        }

        ann_id_counter = 1

        for record in dataset_records:
            img_id = record["image_id"]
            file_name = record["file_name"]
            img_full_path = os.path.join(images_dir, file_name)

            width, height = 640, 480  # Default di fallback
            if os.path.exists(img_full_path):
                img = cv2.imread(img_full_path)
                if img is not None:
                    height, width = img.shape[:2]

            coco_data["images"].append({
                "id": img_id,
                "file_name": file_name,
                "width": width,
                "height": height
            })

            # Inseriamo le annotazioni verificate dall'oracolo
            for ann in record.get("verified_annotations", []):
                bbox = ann.get("bbox", [])
                if len(bbox) == 4:
                    coco_data["annotations"].append({
                        "id": ann_id_counter,
                        "image_id": img_id,
                        "category_id": ann.get("category_id"),
                        "bbox": [round(float(v), 2) for v in bbox],
                        "area": round(float(bbox[2] * bbox[3]), 2),
                        "iscrowd": 0,
                        "provenance": record.get("provenance", {})
                    })
                    ann_id_counter += 1

        with open(coco_file_path, "w", encoding="utf-8") as f:
            json.dump(coco_data, f, indent=4)

        print(f"   [COCO Export] Salvato con successo in: {coco_file_path}")
        return coco_file_path

    def export_to_yolo(
        self,
        dataset_records: List[Dict[str, Any]],
        version_tag: str,
        category_mapping: Dict[int, int],
        images_dir: str
    ) -> str:
        """
        Esporta le etichette in formato YOLO standard (.txt normalizzato per frame):
        <class_index> <x_center_norm> <y_center_norm> <width_norm> <height_norm>
        """
        yolo_dir = os.path.join(self.output_base_dir, "yolo", version_tag, "labels")
        os.makedirs(yolo_dir, exist_ok=True)

        for record in dataset_records:
            file_name = record["file_name"]
            img_full_path = os.path.join(images_dir, file_name)

            img_w, img_h = 640.0, 480.0
            if os.path.exists(img_full_path):
                img = cv2.imread(img_full_path)
                if img is not None:
                    img_h, img_w = float(img.shape[0]), float(img.shape[1])

            txt_name = os.path.splitext(file_name)[0] + ".txt"
            txt_path = os.path.join(yolo_dir, txt_name)

            with open(txt_path, "w", encoding="utf-8") as f:
                for ann in record.get("verified_annotations", []):
                    bbox = ann.get("bbox", [])
                    if len(bbox) == 4:
                        x, y, w, h = bbox
                        # Conversione da coordinate assolute COCO [x, y, w, h] a YOLO normalizzato
                        x_center = (x + w / 2.0) / img_w
                        y_center = (y + h / 2.0) / img_h
                        norm_w = w / img_w
                        norm_h = h / img_h

                        raw_cat_id = ann.get("category_id")
                        yolo_cat_id = category_mapping.get(raw_cat_id, 0)

                        f.write(
                            f"{yolo_cat_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n"
                        )

        print(f"   [YOLO Export] File .txt salvati nella cartella: {yolo_dir}")
        return yolo_dir