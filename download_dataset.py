import json
import os
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


def download_file(url: str, dest_path: str) -> None:
    if not os.path.exists(dest_path):
        urllib.request.urlretrieve(url, dest_path)


def prepare_homeobjects_3k(
    target_dir: str = "data/_raw_sources/homeobjects_3k",
    max_door_imgs: int = 35,
) -> None:
    """
    Scarica l'archivio pubblico HomeObjects-3K (formato YOLO) e converte
    un subset deterministico di immagini contenenti la classe 'door' nel
    formato COCO atteso da build_unified_dataset().
    """
    if os.path.exists(os.path.join(target_dir, "labels.json")):
        print("HomeObjects-3K gia' preparato in cache locale.")
        return

    raw_zip = os.path.join("data", "_raw_homeobjects.zip")
    extract_dir = os.path.join("data", "_raw_homeobjects_extracted")
    if not os.path.exists(extract_dir):
        print("Download archivio pubblico HomeObjects-3K (Ultralytics assets)...")
        url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/homeobjects-3k.zip"
        urllib.request.urlretrieve(url, raw_zip)
        with zipfile.ZipFile(raw_zip, "r") as zf:
            zf.extractall(extract_dir)

    # Mappa classi ufficiale HomeObjects-3K (ID 4 = door)
    ho_classes = {
        0: "bed",
        1: "sofa",
        2: "chair",
        3: "table",
        4: "door",
        5: "window",
        6: "lamp",
        7: "tv",
        8: "plant",
        9: "mirror",
        10: "pillow",
        11: "rug",
    }
    coco_cats = [{"id": cid + 1, "name": cname} for cid, cname in ho_classes.items()]

    out_imgs_dir = os.path.join(target_dir, "data")
    os.makedirs(out_imgs_dir, exist_ok=True)

    images_list = []
    anns_list = []
    img_id = 1
    ann_id = 1

    # Supporta sia root diretta (images/train) sia sottocartella (homeobjects-3k/images/train)
    base_root = extract_dir
    if not os.path.exists(os.path.join(base_root, "images")):
        sub = os.path.join(extract_dir, "homeobjects-3k")
        if os.path.exists(os.path.join(sub, "images")):
            base_root = sub

    for split in ["train", "val"]:
        img_folder = os.path.join(base_root, "images", split)
        lbl_folder = os.path.join(base_root, "labels", split)
        if not os.path.exists(img_folder):
            continue

        for fname in sorted(os.listdir(img_folder)):
            if len(images_list) >= max_door_imgs:
                break
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = os.path.join(lbl_folder, f"{stem}.txt")
            if not os.path.exists(lbl_path):
                continue

            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = [ln.strip().split() for ln in f if ln.strip()]

            # Verifica che nell'immagine ci sia almeno una 'door' (class_id == 4)
            has_door = any(int(parts[0]) == 4 for parts in lines)
            if not has_door:
                continue

            src_img = os.path.join(img_folder, fname)
            with Image.open(src_img) as im:
                w, h = im.size

            shutil.copy2(src_img, os.path.join(out_imgs_dir, fname))
            images_list.append({
                "id": img_id,
                "file_name": fname,
                "width": w,
                "height": h,
            })

            for parts in lines:
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x_min = (xc - bw / 2.0) * w
                y_min = (yc - bh / 2.0) * h
                box_w = bw * w
                box_h = bh * h
                anns_list.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid + 1,
                    "bbox": [round(x_min, 2), round(y_min, 2), round(box_w, 2), round(box_h, 2)],
                    "area": round(box_w * box_h, 2),
                    "iscrowd": 0,
                })
                ann_id += 1
            img_id += 1

    with open(os.path.join(target_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"categories": coco_cats, "images": images_list, "annotations": anns_list},
            f,
            indent=2,
        )

    print(
        f"HomeObjects-3K preparato: {len(images_list)} immagini con 'door', "
        f"{len(anns_list)} annotazioni."
    )


def extract_bboxes_from_mapillary_mask(
    mask_path: str,
    target_class_ids: dict[int, str],
    min_area: int = 100,
) -> list[dict]:
    """
    Converte una maschera di istanza Mapillary Vistas (PNG uint16/RGB)
    in una lista di bounding box in formato MS-COCO [x, y, w, h].
    In Mapillary Vistas: pixel_value = class_id * 256 + instance_id.
    """
    mask = np.array(Image.open(mask_path), dtype=np.int32)
    if mask.ndim == 3:
        mask = mask[:, :, 0] * 256 + mask[:, :, 1]

    extracted = []
    unique_vals = np.unique(mask)
    for val in unique_vals:
        class_id = int(val) // 256
        if class_id not in target_class_ids:
            continue
        ys, xs = np.where(mask == val)
        if len(xs) == 0 or len(ys) == 0:
            continue
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        w = x_max - x_min
        h = y_max - y_min
        area = w * h
        if area >= min_area and w > 2 and h > 2:
            extracted.append({
                "category_name": target_class_ids[class_id],
                "bbox": [x_min, y_min, w, h],
                "area": float(area),
            })
    return extracted


def build_unified_dataset(
    max_per_class: int = 30,
    seed: int = 42,
    export_dir: str = "data/homeobjects_3k",
    raw_sources_dir: str = "data/_raw_sources",
) -> None:
    """
    Costruisce un dataset unificato deterministico in formato MS-COCO JSON
    combinando classi interne (door da HomeObjects-3K) e classi esterne
    (es. pole, bench/barrier da Mapillary Vistas / MS-COCO val2017).
    """
    rng = random.Random(seed)
    images_dir = os.path.join(export_dir, "data")
    labels_path = os.path.join(export_dir, "labels.json")

    # Pulizia preventiva per evitare immagini orfane da esecuzioni precedenti
    if os.path.exists(images_dir):
        shutil.rmtree(images_dir)
    os.makedirs(images_dir, exist_ok=True)

    # Prepara automaticamente HomeObjects-3K se non presente
    home_dir = os.path.join(raw_sources_dir, "homeobjects_3k")
    prepare_homeobjects_3k(target_dir=home_dir, max_door_imgs=max_per_class + 5)

    # Categorie unificate (note + target mascherabili)
    unified_categories = [
        {"id": 1, "name": "person", "supercategory": "known"},
        {"id": 2, "name": "car", "supercategory": "known"},
        {"id": 3, "name": "chair", "supercategory": "known"},
        {"id": 4, "name": "dining table", "supercategory": "known"},
        {"id": 10, "name": "door", "supercategory": "indoor_obstacle"},
        {"id": 11, "name": "pole", "supercategory": "outdoor_obstacle"},
        {"id": 12, "name": "barrier", "supercategory": "outdoor_obstacle"},
        {"id": 13, "name": "curb", "supercategory": "outdoor_obstacle"},
        {"id": 14, "name": "bench", "supercategory": "outdoor_obstacle"},
    ]
    cat_name_to_id = {c["name"]: c["id"] for c in unified_categories}

    unified_images = []
    unified_annotations = []
    next_img_id = 1
    next_ann_id = 1

    # -------------------------------------------------------------------------
    # 1. INGESTIONE INTERNI: HomeObjects-3K (classe interna 'door')
    # -------------------------------------------------------------------------
    home_ann_path = os.path.join(home_dir, "labels.json")
    if os.path.exists(home_ann_path):
        print("=== Caricamento classe interna 'door' da HomeObjects-3K ===")
        with open(home_ann_path, "r", encoding="utf-8") as f:
            home_coco = json.load(f)

        home_cat_map = {c["id"]: c["name"].lower() for c in home_coco["categories"]}
        # Mappa 'table' di HomeObjects-3K a 'dining table' (classe nota)
        home_to_unified = {"table": "dining table"}

        door_img_ids = {
            ann["image_id"]
            for ann in home_coco["annotations"]
            if home_cat_map.get(ann["category_id"]) == "door"
        }
        selected_home_imgs = sorted(
            [img for img in home_coco["images"] if img["id"] in door_img_ids],
            key=lambda x: x["id"],
        )[:max_per_class]

        for img in selected_home_imgs:
            src_img = os.path.join(home_dir, "data", img["file_name"])
            if not os.path.exists(src_img):
                continue
            new_fname = f"home_{img['file_name']}"
            shutil.copy2(src_img, os.path.join(images_dir, new_fname))

            unified_images.append({
                "id": next_img_id,
                "file_name": new_fname,
                "width": img["width"],
                "height": img["height"],
                "domain": "indoor",
            })
            for ann in home_coco["annotations"]:
                if ann["image_id"] == img["id"]:
                    raw_cname = home_cat_map.get(ann["category_id"], "")
                    cname = home_to_unified.get(raw_cname, raw_cname)
                    if cname in cat_name_to_id:
                        unified_annotations.append({
                            "id": next_ann_id,
                            "image_id": next_img_id,
                            "category_id": cat_name_to_id[cname],
                            "bbox": ann["bbox"],
                            "area": ann.get("area", ann["bbox"][2] * ann["bbox"][3]),
                            "iscrowd": 0,
                        })
                        next_ann_id += 1
            next_img_id += 1

    # -------------------------------------------------------------------------
    # 2. INGESTIONE ESTERNI: Mapillary Vistas (maschere -> bounding box COCO)
    # -------------------------------------------------------------------------
    mapillary_dir = os.path.join(raw_sources_dir, "mapillary_vistas")
    map_imgs_dir = os.path.join(mapillary_dir, "images")
    map_masks_dir = os.path.join(mapillary_dir, "instances")
    if os.path.exists(map_imgs_dir) and os.path.exists(map_masks_dir):
        print("=== Estrazione bounding box da maschere Mapillary Vistas ===")
        mapillary_target_ids = {
            45: "pole",
            44: "pole",
            6: "barrier",
            2: "curb",
        }
        mask_files = sorted(os.listdir(map_masks_dir))
        rng.shuffle(mask_files)
        added_outdoor = 0

        for mfile in mask_files:
            if added_outdoor >= max_per_class * 2:
                break
            stem = os.path.splitext(mfile)[0]
            img_path = os.path.join(map_imgs_dir, f"{stem}.jpg")
            mask_path = os.path.join(map_masks_dir, mfile)
            if not os.path.exists(img_path):
                continue

            boxes = extract_bboxes_from_mapillary_mask(mask_path, mapillary_target_ids)
            if not boxes:
                continue

            with Image.open(img_path) as im:
                w, h = im.size
            new_fname = f"mapillary_{stem}.jpg"
            shutil.copy2(img_path, os.path.join(images_dir, new_fname))

            unified_images.append({
                "id": next_img_id,
                "file_name": new_fname,
                "width": w,
                "height": h,
                "domain": "outdoor",
            })
            for b in boxes:
                unified_annotations.append({
                    "id": next_ann_id,
                    "image_id": next_img_id,
                    "category_id": cat_name_to_id[b["category_name"]],
                    "bbox": b["bbox"],
                    "area": b["area"],
                    "iscrowd": 0,
                })
                next_ann_id += 1
            next_img_id += 1
            added_outdoor += 1

    # -------------------------------------------------------------------------
    # 3. INTEGRAZIONE ESTERNI: MS-COCO val2017 mirato (bench + pole)
    # -------------------------------------------------------------------------
    if len(unified_images) < max_per_class * 3:
        print("=== Integrazione deterministica esterni da MS-COCO val2017 ===")
        raw_dir = os.path.join("data", "_raw_coco")
        os.makedirs(raw_dir, exist_ok=True)
        ann_zip_path = os.path.join(raw_dir, "annotations_trainval2017.zip")
        raw_instances_path = os.path.join(raw_dir, "annotations", "instances_val2017.json")

        if not os.path.exists(raw_instances_path):
            ann_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
            urllib.request.urlretrieve(ann_url, ann_zip_path)
            with zipfile.ZipFile(ann_zip_path, "r") as zf:
                zf.extract("annotations/instances_val2017.json", path=raw_dir)

        with open(raw_instances_path, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        coco_cat_map = {c["id"]: c["name"] for c in coco_data["categories"]}
        coco_to_unified = {
            "person": "person",
            "car": "car",
            "chair": "chair",
            "dining table": "dining table",
            "bench": "bench",
            "fire hydrant": "pole",
            "parking meter": "pole",
        }

        target_coco_ids = {
            cid for cid, cname in coco_cat_map.items() if cname in {"bench", "fire hydrant", "parking meter"}
        }
        candidate_img_ids = sorted({
            ann["image_id"] for ann in coco_data["annotations"] if ann["category_id"] in target_coco_ids
        })
        needed = max(0, (max_per_class * 3) - len(unified_images))
        selected_coco_ids = set(candidate_img_ids[:needed])

        selected_coco_imgs = [
            img for img in coco_data["images"] if img["id"] in selected_coco_ids
        ]

        def _fetch_coco_img(img_info: dict) -> None:
            url = f"http://images.cocodataset.org/val2017/{img_info['file_name']}"
            dest = os.path.join(images_dir, f"coco_{img_info['file_name']}")
            download_file(url, dest)

        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(_fetch_coco_img, selected_coco_imgs))

        coco_id_map = {}
        for img in selected_coco_imgs:
            coco_id_map[img["id"]] = next_img_id
            unified_images.append({
                "id": next_img_id,
                "file_name": f"coco_{img['file_name']}",
                "width": img["width"],
                "height": img["height"],
                "domain": "outdoor_coco",
            })
            next_img_id += 1

        for ann in coco_data["annotations"]:
            if ann["image_id"] in coco_id_map:
                raw_cname = coco_cat_map.get(ann["category_id"], "")
                mapped_cname = coco_to_unified.get(raw_cname)
                if mapped_cname in cat_name_to_id:
                    unified_annotations.append({
                        "id": next_ann_id,
                        "image_id": coco_id_map[ann["image_id"]],
                        "category_id": cat_name_to_id[mapped_cname],
                        "bbox": ann["bbox"],
                        "area": ann["area"],
                        "iscrowd": ann.get("iscrowd", 0),
                    })
                    next_ann_id += 1

    subset_coco = {
        "info": {"description": "BOSS Unified Multi-Domain Obstacle Dataset", "seed": seed},
        "licenses": [],
        "categories": unified_categories,
        "images": unified_images,
        "annotations": unified_annotations,
    }

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(subset_coco, f, indent=2)

    print("=== Dataset unificato creato con successo! ===")
    print(f"Totale immagini: {len(unified_images)} | Totale annotazioni: {len(unified_annotations)}")


if __name__ == "__main__":
    build_unified_dataset()