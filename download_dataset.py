import json
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor


def download_file(url: str, dest_path: str) -> None:
    if not os.path.exists(dest_path):
        urllib.request.urlretrieve(url, dest_path)


def download_coco_home_subset(max_samples: int = 100, export_dir: str = "data/homeobjects_3k") -> None:
    print("=== Avvio download del pool di immagini reali (MS-COCO val2017 subset) ===")

    images_dir = os.path.join(export_dir, "data")
    labels_path = os.path.join(export_dir, "labels.json")
    os.makedirs(images_dir, exist_ok=True)

    # 1. Scarica ed estrae le annotazioni ufficiali val2017 (se non gia' presenti)
    raw_dir = os.path.join("data", "_raw_coco")
    os.makedirs(raw_dir, exist_ok=True)
    ann_zip_path = os.path.join(raw_dir, "annotations_trainval2017.zip")
    raw_instances_path = os.path.join(raw_dir, "annotations", "instances_val2017.json")

    if not os.path.exists(raw_instances_path):
        print("Download annotazioni ufficiali MS-COCO 2017...")
        ann_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
        urllib.request.urlretrieve(ann_url, ann_zip_path)
        with zipfile.ZipFile(ann_zip_path, "r") as zf:
            zf.extract("annotations/instances_val2017.json", path=raw_dir)

    with open(raw_instances_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    # 2. Seleziona deterministicamente le prime max_samples immagini ordinate per ID
    sorted_images = sorted(coco_data["images"], key=lambda x: x["id"])[:max_samples]
    selected_ids = {img["id"] for img in sorted_images}

    # 3. Scarica solo le immagini selezionate in parallelo
    print(f"Download di {len(sorted_images)} immagini reali in {images_dir}...")

    def _fetch_image(img_info: dict) -> None:
        file_name = img_info["file_name"]
        url = f"http://images.cocodataset.org/val2017/{file_name}"
        dest = os.path.join(images_dir, file_name)
        download_file(url, dest)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(_fetch_image, sorted_images))

    # 4. Filtra le annotazioni corrispondenti e salva in formato COCO standard
    filtered_annotations = [
        ann for ann in coco_data["annotations"] if ann["image_id"] in selected_ids
    ]

    subset_coco = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "categories": coco_data["categories"],
        "images": sorted_images,
        "annotations": filtered_annotations,
    }

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(subset_coco, f, indent=2)

    print("=== Download ed esportazione completati con successo! ===")
    print(f"Immagini salvate in: {images_dir}/ ({len(sorted_images)} file)")
    print(f"Annotazioni COCO salvate in: {labels_path} ({len(filtered_annotations)} istanze)")


if __name__ == "__main__":
    download_coco_home_subset()