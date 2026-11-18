import fiftyone as fo
import fiftyone.zoo as foz


def download_coco_home_subset():
    print("=== Avvio download del pool di immagini reali (senza filtri rigidi) ===")

    # Scarichiamo un sottoinsieme di validazione generale da COCO-2017
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        label_types=["detections"],
        max_samples=100,
        dataset_name="boss_real_pool"
    )

    export_dir = "data/homeobjects_3k"

    print(f"Esportazione dataset in formato COCO in corso verso: {export_dir}...")

    # FiftyOne esporta le immagini in 'data/' e le etichette in 'labels.json'
    dataset.export(
        export_dir=export_dir,
        dataset_type=fo.types.COCODetectionDataset,
        label_field="ground_truth"
    )

    print("=== Download ed esportazione completati con successo! ===")
    print(f"Immagini salvate in: {export_dir}/data/")
    print(f"Annotazioni COCO salvate in: {export_dir}/labels.json")


if __name__ == "__main__":
    download_coco_home_subset()