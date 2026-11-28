import os
import json
import time
import random
import cv2
import numpy as np
from src.adapters.dataset_adapter import COCODatasetAdapter
from src.adapters.dataset_exporter import DatasetExporter
from src.annotators.yolo_world_annotator import YOLOWorldAnnotator
from src.annotators.traditional_yolo_annotator import TraditionalYOLOAnnotator
from src.active_learning.strategies import ActiveLearningStrategies
from src.evaluation.metrics import evaluate_pre_labels, save_benchmark_report


def set_seed(seed=42):
    """Fissa i semi pseudo-casuali per garantire riproducibilità deterministica."""
    random.seed(seed)
    np.random.seed(seed)


def compute_visual_embedding(image_path):
    """Calcola un embedding visivo compatto basato sull'istogramma colore HSV normalizzato."""
    img = cv2.imread(image_path)
    if img is None:
        return np.zeros(128, dtype=np.float32).tolist()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    norm = np.linalg.norm(hist)
    if norm > 0:
        hist = hist / norm
    return hist.tolist()


def run_active_learning_benchmark(
    pool_predictions,
    hidden_gt,
    images_dir,
    output_dir,
    annotator_name="yolov8s-world",
    avg_inference_ms=0.0,
    batch_size=5
):
    """
    Esegue il benchmark sulle tre strategie di Active Learning (RF4),
    simula l'annotatore umano (RF5), calcola le metriche e traccia la provenienza,
    esportando il dataset in formati COCO e YOLO (RF6).
    """
    strategies = {
        "Random": ActiveLearningStrategies.random_sampling,
        "Uncertainty": ActiveLearningStrategies.uncertainty_sampling,
        "Diversity": ActiveLearningStrategies.diversity_sampling
    }

    benchmark_metrics = {
        "_metadata": {
            "annotator_model": annotator_name,
            "avg_inference_time_ms": round(avg_inference_ms, 2),
            "batch_size": batch_size
        }
    }
    exporter = DatasetExporter(output_base_dir=os.path.join(output_dir, "standard_exports"))

    target_categories = [{"id": 1, "name": "obstacle"}]
    category_mapping = {1: 0}

    for strat_name, strat_func in strategies.items():
        print("\n==================================================")
        print(f"-> Analisi Strategia: {strat_name} (Modello: {annotator_name})")
        print("==================================================")

        selected_batch = strat_func(list(pool_predictions), batch_size=batch_size)

        # 1. Valutazione quantitativa delle pre-etichette prima della verifica simulata
        metrics = evaluate_pre_labels(selected_batch, hidden_gt, iou_threshold=0.5)
        benchmark_metrics[strat_name] = metrics
        print(
            f"   [Metriche Pre-etichette] Precision: {metrics['precision']} | "
            f"Recall: {metrics['recall']} | Conf. Media: {metrics['mean_confidence']}"
        )

        strat_output_dir = os.path.join(output_dir, strat_name.lower())
        os.makedirs(strat_output_dir, exist_ok=True)

        verified_dataset_records = []

        # 2. Simulazione Oracolo (RF5) e tracciamento provenienza (RF6)
        for idx, item in enumerate(selected_batch):
            img_info = item["image_info"]
            img_id = img_info.get("id")
            img_path = item["file_name"]

            true_annotations = [gt for gt in hidden_gt if gt.get("image_id") == img_id]

            verified_record = {
                "image_id": img_id,
                "file_name": os.path.basename(img_path),
                "provenance": {
                    "annotator_model": annotator_name,
                    "strategy": strat_name,
                    "confidence_threshold": 0.55,
                    "source": "oracle_verified"
                },
                "pre_labels": item.get("detections", []),
                "verified_annotations": true_annotations
            }
            verified_dataset_records.append(verified_record)

            # Immagine di confronto visivo (Verde: Modello, Rosso: Ground Truth Oracolo)
            image = cv2.imread(img_path)
            if image is not None:
                for det in item.get("detections", []):
                    box = det["bbox"]
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        image,
                        f"Pred: {det['class_name']} ({det['score']:.2f})",
                        (x1, max(y1 - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0),
                        1
                    )

                for ann in true_annotations:
                    bbox = ann.get("bbox")
                    if bbox and len(bbox) == 4:
                        x, y, w, h = bbox
                        x1, y1 = int(x), int(y)
                        x2, y2 = int(x + w), int(y + h)
                        cat_id = ann.get("category_id")
                        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(
                            image,
                            f"Oracle ID: {cat_id}",
                            (x1, max(y2 + 15, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (0, 0, 255),
                            1
                        )

                out_path = os.path.join(strat_output_dir, f"comparison_batch_{idx}.jpg")
                cv2.imwrite(out_path, image)

        # 3. Salvataggio del JSON incrementale custom
        versioned_json_path = os.path.join(output_dir, f"incremental_dataset_{strat_name.lower()}.json")
        with open(versioned_json_path, "w", encoding="utf-8") as f:
            json.dump(verified_dataset_records, f, indent=4)

        # 4. Esportazione nei formati standard COCO e YOLO (RF6)
        version_tag = f"v1_{strat_name.lower()}"
        exporter.export_to_coco(
            dataset_records=verified_dataset_records,
            version_tag=version_tag,
            categories=target_categories,
            images_dir=images_dir
        )
        exporter.export_to_yolo(
            dataset_records=verified_dataset_records,
            version_tag=version_tag,
            category_mapping=category_mapping,
            images_dir=images_dir
        )

    # 5. Salvataggio finale del report quantitativo
    save_benchmark_report(benchmark_metrics, output_dir)


def main():
    set_seed(42)
    print("=== Avvio Pipeline M2: Active Learning & Etichettatori Intercambiabili ===")

    images_dir = "data/homeobjects_3k/data"
    annotations_path = "data/homeobjects_3k/labels.json"
    config_vocab_path = "config/vocabulary.json"
    BATCH_SIZE = 5

    # Impostare "yolo_world" oppure "traditional_yolo"
    SELECTED_ANNOTATOR = "yolo_world"
    #SELECTED_ANNOTATOR = "traditional_yolo"

    if SELECTED_ANNOTATOR == "yolo_world":
        annotator = YOLOWorldAnnotator(model_path="weights/yolov8s-world.pt", confidence_threshold=0.55)
        annotator_id = "yolov8s-world"
    else:
        annotator = TraditionalYOLOAnnotator(model_path="weights/yolov8n.pt", confidence_threshold=0.55)
        annotator_id = "yolov8n-traditional"

    # Cartella di output separata per ogni etichettatore
    output_dir = os.path.join("output/m2_results", SELECTED_ANNOTATOR)
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(annotations_path):
        print(f"[ATTENZIONE] File di annotazioni non trovato: {annotations_path}")
        return

    # 1. Caricamento Dataset e Prompt (RF1 & RF3)
    print("Caricamento dataset tramite COCODatasetAdapter...")
    dataset_adapter = COCODatasetAdapter(
        annotation_path=annotations_path,
        config_vocab_path=config_vocab_path
    )

    images, visible_anns, hidden_gt = dataset_adapter.get_unlabeled_pool_and_ground_truth()
    print(f"-> Pool non etichettato caricato: {len(images)} immagini totali.")

    target_vocab_prompts = dataset_adapter.get_all_text_prompts()
    print(f"Vocabolario open-vocabulary attivo: {target_vocab_prompts}")
    print(f"-> Etichettatore attivo inizializzato: {annotator_id}")

    # 2. Inferenza sul pool grezzo e calcolo tempi
    print("Esecuzione inferenza sul pool grezzo...")
    pool_predictions = []
    inference_times_ms = []

    for img_info in images[:100]:
        file_name = img_info.get("file_name")
        img_path = os.path.join(images_dir, file_name)

        if not os.path.exists(img_path):
            continue

        t0 = time.perf_counter()
        predictions = annotator.predict(image_path=img_path, text_prompts=target_vocab_prompts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        inference_times_ms.append(elapsed_ms)

        formatted_detections = [
            {"class_name": d["cls"], "score": d["score"], "bbox": d["bbox_xyxy"]}
            for d in predictions
        ]

        if len(formatted_detections) > 0:
            pool_predictions.append({
                "image_id": img_info.get("id"),
                "image_info": img_info,
                "file_name": img_path,
                "detections": formatted_detections,
                "embedding": compute_visual_embedding(img_path)
            })

    avg_ms = float(np.mean(inference_times_ms)) if inference_times_ms else 0.0
    print(f"-> Immagini con predizioni valide: {len(pool_predictions)} (Tempo medio: {avg_ms:.2f} ms/img)")

    if len(pool_predictions) == 0:
        print("Nessuna immagine ha superato la soglia di confidenza.")
        return

    # 3. Esecuzione del Benchmark e Pipeline di Export (RF4, RF5, RF6)
    run_active_learning_benchmark(
        pool_predictions=pool_predictions,
        hidden_gt=hidden_gt,
        images_dir=images_dir,
        output_dir=output_dir,
        annotator_name=annotator_id,
        avg_inference_ms=avg_ms,
        batch_size=BATCH_SIZE
    )

    print(f"\n=== Pipeline M2 ({annotator_id}) completata con successo! ===")


if __name__ == "__main__":
    main()