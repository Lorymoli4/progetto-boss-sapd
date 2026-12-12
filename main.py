import os
import json
import shutil
import random
import cv2
import numpy as np
import torch
from typing import List, Dict, Any, Callable
from ultralytics import YOLO

from src.adapters.dataset_adapter import COCODatasetAdapter
from src.annotators.annotator_factory import AnnotatorFactory
from src.active_learning.strategies import ActiveLearningStrategies
from src.repository.dataset_repository import DatasetRepository
from src.pipeline.cycle_observer import ExperimentLoggerObserver
from src.pipeline.active_learning_pipeline import ActiveLearningPipeline


def set_seed(seed: int = 42) -> None:
    """Garantisce riproducibilità deterministica su Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_visual_embedding(image_path: str) -> List[float]:
    """Calcola l'istogramma colore HSV normalizzato a 128 bin per Diversity Sampling."""
    img = cv2.imread(image_path)
    if img is None:
        return np.zeros(128, dtype=np.float32).tolist()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    norm = np.linalg.norm(hist)
    if norm > 0:
        hist = hist / norm
    return hist.tolist()


def build_yolo_split_directory(
    records: List[Dict[str, Any]],
    annotations_list: List[Dict[str, Any]],
    split_dir: str,
) -> str:
    """
    Costruisce una directory standard YOLO (images/ + labels/ + data.yaml)
    per addestramento o valutazione dello Student detector (1 macro-classe: 0 = obstacle).
    """
    images_out = os.path.join(split_dir, "images")
    labels_out = os.path.join(split_dir, "labels")
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(labels_out, exist_ok=True)

    for rec in records:
        img_id = rec["image_id"]
        src_path = rec["full_path"]
        file_name = os.path.basename(src_path)
        dst_img_path = os.path.join(images_out, file_name)

        if not os.path.exists(dst_img_path) and os.path.exists(src_path):
            shutil.copy2(src_path, dst_img_path)

        img_w, img_h = 640.0, 480.0
        if os.path.exists(src_path):
            img = cv2.imread(src_path)
            if img is not None:
                img_h, img_w = float(img.shape[0]), float(img.shape[1])

        anns = [a for a in annotations_list if a.get("image_id") == img_id]
        txt_name = os.path.splitext(file_name)[0] + ".txt"
        txt_path = os.path.join(labels_out, txt_name)

        with open(txt_path, "w", encoding="utf-8") as f:
            for ann in anns:
                bbox = ann.get("bbox", [])
                if len(bbox) == 4:
                    x, y, w, h = bbox
                    xc = max(0.0, min(1.0, (x + w / 2.0) / img_w))
                    yc = max(0.0, min(1.0, (y + h / 2.0) / img_h))
                    nw = max(0.0, min(1.0, w / img_w))
                    nh = max(0.0, min(1.0, h / img_h))
                    f.write(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

    yaml_path = os.path.join(split_dir, "data.yaml")
    abs_split_dir = os.path.abspath(split_dir).replace("\\", "/")
    yaml_content = (
        f"path: {abs_split_dir}\n"
        f"train: images\n"
        f"val: images\n"
        f"nc: 1\n"
        f"names: ['obstacle']\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    return yaml_path


class StudentTrainingPipeline(ActiveLearningPipeline):
    """
    Implementazione concreta del Template Method ActiveLearningPipeline:
    combina una strategia di selezione attiva con il fine-tuning incrementale
    dello Student detector (YOLOv8n) e la valutazione su Test Set fisso.
    """

    def __init__(
        self,
        strategy_func: Callable[[List[Dict[str, Any]], int], List[Dict[str, Any]]],
        base_student_weights: str,
        test_yaml_path: str,
        work_dir: str,
        epochs: int = 10,
        imgsz: int = 320,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.strategy_func = strategy_func
        self.base_student_weights = base_student_weights
        self.test_yaml_path = test_yaml_path
        self.work_dir = work_dir
        self.epochs = epochs
        self.imgsz = imgsz

    def select_batch(self, candidates: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        # Passa una copia per evitare mutazioni in-place (es. pop() in diversity_sampling)
        return self.strategy_func([dict(c) for c in candidates], k)

    def train_and_evaluate_student(
        self,
        cycle_idx: int,
        export_paths: Dict[str, str],
        test_records: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        strat_slug = self.repository.strategy_name.lower()
        cycle_dir = os.path.join(self.work_dir, strat_slug, f"cycle_{cycle_idx}")
        train_split_dir = os.path.join(cycle_dir, "train_dataset")

        # Costruisce il dataset cumulativo v_cycle_idx per il fine-tuning
        cumulative_records = self.repository.get_all_records()
        cumulative_anns = []
        for rec in cumulative_records:
            for ann in rec.get("verified_annotations", []):
                a = dict(ann)
                a["image_id"] = rec["image_id"]
                cumulative_anns.append(a)

        train_yaml_path = build_yolo_split_directory(
            records=cumulative_records,
            annotations_list=cumulative_anns,
            split_dir=train_split_dir,
        )

        # Fine-tuning breve dello Student detector partendo dai pesi base
        student_model = YOLO(self.base_student_weights)
        student_model.train(
            data=train_yaml_path,
            epochs=self.epochs,
            imgsz=self.imgsz,
            batch=min(4, len(cumulative_records)),
            seed=42,
            workers=0,
            project=os.path.join(self.work_dir, strat_slug),
            name=f"student_v{cycle_idx}",
            exist_ok=True,
            verbose=False,
            plots=False,
        )

        # Valutazione su Test Set fisso (indipendente dal pool di training)
        val_results = student_model.val(
            data=self.test_yaml_path,
            imgsz=self.imgsz,
            batch=4,
            workers=0,
            split="val",
            verbose=False,
            plots=False,
        )

        precision = float(val_results.box.mp)
        recall = float(val_results.box.mr)
        map50 = float(val_results.box.map50)
        map50_95 = float(val_results.box.map)

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
        }


def evaluate_cycle0_baseline(
    base_student_weights: str,
    test_yaml_path: str,
    imgsz: int = 320,
) -> Dict[str, float]:
    """
    Valuta lo Student pre-addestrato (Ciclo 0, 0 immagini fine-tuned)
    sul Test Set fisso come punto di riferimento iniziale.
    """
    print("\n=== Valutazione Baseline Ciclo 0 (YOLOv8n senza fine-tuning) ===")
    model = YOLO(base_student_weights)
    val_results = model.val(
        data=test_yaml_path,
        imgsz=imgsz,
        batch=4,
        workers=0,
        split="val",
        single_cls=True,
        verbose=False,
        plots=False,
    )
    baseline = {
        "precision": round(float(val_results.box.mp), 4),
        "recall": round(float(val_results.box.mr), 4),
        "map50": round(float(val_results.box.map50), 4),
        "map50_95": round(float(val_results.box.map), 4),
    }
    print(
        f"[Ciclo 0 Baseline] Precision={baseline['precision']:.4f}, "
        f"Recall={baseline['recall']:.4f}, mAP@0.50={baseline['map50']:.4f}"
    )
    return baseline


def main():
    set_seed(42)
    print("=== Avvio Pipeline BOSS: Active Learning Iterativo (2 Cicli) & Fine-Tuning Student ===")

    images_dir = "data/homeobjects_3k/data"
    annotations_path = "data/homeobjects_3k/labels.json"
    config_vocab_path = "config/vocabulary.json"
    output_root = "output/m3_results"
    os.makedirs(output_root, exist_ok=True)

    BUDGET_K = 5
    NUM_CYCLES = 2
    EPOCHS_PER_CYCLE = 10
    IMGSZ = 320
    STUDENT_WEIGHTS = "weights/yolov8n.pt"

    if not os.path.exists(annotations_path):
        print(f"[ERRORE] File annotazioni non trovato: {annotations_path}")
        return

    # 1. Caricamento dataset e prompt semantici
    adapter = COCODatasetAdapter(
        annotation_path=annotations_path,
        config_vocab_path=config_vocab_path,
    )
    images, _, hidden_gt = adapter.get_unlabeled_pool_and_ground_truth()
    text_prompts = adapter.get_all_text_prompts()

    # Costruisce i record completi per le prime 100 immagini disponibili
    valid_records: List[Dict[str, Any]] = []
    for img_info in images[:100]:
        full_path = os.path.join(images_dir, img_info["file_name"])
        if os.path.exists(full_path):
            valid_records.append({
                "image_id": img_info["id"],
                "image_info": img_info,
                "full_path": full_path,
                "embedding": compute_visual_embedding(full_path),
            })

    # Split deterministico 80 Pool non etichettato / 20 Test Set indipendente
    shuffled = list(valid_records)
    random.shuffle(shuffled)
    test_records = shuffled[:20]
    unlabeled_pool = shuffled[20:]

    print(f"-> Totale immagini valide: {len(valid_records)} (Pool={len(unlabeled_pool)}, Test={len(test_records)})")

    # Prepara il Test Set fisso in formato YOLO per valutare tutti i cicli a parità di condizioni
    test_split_dir = os.path.join(output_root, "fixed_test_set")
    test_yaml_path = build_yolo_split_directory(
        records=test_records,
        annotations_list=hidden_gt,
        split_dir=test_split_dir,
    )

    # 2. Valutazione Baseline Ciclo 0
    cycle0_metrics = evaluate_cycle0_baseline(
        base_student_weights=STUDENT_WEIGHTS,
        test_yaml_path=test_yaml_path,
        imgsz=IMGSZ,
    )

    # 3. Inizializzazione Teacher tramite Factory Method (Creational Pattern)
    composite_teacher = AnnotatorFactory.create_annotator(
        "composite",
        config={
            "yolo_world_weights": "weights/yolov8s-world.pt",
            "traditional_weights": "weights/yolov8n.pt",
            "confidence_threshold": 0.55,
            "nms_iou_threshold": 0.50,
        },
    )

    strategies_map = {
        "Random": ActiveLearningStrategies.random_sampling,
        "Uncertainty": ActiveLearningStrategies.uncertainty_sampling,
        "Diversity": ActiveLearningStrategies.diversity_sampling,
    }

    full_experiment_summary: Dict[str, Any] = {
        "experiment_config": {
            "seed": 42,
            "pool_size": len(unlabeled_pool),
            "test_size": len(test_records),
            "num_cycles": NUM_CYCLES,
            "budget_per_cycle": BUDGET_K,
            "epochs_per_cycle": EPOCHS_PER_CYCLE,
            "imgsz": IMGSZ,
            "teacher_annotator": "CompositeAnnotator(YOLOWorldAnnotator + TraditionalYOLOAnnotator, NMS=0.50)",
            "student_model": STUDENT_WEIGHTS,
        },
        "cycle_0_baseline": cycle0_metrics,
        "strategies": {},
    }

    # 4. Esecuzione dei 2 cicli di Active Learning per ciascuna strategia
    for strat_name, strat_func in strategies_map.items():
        print("\n========================================================")
        print(f"AVVIO SPERIMENTAZIONE ITERATIVA M3 - STRATEGIA: {strat_name.upper()}")
        print("========================================================")

        strat_dir = os.path.join(output_root, strat_name.lower())
        repo = DatasetRepository(
            base_dir=strat_dir,
            strategy_name=strat_name,
            images_dir=images_dir,
        )
        observer = ExperimentLoggerObserver(
            output_dir=strat_dir,
            strategy_name=strat_name.lower(),
        )

        pipeline = StudentTrainingPipeline(
            strategy_func=strat_func,
            base_student_weights=STUDENT_WEIGHTS,
            test_yaml_path=test_yaml_path,
            work_dir=os.path.join(output_root, "training_runs"),
            epochs=EPOCHS_PER_CYCLE,
            imgsz=IMGSZ,
            teacher_annotator=composite_teacher,
            annotator_name="CompositeAnnotator",
            repository=repo,
            text_prompts=text_prompts,
            hidden_gt=hidden_gt,
            budget_k=BUDGET_K,
            conf_threshold=0.55,
            iou_threshold=0.50,
            observers=[observer],
        )

        reports = pipeline.run(
            full_pool=unlabeled_pool,
            test_records=test_records,
            num_cycles=NUM_CYCLES,
        )
        full_experiment_summary["strategies"][strat_name] = reports

    # 5. Salvataggio report comparativo globale M3
    summary_path = os.path.join(output_root, "m3_learning_curves_report.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_experiment_summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Esperimento M3 completato! Report salvato in: {summary_path} ===")


if __name__ == "__main__":
    main()