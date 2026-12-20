import os
import json
import shutil
import random
import cv2
import numpy as np
import torch
from typing import List, Dict, Any, Callable, Optional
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


def build_prompt_to_canonical_map(vocab_cfg: Dict[str, Any], active_classes: List[str]) -> Dict[str, str]:
    """Costruisce la mappa inversa prompt_testuale -> classe_canonica."""
    mapping: Dict[str, str] = {}
    target_dict = vocab_cfg.get("target_classes", {})
    for cls_name in active_classes:
        mapping[cls_name.lower()] = cls_name
        for prompt in target_dict.get(cls_name, []):
            mapping[prompt.lower()] = cls_name
    return mapping


def build_yolo_split_directory(
    records: List[Dict[str, Any]],
    annotations_list: List[Dict[str, Any]],
    split_dir: str,
    target_classes: List[str],
    cat_id_to_name: Optional[Dict[int, str]] = None,
    prompt_to_canonical: Optional[Dict[str, str]] = None,
) -> str:
    """
    Costruisce una directory standard YOLO multi-classe (images/ + labels/ + data.yaml)
    per addestramento o valutazione dello Student detector sulle classi target.
    """
    images_out = os.path.join(split_dir, "images")
    labels_out = os.path.join(split_dir, "labels")
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(labels_out, exist_ok=True)

    cls_to_idx = {name: idx for idx, name in enumerate(target_classes)}
    cat_id_to_name = cat_id_to_name or {}
    prompt_to_canonical = prompt_to_canonical or {name.lower(): name for name in target_classes}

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
                raw_name = ann.get("category_name") or ann.get("cls")
                if not raw_name and "category_id" in ann:
                    raw_name = cat_id_to_name.get(ann["category_id"], "")
                canonical = prompt_to_canonical.get(str(raw_name).lower(), str(raw_name).lower())

                if canonical not in cls_to_idx:
                    continue

                cls_idx = cls_to_idx[canonical]
                bbox = ann.get("bbox", [])
                if len(bbox) == 4:
                    x, y, w, h = bbox
                    xc = max(0.0, min(1.0, (x + w / 2.0) / img_w))
                    yc = max(0.0, min(1.0, (y + h / 2.0) / img_h))
                    nw = max(0.0, min(1.0, w / img_w))
                    nh = max(0.0, min(1.0, h / img_h))
                    f.write(f"{cls_idx} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

    yaml_path = os.path.join(split_dir, "data.yaml")
    abs_split_dir = os.path.abspath(split_dir).replace("\\", "/")
    names_repr = "[" + ", ".join(f"'{c}'" for c in target_classes) + "]"
    yaml_content = (
        f"path: {abs_split_dir}\n"
        f"train: images\n"
        f"val: images\n"
        f"nc: {len(target_classes)}\n"
        f"names: {names_repr}\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    return yaml_path


def extract_ultralytics_metrics(val_results: Any, target_classes: List[str]) -> Dict[str, Any]:
    """Estrae sia le metriche aggregate che quelle disaggregate per singola classe."""
    metrics: Dict[str, Any] = {
        "precision": round(float(val_results.box.mp), 4),
        "recall": round(float(val_results.box.mr), 4),
        "map50": round(float(val_results.box.map50), 4),
        "map50_95": round(float(val_results.box.map), 4),
        "per_class": {},
    }

    ap_class_indices = getattr(val_results.box, "ap_class_index", [])
    p_arr = getattr(val_results.box, "p", [])
    r_arr = getattr(val_results.box, "r", [])
    ap50_arr = getattr(val_results.box, "ap50", [])
    ap_arr = getattr(val_results.box, "ap", [])

    idx_to_pos = {int(c_idx): pos for pos, c_idx in enumerate(ap_class_indices)}
    for idx, cls_name in enumerate(target_classes):
        if idx in idx_to_pos:
            pos = idx_to_pos[idx]
            metrics["per_class"][cls_name] = {
                "precision": round(float(p_arr[pos]), 4),
                "recall": round(float(r_arr[pos]), 4),
                "map50": round(float(ap50_arr[pos]), 4),
                "map50_95": round(float(ap_arr[pos]), 4),
            }
        else:
            metrics["per_class"][cls_name] = {
                "precision": 0.0,
                "recall": 0.0,
                "map50": 0.0,
                "map50_95": 0.0,
            }
    return metrics


class StudentTrainingPipeline(ActiveLearningPipeline):
    """
    Implementazione concreta del Template Method ActiveLearningPipeline:
    combina una strategia di selezione attiva con il fine-tuning incrementale
    multi-classe dello Student detector (YOLOv8n) e la valutazione su Test Set fisso.
    """

    def __init__(
        self,
        strategy_func: Callable[[List[Dict[str, Any]], int], List[Dict[str, Any]]],
        base_student_weights: str,
        test_yaml_path: str,
        work_dir: str,
        target_classes: List[str],
        cat_id_to_name: Dict[int, str],
        prompt_to_canonical: Dict[str, str],
        epochs: int = 10,
        imgsz: int = 320,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.strategy_func = strategy_func
        self.base_student_weights = base_student_weights
        self.test_yaml_path = test_yaml_path
        self.work_dir = work_dir
        self.target_classes = target_classes
        self.cat_id_to_name = cat_id_to_name
        self.prompt_to_canonical = prompt_to_canonical
        self.epochs = epochs
        self.imgsz = imgsz

    def select_batch(self, candidates: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        return self.strategy_func([dict(c) for c in candidates], k)

    def train_and_evaluate_student(
        self,
        cycle_idx: int,
        export_paths: Dict[str, str],
        test_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        strat_slug = self.repository.strategy_name.lower()
        cycle_dir = os.path.join(self.work_dir, strat_slug, f"cycle_{cycle_idx}")
        train_split_dir = os.path.join(cycle_dir, "train_dataset")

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
            target_classes=self.target_classes,
            cat_id_to_name=self.cat_id_to_name,
            prompt_to_canonical=self.prompt_to_canonical,
        )

        student_model = YOLO(self.base_student_weights)
        student_model.train(
            data=train_yaml_path,
            epochs=self.epochs,
            imgsz=self.imgsz,
            batch=min(4, max(1, len(cumulative_records))),
            seed=42,
            workers=0,
            project=os.path.join(self.work_dir, strat_slug),
            name=f"student_v{cycle_idx}",
            exist_ok=True,
            verbose=False,
            plots=False,
        )

        val_results = student_model.val(
            data=self.test_yaml_path,
            imgsz=self.imgsz,
            batch=4,
            workers=0,
            split="val",
            verbose=False,
            plots=False,
        )

        return extract_ultralytics_metrics(val_results, self.target_classes)


def evaluate_cycle0_baseline(
    base_student_weights: str,
    test_yaml_path: str,
    target_classes: List[str],
    imgsz: int = 320,
) -> Dict[str, Any]:
    """Valuta lo Student pre-addestrato (Ciclo 0) sul Test Set multi-classe."""
    print("\n=== Valutazione Baseline Ciclo 0 (YOLOv8n senza fine-tuning) ===")
    model = YOLO(base_student_weights)
    val_results = model.val(
        data=test_yaml_path,
        imgsz=imgsz,
        batch=4,
        workers=0,
        split="val",
        verbose=False,
        plots=False,
    )
    baseline = extract_ultralytics_metrics(val_results, target_classes)
    print(
        f"[Ciclo 0 Baseline] Precision={baseline['precision']:.4f}, "
        f"Recall={baseline['recall']:.4f}, mAP@0.50={baseline['map50']:.4f}"
    )
    return baseline


def evaluate_prelabeling_sensitivity(
    test_records: List[Dict[str, Any]],
    hidden_gt: List[Dict[str, Any]],
    vocab_cfg: Dict[str, Any],
    active_classes: List[str],
    cat_id_to_name: Dict[int, str],
    output_dir: str,
) -> Dict[str, Any]:
    """
    Misura la qualità delle pre-etichette del Teacher al variare di soglia e prompt
    (prompt singolo vs prompt multipli) sul Test Set fisso.
    """
    print("\n=== Analisi Sensibilità Pre-Etichettatura (Soglie e Prompt Testuali) ===")
    prompt_to_canonical = build_prompt_to_canonical_map(vocab_cfg, active_classes)
    thresholds = [0.35, 0.55, 0.70]
    prompt_modes = {
        "single_prompt": list(active_classes),
        "multi_prompt": [
            p for c in active_classes for p in vocab_cfg.get("target_classes", {}).get(c, [c])
        ],
    }

    gt_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in hidden_gt:
        cname = ann.get("category_name") or cat_id_to_name.get(ann.get("category_id", -1), "")
        canonical = prompt_to_canonical.get(str(cname).lower(), str(cname).lower())
        if canonical in active_classes:
            gt_by_img.setdefault(ann["image_id"], []).append({
                "cls": canonical,
                "bbox": ann["bbox"],  # [x, y, w, h]
            })

    def _iou_xywh(b1: List[float], b2: List[float]) -> float:
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xa = max(x1, x2)
        ya = max(y1, y2)
        xb = min(x1 + w1, x2 + w2)
        yb = min(y1 + h1, y2 + h2)
        inter = max(0.0, xb - xa) * max(0.0, yb - ya)
        union = w1 * h1 + w2 * h2 - inter
        return inter / union if union > 0 else 0.0

    teacher = YOLO("weights/yolov8s-world.pt")
    sensitivity_results: Dict[str, Any] = {}

    for mode_name, prompts in prompt_modes.items():
        teacher.set_classes(prompts)
        sensitivity_results[mode_name] = {}

        for thr in thresholds:
            tp_by_cls = {c: 0 for c in active_classes}
            fp_by_cls = {c: 0 for c in active_classes}
            fn_by_cls = {c: 0 for c in active_classes}

            for rec in test_records:
                img_id = rec["image_id"]
                gts = [dict(g, matched=False) for g in gt_by_img.get(img_id, [])]
                preds = teacher.predict(rec["full_path"], conf=thr, verbose=False)[0]

                for box in preds.boxes:
                    raw_lbl = preds.names[int(box.cls[0])].lower()
                    pred_cls = prompt_to_canonical.get(raw_lbl, raw_lbl)
                    if pred_cls not in active_classes:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    pred_xywh = [x1, y1, x2 - x1, y2 - y1]

                    best_iou = 0.0
                    best_gt = None
                    for g in gts:
                        if not g["matched"] and g["cls"] == pred_cls:
                            iou = _iou_xywh(pred_xywh, g["bbox"])
                            if iou > best_iou:
                                best_iou = iou
                                best_gt = g

                    if best_iou >= 0.50 and best_gt is not None:
                        best_gt["matched"] = True
                        tp_by_cls[pred_cls] += 1
                    else:
                        fp_by_cls[pred_cls] += 1

                for g in gts:
                    if not g["matched"]:
                        fn_by_cls[g["cls"]] += 1

            per_cls_summary = {}
            for c in active_classes:
                tp, fp, fn = tp_by_cls[c], fp_by_cls[c], fn_by_cls[c]
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                per_cls_summary[c] = {
                    "precision": round(prec, 4),
                    "recall": round(rec_val, 4),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }

            tot_tp = sum(tp_by_cls.values())
            tot_fp = sum(fp_by_cls.values())
            tot_fn = sum(fn_by_cls.values())
            sensitivity_results[mode_name][f"conf_{thr:.2f}"] = {
                "macro_precision": round(tot_tp / (tot_tp + tot_fp), 4) if (tot_tp + tot_fp) > 0 else 0.0,
                "macro_recall": round(tot_tp / (tot_tp + tot_fn), 4) if (tot_tp + tot_fn) > 0 else 0.0,
                "per_class": per_cls_summary,
            }

    report_path = os.path.join(output_dir, "prelabel_sensitivity_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(sensitivity_results, f, indent=2, ensure_ascii=False)
    print(f"-> Report sensibilità pre-etichette salvato in: {report_path}")
    return sensitivity_results


def main():
    set_seed(42)
    print("=== Avvio Pipeline BOSS: Active Learning Multi-Classe (Interni + Esterni) ===")

    images_dir = "data/homeobjects_3k/data"
    annotations_path = "data/homeobjects_3k/labels.json"
    config_vocab_path = "config/vocabulary.json"
    output_root = "output/final_results"
    os.makedirs(output_root, exist_ok=True)

    BUDGET_K = 10
    NUM_CYCLES = 2
    EPOCHS_PER_CYCLE = 12
    IMGSZ = 320
    STUDENT_WEIGHTS = "weights/yolov8n.pt"

    if not os.path.exists(annotations_path):
        print(f"[ERRORE] File annotazioni non trovato: {annotations_path}")
        return

    with open(config_vocab_path, "r", encoding="utf-8") as f:
        vocab_cfg = json.load(f)

    # Classi attive: almeno 1 interna (door) + 2 esterne (es. pole, barrier)
    active_target_classes = vocab_cfg.get("active_target_classes", ["door", "pole", "barrier"])
    prompt_to_canonical = build_prompt_to_canonical_map(vocab_cfg, active_target_classes)

    with open(annotations_path, "r", encoding="utf-8") as f:
        raw_coco = json.load(f)
    cat_id_to_name = {c["id"]: c["name"] for c in raw_coco.get("categories", [])}

    # 1. Caricamento dataset e prompt semantici tramite Adapter
    adapter = COCODatasetAdapter(
        annotation_path=annotations_path,
        config_vocab_path=config_vocab_path,
    )
    images, _, hidden_gt = adapter.get_unlabeled_pool_and_ground_truth()
    text_prompts = [
        p for c in active_target_classes for p in vocab_cfg.get("target_classes", {}).get(c, [c])
    ]

    valid_records: List[Dict[str, Any]] = []
    for img_info in images[:120]:
        full_path = os.path.join(images_dir, img_info["file_name"])
        if os.path.exists(full_path):
            valid_records.append({
                "image_id": img_info["id"],
                "image_info": img_info,
                "full_path": full_path,
                "embedding": compute_visual_embedding(full_path),
            })

    # Split deterministico 80% Pool non etichettato / 20% Test Set indipendente
    shuffled = list(valid_records)
    random.shuffle(shuffled)
    split_idx = max(1, int(len(shuffled) * 0.2))
    test_records = shuffled[:split_idx]
    unlabeled_pool = shuffled[split_idx:]

    print(
        f"-> Classi target attive ({len(active_target_classes)}): {active_target_classes}\n"
        f"-> Totale immagini valide: {len(valid_records)} (Pool={len(unlabeled_pool)}, Test={len(test_records)})"
    )

    # Prepara il Test Set fisso multi-classe in formato YOLO
    test_split_dir = os.path.join(output_root, "fixed_test_set")
    test_yaml_path = build_yolo_split_directory(
        records=test_records,
        annotations_list=hidden_gt,
        split_dir=test_split_dir,
        target_classes=active_target_classes,
        cat_id_to_name=cat_id_to_name,
        prompt_to_canonical=prompt_to_canonical,
    )

    # 2. Analisi Sensibilità Pre-Etichettatura (Soglie & Prompt)
    sensitivity_report = evaluate_prelabeling_sensitivity(
        test_records=test_records,
        hidden_gt=hidden_gt,
        vocab_cfg=vocab_cfg,
        active_classes=active_target_classes,
        cat_id_to_name=cat_id_to_name,
        output_dir=output_root,
    )

    # 3. Valutazione Baseline Ciclo 0
    cycle0_metrics = evaluate_cycle0_baseline(
        base_student_weights=STUDENT_WEIGHTS,
        test_yaml_path=test_yaml_path,
        target_classes=active_target_classes,
        imgsz=IMGSZ,
    )

    # 4. Inizializzazione Teacher tramite Factory Method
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
            "active_target_classes": active_target_classes,
            "pool_size": len(unlabeled_pool),
            "test_size": len(test_records),
            "num_cycles": NUM_CYCLES,
            "budget_per_cycle": BUDGET_K,
            "epochs_per_cycle": EPOCHS_PER_CYCLE,
            "imgsz": IMGSZ,
            "teacher_annotator": "CompositeAnnotator(YOLOWorldAnnotator + TraditionalYOLOAnnotator, NMS=0.50)",
            "student_model": STUDENT_WEIGHTS,
        },
        "prelabel_sensitivity": sensitivity_report,
        "cycle_0_baseline": cycle0_metrics,
        "strategies": {},
    }

    # 5. Esecuzione dei 2 cicli di Active Learning per ciascuna strategia
    for strat_name, strat_func in strategies_map.items():
        print("\n========================================================")
        print(f"AVVIO SPERIMENTAZIONE MULTI-CLASSE - STRATEGIA: {strat_name.upper()}")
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
            target_classes=active_target_classes,
            cat_id_to_name=cat_id_to_name,
            prompt_to_canonical=prompt_to_canonical,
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

    # 6. Salvataggio report comparativo globale Finale
    summary_path = os.path.join(output_root, "final_learning_curves_report.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_experiment_summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Esperimento Finale completato! Report salvato in: {summary_path} ===")


if __name__ == "__main__":
    main()