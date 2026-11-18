import os
import json
import numpy as np


def calculate_iou(box1, box2):
    """Calcola la Intersection over Union (IoU) tra due box [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def evaluate_pre_labels(selected_batch, hidden_gt, iou_threshold=0.5):
    """
    Valuta la qualità delle pre-etichette di YOLO-World confrontandole
    con la Ground Truth dell'oracolo (True Positives, False Positives, False Negatives).
    """
    total_tp, total_fp, total_fn = 0, 0, 0
    all_confidences = []

    for item in selected_batch:
        img_id = item["image_id"]
        predictions = item.get("detections", [])
        true_annotations = [gt for gt in hidden_gt if gt.get("image_id") == img_id]

        for det in predictions:
            all_confidences.append(det.get("score", 0.0))

        # Convertiamo la Ground Truth in formato [x1, y1, x2, y2]
        gt_boxes = []
        for ann in true_annotations:
            bbox = ann.get("bbox")
            if bbox and len(bbox) == 4:
                x, y, w, h = bbox
                gt_boxes.append([x, y, x + w, y + h])

        pred_boxes = [det["bbox"] for det in predictions]

        matched_gt = set()
        tp = 0
        for p_box in pred_boxes:
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, g_box in enumerate(gt_boxes):
                if g_idx in matched_gt:
                    continue
                iou = calculate_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx

            if best_iou >= iou_threshold and best_gt_idx != -1:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                total_fp += 1

        total_tp += tp
        total_fn += (len(gt_boxes) - len(matched_gt))

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    mean_conf = np.mean(all_confidences) if all_confidences else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mean_confidence": round(mean_conf, 4),
        "total_predictions": len(all_confidences)
    }


def save_benchmark_report(benchmark_metrics, output_dir):
    """Salva il report riepilogativo delle metriche in formato JSON."""
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "benchmark_metrics_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_metrics, f, indent=4)
    print(f"   Report riepilogativo metriche salvato in: {report_path}")