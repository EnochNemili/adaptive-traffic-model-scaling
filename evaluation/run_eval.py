"""
Unified YOLO Model Evaluation with JSON Caching

Runs YOLOv8 (and optionally YOLOv26) models against TrafficCAM and DAWN datasets.
Computes multiple metrics per model/dataset combo and caches results to JSON.
Skips any model+dataset that already has cached results (unless --force is used).

Usage:
    python evaluation/run_eval.py              # run all, skip cached
    python evaluation/run_eval.py --force      # re-run everything
    python evaluation/run_eval.py --dataset trafficcam  # only TrafficCAM
    python evaluation/run_eval.py --dataset dawn         # only DAWN
"""

import os
import sys
import json
import time
import glob
import argparse
import numpy as np
import yaml

# ===============================
# LOAD CONFIG
# ===============================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

CONF_THRESHOLD = config["evaluation"]["confidence_threshold"]
IOU_THRESHOLD = config["evaluation"]["iou_threshold"]
VEHICLE_CLASS_IDS = set(config["evaluation"]["vehicle_classes"])
RESULTS_DIR = os.path.join(PROJECT_ROOT, config["results_dir"])
os.makedirs(RESULTS_DIR, exist_ok=True)

# COCO vehicle class names (for filtering predictions)
COCO_VEHICLE_NAMES = ["car", "motorcycle", "bus", "truck"]

# Ground truth vehicle label variants (for TrafficCAM JSON labels)
GT_VEHICLE_LABELS = [
    "car", "truck", "bus", "motorcycle", "motorbike",
    "vehicle", "auto", "lcv", "lmv"
]

# ===============================
# IoU COMPUTATION
# ===============================

def compute_iou(box1, box2):
    """Compute IoU between two [x_min, y_min, x_max, y_max] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0

# ===============================
# GROUND TRUTH LOADERS
# ===============================

def load_gt_trafficcam(img_path):
    """Load vehicle bounding boxes from TrafficCAM JSON annotation."""
    json_path = img_path.replace(".jpg", ".json")
    if not os.path.exists(json_path):
        return []

    with open(json_path, "r") as f:
        data = json.load(f)

    boxes = []
    for shape in data.get("shapes", []):
        if shape["label"].lower() in GT_VEHICLE_LABELS:
            pts = shape["points"]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append([min(xs), min(ys), max(xs), max(ys)])
    return boxes


def load_gt_dawn(img_path):
    """Load vehicle bounding boxes from DAWN YOLO-format .txt annotation."""
    import cv2
    txt_path = img_path.replace(".jpg", ".txt")
    if not os.path.exists(txt_path):
        return []

    img = cv2.imread(img_path)
    if img is None:
        return []
    h, w = img.shape[:2]

    boxes = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x_min = (cx - bw / 2) * w
            y_min = (cy - bh / 2) * h
            x_max = (cx + bw / 2) * w
            y_max = (cy + bh / 2) * h
            boxes.append([x_min, y_min, x_max, y_max])
    return boxes


def load_gt_dawn_xml(img_path, xml_path):
    """Load vehicle count from UA-DETRAC XML (DAWN low complexity)."""
    import xml.etree.ElementTree as ET
    filename = os.path.basename(img_path)
    if not os.path.exists(xml_path):
        return []

    try:
        frame_num = str(int("".join(filter(str.isdigit, filename))))
        tree = ET.parse(xml_path)
        root = tree.getroot()
        frame = root.find(f".//frame[@num='{frame_num}']")
        if frame is not None:
            target_list = frame.find("target_list")
            if target_list is not None:
                # XML doesn't give us boxes in pixel coords easily,
                # so return count as a list of dummy boxes for compatibility
                count = len(target_list.findall("target"))
                return [None] * count  # sentinel: count-only mode
    except Exception as e:
        print(f"  Warning: XML parse error for {filename}: {e}")
    return []

# ===============================
# EVALUATION ENGINE
# ===============================

def evaluate_model_on_dataset(model, folder_path, gt_loader, limit=None):
    """
    Run a YOLO model on all images in folder_path, compare to ground truth.

    Returns dict with: f1, precision, recall, accuracy, avg_inference_ms,
                       tp, fp, fn, num_images
    """
    images = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".jpg")
    ])
    if limit:
        images = images[:limit]

    tp_total = 0
    fp_total = 0
    fn_total = 0
    correct_count = 0
    inference_times = []

    for img_name in images:
        img_path = os.path.join(folder_path, img_name)
        gt_boxes = gt_loader(img_path)

        # Run inference with timing
        start = time.time()
        results = model(img_path, verbose=False, conf=CONF_THRESHOLD)
        elapsed_ms = (time.time() - start) * 1000
        inference_times.append(elapsed_ms)

        # Extract vehicle-only predictions as [x_min, y_min, x_max, y_max]
        pred_boxes = []
        for box in results[0].boxes:
            cls_id = int(box.cls)
            cls_name = model.names.get(cls_id, "").lower()
            if cls_name in COCO_VEHICLE_NAMES:
                pred_boxes.append(box.xyxy[0].tolist())

        predicted_count = len(pred_boxes)
        gt_count = len(gt_boxes)

        # Check if gt is count-only mode (XML sentinel)
        if gt_count > 0 and gt_boxes[0] is None:
            # Count-based accuracy only (no IoU matching possible)
            if max(predicted_count, gt_count) > 0:
                acc = min(predicted_count, gt_count) / max(predicted_count, gt_count)
            else:
                acc = 1.0
            correct_count += acc
            # Approximate TP/FP/FN from counts
            matched = min(predicted_count, gt_count)
            tp_total += matched
            fp_total += max(0, predicted_count - gt_count)
            fn_total += max(0, gt_count - predicted_count)
            continue

        # IoU-based greedy matching
        matched_gt = set()
        tp = 0
        fp = 0

        for pred in pred_boxes:
            best_iou = 0
            best_idx = -1
            for i, gt in enumerate(gt_boxes):
                if i in matched_gt:
                    continue
                iou = compute_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_iou >= IOU_THRESHOLD:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1

        fn = gt_count - len(matched_gt)

        tp_total += tp
        fp_total += fp
        fn_total += fn

        # Count-based accuracy for this image
        if max(predicted_count, gt_count) > 0:
            correct_count += min(predicted_count, gt_count) / max(predicted_count, gt_count)
        else:
            correct_count += 1.0

    # Aggregate metrics
    num_images = len(images)
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = correct_count / num_images if num_images > 0 else 0
    avg_time = float(np.mean(inference_times)) if inference_times else 0

    return {
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
        "avg_inference_ms": round(avg_time, 2),
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "num_images": num_images,
        "conf_threshold": CONF_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
    }

# ===============================
# CACHE HELPERS
# ===============================

def result_key(model_name, dataset_name, split):
    """Generate a unique key like 'yolov8n_trafficcam_low'."""
    base = os.path.splitext(model_name)[0]  # strip .pt
    return f"{base}_{dataset_name}_{split}"


def load_cache():
    """Load existing results from results/eval_results.json."""
    cache_path = os.path.join(RESULTS_DIR, "eval_results.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    """Save results to results/eval_results.json."""
    cache_path = os.path.join(RESULTS_DIR, "eval_results.json")
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)
    print(f"\nResults saved to {cache_path}")

# ===============================
# MAIN
# ===============================

def main():
    parser = argparse.ArgumentParser(description="Run YOLO evaluation with caching")
    parser.add_argument("--force", action="store_true", help="Re-run all evaluations, ignoring cache")
    parser.add_argument("--dataset", choices=["trafficcam", "dawn", "all"], default="all",
                        help="Which dataset to evaluate")
    args = parser.parse_args()

    # Lazy import so script loads fast when just checking cache
    from ultralytics import YOLO

    cache = load_cache()
    datasets_to_run = []

    # Build list of (model_path, dataset_name, split, folder, gt_loader)
    model_files = [m for family in config["models"].values() for m in family]

    if args.dataset in ("trafficcam", "all"):
        tc_low = os.path.join(PROJECT_ROOT, config["datasets"]["trafficcam"]["low"])
        tc_high = os.path.join(PROJECT_ROOT, config["datasets"]["trafficcam"]["high"])
        for m in model_files:
            datasets_to_run.append((m, "trafficcam", "low", tc_low, load_gt_trafficcam))
            datasets_to_run.append((m, "trafficcam", "high", tc_high, load_gt_trafficcam))

    if args.dataset in ("dawn", "all"):
        dawn_low = os.path.join(PROJECT_ROOT, config["datasets"]["dawn"]["low"])
        dawn_high = os.path.join(PROJECT_ROOT, config["datasets"]["dawn"]["high"])

        # DAWN low uses XML ground truth
        xml_files = glob.glob(os.path.join(dawn_low, "*.xml"))
        xml_path = xml_files[0] if xml_files else ""

        for m in model_files:
            datasets_to_run.append((
                m, "dawn", "low", dawn_low,
                lambda img_path, xp=xml_path: load_gt_dawn_xml(img_path, xp)
            ))
            datasets_to_run.append((m, "dawn", "high", dawn_high, load_gt_dawn))

    # Run evaluations
    total = len(datasets_to_run)
    skipped = 0
    ran = 0

    for i, (model_path, ds_name, split, folder, gt_loader) in enumerate(datasets_to_run, 1):
        key = result_key(model_path, ds_name, split)

        if key in cache and not args.force:
            print(f"[{i}/{total}] CACHED: {key}")
            skipped += 1
            continue

        if not os.path.exists(folder):
            print(f"[{i}/{total}] SKIP (folder missing): {folder}")
            continue

        print(f"[{i}/{total}] Running: {key} ...")
        model = YOLO(model_path)
        results = evaluate_model_on_dataset(model, folder, gt_loader)
        results["model"] = model_path
        results["dataset"] = ds_name
        results["split"] = split
        results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

        cache[key] = results
        save_cache(cache)  # save after each run so partial results survive crashes
        ran += 1

        print(f"  F1={results['f1']:.4f}  Prec={results['precision']:.4f}  "
              f"Rec={results['recall']:.4f}  Acc={results['accuracy']:.4f}  "
              f"Time={results['avg_inference_ms']:.1f}ms")

    print(f"\nDone! Ran {ran}, skipped {skipped} cached, total {total}.")
    print(f"Results: {os.path.join(RESULTS_DIR, 'eval_results.json')}")


if __name__ == "__main__":
    main()
