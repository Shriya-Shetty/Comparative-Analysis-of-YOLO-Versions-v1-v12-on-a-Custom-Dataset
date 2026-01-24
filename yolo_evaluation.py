"""
YOLO Evaluation & Metrics System
Comprehensive evaluation with mAP, precision, recall, and speed metrics
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import yaml
import os
import cv2
from ultralytics import YOLO

# ===================== CONFIGURATION =====================
def get_eval_config():
    """Get evaluation configuration"""
    return {
        'data_yaml': 'octopus_dataset/data.yaml',
        'model_dir': 'trained_models',
        'ultralytics_dir': 'runs/train',
        'results_dir': 'evaluation_results',
        'conf_thresholds': [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        'iou_threshold': 0.5,
        'img_size': 640,
        'grid_size': 7
    }

# ===================== METRICS CALCULATION =====================
def calculate_iou(box1, box2):
    """Calculate IoU between two boxes"""
    x1_1 = box1['x'] - box1['w'] / 2
    y1_1 = box1['y'] - box1['h'] / 2
    x2_1 = box1['x'] + box1['w'] / 2
    y2_1 = box1['y'] + box1['h'] / 2
    
    x1_2 = box2['x'] - box2['w'] / 2
    y1_2 = box2['y'] - box2['h'] / 2
    x2_2 = box2['x'] + box2['w'] / 2
    y2_2 = box2['y'] + box2['h'] / 2
    
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    area1 = box1['w'] * box1['h']
    area2 = box2['w'] * box2['h']
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def match_predictions(pred_boxes, gt_boxes, iou_threshold):
    """Match predictions with ground truth boxes"""
    pred_boxes = sorted(pred_boxes, key=lambda x: x['conf'], reverse=True)
    
    matched_gt = set()
    tp = []
    fp = []
    fn = []
    
    for pred in pred_boxes:
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            
            if pred['class'] != gt['class']:
                continue
            
            iou = calculate_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp.append(pred)
            matched_gt.add(best_gt_idx)
        else:
            fp.append(pred)
    
    for gt_idx, gt in enumerate(gt_boxes):
        if gt_idx not in matched_gt:
            fn.append(gt)
    
    return tp, fp, fn

def calculate_precision_recall(tp, fp, fn):
    """Calculate precision and recall"""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall

def calculate_f1(precision, recall):
    """Calculate F1 score"""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def calculate_ap(precisions, recalls):
    """Calculate Average Precision using 11-point interpolation"""
    sorted_indices = np.argsort(recalls)
    recalls = [recalls[i] for i in sorted_indices]
    precisions = [precisions[i] for i in sorted_indices]
    
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p_interp = [p for r, p in zip(recalls, precisions) if r >= t]
        p_max = max(p_interp) if p_interp else 0.0
        ap += p_max / 11.0
    
    return ap

# ===================== INFERENCE FUNCTIONS =====================
def preprocess_frame(frame, img_size, device):
    """Preprocess frame for custom models"""
    img = cv2.resize(frame, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    img = img.astype(np.float32) / 255.0
    img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img.to(device)

def postprocess_predictions(predictions, conf_thresh, grid_size, num_classes):
    """Convert model output to bounding boxes"""
    preds = predictions[0].permute(1, 2, 0).cpu().detach().numpy()
    
    boxes = []
    h, w = preds.shape[:2]
    
    for i in range(h):
        for j in range(w):
            objectness = preds[i, j, 0]
            
            if objectness < conf_thresh:
                continue
            
            x_cell, y_cell, w_box, h_box = preds[i, j, 1:5]
            
            x_center = (j + x_cell) / grid_size
            y_center = (i + y_cell) / grid_size
            
            class_probs = preds[i, j, 5:]
            class_id = np.argmax(class_probs)
            class_conf = class_probs[class_id]
            
            confidence = objectness * class_conf
            
            if confidence < conf_thresh:
                continue
            
            boxes.append({
                'x': x_center,
                'y': y_center,
                'w': w_box,
                'h': h_box,
                'conf': float(confidence),
                'class': int(class_id)
            })
    
    return boxes

def detect_custom_model(model, frame, conf_thresh, config):
    """Run detection with custom model"""
    with torch.no_grad():
        img_tensor = preprocess_frame(frame, config['img_size'], 
                                     'cuda' if torch.cuda.is_available() else 'cpu')
        predictions = model(img_tensor)
        boxes = postprocess_predictions(predictions, conf_thresh, 
                                       config['grid_size'], model[-1].out_channels - 5)
    return boxes

def detect_ultralytics_model(model, frame, conf_thresh):
    """Run detection with Ultralytics model"""
    results = model(frame, conf=conf_thresh, verbose=False)
    
    boxes = []
    if len(results) > 0 and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            h, w = frame.shape[:2]
            
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            width = (x2 - x1) / w
            height = (y2 - y1) / h
            
            boxes.append({
                'x': float(x_center),
                'y': float(y_center),
                'w': float(width),
                'h': float(height),
                'conf': float(box.conf[0].cpu().numpy()),
                'class': int(box.cls[0].cpu().numpy())
            })
    
    return boxes

# ===================== EVALUATION =====================
def evaluate_model(model_name, model_info, test_data, config):
    """Evaluate a single model"""
    print(f"\nEvaluating {model_name}...")
    
    all_results = {
        'conf_threshold': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'inference_time': []
    }
    
    for conf_thresh in tqdm(config['conf_thresholds'], desc=f"{model_name}"):
        all_tp, all_fp, all_fn = 0, 0, 0
        inference_times = []
        
        for img, gt_boxes in test_data:
            start_time = time.time()
            
            # Run detection based on model type
            if model_info['type'] == 'custom':
                pred_boxes = detect_custom_model(model_info['model'], img, conf_thresh, config)
            else:
                pred_boxes = detect_ultralytics_model(model_info['model'], img, conf_thresh)
            
            inference_time = time.time() - start_time
            inference_times.append(inference_time)
            
            tp, fp, fn = match_predictions(pred_boxes, gt_boxes, config['iou_threshold'])
            
            all_tp += len(tp)
            all_fp += len(fp)
            all_fn += len(fn)
        
        precision, recall = calculate_precision_recall(all_tp, all_fp, all_fn)
        f1 = calculate_f1(precision, recall)
        avg_inference_time = np.mean(inference_times) * 1000
        
        all_results['conf_threshold'].append(conf_thresh)
        all_results['precision'].append(precision)
        all_results['recall'].append(recall)
        all_results['f1'].append(f1)
        all_results['inference_time'].append(avg_inference_time)
    
    mAP = calculate_ap(all_results['precision'], all_results['recall'])
    
    best_f1_idx = np.argmax(all_results['f1'])
    best_conf = all_results['conf_threshold'][best_f1_idx]
    
    summary = {
        'model': model_name,
        'mAP@0.5': mAP,
        'best_f1': all_results['f1'][best_f1_idx],
        'best_precision': all_results['precision'][best_f1_idx],
        'best_recall': all_results['recall'][best_f1_idx],
        'best_conf_threshold': best_conf,
        'avg_inference_time_ms': np.mean(all_results['inference_time']),
        'fps': 1000.0 / np.mean(all_results['inference_time']),
        'detailed_results': all_results
    }
    
    return summary

def evaluate_all_models(models, test_data, config):
    """Evaluate all models"""
    results = {}
    
    for model_name, model_info in models.items():
        try:
            results[model_name] = evaluate_model(model_name, model_info, test_data, config)
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
    
    return results

# ===================== VISUALIZATION =====================
def plot_comparison(results, output_dir):
    """Create comparison plots"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    models = list(results.keys())
    mAPs = [results[m]['mAP@0.5'] for m in models]
    f1_scores = [results[m]['best_f1'] for m in models]
    precisions = [results[m]['best_precision'] for m in models]
    recalls = [results[m]['best_recall'] for m in models]
    fps_values = [results[m]['fps'] for m in models]
    inference_times = [results[m]['avg_inference_time_ms'] for m in models]
    
    sns.set_style("whitegrid")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # mAP Comparison
    ax = axes[0, 0]
    bars = ax.bar(models, mAPs, color='steelblue', alpha=0.7)
    ax.set_ylabel('mAP@0.5', fontsize=12)
    ax.set_title('Mean Average Precision Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, mAPs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    # F1 Score Comparison
    ax = axes[0, 1]
    bars = ax.bar(models, f1_scores, color='coral', alpha=0.7)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('F1 Score Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    # Precision vs Recall
    ax = axes[0, 2]
    ax.scatter(recalls, precisions, s=200, alpha=0.6, c=range(len(models)), cmap='viridis')
    for i, model in enumerate(models):
        ax.annotate(model, (recalls[i], precisions[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision vs Recall', fontsize=14, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    
    # FPS Comparison
    ax = axes[1, 0]
    bars = ax.bar(models, fps_values, color='mediumseagreen', alpha=0.7)
    ax.set_ylabel('FPS', fontsize=12)
    ax.set_title('Inference Speed (FPS)', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, fps_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
               f'{val:.1f}', ha='center', va='bottom', fontsize=10)
    
    # Inference Time
    ax = axes[1, 1]
    bars = ax.bar(models, inference_times, color='mediumpurple', alpha=0.7)
    ax.set_ylabel('Time (ms)', fontsize=12)
    ax.set_title('Average Inference Time', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, inference_times):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
               f'{val:.1f}', ha='center', va='bottom', fontsize=10)
    
    # Speed vs Accuracy
    ax = axes[1, 2]
    ax.scatter(fps_values, mAPs, s=200, alpha=0.6, c=range(len(models)), cmap='plasma')
    for i, model in enumerate(models):
        ax.annotate(model, (fps_values[i], mAPs[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax.set_xlabel('FPS', fontsize=12)
    ax.set_ylabel('mAP@0.5', fontsize=12)
    ax.set_title('Speed vs Accuracy Trade-off', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'comparison_plots.png', dpi=300, bbox_inches='tight')
    print(f"✓ Plots saved to {output_path / 'comparison_plots.png'}")

def plot_pr_curves(results, output_dir):
    """Plot Precision-Recall curves"""
    output_path = Path(output_dir)
    
    plt.figure(figsize=(12, 8))
    
    for model_name, model_results in results.items():
        precisions = model_results['detailed_results']['precision']
        recalls = model_results['detailed_results']['recall']
        
        sorted_indices = np.argsort(recalls)
        recalls_sorted = [recalls[i] for i in sorted_indices]
        precisions_sorted = [precisions[i] for i in sorted_indices]
        
        plt.plot(recalls_sorted, precisions_sorted, 
                marker='o', label=f"{model_name} (AP={model_results['mAP@0.5']:.3f})",
                linewidth=2, markersize=4)
    
    plt.xlabel('Recall', fontsize=14)
    plt.ylabel('Precision', fontsize=14)
    plt.title('Precision-Recall Curves', fontsize=16, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_path / 'pr_curves.png', dpi=300, bbox_inches='tight')
    print(f"✓ PR curves saved to {output_path / 'pr_curves.png'}")

def generate_report(results, output_dir):
    """Generate markdown report"""
    output_path = Path(output_dir)
    
    report = []
    report.append("# YOLO Models Comparison Report\n")
    report.append("## Performance Summary\n")
    
    report.append("| Model | mAP@0.5 | F1 Score | Precision | Recall | FPS | Inference Time (ms) |")
    report.append("|-------|---------|----------|-----------|--------|-----|---------------------|")
    
    for model_name in sorted(results.keys()):
        r = results[model_name]
        report.append(
            f"| {model_name} | {r['mAP@0.5']:.4f} | {r['best_f1']:.4f} | "
            f"{r['best_precision']:.4f} | {r['best_recall']:.4f} | "
            f"{r['fps']:.2f} | {r['avg_inference_time_ms']:.2f} |"
        )
    
    report.append("\n## Best Models\n")
    
    best_map = max(results.items(), key=lambda x: x[1]['mAP@0.5'])
    report.append(f"- **Best mAP**: {best_map[0]} ({best_map[1]['mAP@0.5']:.4f})")
    
    best_f1 = max(results.items(), key=lambda x: x[1]['best_f1'])
    report.append(f"- **Best F1**: {best_f1[0]} ({best_f1[1]['best_f1']:.4f})")
    
    fastest = max(results.items(), key=lambda x: x[1]['fps'])
    report.append(f"- **Fastest**: {fastest[0]} ({fastest[1]['fps']:.2f} FPS)")
    
    with open(output_path / 'report.md', 'w') as f:
        f.write('\n'.join(report))
    
    print(f"✓ Report saved to {output_path / 'report.md'}")

def save_results(results, output_dir):
    """Save evaluation results"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / 'evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to {output_path}")

# ===================== MAIN =====================
def main():
    """Main evaluation pipeline"""
    config = get_eval_config()
    
    print("YOLO Evaluation System")
    print("=" * 60)
    print("Note: Implement load_test_data() and load_all_models()")
    print("      based on your dataset and model paths")
    print("=" * 60)

if __name__ == "__main__":
    main()