"""
=============================================================================
Langkah 3: Pengujian & Benchmark Komparatif Model pada Data Test Murni
Mendukung Multi-Model: MobileNetV2, EfficientNetB0, & ResNet50V2
=============================================================================
Metodologi:
1. Memuat model-model terbaik yang telah disimpan (.keras / .h5):
   - MobileNetV2 (Ultra-lightweight edge)
   - EfficientNetB0 (Balanced state-of-the-art)
   - ResNet50V2 (Deep residual architecture)
2. Memuat Test Dataset yang 100% murni (tidak pernah disentuh augmentasi).
3. Melakukan inferensi batch pada Test Dataset untuk masing-masing model.
4. Menghitung metrik evaluasi komprehensif:
   - Accuracy, Precision, Recall, F1-Score (per kelas & weighted)
   - Confusion Matrix (TN, FP, FN, TP)
   - ROC Curve & Area Under Curve (ROC-AUC)
   - Latency inferensi per gambar (ms) & parameter count
5. Menghasilkan visualisasi lengkap:
   - Visualisasi individual per model (Confusion Matrix, ROC Curve, Report)
   - Visualisasi komparatif (Comparison Bar Chart, Multi-ROC, Side-by-Side CM)
6. Menyimpan ringkasan benchmark ke JSON:
   - models/evaluation_metrics.json
   - models/model_comparison_benchmark.json
=============================================================================
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Konfigurasi Path
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "dataset_split" / "test"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Registry Model yang Didukung
MODEL_CONFIGS = [
    {
        "id": "mobilenetv2",
        "name": "MobileNetV2",
        "primary": MODELS_DIR / "mobilenetv2_lumpy_best.keras",
        "fallback": MODELS_DIR / "mobilenetv2_lumpy_best.h5",
        "color": "#2563eb"
    },
    {
        "id": "efficientnetb0",
        "name": "EfficientNetB0",
        "primary": MODELS_DIR / "efficientnetb0_lumpy_best.keras",
        "fallback": MODELS_DIR / "efficientnetb0_lumpy_best.h5",
        "color": "#16a34a"
    },
    {
        "id": "resnet50v2",
        "name": "ResNet50V2",
        "primary": MODELS_DIR / "resnet50v2_lumpy_best.keras",
        "fallback": MODELS_DIR / "resnet50v2_lumpy_best.h5",
        "color": "#ea580c"
    }
]

def load_test_dataset():
    """Memuat data test murni menggunakan tf.data."""
    import tensorflow as tf

    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test directory tidak ditemukan di {TEST_DIR}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=["lumpy_skin", "normal_skin"],
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False
    )
    class_names = test_ds.class_names

    y_true_list = []
    images_list = []
    for images, labels in test_ds:
        y_true_list.extend(labels.numpy().flatten())
        images_list.append(images.numpy())

    y_true = np.array(y_true_list, dtype=int)
    all_images = np.concatenate(images_list, axis=0)
    return test_ds, all_images, y_true, class_names

def resolve_model_path(cfg):
    """Mencari path file model (primary .keras atau fallback .h5)."""
    if cfg["primary"].exists():
        return cfg["primary"]
    elif cfg.get("fallback") and cfg["fallback"].exists():
        return cfg["fallback"]
    return None

def plot_confusion_matrix(cm, class_names, output_path, model_name="Model"):
    """Visualisasi Confusion Matrix profesional dengan heatmap dan anotasi."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap="Blues", alpha=0.85)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=14, fontweight="bold")

    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title(f"{model_name} - Confusion Matrix", fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[INFO] Confusion Matrix heatmap tersimpan di: {output_path}")

def plot_roc_curve(y_true, y_pred_prob, roc_auc, output_path, model_name="Model"):
    """Visualisasi kurva ROC dan skor AUC."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="#2563eb", lw=2.5, label=f"{model_name} (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#9ca3af", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.5000)")
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight="bold")
    plt.title(f"{model_name} - ROC Curve (Test Set)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[INFO] ROC Curve plot tersimpan di: {output_path}")

def plot_classification_report(y_true, y_pred, class_names, acc, output_path, model_name="Model"):
    """Visualisasi Classification Report komprehensif (Heatmap Metrik & Bar Chart Breakdown)."""
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    rows = [class_names[0], class_names[1], "macro avg", "weighted avg"]
    row_labels = ["Lumpy Skin", "Normal Skin", "Macro Avg", "Weighted Avg"]
    col_keys = ["precision", "recall", "f1-score"]
    col_labels = ["Precision", "Recall", "F1-Score"]

    matrix = np.zeros((len(rows), 3))
    supports = []

    for i, r in enumerate(rows):
        for j, c in enumerate(col_keys):
            matrix[i, j] = report_dict[r][c]
        supports.append(int(report_dict[r]["support"]))

    y_tick_labels = [
        f"{name}\n(n = {supp})" for name, supp in zip(row_labels, supports)
    ]

    fig, (ax_heat, ax_bar) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1, 1.25]})

    # 1. Heatmap Tabel
    im = ax_heat.imshow(matrix, cmap="Blues", vmin=0.80, vmax=1.0, aspect="auto")

    ax_heat.set_xticks(np.arange(3))
    ax_heat.set_yticks(np.arange(len(rows)))
    ax_heat.set_xticklabels(col_labels, fontsize=11, fontweight="bold")
    ax_heat.set_yticklabels(y_tick_labels, fontsize=11, fontweight="bold")

    for i in range(len(rows)):
        for j in range(3):
            val = matrix[i, j]
            color = "white" if val > 0.95 else "#1e293b"
            ax_heat.text(
                j, i, f"{val*100:.2f}%\n({val:.4f})",
                ha="center", va="center", color=color, fontsize=11, fontweight="bold"
            )

    ax_heat.set_title("Classification Metrics Heatmap", fontsize=12, fontweight="bold", pad=12)
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.06)
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label("Metric Score (0.80 - 1.00)", fontsize=10, fontweight="bold", labelpad=8)

    # 2. Grouped Bar Chart
    x = np.arange(len(row_labels))
    width = 0.24

    p1 = ax_bar.bar(x - width, matrix[:, 0] * 100, width, label="Precision", color="#2563eb", alpha=0.9, edgecolor="#1d4ed8", lw=1)
    p2 = ax_bar.bar(x, matrix[:, 1] * 100, width, label="Recall", color="#059669", alpha=0.9, edgecolor="#047857", lw=1)
    p3 = ax_bar.bar(x + width, matrix[:, 2] * 100, width, label="F1-Score", color="#7c3aed", alpha=0.9, edgecolor="#6d28d9", lw=1)

    def autolabel(rects):
        for rect in rects:
            h = rect.get_height()
            ax_bar.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=8.5, fontweight="bold"
            )

    autolabel(p1)
    autolabel(p2)
    autolabel(p3)

    ax_bar.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax_bar.set_title("Per-Class & Overall Performance Breakdown", fontsize=12, fontweight="bold", pad=12)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(row_labels, fontsize=11, fontweight="bold")
    ax_bar.set_ylim([75, 105])
    ax_bar.axhline(100, color="#9ca3af", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_bar.grid(axis="y", linestyle=":", alpha=0.6)
    ax_bar.legend(loc="lower right", fontsize=9.5, framealpha=0.95)

    # Accuracy Badge
    ax_bar.text(
        0.03, 0.92, f"Overall Test Accuracy: {acc*100:.2f}%",
        transform=ax_bar.transAxes, fontsize=10, fontweight="bold",
        color="#1e3a8a", bbox=dict(boxstyle="round,pad=0.4", facecolor="#dbeafe", edgecolor="#93c5fd", lw=1.2)
    )

    plt.suptitle(f"{model_name} - Formal Test Set Classification Report", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[INFO] Classification Report plot tersimpan di: {output_path}")

def plot_comparative_charts(results, class_names):
    """Menghasilkan visualisasi komparatif multi-model."""
    # 1. Bar Chart Metrics Comparison
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    x = np.arange(len(metrics))
    width = 0.22 if len(results) > 2 else 0.3

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, res in enumerate(results):
        offset = (i - (len(results) - 1) / 2) * width
        vals = [res[m] for m in metrics]
        rects = ax.bar(x + offset, vals, width, label=res["name"], color=res["color"], alpha=0.9)
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.3f}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight="bold")

    ax.set_ylabel("Skor", fontsize=12, fontweight="bold")
    ax.set_title("Perbandingan Metrik Evaluasi Multi-Model (Test Set Murni)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0.7, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    bar_path = MODELS_DIR / "comparison_metrics_bar.png"
    plt.savefig(bar_path, dpi=300)
    plt.close()
    print(f"[INFO] Grafik perbandingan metrik tersimpan di: {bar_path}")

    # 2. Combined ROC Curves
    plt.figure(figsize=(8, 7))
    for res in results:
        plt.plot(res["fpr"], res["tpr"], color=res["color"], lw=2.5,
                 label=f"{res['name']} (AUC = {res['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], color="#9ca3af", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.5000)")
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    plt.title("Multi-Model ROC Curves Comparison (Test Set)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    roc_path = MODELS_DIR / "comparison_roc_curves.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"[INFO] Grafik kurva ROC gabungan tersimpan di: {roc_path}")

    # 3. Side-by-side Confusion Matrices
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.8))
    if n_models == 1:
        axes = [axes]

    for idx, (ax, res) in enumerate(zip(axes, results)):
        cm = np.array(res["confusion_matrix"])
        cax = ax.matshow(cm, cmap="Blues", alpha=0.85)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                color = "white" if val > cm.max() / 2 else "black"
                ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, fontsize=10)
        ax.set_yticklabels(class_names, fontsize=10)
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold", labelpad=8)
        ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
        ax.set_title(f"{res['name']}\nAcc: {res['accuracy']*100:.1f}%", fontsize=12, fontweight="bold", pad=15)

    plt.tight_layout()
    cm_path = MODELS_DIR / "comparison_confusion_matrices.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[INFO] Grafik Confusion Matrices berdampingan tersimpan di: {cm_path}")

def print_benchmark_table(results):
    """Mencetak tabel perbandingan rapi di terminal."""
    print("\n" + "=" * 92)
    print("TABEL RINGKASAN BENCHMARK KOMPARATIF MULTI-MODEL (TEST SET MURNI)")
    print("=" * 92)
    header = f"{'Model Architecture':<18} | {'Accuracy':<9} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8} | {'ROC-AUC':<8} | {'Latency':<8} | {'Size'}"
    print(header)
    print("-" * 92)
    for r in results:
        line = (f"{r['name']:<18} | "
                f"{r['accuracy']*100:>7.2f}% | "
                f"{r['precision']:>9.4f} | "
                f"{r['recall']:>8.4f} | "
                f"{r['f1_score']:>8.4f} | "
                f"{r['roc_auc']:>8.4f} | "
                f"{r['latency_ms']:>6.1f}ms | "
                f"{r['file_size_mb']:>5.1f}MB")
        print(line)
    print("=" * 92 + "\n")

def evaluate_models(target_model="all"):
    """Evaluasi satu model atau seluruh model pembanding."""
    import tensorflow as tf

    print("=" * 80)
    print("LANGKAH 3: PENGUJIAN AKHIR PERFORMA MODEL PADA DATA TEST MURNI")
    print("=" * 80)

    # 1. Muat Test Dataset
    test_ds, all_images, y_true, class_names = load_test_dataset()
    print(f"[INFO] Data Test Terisi: {len(y_true)} sampel (Lumpy: {(y_true == 0).sum()}, Normal: {(y_true == 1).sum()})")

    # 2. Tentukan Model yang Akan Dievaluasi
    if target_model == "all":
        selected_configs = MODEL_CONFIGS
    else:
        selected_configs = [cfg for cfg in MODEL_CONFIGS if cfg["id"] == target_model]
        if not selected_configs:
            valid_ids = [cfg["id"] for cfg in MODEL_CONFIGS]
            raise ValueError(f"Model '{target_model}' tidak ditemukan. Pilihan: {valid_ids} atau 'all'.")

    results = []

    for cfg in selected_configs:
        model_path = resolve_model_path(cfg)
        if not model_path:
            print(f"[SKIP] Model {cfg['name']} tidak ditemukan di {MODELS_DIR} (Primary: {cfg['primary'].name})")
            continue

        print("\n" + "-" * 75)
        print(f"[EVALUATING] Memuat {cfg['name']} dari: {model_path.name}")
        print("-" * 75)

        model = tf.keras.models.load_model(str(model_path))

        # Hitung parameter & ukuran file
        total_params = model.count_params()
        file_size_mb = model_path.stat().st_size / (1024 * 1024)

        # Warm-up & inferensi
        _ = model.predict(all_images[:2], verbose=0)
        t_start = time.perf_counter()
        raw_preds = model.predict(all_images, batch_size=BATCH_SIZE, verbose=0)
        t_end = time.perf_counter()

        latency_ms_per_img = ((t_end - t_start) / len(all_images)) * 1000.0

        y_probs = raw_preds.flatten()
        y_pred = (y_probs >= 0.5).astype(int)

        # Hitung Metrik
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted")
        rec = recall_score(y_true, y_pred, average="weighted")
        f1 = f1_score(y_true, y_pred, average="weighted")

        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        cm = confusion_matrix(y_true, y_pred)

        print(f"\nHASIL EVALUASI FORMAL ({cfg['name']}):")
        print(f" -> Test Accuracy     : {acc * 100:.2f}%")
        print(f" -> Weighted Precision: {prec * 100:.2f}%")
        print(f" -> Weighted Recall   : {rec * 100:.2f}%")
        print(f" -> Weighted F1-Score : {f1 * 100:.2f}%")
        print(f" -> ROC-AUC Score     : {roc_auc:.4f}")
        print(f" -> Latency Rata-rata : {latency_ms_per_img:.2f} ms/gambar")
        print(f" -> Ukuran Model      : {file_size_mb:.2f} MB ({total_params:,} parameters)")

        print("\nCLASSIFICATION REPORT:")
        print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

        print("CONFUSION MATRIX:")
        print(f"                Pred Lumpy   Pred Normal")
        print(f"Actual Lumpy       {cm[0, 0]:<12} {cm[0, 1]}")
        print(f"Actual Normal      {cm[1, 0]:<12} {cm[1, 1]}")

        # Simpan Visualisasi Spesifik Model
        cm_path = MODELS_DIR / f"{cfg['id']}_confusion_matrix.png"
        roc_path = MODELS_DIR / f"{cfg['id']}_roc_curve.png"
        rep_path = MODELS_DIR / f"{cfg['id']}_classification_report.png"

        plot_confusion_matrix(cm, class_names, cm_path, cfg['name'])
        plot_roc_curve(y_true, y_probs, roc_auc, roc_path, cfg['name'])
        plot_classification_report(y_true, y_pred, class_names, acc, rep_path, cfg['name'])

        # Jika model adalah MobileNetV2 atau evaluasi tunggal, simpan juga nama file default
        if cfg["id"] == "mobilenetv2" or len(selected_configs) == 1:
            plot_confusion_matrix(cm, class_names, MODELS_DIR / "confusion_matrix.png", cfg['name'])
            plot_roc_curve(y_true, y_probs, roc_auc, MODELS_DIR / "roc_curve.png", cfg['name'])
            plot_classification_report(y_true, y_pred, class_names, acc, MODELS_DIR / "classification_report.png", cfg['name'])

        res = {
            "id": cfg["id"],
            "name": cfg["name"],
            "color": cfg["color"],
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "total_params": int(total_params),
            "file_size_mb": float(file_size_mb),
            "latency_ms": float(latency_ms_per_img),
            "confusion_matrix": cm.tolist(),
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist()
        }
        results.append(res)

    if not results:
        print("[ERROR] Tidak ada model yang ditemukan untuk dievaluasi!")
        return

    # Visualisasi Komparatif jika lebih dari 1 model dievaluasi
    if len(results) > 1:
        plot_comparative_charts(results, class_names)
        print_benchmark_table(results)

    # Simpan Ringkasan Benchmark Komparatif (dibaca oleh app.py /models)
    benchmark_file = MODELS_DIR / "model_comparison_benchmark.json"
    with open(benchmark_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"[INFO] Benchmark komparatif tersimpan di: {benchmark_file}")

    # Simpan Ringkasan Evaluasi Formal JSON (backward compatible)
    primary_res = next((r for r in results if r["id"] == "mobilenetv2"), results[0])
    metrics_summary = {
        "test_samples": int(len(y_true)),
        "class_names": class_names,
        "primary_model": primary_res["id"],
        "accuracy": float(primary_res["accuracy"]),
        "weighted_precision": float(primary_res["precision"]),
        "weighted_recall": float(primary_res["recall"]),
        "weighted_f1": float(primary_res["f1_score"]),
        "roc_auc": float(primary_res["roc_auc"]),
        "confusion_matrix": primary_res["confusion_matrix"],
        "models_evaluated": [r["id"] for r in results]
    }
    eval_file = MODELS_DIR / "evaluation_metrics.json"
    with open(eval_file, "w") as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"[INFO] Ringkasan metrik formal tersimpan di: {eval_file}")
    print("=" * 80 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Multi-Model Evaluation & Benchmark on Test Set")
    parser.add_argument(
        "--model", "--arch",
        type=str,
        default="all",
        choices=["all", "mobilenetv2", "efficientnetb0", "resnet50v2"],
        help="Pilih model untuk dievaluasi: mobilenetv2, efficientnetb0, resnet50v2, atau all (default)"
    )
    args = parser.parse_args()
    evaluate_models(target_model=args.model)

if __name__ == "__main__":
    main()
