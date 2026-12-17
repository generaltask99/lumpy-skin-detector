"""
=============================================================================
Skrip Training Model Pembanding (Multi-Model Benchmark) - VERSI PERBAIKAN
Arsitektur: MobileNetV2, EfficientNetB0, & ResNet50V2
=============================================================================
Perbaikan dibanding versi sebelumnya:
1. Seed di-reset di awal setiap arsitektur (perbandingan adil & reproducible).
2. Sesi Keras + memori dibersihkan setelah tiap model (clear_session + gc).
3. Callback dibuat baru untuk setiap tahap (EarlyStopping/ReduceLR tidak
   membawa counter dari tahap 1 ke tahap 2).
4. ModelCheckpoint, EarlyStopping, dan ReduceLROnPlateau semuanya memantau
   val_loss (konsisten), dan checkpoint tahap 2 tidak menimpa model tahap 1
   yang lebih baik (initial_value_threshold).
5. Layer BatchNormalization tetap dibekukan saat fine-tuning.
6. Dead code di build_model dihapus.
7. initial_epoch / total epoch dihitung dari epoch yang benar-benar berjalan.
8. Evaluasi akhir model terbaik + ringkasan hasil ke JSON untuk perbandingan.
=============================================================================
"""

import gc
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # aman untuk server/tanpa display
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_split"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
CLASS_NAMES = ["lumpy_skin", "normal_skin"]


def configure_environment():
    """Konfigurasi hardware (GPU memory growth & mixed precision)."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            print(f"[INFO] GPU terdeteksi: {len(gpus)} unit, mixed_float16 aktif.")
        except Exception as e:
            print(f"[WARNING] GPU config issue: {e}")
    else:
        print("[INFO] Berjalan pada CPU (oneDNN multi-threading aktif).")


def load_datasets():
    """Memuat train dataset dan validation dataset."""
    import tensorflow as tf

    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        raise FileNotFoundError(f"Direktori dataset tidak ditemukan di {DATASET_DIR}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=RANDOM_SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False,
    )

    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    return train_ds, val_ds


def build_model(architecture: str):
    """Membangun model Transfer Learning berdasarkan arsitektur terpilih."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)

    if architecture == "mobilenetv2":
        x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        model_name = "LumpySkin_MobileNetV2"
        unfreeze_layers = 30
    elif architecture == "efficientnetb0":
        # Di Keras, normalisasi sudah ada di dalam EfficientNet (pass-through).
        x = tf.keras.applications.efficientnet.preprocess_input(inputs)
        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        model_name = "LumpySkin_EfficientNetB0"
        unfreeze_layers = 30
    elif architecture == "resnet50v2":
        x = tf.keras.applications.resnet_v2.preprocess_input(inputs)
        base_model = tf.keras.applications.ResNet50V2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        model_name = "LumpySkin_ResNet50V2"
        unfreeze_layers = 25
    else:
        raise ValueError(
            f"Arsitektur '{architecture}' tidak dikenali. "
            "Pilih 'mobilenetv2', 'efficientnetb0', atau 'resnet50v2'."
        )

    base_model.trainable = False
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="batch_norm")(x)
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense_feature",
    )(x)
    x = layers.Dropout(0.35, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
    return model, base_model, unfreeze_layers


def make_callbacks(checkpoint_path, phase: int, initial_best_loss=None):
    """
    Membuat callback BARU untuk setiap tahap agar counter tidak terbawa.
    Semua callback memantau val_loss supaya konsisten.
    """
    import tensorflow as tf
    import numpy as np

    threshold = initial_best_loss if initial_best_loss is not None else np.inf

    if phase == 1:
        es_patience, lr_patience, min_lr = 5, 3, 1e-6
    else:
        es_patience, lr_patience, min_lr = 4, 2, 1e-7

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            initial_value_threshold=threshold,  # tidak menimpa model yang sudah lebih baik
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=es_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.2,
            patience=lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
    ]


def set_finetune_trainable(base_model, unfreeze_layers: int):
    """Unfreeze N layer teratas, tetapi BatchNormalization tetap beku."""
    import tensorflow as tf

    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def plot_history(history_phase1, history_phase2, output_path, arch_name):
    """Menyimpan grafik akurasi dan loss."""

    def merge(key):
        h1 = history_phase1.history.get(key, [])
        h2 = history_phase2.history.get(key, []) if history_phase2 else []
        return h1 + h2

    acc, val_acc = merge("accuracy"), merge("val_accuracy")
    loss, val_loss = merge("loss"), merge("val_loss")
    split_epoch = len(history_phase1.history.get("accuracy", []))

    epochs_range = range(1, len(acc) + 1)
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy", color="#2563eb", lw=2)
    plt.plot(epochs_range, val_acc, label="Validation Accuracy", color="#16a34a", lw=2)
    if history_phase2:
        plt.axvline(x=split_epoch, color="gray", linestyle="--", label="Start Fine-Tuning")
    plt.title(f"{arch_name} - Accuracy", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss", color="#dc2626", lw=2)
    plt.plot(epochs_range, val_loss, label="Validation Loss", color="#ea580c", lw=2)
    if history_phase2:
        plt.axvline(x=split_epoch, color="gray", linestyle="--", label="Start Fine-Tuning")
    plt.title(f"{arch_name} - Loss", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[INFO] Grafik training tersimpan di: {output_path}")


def train_single_architecture(arch: str, train_ds, val_ds, epochs_p1: int = 10, epochs_p2: int = 8):
    """Menjalankan siklus training lengkap untuk satu arsitektur."""
    import tensorflow as tf

    print("\n" + "=" * 75)
    print(f"MEMULAI TRAINING MODEL PEMBANDING: {arch.upper()}")
    print("=" * 75)

    # Reset seed per arsitektur -> hasil sama dengan menjalankan --arch tunggal
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    model, base_model, unfreeze_layers = build_model(arch)

    model_keras_path = MODELS_DIR / f"{arch}_lumpy_best.keras"
    plot_path = MODELS_DIR / f"{arch}_training_curves.png"

    metrics = ["accuracy", tf.keras.metrics.AUC(name="auc")]

    # --- TAHAP 1: FEATURE EXTRACTION ---
    print(f"\n[TAHAP 1] Feature Extraction ({arch.upper()}) - Frozen Backbone")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=metrics,
    )

    history_p1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_p1,
        callbacks=make_callbacks(model_keras_path, phase=1),
    )
    epochs_done_p1 = len(history_p1.epoch)
    best_val_loss_p1 = min(history_p1.history["val_loss"])

    # --- TAHAP 2: FINE TUNING ---
    print(f"\n[TAHAP 2] Fine Tuning ({arch.upper()}) - Unfreeze Top {unfreeze_layers} Layers (BN tetap beku)")
    set_finetune_trainable(base_model, unfreeze_layers)

    # Compile ulang setelah mengubah trainable
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    history_p2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_done_p1 + epochs_p2,
        initial_epoch=epochs_done_p1,
        callbacks=make_callbacks(model_keras_path, phase=2, initial_best_loss=best_val_loss_p1),
    )

    plot_history(history_p1, history_p2, plot_path, arch.upper())

    # --- EVALUASI AKHIR dari checkpoint terbaik ---
    best_model = tf.keras.models.load_model(model_keras_path)
    results = best_model.evaluate(val_ds, verbose=0, return_dict=True)
    summary = {
        "architecture": arch,
        "val_loss": float(results.get("loss", float("nan"))),
        "val_accuracy": float(results.get("accuracy", float("nan"))),
        "val_auc": float(results.get("auc", float("nan"))),
        "epochs_phase1": epochs_done_p1,
        "epochs_phase2": len(history_p2.epoch),
        "model_path": str(model_keras_path),
    }
    print(f"\n[SUCCESS] {arch.upper()} selesai dilatih! Disimpan di: {model_keras_path}")
    print(f"[HASIL] val_loss={summary['val_loss']:.4f} | "
          f"val_acc={summary['val_accuracy']:.4f} | val_auc={summary['val_auc']:.4f}")

    # Bersihkan memori sebelum model berikutnya
    del model, base_model, best_model
    tf.keras.backend.clear_session()
    gc.collect()

    return summary


def main():
    parser = argparse.ArgumentParser(description="Train Comparison Models")
    parser.add_argument(
        "--arch",
        type=str,
        default="all",
        choices=["mobilenetv2", "efficientnetb0", "resnet50v2", "all"],
        help="Pilih arsitektur: mobilenetv2, efficientnetb0, resnet50v2, atau all",
    )
    parser.add_argument("--epochs_p1", type=int, default=10, help="Jumlah epoch tahap 1")
    parser.add_argument("--epochs_p2", type=int, default=8, help="Jumlah epoch tahap 2 (fine-tuning)")
    args = parser.parse_args()

    configure_environment()
    train_ds, val_ds = load_datasets()  # dimuat sekali, split identik untuk semua model

    targets = ["mobilenetv2", "efficientnetb0", "resnet50v2"] if args.arch == "all" else [args.arch]

    all_results = []
    for target in targets:
        all_results.append(
            train_single_architecture(
                target, train_ds, val_ds, epochs_p1=args.epochs_p1, epochs_p2=args.epochs_p2
            )
        )

    summary_path = MODELS_DIR / "benchmark_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("RINGKASAN PERBANDINGAN (Validation Set)")
    print("=" * 75)
    for r in all_results:
        print(f"{r['architecture']:<16} loss={r['val_loss']:.4f}  "
              f"acc={r['val_accuracy']:.4f}  auc={r['val_auc']:.4f}")
    print(f"\n[INFO] Ringkasan tersimpan di: {summary_path}")


if __name__ == "__main__":
    main()
