"""
=============================================================================
Langkah 1 & 2: Dataset Splitting & Targeted Offline Augmentation
=============================================================================
Metodologi:
1. Menghitung jumlah gambar asli dari masing-masing kelas.
2. Membagi data menjadi Train (80%), Val (10%), dan Test (10%) SEBELUM augmentasi
   untuk menjamin TIDAK ADA DATA LEAKAGE (Validation & Test 100% murni).
3. Melakukan augmentasi offline HANYA pada kelas minoritas di Data Train
   (lumpy_skin) sampai seimbang 1:1 dengan kelas normal_skin.
4. Menyimpan gambar hasil augmentasi ke folder tersendiri (augmented_lumpy_raw)
   dan mengintegrasikannya ke dataset_split/train/lumpy_skin.
=============================================================================
"""

import os
import shutil
import random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
from tqdm import tqdm

# Konfigurasi Path & Parameter
BASE_DIR = Path(__file__).resolve().parent
DATASET_RAW = BASE_DIR
SPLIT_DIR = BASE_DIR / "dataset_split"
AUG_RAW_DIR = SPLIT_DIR / "augmented_lumpy_raw"

CLASS_NAMES = {
    "lumpy_skin": ["Lumpy_Skin", "lumpy_skin"],
    "normal_skin": ["Normal_Skin", "normal_skin"]
}

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42

def find_class_folder(base_path: Path, class_key: str) -> Path:
    """Mencari direktori kelas baik dengan format PascalCase maupun snake_case."""
    possible_names = CLASS_NAMES[class_key]
    for name in possible_names:
        p = base_path / name
        if p.exists() and p.is_dir():
            return p
    raise FileNotFoundError(f"Folder untuk kelas '{class_key}' tidak ditemukan di {base_path}")

def get_image_files(folder: Path):
    """Mengambil semua file gambar yang valid."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in valid_exts]

def augment_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """
    Menerapkan transformasi acak yang realistis untuk lesi kulit veteriner:
    - Rotasi acak (-30 hingga +30 derajat)
    - Horizontal Flip (50% probabilitas)
    - Vertical Flip (30% probabilitas)
    - Brightness jitter (0.8 - 1.25)
    - Contrast jitter (0.8 - 1.25)
    - Random crop / zoom (skala 0.88 - 1.0)
    """
    # Pastikan mode RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    # 1. Flip
    if rng.random() > 0.5:
        img = ImageOps.mirror(img)
    if rng.random() > 0.7:
        img = ImageOps.flip(img)

    # 2. Rotasi
    angle = rng.uniform(-30, 30)
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)

    # 3. Brightness
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(rng.uniform(0.85, 1.20))

    # 4. Contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(rng.uniform(0.85, 1.20))

    # 5. Color Saturation
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(rng.uniform(0.90, 1.15))

    # 6. Random Crop & Resize (Zoom simulation)
    w, h = img.size
    crop_factor = rng.uniform(0.88, 1.0)
    new_w, new_h = int(w * crop_factor), int(h * crop_factor)
    left = rng.randint(0, w - new_w)
    top = rng.randint(0, h - new_h)
    img = img.crop((left, top, left + new_w, top + new_h))
    img = img.resize((w, h), Image.Resampling.BILINEAR)

    return img

def main():
    print("=" * 70)
    print("STEP 1: ANALISIS DATASET & PEMBAGIAN (SPLITTING FIRST)")
    print("=" * 70)

    # 1. Deteksi Folder Sumber
    lumpy_dir = find_class_folder(DATASET_RAW, "lumpy_skin")
    normal_dir = find_class_folder(DATASET_RAW, "normal_skin")

    lumpy_images = sorted(get_image_files(lumpy_dir))
    normal_images = sorted(get_image_files(normal_dir))

    n_lumpy_total = len(lumpy_images)
    n_normal_total = len(normal_images)
    total_images = n_lumpy_total + n_normal_total

    print(f"[INFO] Folder Lumpy Skin  : {lumpy_dir.name} -> {n_lumpy_total} gambar")
    print(f"[INFO] Folder Normal Skin : {normal_dir.name} -> {n_normal_total} gambar")
    print(f"[INFO] Total Seluruh Data : {total_images} gambar")
    print(f"[INFO] Rasio Ketimpangan Awal (Imbalance): 1 : {n_normal_total / n_lumpy_total:.2f}")

    # Acak urutan sebelum split dengan fixed seed
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(lumpy_images)
    rng.shuffle(normal_images)

    # Hitung Split per Kelas (Stratified 80:10:10)
    def split_list(items, train_r, val_r):
        n = len(items)
        n_train = int(n * train_r)
        n_val = int(n * val_r)
        return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]

    train_lumpy, val_lumpy, test_lumpy = split_list(lumpy_images, TRAIN_RATIO, VAL_RATIO)
    train_normal, val_normal, test_normal = split_list(normal_images, TRAIN_RATIO, VAL_RATIO)

    # Bersihkan direktori split lama jika ada untuk memastikan idempotensi (zero-duplication)
    if SPLIT_DIR.exists():
        print(f"[INFO] Membersihkan folder lama di {SPLIT_DIR.name} untuk menjamin zero-duplication...")
        for sub_folder in ["train", "val", "test", "augmented_lumpy_raw"]:
            target_path = SPLIT_DIR / sub_folder
            if target_path.exists():
                shutil.rmtree(target_path, ignore_errors=True)

    # Siapkan Direktori Output Baru
    for split_name in ["train", "val", "test"]:
        for cls_name in ["lumpy_skin", "normal_skin"]:
            os.makedirs(SPLIT_DIR / split_name / cls_name, exist_ok=True)
    os.makedirs(AUG_RAW_DIR, exist_ok=True)

    print("\n[INFO] Menyalin gambar asli ke train, val, dan test...")
    copies = [
        ("train", "lumpy_skin", train_lumpy),
        ("train", "normal_skin", train_normal),
        ("val", "lumpy_skin", val_lumpy),
        ("val", "normal_skin", val_normal),
        ("test", "lumpy_skin", test_lumpy),
        ("test", "normal_skin", test_normal),
    ]

    for split_name, cls_name, file_list in copies:
        dest_folder = SPLIT_DIR / split_name / cls_name
        for src in file_list:
            shutil.copy2(src, dest_folder / src.name)

    print("\n--- DISTRIBUSI SEBELUM AUGMENTASI ---")
    print(f"Train Set      -> Normal: {len(train_normal)}, Lumpy: {len(train_lumpy)} (Total: {len(train_normal)+len(train_lumpy)})")
    print(f"Validation Set -> Normal: {len(val_normal)}, Lumpy: {len(val_lumpy)} (Total: {len(val_normal)+len(val_lumpy)}) [100% Asli]")
    print(f"Test Set       -> Normal: {len(test_normal)}, Lumpy: {len(test_lumpy)} (Total: {len(test_normal)+len(test_lumpy)}) [100% Asli]")

    # =========================================================================
    # STEP 2: TARGETED OFFLINE AUGMENTATION HINGGA SEIMBANG 1:1
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: TARGETED OFFLINE AUGMENTATION UNTUK KESEIMBANGAN 1:1")
    print("=" * 70)

    n_normal_train = len(train_normal)
    n_lumpy_train = len(train_lumpy)

    if n_normal_train > n_lumpy_train:
        minority_cls = "lumpy_skin"
        minority_list = train_lumpy
        deficit = n_normal_train - n_lumpy_train
    elif n_lumpy_train > n_normal_train:
        minority_cls = "normal_skin"
        minority_list = train_normal
        deficit = n_lumpy_train - n_normal_train
    else:
        minority_cls = None
        deficit = 0

    if deficit > 0 and minority_cls:
        print(f"[TARGET] Kelas minoritas: '{minority_cls}' (Kekurangan: {deficit} gambar)")
        print(f"[ACTION] Menghasilkan {deficit} gambar augmentasi baru dari data train asli...")
        print(f"[STORAGE] Folder Khusus Hasil Augmentasi : {AUG_RAW_DIR}")

        target_train_dir = SPLIT_DIR / "train" / minority_cls
        aug_count = 0

        with tqdm(total=deficit, desc=f"Augmenting {minority_cls}") as pbar:
            while aug_count < deficit:
                for base_img_path in minority_list:
                    if aug_count >= deficit:
                        break

                    try:
                        with Image.open(base_img_path) as img:
                            aug_img = augment_image(img, rng)
                            aug_filename = f"aug_{aug_count+1:04d}_{base_img_path.stem}.png"

                            # 1. Simpan ke folder khusus hasil augmentasi
                            aug_raw_path = AUG_RAW_DIR / aug_filename
                            aug_img.save(aug_raw_path, format="PNG")

                            # 2. Simpan juga ke folder training kelas minoritas
                            train_target_path = target_train_dir / aug_filename
                            shutil.copy2(aug_raw_path, train_target_path)

                            aug_count += 1
                            pbar.update(1)
                    except Exception as e:
                        print(f"[WARNING] Gagal augmentasi {base_img_path.name}: {e}")
    else:
        print("[INFO] Dataset training sudah seimbang 1:1. Tidak diperlukan augmentasi offline.")

    # Verifikasi Akhir
    final_train_lumpy = len(get_image_files(SPLIT_DIR / "train" / "lumpy_skin"))
    final_train_normal = len(get_image_files(SPLIT_DIR / "train" / "normal_skin"))
    final_aug_raw = len(get_image_files(AUG_RAW_DIR)) if AUG_RAW_DIR.exists() else 0

    print("\n" + "=" * 70)
    print("RINGKASAN AKHIR DATASET SETELAH AUGMENTASI")
    print("=" * 70)
    print(f"Data Train Normal Skin : {final_train_normal}")
    print(f"Data Train Lumpy Skin  : {final_train_lumpy}")
    ratio_val = final_train_normal / final_train_lumpy if final_train_lumpy > 0 else 0
    print(f"Keseimbangan Train Set : 1 : {ratio_val:.2f} (SEIMBANG 1:1)")
    print(f"Folder Khusus Augmentasi: {AUG_RAW_DIR} ({final_aug_raw} file)")
    print(f"Validation Set Murni    : {len(val_normal) + len(val_lumpy)} gambar (Tanpa Augmentasi)")
    print(f"Test Set Murni          : {len(test_normal) + len(test_lumpy)} gambar (Tanpa Augmentasi)")
    print("=" * 70)
    print("[SUCCESS] Splitting dan Targeted Augmentation selesai tanpa Data Leakage!\n")

if __name__ == "__main__":
    main()
