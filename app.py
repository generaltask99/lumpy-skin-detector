"""
=============================================================================
Langkah 4: Backend Web Inferensi (FastAPI Production-Ready Multi-Model)
=============================================================================
Fitur:
1. RESTful API berkecepatan tinggi dengan FastAPI & Uvicorn.
2. Mendukung Multi-Model Benchmark Inference:
   - MobileNetV2 (Default ultra-lightweight)
   - EfficientNetB0 (Balanced state-of-the-art)
   - ResNet50V2 (Highest accuracy & zero FP)
3. Endpoint:
   - GET /         : Dashboard Web Interaktif
   - POST /predict : Endpoint inferensi multi-model (multipart/form-data)
   - GET /models   : Daftar model yang tersedia beserta metrik komparasinya
   - GET /health   : Endpoint monitoring kesiapan service & model
   - GET /docs     : Dokumentasi interaktif Swagger UI
4. Model in-memory caching (Singleton multi-model).
=============================================================================
"""

import io
import time
import json
import uuid
from pathlib import Path
from typing import Dict, Any, Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Form, Depends
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import text
from PIL import Image
import numpy as np

from database import Cow, Inspection, init_db, get_db, SessionLocal

# Konfigurasi Path
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
INDEX_HTML_PATH = BASE_DIR / "templates" / "index.html"
CLASS_INDICES_PATH = MODELS_DIR / "class_indices.json"
BENCHMARK_PATH = MODELS_DIR / "model_comparison_benchmark.json"

IMG_SIZE = (224, 224)

# Definisi Registry Model yang Didukung
MODEL_REGISTRY = {
    "mobilenetv2": {
        "name": "MobileNetV2",
        "primary_file": MODELS_DIR / "mobilenetv2_lumpy_best.keras",
        "fallback_file": MODELS_DIR / "mobilenetv2_lumpy_best.h5",
        "description": "Ultra-lightweight edge architecture (11.1MB, ~33ms)"
    },
    "efficientnetb0": {
        "name": "EfficientNetB0",
        "primary_file": MODELS_DIR / "efficientnetb0_lumpy_best.keras",
        "fallback_file": None,
        "description": "Compound scaled balanced architecture (18.2MB, ~46ms)"
    },
    "resnet50v2": {
        "name": "ResNet50V2",
        "primary_file": MODELS_DIR / "resnet50v2_lumpy_best.keras",
        "fallback_file": None,
        "description": "Deep residual architecture, highest test accuracy 94.95% (93.6MB)"
    }
}

# Cache Model in-memory
LOADED_MODELS: Dict[str, Any] = {}
CLASS_MAPPING = {0: "lumpy_skin", 1: "normal_skin"}

def get_model(model_id: str = "efficientnetb0"):
    """Mengambil model dari cache atau memuatnya secara on-demand."""
    global LOADED_MODELS, CLASS_MAPPING
    model_id = model_id.lower().strip()

    if model_id not in MODEL_REGISTRY:
        valid_keys = ", ".join(MODEL_REGISTRY.keys())
        raise HTTPException(status_code=400, detail=f"Model '{model_id}' tidak valid. Pilihan: {valid_keys}")

    if model_id in LOADED_MODELS:
        return LOADED_MODELS[model_id]

    import tensorflow as tf

    cfg = MODEL_REGISTRY[model_id]
    target_path = None
    if cfg["primary_file"].exists():
        target_path = cfg["primary_file"]
    elif cfg["fallback_file"] and cfg["fallback_file"].exists():
        target_path = cfg["fallback_file"]

    if target_path is None:
        raise FileNotFoundError(
            f"File model '{cfg['name']}' tidak ditemukan di {MODELS_DIR}. "
            "Harap latih model terlebih dahulu!"
        )

    print(f"[FASTAPI] Memuat model {cfg['name']} dari {target_path}...")
    loaded = tf.keras.models.load_model(str(target_path))
    LOADED_MODELS[model_id] = loaded

    # Muat class indices jika ada
    if CLASS_INDICES_PATH.exists():
        try:
            with open(CLASS_INDICES_PATH, "r") as f:
                loaded_map = json.load(f)
                CLASS_MAPPING = {int(k): v for k, v in loaded_map.items()}
        except Exception as e:
            print(f"[FASTAPI WARNING] Gagal membaca {CLASS_INDICES_PATH}: {e}")

    return loaded

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern Lifespan Event Handler menggantikan on_event('startup')."""
    print("[FASTAPI LIFESPAN] Memulai server inferensi multi-model...")
    # Inisialisasi tabel database Neon PostgreSQL
    try:
        init_db()
        print("[FASTAPI LIFESPAN] Terhubung ke Neon PostgreSQL & tabel siap.")
    except Exception as e:
        print(f"[FASTAPI WARNING] Gagal inisialisasi database Neon: {e}")

    # Preload model default (EfficientNetB0)
    try:
        get_model("efficientnetb0")
    except Exception as e:
        print(f"[FASTAPI INFO] Default EfficientNetB0 notice: {e}")
    yield
    print("[FASTAPI LIFESPAN] Mematikan server inferensi...")

# Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="Lumpy Skin Disease Multi-Model Classifier API",
    description="Production-grade API untuk deteksi Lumpy Skin Disease dengan MobileNetV2, EfficientNetB0, & ResNet50V2",
    version="2.0.0",
    lifespan=lifespan
)

# Middleware CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Menampilkan dashboard web diagnosis interaktif."""
    if not INDEX_HTML_PATH.exists():
        return HTMLResponse(
            "<h1>Lumpy Skin Disease Detector API Aktif</h1>"
            "<p>Kunjungi <a href='/docs'>/docs</a> untuk Swagger API Documentation.</p>"
        )
    with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

@app.get("/health")
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Health check endpoint untuk Kubernetes / Docker / Monitoring."""
    available = []
    for mid, cfg in MODEL_REGISTRY.items():
        if cfg["primary_file"].exists() or (cfg["fallback_file"] and cfg["fallback_file"].exists()):
            available.append(mid)

    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    return {
        "status": "healthy" if available else "no_models_found",
        "service": "Lumpy Skin Disease Multi-Model Classifier",
        "database_connected": db_ok,
        "available_models": available,
        "loaded_models_in_memory": list(LOADED_MODELS.keys()),
        "classes": list(CLASS_MAPPING.values())
    }

@app.get("/models")
def list_models():
    """Mengembalikan daftar model dan hasil perbandingan benchmark."""
    benchmarks = []
    if BENCHMARK_PATH.exists():
        try:
            with open(BENCHMARK_PATH, "r") as f:
                benchmarks = json.load(f)
        except Exception:
            pass

    models_info = {}
    for mid, cfg in MODEL_REGISTRY.items():
        exists = cfg["primary_file"].exists() or (cfg["fallback_file"] and cfg["fallback_file"].exists())
        bm = next((b for b in benchmarks if b.get("id") == mid), None)
        models_info[mid] = {
            "name": cfg["name"],
            "description": cfg["description"],
            "is_trained": exists,
            "is_loaded": mid in LOADED_MODELS,
            "benchmark": bm
        }

    return {
        "default_model": "efficientnetb0",
        "models": models_info
    }

# =============================================================================
# Helper Database & Progres Kesembuhan Sapi
# =============================================================================

class CowCreateRequest(BaseModel):
    name: str
    cow_code: Optional[str] = None
    notes: Optional[str] = None


def compress_image_for_storage(image: Image.Image, max_size: int = 800, quality: int = 82) -> bytes:
    """Mengompresi gambar ke JPEG agar hemat ruang penyimpanan di Neon PostgreSQL."""
    img_copy = image.copy()
    if max(img_copy.size) > max_size:
        img_copy.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img_copy.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def generate_cow_code(db: Session) -> str:
    """Membuat kode unik sapi otomatis seperti SAPI-001, SAPI-002, dst."""
    count = db.query(Cow).count() + 1
    while True:
        candidate = f"SAPI-{count:03d}"
        exists = db.query(Cow).filter(Cow.cow_code == candidate).first()
        if not exists:
            return candidate
        count += 1


def serialize_inspection(ins: Inspection) -> Dict[str, Any]:
    return {
        "id": ins.id,
        "cow_id": ins.cow_id,
        "image_url": f"/api/inspections/{ins.id}/image",
        "filename": ins.filename,
        "model_id": ins.model_id,
        "model_used": ins.model_used,
        "prediction": ins.prediction,
        "confidence": round(ins.confidence, 4),
        "prob_lumpy": round(ins.prob_lumpy, 4),
        "prob_normal": round(ins.prob_normal, 4),
        "inference_time_ms": ins.inference_time_ms,
        "notes": ins.notes,
        "inspected_at": ins.inspected_at.isoformat() if ins.inspected_at else None,
    }


def compute_progress_summary(inspections_desc: List[Inspection]) -> Dict[str, Any]:
    """Menghitung status progres kesembuhan sapi dari riwayat pemeriksaan (terbaru -> terlama)."""
    if not inspections_desc:
        return {
            "status": "no_data",
            "label": "Belum Ada Pemeriksaan",
            "message": "Belum ada foto pemeriksaan untuk sapi ini.",
            "delta_lumpy_pct": None,
        }

    # Urutkan dari terlama ke terbaru untuk membandingkan progres
    inspections_asc = list(reversed(inspections_desc))
    latest = inspections_asc[-1]

    if len(inspections_asc) == 1:
        if latest.prediction == "lumpy_skin":
            return {
                "status": "infected",
                "label": "Terdeteksi Lumpy Skin",
                "message": "Pemeriksaan awal terdeteksi Lumpy Skin. Unggah foto lagi di lain hari untuk memantau kesembuhan.",
                "delta_lumpy_pct": None,
            }
        return {
            "status": "healthy",
            "label": "Normal / Sehat",
            "message": "Pemeriksaan awal menunjukkan kulit sapi normal dan sehat.",
            "delta_lumpy_pct": None,
        }

    previous = inspections_asc[-2]
    first = inspections_asc[0]
    delta_lumpy_pct = round((latest.prob_lumpy - previous.prob_lumpy) * 100, 2)
    had_lumpy_before = (first.prediction == "lumpy_skin") or (previous.prediction == "lumpy_skin")

    if had_lumpy_before:
        if latest.prediction == "normal_skin":
            return {
                "status": "recovered",
                "label": "Sembuh / Normal",
                "message": (
                    f"Kabar baik! Sapi menunjukkan pemulihan dari Lumpy Skin menjadi Normal Skin "
                    f"(probabilitas Lumpy turun {abs(delta_lumpy_pct):.1f}% dibanding pemeriksaan sebelumnya)."
                ),
                "delta_lumpy_pct": delta_lumpy_pct,
            }
        if delta_lumpy_pct <= -5.0:
            return {
                "status": "improving",
                "label": "Masih Lumpy (Membaik)",
                "message": (
                    f"Masih terdeteksi Lumpy Skin, namun probabilitas gejala turun "
                    f"{abs(delta_lumpy_pct):.1f}% dibanding pemeriksaan sebelumnya."
                ),
                "delta_lumpy_pct": delta_lumpy_pct,
            }
        if delta_lumpy_pct >= 5.0:
            return {
                "status": "worsening",
                "label": "Masih Lumpy (Memburuk)",
                "message": (
                    f"Masih terdeteksi Lumpy Skin dan probabilitas gejala naik "
                    f"{delta_lumpy_pct:.1f}% dibanding pemeriksaan sebelumnya."
                ),
                "delta_lumpy_pct": delta_lumpy_pct,
            }
        return {
            "status": "infected",
            "label": "Masih Terkena Lumpy Skin",
            "message": "Masih terdeteksi Lumpy Skin dengan kondisi yang relatif sama seperti pemeriksaan sebelumnya.",
            "delta_lumpy_pct": delta_lumpy_pct,
        }

    # Sebelumnya normal
    if latest.prediction == "lumpy_skin":
        return {
            "status": "worsening",
            "label": "Terdeteksi Lumpy Skin Baru",
            "message": (
                f"Perhatian: Sebelumnya kulit normal, kini terdeteksi Lumpy Skin "
                f"(probabilitas naik {delta_lumpy_pct:.1f}%)."
            ),
            "delta_lumpy_pct": delta_lumpy_pct,
        }
    return {
        "status": "healthy",
        "label": "Tetap Normal / Sehat",
        "message": "Kondisi kulit sapi tetap normal dan sehat.",
        "delta_lumpy_pct": delta_lumpy_pct,
    }


@app.get("/api/cows")
def list_cows(db: Session = Depends(get_db)):
    """Mengembalikan daftar seluruh sapi beserta ringkasan progres terbaru."""
    cows = db.query(Cow).order_by(Cow.updated_at.desc(), Cow.id.desc()).all()
    results = []
    for cow in cows:
        inspections = cow.inspections  # sudah terurut desc
        results.append({
            "id": cow.id,
            "cow_code": cow.cow_code,
            "name": cow.name,
            "notes": cow.notes,
            "created_at": cow.created_at.isoformat() if cow.created_at else None,
            "total_inspections": len(inspections),
            "latest_inspection": serialize_inspection(inspections[0]) if inspections else None,
            "first_inspection": serialize_inspection(inspections[-1]) if inspections else None,
            "progress": compute_progress_summary(inspections),
        })
    return {"cows": results}


@app.post("/api/cows")
def create_cow(payload: CowCreateRequest, db: Session = Depends(get_db)):
    """Mendaftarkan profil sapi baru."""
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Nama sapi wajib diisi.")

    cow_code = payload.cow_code.strip() if payload.cow_code else ""
    if not cow_code:
        cow_code = generate_cow_code(db)
    else:
        existing = db.query(Cow).filter(Cow.cow_code == cow_code).first()
        if existing:
            raise HTTPException(status_code=400, detail=f"Kode sapi '{cow_code}' sudah terdaftar.")

    cow = Cow(cow_code=cow_code, name=name, notes=payload.notes)
    db.add(cow)
    db.commit()
    db.refresh(cow)
    return {
        "id": cow.id,
        "cow_code": cow.cow_code,
        "name": cow.name,
        "notes": cow.notes,
        "created_at": cow.created_at.isoformat() if cow.created_at else None,
        "total_inspections": 0,
        "progress": compute_progress_summary([]),
    }


@app.get("/api/cows/{cow_id}")
def get_cow_detail(cow_id: int, db: Session = Depends(get_db)):
    """Mengembalikan detail sapi beserta seluruh riwayat foto & hasil diagnosis."""
    cow = db.query(Cow).filter(Cow.id == cow_id).first()
    if not cow:
        raise HTTPException(status_code=404, detail="Profil sapi tidak ditemukan.")

    inspections = cow.inspections  # terurut terbaru -> terlama
    return {
        "id": cow.id,
        "cow_code": cow.cow_code,
        "name": cow.name,
        "notes": cow.notes,
        "created_at": cow.created_at.isoformat() if cow.created_at else None,
        "total_inspections": len(inspections),
        "progress": compute_progress_summary(inspections),
        "inspections": [serialize_inspection(ins) for ins in inspections],
    }


@app.delete("/api/cows/{cow_id}")
def delete_cow(cow_id: int, db: Session = Depends(get_db)):
    """Menghapus profil sapi beserta seluruh riwayat fotonya."""
    cow = db.query(Cow).filter(Cow.id == cow_id).first()
    if not cow:
        raise HTTPException(status_code=404, detail="Profil sapi tidak ditemukan.")
    db.delete(cow)
    db.commit()
    return {"status": "deleted", "cow_id": cow_id}


@app.get("/api/inspections/{inspection_id}/image")
def get_inspection_image(inspection_id: int, db: Session = Depends(get_db)):
    """Menyajikan gambar foto sapi yang tersimpan di Neon PostgreSQL."""
    ins = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not ins:
        raise HTTPException(status_code=404, detail="Foto pemeriksaan tidak ditemukan.")
    return Response(content=ins.image_data, media_type=ins.image_mime or "image/jpeg")


@app.delete("/api/inspections/{inspection_id}")
def delete_inspection(inspection_id: int, db: Session = Depends(get_db)):
    """Menghapus satu riwayat pemeriksaan."""
    ins = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not ins:
        raise HTTPException(status_code=404, detail="Riwayat pemeriksaan tidak ditemukan.")
    db.delete(ins)
    db.commit()
    return {"status": "deleted", "inspection_id": inspection_id}


@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    model_id: str = Query("efficientnetb0", description="Pilih arsitektur: efficientnetb0, mobilenetv2, atau resnet50v2"),
    cow_id: Optional[int] = Form(None),
    new_cow_name: Optional[str] = Form(None),
    new_cow_code: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    """
    Endpoint Inferensi Multi-Model:
    Menerima file gambar dan parameter model_id, lalu melakukan inferensi.
    Jika cow_id atau new_cow_name disertakan, foto dan hasil diagnosis disimpan ke Neon PostgreSQL.
    """
    # 1. Validasi jenis file
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar (image/*)!")

    # 2. Cek dan Ambil Model
    try:
        model = get_model(model_id)
        model_name = MODEL_REGISTRY[model_id]["name"]
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

    start_time = time.perf_counter()

    # 3. Baca dan Preprocess Gambar
    try:
        contents = await file.read()
        original_image = Image.open(io.BytesIO(contents)).convert("RGB")
        resized_image = original_image.resize(IMG_SIZE, Image.Resampling.BILINEAR)

        # Ubah ke numpy array [1, 224, 224, 3] (float32)
        img_array = np.array(resized_image, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal memproses gambar: {str(e)}")

    # 4. Inferensi Model
    try:
        pred_sigmoid = float(model.predict(img_batch, verbose=0)[0][0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Kesalahan internal inferensi: {str(e)}")

    inference_duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # 5. Interpretasi Probabilitas
    prob_normal = pred_sigmoid
    prob_lumpy = 1.0 - pred_sigmoid

    if prob_lumpy >= 0.5:
        predicted_class = "lumpy_skin"
        confidence = prob_lumpy
    else:
        predicted_class = "normal_skin"
        confidence = prob_normal

    # 6. Simpan ke Neon PostgreSQL jika profil sapi dipilih / dibuat baru
    saved_cow = None
    saved_inspection = None
    cow_progress = None

    target_cow = None
    if cow_id is not None:
        target_cow = db.query(Cow).filter(Cow.id == cow_id).first()
        if not target_cow:
            raise HTTPException(status_code=404, detail=f"Profil sapi dengan ID {cow_id} tidak ditemukan.")
    elif new_cow_name and new_cow_name.strip():
        clean_code = new_cow_code.strip() if new_cow_code else ""
        if clean_code:
            existing_cow = db.query(Cow).filter(Cow.cow_code == clean_code).first()
            if existing_cow:
                target_cow = existing_cow
        if target_cow is None:
            if not clean_code:
                clean_code = generate_cow_code(db)
            target_cow = Cow(cow_code=clean_code, name=new_cow_name.strip())
            db.add(target_cow)
            db.flush()

    if target_cow is not None:
        compressed_bytes = compress_image_for_storage(original_image)
        inspection = Inspection(
            cow_id=target_cow.id,
            image_data=compressed_bytes,
            image_mime="image/jpeg",
            filename=file.filename,
            model_id=model_id,
            model_used=model_name,
            prediction=predicted_class,
            confidence=round(confidence, 4),
            prob_lumpy=round(prob_lumpy, 4),
            prob_normal=round(prob_normal, 4),
            inference_time_ms=inference_duration_ms,
            notes=notes.strip() if notes and notes.strip() else None,
        )
        db.add(inspection)
        # Update timestamp sapi
        from sqlalchemy import func as sql_func
        target_cow.updated_at = sql_func.now()
        db.commit()
        db.refresh(inspection)
        db.refresh(target_cow)

        saved_cow = {
            "id": target_cow.id,
            "cow_code": target_cow.cow_code,
            "name": target_cow.name,
        }
        saved_inspection = serialize_inspection(inspection)
        cow_progress = compute_progress_summary(target_cow.inspections)

    return JSONResponse(content={
        "model_used": model_name,
        "model_id": model_id,
        "prediction": predicted_class,
        "confidence": round(confidence, 4),
        "probabilities": {
            "lumpy_skin": round(prob_lumpy, 4),
            "normal_skin": round(prob_normal, 4)
        },
        "inference_time_ms": inference_duration_ms,
        "filename": file.filename,
        "saved_cow": saved_cow,
        "saved_inspection": saved_inspection,
        "cow_progress": cow_progress,
    })

if __name__ == "__main__":
    import uvicorn
    print("\n[SERVER] Menjalankan FastAPI Server di http://127.0.0.1:8000")
    print("[SERVER] Dokumentasi API Swagger tersedia di: http://127.0.0.1:8000/docs")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
