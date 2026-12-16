"""
Konfigurasi Database PostgreSQL (Neon) menggunakan SQLAlchemy.
Menyimpan profil sapi (`cows`) dan riwayat foto pemeriksaan (`inspections`)
untuk melacak progres kesembuhan Lumpy Skin Disease dari waktu ke waktu.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    Float,
    LargeBinary,
    DateTime,
    ForeignKey,
    func,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# Muat variabel lingkungan dari .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL tidak ditemukan di environment atau file .env")

if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)
elif DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)

# Neon serverless Postgres membutuhkan pool_pre_ping & pool_recycle agar koneksi idle tidak error
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
    pool_size=5,
    max_overflow=10,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Cow(Base):
    """Model tabel `cows` untuk menyimpan identitas sapi."""

    __tablename__ = "cows"

    id = Column(Integer, primary_key=True, index=True)
    cow_code = Column(String(64), unique=True, nullable=False, index=True)
    name = Column(String(120), nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    inspections = relationship(
        "Inspection",
        back_populates="cow",
        cascade="all, delete-orphan",
        order_by="Inspection.inspected_at.desc()",
    )


class Inspection(Base):
    """Model tabel `inspections` untuk menyimpan foto & hasil diagnosis per tanggal."""

    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)
    cow_id = Column(
        Integer,
        ForeignKey("cows.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    image_data = Column(LargeBinary, nullable=False)
    image_mime = Column(String(50), default="image/jpeg", nullable=False)
    filename = Column(String(255), nullable=True)
    model_id = Column(String(50), nullable=False)
    model_used = Column(String(100), nullable=False)
    prediction = Column(String(50), nullable=False)  # 'lumpy_skin' | 'normal_skin'
    confidence = Column(Float, nullable=False)
    prob_lumpy = Column(Float, nullable=False)
    prob_normal = Column(Float, nullable=False)
    inference_time_ms = Column(Float, nullable=True)
    notes = Column(Text, nullable=True)
    inspected_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    cow = relationship("Cow", back_populates="inspections")


def init_db():
    """Membuat tabel di database Neon jika belum ada."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency generator untuk FastAPI."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
