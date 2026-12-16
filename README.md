---
title: Lumpy Skin Disease Detection
emoji: 🐄
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Lumpy Skin Disease Detection System

Sistem deteksi Lumpy Skin Disease pada sapi berbasis Deep Learning (EfficientNetB0, MobileNetV2, ResNet50V2) dengan pelacakan riwayat foto & progres kesembuhan menggunakan **FastAPI** dan **Neon PostgreSQL**.

## Konfigurasi Environment Variable
Tambahkan secret berikut di **Hugging Face Spaces → Settings → Variables and secrets**:
- `DATABASE_URL`: Connection string PostgreSQL dari Neon.
