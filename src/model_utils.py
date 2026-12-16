from pathlib import Path
import json
import os
import threading
import urllib.request

import streamlit as st
import torch
import timm
import numpy as np

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "model"
MODEL_PATH = MODEL_DIR / "vit_b16_ikan.pth"
CONFIG_PATH = MODEL_DIR / "model_config.json"
CLASS_PATH = MODEL_DIR / "class_names.json"

# Satu model dipakai bersama semua pengunjung, jadi inferensi dijalankan bergantian.
MODEL_LOCK = threading.Lock()


def ensure_checkpoint():
    """Saat online, unduh bobot dari MODEL_URL bila file lokal belum ada."""
    if MODEL_PATH.exists():
        return
    url = os.environ.get("MODEL_URL")
    if not url:
        try:
            url = st.secrets["MODEL_URL"]
        except Exception:
            url = None
    if not url:
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {MODEL_PATH}. Isi MODEL_URL di Secrets untuk mengunduhnya."
        )
    MODEL_DIR.mkdir(exist_ok=True)
    partial = MODEL_PATH.with_name(f"{MODEL_PATH.name}.{threading.get_ident()}.part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(MODEL_PATH)


# ============================================================
# LOAD CONFIGURATION
# ============================================================

@st.cache_data
def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Konfigurasi model tidak ditemukan: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    if CLASS_PATH.exists():
        with open(CLASS_PATH, "r", encoding="utf-8") as f:
            class_data = json.load(f)

        if isinstance(class_data, list):
            config["classes"] = class_data
        elif isinstance(class_data, dict):
            config["classes"] = class_data.get(
                "classes",
                class_data.get("class_names", [])
            )

    if not config.get("classes"):
        raise ValueError("Daftar kelas ikan tidak ditemukan.")

    return config


# ============================================================
# PREPROCESSING
# ============================================================

def get_transform(config):
    image_size = int(config.get("image_size", 224))

    mean = config.get(
        "mean",
        [0.485, 0.456, 0.406]
    )

    std = config.get(
        "std",
        [0.229, 0.224, 0.225]
    )

    return transforms.Compose([
        transforms.Resize(
            256,
            interpolation=InterpolationMode.BICUBIC
        ),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])


def preprocess_image(image, config):
    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = ImageOps.exif_transpose(image).convert("RGB")

    transform = get_transform(config)

    tensor = transform(image)

    return tensor.unsqueeze(0)


# ============================================================
# LOAD VISION TRANSFORMER MODEL
# ============================================================

@st.cache_resource
def load_model():
    ensure_checkpoint()

    config = load_config()

    classes = config["classes"]
    num_classes = len(classes)

    model_name = config.get(
        "model_name",
        "vit_base_patch16_224.augreg_in21k_ft_in1k"
    )

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=num_classes
    )

    # Checkpoint ini merupakan file hasil pelatihan sendiri.
    # weights_only=False hanya digunakan untuk checkpoint tepercaya.
    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu"
        )

    # Support beberapa format checkpoint.
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "model" in checkpoint and isinstance(
            checkpoint["model"], dict
        ):
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        raise ValueError(
            "Format checkpoint tidak dikenali."
        )

    # Remove DataParallel prefix if present.
    cleaned_state = {}

    for key, value in state_dict.items():
        new_key = key

        if new_key.startswith("module."):
            new_key = new_key.replace("module.", "", 1)

        cleaned_state[new_key] = value

    # Strict loading: jangan mengabaikan ketidakcocokan bobot.
    model.load_state_dict(
        cleaned_state,
        strict=True
    )

    model.eval()

    device = torch.device("cpu")
    model.to(device)

    return model, config


# ============================================================
# PREDICTION
# ============================================================

def predict(model, image, config):
    tensor = preprocess_image(
        image,
        config
    )

    device = next(model.parameters()).device

    tensor = tensor.to(device)

    with MODEL_LOCK, torch.inference_mode():
        logits = model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    return probabilities[0].cpu().numpy()
