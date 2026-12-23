"""FastAPI backend serving the Gender Classification CNN model with YuNet face cropping."""

from __future__ import annotations

import base64
import io
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Use PyTorch backend for Keras 3 before importing keras
os.environ.setdefault("KERAS_BACKEND", "torch")

import cv2  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "gender_classification_cnn.keras"
FACE_MODEL_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
STATIC_DIR = BASE_DIR / "static"

INPUT_SIZE = (128, 128)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif"}

# Empirically verified against Data/gender_dataset_face:
# - RGB input scaled to [0, 1], sigmoid output 0 = Man, 1 = Woman.
# - GlobalAveragePooling2D is sensitive to extra dark/room background pixels,
#   which strongly biases predictions toward Man on vertical photos & webcams.
#   Tight YuNet face cropping fixes this across dark/light 9:16 and 16:9 frames.
CLASS_NAMES = ("Man", "Woman")
DECISION_THRESHOLD = 0.45
LOGIT_BIAS = -math.log(DECISION_THRESHOLD / (1.0 - DECISION_THRESHOLD))

model_state: dict[str, Any] = {
    "model": None,
    "face_detector": None,
    "params": 0,
    "loaded_at": None,
    "lock": threading.Lock(),
}


def _create_face_detector() -> cv2.FaceDetectorYN | None:
    if not FACE_MODEL_PATH.exists():
        return None
    return cv2.FaceDetectorYN.create(
        str(FACE_MODEL_PATH),
        "",
        (320, 320),
        score_threshold=0.5,
        nms_threshold=0.3,
        top_k=5000,
    )


def load_inference_model() -> None:
    """Load the Keras CNN and YuNet face detector once and run a warm-up pass."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    model = keras.saving.load_model(str(MODEL_PATH), compile=False)
    dummy = np.zeros((1, INPUT_SIZE[0], INPUT_SIZE[1], 3), dtype=np.float32)
    model.predict(dummy, verbose=0)

    model_state["model"] = model
    model_state["face_detector"] = _create_face_detector()
    model_state["params"] = int(model.count_params())
    model_state["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def decode_image(image_bytes: bytes) -> Image.Image:
    """Decode uploaded bytes into an EXIF-oriented RGB PIL image."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (15, 23, 42, 255))
                return Image.alpha_composite(background, rgba).convert("RGB")
            return img.convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. Please upload a valid JPG, PNG, or WebP file.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file.",
        ) from exc


def _detect_largest_face_once(
    detector: cv2.FaceDetectorYN,
    rgb_img: Image.Image,
) -> np.ndarray | None:
    bgr = cv2.cvtColor(np.asarray(rgb_img), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    max_side = 640
    scale = min(1.0, max_side / max(h, w))
    dw = max(1, int(round(w * scale)))
    dh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (dw, dh)) if scale < 1.0 else bgr

    detector.setInputSize((dw, dh))
    _, faces = detector.detect(resized)
    if faces is None or len(faces) == 0:
        return None

    best = max(faces, key=lambda f: (float(f[2]) * float(f[3])) * float(f[14]))
    scale_vec = np.array([scale] * 14 + [1.0], dtype=np.float32)
    return best / scale_vec


def detect_and_crop_face(
    rgb_img: Image.Image,
) -> tuple[Image.Image, dict[str, Any]]:
    """Detect the primary face (trying 90/270/180 deg if missing) and crop tightly."""
    detector: cv2.FaceDetectorYN | None = model_state["face_detector"]
    original_w, original_h = rgb_img.size

    if detector is None:
        return rgb_img, {
            "face_detected": False,
            "face_box": None,
            "face_confidence": None,
            "rotation_applied": 0,
        }

    # Try original orientation first; only check rotated orientations if no face is found.
    best_face = None
    best_img = rgb_img
    best_rot = 0

    for rot in (0, 90, 270, 180):
        candidate = rgb_img if rot == 0 else rgb_img.rotate(rot, expand=True)
        face = _detect_largest_face_once(detector, candidate)
        if face is not None:
            score = float(face[14])
            if rot == 0 or score >= 0.72:
                best_face = face
                best_img = candidate
                best_rot = rot
                break
            if best_face is None or score > float(best_face[14]):
                best_face = face
                best_img = candidate
                best_rot = rot

    if best_face is None:
        return rgb_img, {
            "face_detected": False,
            "face_box": None,
            "face_confidence": None,
            "rotation_applied": 0,
        }

    img_w, img_h = best_img.size
    fx, fy, fw, fh = (float(best_face[0]), float(best_face[1]), float(best_face[2]), float(best_face[3]))

    # Eye-roll alignment (keeps tilted, sideways, or upside-down faces upright)
    rx, ry = float(best_face[4]), float(best_face[5])
    lx, ly = float(best_face[6]), float(best_face[7])
    angle_deg = math.degrees(math.atan2(ly - ry, lx - rx))
    if abs(angle_deg) > 4.0:
        if abs(angle_deg) > 35.0:
            best_img = best_img.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=True)
            img_w, img_h = best_img.size
        else:
            cx = fx + fw / 2.0
            cy = fy + fh / 2.0
            arr = np.asarray(best_img)
            rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
            aligned = cv2.warpAffine(
                arr,
                rot_mat,
                (img_w, img_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            best_img = Image.fromarray(aligned)
        # Re-detect on the aligned image for a tight axis-aligned box
        re_face = _detect_largest_face_once(detector, best_img)
        if re_face is not None:
            fx, fy, fw, fh = (
                float(re_face[0]),
                float(re_face[1]),
                float(re_face[2]),
                float(re_face[3]),
            )
            best_face = re_face
            best_rot = int(round((best_rot + angle_deg) % 360))

    # Tight bounding-box crop (0 padding): eliminates background/shoulder bias
    # caused by GlobalAveragePooling2D in the CNN.
    x1 = max(0, int(round(fx)))
    y1 = max(0, int(round(fy)))
    x2 = min(img_w, int(round(fx + fw)))
    y2 = min(img_h, int(round(fy + fh)))

    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return best_img, {
            "face_detected": False,
            "face_box": None,
            "face_confidence": None,
            "rotation_applied": best_rot,
        }

    crop = best_img.crop((x1, y1, x2, y2))
    return crop, {
        "face_detected": True,
        "face_box": [x1, y1, x2 - x1, y2 - y1],
        "face_confidence": round(float(best_face[14]), 4),
        "rotation_applied": best_rot,
        "source_size": [original_w, original_h],
    }


def calibrate_probability(raw_prob: float) -> float:
    """Shift sigmoid logits so the balanced decision threshold (0.45) maps to 0.50."""
    eps = 1e-6
    p = float(np.clip(raw_prob, eps, 1.0 - eps))
    logit = math.log(p / (1.0 - p))
    shifted = logit + LOGIT_BIAS
    return 1.0 / (1.0 + math.exp(-shifted))


def encode_crop_data_url(crop: Image.Image) -> str:
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_inference_model()
    yield


app = FastAPI(
    title="Gender Classification AI",
    description="Minimal web interface and REST API for gender_classification_cnn.keras",
    version="1.1.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend assets not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health() -> JSONResponse:
    ready = model_state["model"] is not None
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "loading",
            "model_file": MODEL_PATH.name,
            "face_detector": "YuNet (ONNX)" if model_state["face_detector"] is not None else "disabled",
            "backend": keras.backend.backend(),
            "loaded_at": model_state["loaded_at"],
        },
    )


@app.get("/api/model-info")
async def model_info() -> dict[str, Any]:
    return {
        "name": "Gender Classification CNN",
        "file": MODEL_PATH.name,
        "format": "Keras 3 (.keras)",
        "runtime_backend": keras.backend.backend(),
        "face_detector": "YuNet ONNX (tight face crop + eye alignment)"
        if model_state["face_detector"] is not None
        else "None",
        "input_shape": [INPUT_SIZE[0], INPUT_SIZE[1], 3],
        "color_space": "RGB",
        "normalization": "[0, 1] float32 + Horizontal Flip TTA",
        "decision_threshold": DECISION_THRESHOLD,
        "classes": list(CLASS_NAMES),
        "output": f"Calibrated Binary Sigmoid (threshold {DECISION_THRESHOLD:.2f})",
        "parameters": model_state["params"],
        "weights_size_kb": round(MODEL_PATH.stat().st_size / 1024, 1) if MODEL_PATH.exists() else None,
        "architecture": [
            {"layer": "YuNet Face Detector", "detail": "Tight crop, auto-rotation & tilt alignment"},
            {"layer": "Conv2D + MaxPool", "detail": "32 filters, 3x3, ReLU"},
            {"layer": "Conv2D + MaxPool", "detail": "64 filters, 3x3, ReLU"},
            {"layer": "Conv2D + MaxPool", "detail": "128 filters, 3x3, ReLU"},
            {"layer": "GlobalAveragePooling2D", "detail": "128 features"},
            {"layer": "Dense + Dropout", "detail": "128 units, ReLU, dropout 0.4"},
            {"layer": "Dense + H-Flip TTA", "detail": "1 unit, Sigmoid, calibrated"},
        ],
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    model = model_state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still initializing. Please try again.")

    filename = file.filename or "upload.jpg"
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    if ext and ext not in ALLOWED_EXTENSIONS and not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPG, PNG, WebP, or BMP image.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB size limit. Please choose a smaller file.",
        )

    rgb_img = decode_image(image_bytes)
    original_size = list(rgb_img.size)

    with model_state["lock"]:
        t0 = time.perf_counter()
        crop_img, face_meta = detect_and_crop_face(rgb_img)
        resized = crop_img.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        # Horizontal-flip Test-Time Augmentation for balanced, mirror-invariant output
        tta_batch = np.stack([arr, arr[:, ::-1, :]], axis=0)
        raw_preds = model.predict(tta_batch, verbose=0).ravel()
        inference_ms = (time.perf_counter() - t0) * 1000.0

    orig_score = float(np.clip(raw_preds[0], 0.0, 1.0))
    flip_score = float(np.clip(raw_preds[1], 0.0, 1.0))
    raw_woman = 0.5 * (orig_score + flip_score)
    cal_woman = calibrate_probability(raw_woman)
    cal_man = 1.0 - cal_woman

    if raw_woman >= DECISION_THRESHOLD:
        label = CLASS_NAMES[1]
        confidence = cal_woman
    else:
        label = CLASS_NAMES[0]
        confidence = cal_man

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "raw_score": round(raw_woman, 4),
        "threshold": DECISION_THRESHOLD,
        "tta_scores": [round(orig_score, 4), round(flip_score, 4)],
        "probabilities": {
            "man": round(cal_man, 4),
            "woman": round(cal_woman, 4),
        },
        "inference_ms": round(inference_ms, 1),
        "input_size": list(INPUT_SIZE),
        "original_size": original_size,
        "face_detected": face_meta["face_detected"],
        "face_box": face_meta["face_box"],
        "face_confidence": face_meta["face_confidence"],
        "rotation_applied": face_meta["rotation_applied"],
        "crop_preview": encode_crop_data_url(resized),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
