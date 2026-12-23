# Gender Classification AI

Minimal web application deploying `gender_classification_cnn.keras` with a FastAPI backend (Keras 3 on the PyTorch runtime) and a responsive dark-mode interface.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## API Endpoints

- `GET /api/health` — Readiness status and active Keras backend
- `GET /api/model-info` — Model input shape, classes, parameter count, and layer summary
- `POST /api/predict` — Multipart image upload (`file`) returning predicted label (`Man` / `Woman`), confidence score, probability breakdown, and inference latency

## Model Notes

- Architecture: Sequential CNN (`109,889` trainable parameters)
- Face Detection: OpenCV YuNet ONNX (`models/face_detection_yunet_2023mar.onnx`) with tight face bounding-box cropping, auto-rotation fallback (`90°` / `270°` / `180°`), and mild eye-roll alignment
- Input: `128 × 128 × 3` RGB normalized to `[0, 1]` with horizontal-flip Test-Time Augmentation (TTA)
- Output: Calibrated binary sigmoid (`0` = Man, `1` = Woman, balanced threshold `0.45`)
- Why tight cropping matters: Because the CNN uses `GlobalAveragePooling2D`, extra dark or room background pixels in vertical portraits or webcam frames bias uncropped predictions heavily toward `Man`. Tight YuNet face cropping restores balanced accuracy across tight, 9:16 vertical, and 16:9 webcam frames.

