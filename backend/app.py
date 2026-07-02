"""
FastAPI backend for the digit recognizer.

Endpoints:
    POST /api/predict   -> multipart file upload (any image), returns prediction
    GET  /               -> serves the frontend (static/index.html)

Run with:
    uvicorn app:app --reload --port 8000
"""
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from PIL import Image, ImageOps, ImageFilter

from model import DigitCNN

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mnist_cnn.pth"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

app = FastAPI(title="MNIST Digit Recognizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitCNN().to(device)
model_ready = False

if MODEL_PATH.exists():
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    model_ready = True
else:
    print(f"[warning] No trained weights found at {MODEL_PATH}. "
          f"Run `python train.py` first. /api/predict will return 503 until then.")


def mnist_preprocess(pil_img: Image.Image) -> np.ndarray:
    """
    Convert an arbitrary uploaded/drawn image into a 28x28 array that matches
    MNIST's conventions: white digit on black background, centered on its
    center of mass, scaled so the digit's bounding box fits in a 20x20 box.

    This centering step is what the original MNIST dataset itself uses, and
    skipping it is the single biggest reason browser-drawn digits get
    misclassified even by a well-trained model.
    """
    img = pil_img.convert("L")  # grayscale

    arr = np.array(img, dtype=np.float32)

    # Canvas drawings are typically dark strokes on a light background;
    # uploaded photos vary. Decide polarity by checking which is the minority
    # (the "ink") vs majority ("paper") and invert so digit is bright on dark.
    if arr.mean() > 127:
        arr = 255.0 - arr

    # Threshold out near-zero noise so the bounding box isn't thrown off by
    # faint JPEG/canvas anti-aliasing artifacts.
    mask = arr > 20
    if not mask.any():
        # Blank input — return a black 28x28 image rather than crashing.
        return np.zeros((28, 28), dtype=np.float32)

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    digit = arr[rmin:rmax + 1, cmin:cmax + 1]

    # Scale so the longer side becomes 20px, preserving aspect ratio
    # (matches MNIST's own normalization box).
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    digit_img = Image.fromarray(digit.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    digit = np.array(digit_img, dtype=np.float32)

    # Paste onto a 28x28 canvas, then shift so the center of mass sits at
    # the image center (28x28 grid -> center at (13.5, 13.5)).
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = digit

    total = canvas.sum()
    if total > 0:
        ys, xs = np.indices(canvas.shape)
        cy = (ys * canvas).sum() / total
        cx = (xs * canvas).sum() / total
        shift_y = round(13.5 - cy)
        shift_x = round(13.5 - cx)
        canvas = np.roll(canvas, shift_y, axis=0)
        canvas = np.roll(canvas, shift_x, axis=1)
    # Soften crisp canvas/resize edges to resemble MNIST's natural anti-aliasing.
    # Without this, sharp-edged browser strokes look statistically unlike anything
    # the model trained on, which is why predictions can collapse to one class.
    blurred = Image.fromarray(canvas.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.6))
    canvas = np.array(blurred, dtype=np.float32)

    return canvas


def to_model_input(canvas: np.ndarray) -> torch.Tensor:
    normalized = (canvas / 255.0 - MNIST_MEAN) / MNIST_STD
    tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor.to(device)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_ready": model_ready, "device": str(device)}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not model_ready:
        raise HTTPException(status_code=503, detail="Model weights not found. Run train.py first.")

    contents = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(contents))
        pil_img = ImageOps.exif_transpose(pil_img)  # respect phone-camera orientation
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    canvas = mnist_preprocess(pil_img)
    print(f"[debug] mean={canvas.mean():.2f} std={canvas.std():.2f} max={canvas.max():.2f} nonzero_frac={(canvas>20).mean():.3f}")


    if canvas.sum() == 0:
        raise HTTPException(status_code=422, detail="No drawing detected in the image.")

    with torch.no_grad():
        logits = model(to_model_input(canvas))
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    predicted = int(probs.argmax())

    return {
        "predicted_digit": predicted,
        "confidence": float(probs[predicted]),
        "probabilities": [float(p) for p in probs],
        # Sent back so the frontend can render exactly what the model saw —
        # this is the actual 28x28 tensor, not the original upload.
        "processed_grid": (canvas / 255.0).round(4).tolist(),
    }


# Serve the frontend (index.html, style.css, script.js) at "/"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
