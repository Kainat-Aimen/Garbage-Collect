import ast
import io
import uuid
from collections import OrderedDict

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

SIZE = 224
MAX_BYTES = 5 * 1024 * 1024

session = ort.InferenceSession("waste.onnx", providers=["CPUExecutionProvider"])
NAMES = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])

ADVICE = {
    "cardboard": "Flatten it, keep it dry and put it in paper/cardboard recycling.",
    "glass": "Rinse it and put it in glass recycling. Wrap broken pieces safely.",
    "metal": "Empty and rinse cans, then put them in metal recycling.",
    "paper": "Clean, dry paper can be recycled. Greasy paper goes to general waste.",
    "plastic": "Empty, rinse and put it in plastic recycling if accepted locally.",
    "trash": "This goes to general waste.",
}

images: "OrderedDict[str, bytes]" = OrderedDict()  # sirf last 50 images yaad rakhta hai

app = FastAPI(title="Smart Waste Classifier API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def health():
    return {"status": "ok", "classes": list(NAMES.values())}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image must be under 5 MB")
    try:
        Image.open(io.BytesIO(data)).verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise HTTPException(400, "Not a valid image")
    image_id = uuid.uuid4().hex
    images[image_id] = data
    while len(images) > 50:
        images.popitem(last=False)
    return {"image_id": image_id}


def preprocess(data: bytes) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    # short side = 224, phir center crop (training jaisa)
    img = ImageOps.fit(img, (SIZE, SIZE), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    return x.transpose(2, 0, 1)[None]


@app.get("/classify/{image_id}")
def classify(image_id: str):
    if image_id not in images:
        raise HTTPException(404, "Image not found, upload it again")
    probs = session.run(None, {session.get_inputs()[0].name: preprocess(images[image_id])})[0][0]
    best = int(np.argmax(probs))
    return {"category": NAMES[best], "confidence": round(float(probs[best]), 3)}


@app.get("/advice/{category}")
def advice(category: str):
    key = category.lower()
    if key not in ADVICE:
        raise HTTPException(404, "Unknown category")
    return {"category": key, "advice": ADVICE[key]}
