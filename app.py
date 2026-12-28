from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
import io


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "mobilenet_v3_small_finetuned.pth"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = mobilenet_v3_small(weights=None)

    num_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_features, len(CLASS_NAMES))

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

app = FastAPI(
    title="Waste Classification API",
    description="An image classification API for six household waste categories.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Waste Classification API is running",
        "classes": CLASS_NAMES
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported."
        )

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(probabilities, dim=1)

        return {
            "predicted_class": CLASS_NAMES[predicted_index.item()],
            "confidence": round(confidence.item(), 4)
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process image: {str(error)}"
        )
