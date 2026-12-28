import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small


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


def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image)

    return image.unsqueeze(0).to(DEVICE)


def predict(image_path, model):
    image_tensor = preprocess_image(image_path)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(probabilities, dim=1)

    return {
        "predicted_class": CLASS_NAMES[predicted_index.item()],
        "confidence": confidence.item()
    }


def main():
    parser = argparse.ArgumentParser(
        description="Classify household waste images."
    )

    parser.add_argument(
        "image",
        help="Path to the image to classify"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = load_model()
    result = predict(image_path, model)

    print(f"Predicted class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")


if __name__ == "__main__":
    main()
