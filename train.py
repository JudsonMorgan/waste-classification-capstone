
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)
from sklearn.metrics import classification_report


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "trashnet" / "data" / "dataset-resized"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"

# Keep script-generated models separate from existing checkpoints
MODEL_DIR = PROJECT_ROOT / "models" / "script_runs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Project root:", PROJECT_ROOT)
print("Using device:", DEVICE)
print("Model output directory:", MODEL_DIR)


# --------------------------------------------------
# 2. LOAD DATA SPLITS
# --------------------------------------------------

df_train = pd.read_csv(SPLIT_DIR / "train.csv")
df_val = pd.read_csv(SPLIT_DIR / "validation.csv")
df_test = pd.read_csv(SPLIT_DIR / "test.csv")

for dataframe in [df_train, df_val, df_test]:
    dataframe["image_path"] = dataframe["image_path"].apply(
        lambda path: DATASET_DIR / path
    )

all_paths = pd.concat([
    df_train["image_path"],
    df_val["image_path"],
    df_test["image_path"],
])

if not all(path.exists() for path in all_paths):
    raise FileNotFoundError(
        "Some dataset images are missing. Check the TrashNet dataset path."
    )

CLASS_NAMES = sorted(df_train["label"].unique())

CLASS_TO_IDX = {
    class_name: idx
    for idx, class_name in enumerate(CLASS_NAMES)
}

NUM_CLASSES = len(CLASS_NAMES)

print("Training images:", len(df_train))
print("Validation images:", len(df_val))
print("Test images:", len(df_test))
print("Classes:", CLASS_TO_IDX)


# --------------------------------------------------
# 3. DATASET CLASS
# --------------------------------------------------

class TrashDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image = Image.open(row["image_path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = CLASS_TO_IDX[row["label"]]

        return image, label


# --------------------------------------------------
# 4. TRAINING AND EVALUATION FUNCTIONS
# --------------------------------------------------

def train_one_epoch(model, data_loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in data_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def evaluate(model, data_loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


# --------------------------------------------------
# 5. BASELINE CNN
# --------------------------------------------------

class TrashCNN(nn.Module):

    def __init__(self, num_classes=6):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def run_baseline():

    print("\n" + "=" * 55)
    print("BASELINE CNN TRAINING")
    print("=" * 55)

    image_size = 128
    batch_size = 16
    epochs = 10

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = TrashDataset(df_train, train_transform)
    val_dataset = TrashDataset(df_val, eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = TrashCNN(NUM_CLASSES).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    best_val_accuracy = 0.0
    best_weights = deepcopy(model.state_dict())

    for epoch in range(epochs):

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_accuracy = evaluate(
            model, val_loader, criterion
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_weights = deepcopy(model.state_dict())

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

    model.load_state_dict(best_weights)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_idx": CLASS_TO_IDX,
            "image_size": image_size,
        },
        MODEL_DIR / "baseline_cnn.pth",
    )

    print("Best baseline validation accuracy:", best_val_accuracy)
    print("Baseline CNN saved.")


# --------------------------------------------------
# 6. MOBILENETV3 TRANSFER LEARNING AND FINE-TUNING
# --------------------------------------------------

def run_mobilenet():

    print("\n" + "=" * 55)
    print("MOBILENETV3 TRANSFER LEARNING")
    print("=" * 55)

    image_size = 160
    batch_size = 8

    weights = MobileNet_V3_Small_Weights.DEFAULT

    mean = weights.transforms().mean
    std = weights.transforms().std

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dataset = TrashDataset(df_train, train_transform)
    val_dataset = TrashDataset(df_val, eval_transform)
    test_dataset = TrashDataset(df_test, eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = mobilenet_v3_small(weights=weights)

    for param in model.features.parameters():
        param.requires_grad = False

    num_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        num_features,
        NUM_CLASSES,
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.classifier.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    best_val_accuracy = 0.0
    best_weights = deepcopy(model.state_dict())

    for epoch in range(8):

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_accuracy = evaluate(
            model, val_loader, criterion
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_weights = deepcopy(model.state_dict())

        print(
            f"Transfer Epoch {epoch + 1}/8 | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

    model.load_state_dict(best_weights)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_idx": CLASS_TO_IDX,
            "image_size": image_size,
            "architecture": "mobilenet_v3_small",
        },
        MODEL_DIR / "mobilenet_v3_small.pth",
    )

    print("Best transfer validation accuracy:", best_val_accuracy)
    print("Transfer learning checkpoint saved.")

    # ----------------------------------------------
    # 7. FINE-TUNING
    # ----------------------------------------------

    print("\n" + "=" * 55)
    print("MOBILENETV3 FINE-TUNING")
    print("=" * 55)

    for param in model.features.parameters():
        param.requires_grad = False

    for block in list(model.features.children())[-3:]:
        for param in block.parameters():
            param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(
        filter(
            lambda param: param.requires_grad,
            model.parameters(),
        ),
        lr=0.00001,
        weight_decay=1e-4,
    )

    best_finetune_accuracy = 0.0
    best_finetune_weights = deepcopy(model.state_dict())

    for epoch in range(5):

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_accuracy = evaluate(
            model, val_loader, criterion
        )

        if val_accuracy > best_finetune_accuracy:
            best_finetune_accuracy = val_accuracy
            best_finetune_weights = deepcopy(model.state_dict())

        print(
            f"Fine-tuning Epoch {epoch + 1}/5 | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

    model.load_state_dict(best_finetune_weights)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_idx": CLASS_TO_IDX,
            "image_size": image_size,
            "architecture": "mobilenet_v3_small_finetuned",
        },
        MODEL_DIR / "mobilenet_v3_small_finetuned.pth",
    )

    print(
        "Best fine-tuned validation accuracy:",
        best_finetune_accuracy,
    )

    # ----------------------------------------------
    # 8. FINAL TEST SET EVALUATION
    # ----------------------------------------------

    print("\n" + "=" * 55)
    print("FINAL TEST SET EVALUATION")
    print("=" * 55)

    test_loss, test_accuracy = evaluate(
        model, test_loader, criterion
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    class_names = [
        name
        for name, index in sorted(
            CLASS_TO_IDX.items(),
            key=lambda item: item[1],
        )
    ]

    print("\nTEST CLASSIFICATION REPORT")

    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    print("Training script completed successfully.")


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    run_baseline()
    run_mobilenet()
