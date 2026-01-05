import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(256, 2),
        nn.Dropout(p=0.5),
    )
    return model


def train_model(model, dataloaders, dataset_sizes, device, epochs, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.fc.parameters(), lr=lr, momentum=0.9)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    best_model_wts = model.state_dict()
    best_acc = 0.0

    for epoch in range(epochs):
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += (preds == labels).sum().item()

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects / dataset_sizes[phase]

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict()

        print(f"Epoch {epoch+1}/{epochs} | best val acc: {best_acc:.4f}")

    model.load_state_dict(best_model_wts)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="hymenoptera_data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[1] / "models"))
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"Missing dataset at {data_dir}")

    data_transforms = {
        "train": transforms.Compose(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
    }

    image_datasets = {
        x: datasets.ImageFolder(str(data_dir / x), data_transforms[x])
        for x in ["train", "val"]
    }

    val_dataset = image_datasets["val"]
    val_len = int(0.7 * len(val_dataset))
    test_len = len(val_dataset) - val_len
    val_dataset, test_dataset = random_split(val_dataset, [val_len, test_len])

    dataloaders = {
        "train": DataLoader(image_datasets["train"], batch_size=args.batch_size, shuffle=True, num_workers=0),
        "val": DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0),
        "test": DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0),
    }
    dataset_sizes = {
        "train": len(image_datasets["train"]),
        "val": len(val_dataset),
        "test": len(test_dataset),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)

    model = train_model(model, dataloaders, dataset_sizes, device, args.epochs, args.lr)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "hymenoptera_resnet18_fp32.pt"
    torch.save(model.state_dict(), fp32_path)
    print(f"Saved FP32 weights to {fp32_path}")

    if args.quantize:
        model_cpu = build_model().cpu()
        model_cpu.load_state_dict(torch.load(fp32_path, map_location="cpu"))
        model_int8 = torch.quantization.quantize_dynamic(model_cpu, {nn.Linear}, dtype=torch.qint8)
        int8_path = output_dir / "hymenoptera_resnet18_int8_dynamic.pt"
        torch.save(model_int8.state_dict(), int8_path)
        print(f"Saved INT8 weights to {int8_path}")


if __name__ == "__main__":
    main()
