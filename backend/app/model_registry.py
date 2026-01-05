from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional
import io
import json
import time

import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
from torchvision import transforms

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"
LABELS_PATH = ASSETS_DIR / "imagenet-simple-labels.json"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

IMAGENET_LABELS: List[str] = []
if LABELS_PATH.exists():
    IMAGENET_LABELS = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

HYMENOPTERA_LABELS = ["ants", "bees"]

CIFAR10_LABELS = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CIFAR10_PREPROCESS = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)

IMAGENET_PREPROCESS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


@dataclass
class ModelSpec:
    model_id: str
    name: str
    task: str
    labels: List[str]
    preprocess: Callable[[Image.Image], torch.Tensor]
    builder: Callable[[], torch.nn.Module]
    quantized: bool = False
    quantize_on_load: bool = False
    weights_path: Optional[Path] = None
    available: bool = True
    unavailable_reason: str = ""
    _model: Optional[torch.nn.Module] = None
    size_mb: Optional[float] = None

    def load(self) -> torch.nn.Module:
        if self._model is not None:
            return self._model

        if self.weights_path is not None and not self.weights_path.exists():
            self.available = False
            self.unavailable_reason = (
                f"Missing weights: {self.weights_path.name}. Run the training script."
            )
            return None

        model = self.builder()
        if self.weights_path is not None:
            state = torch.load(self.weights_path, map_location="cpu")
            model.load_state_dict(state)

        model = model.cpu().eval()

        if self.quantized and self.quantize_on_load:
            model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

        self._model = model
        self.size_mb = estimate_model_size_mb(model)
        return model


class CifarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class CifarNetDeep(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 64)
        self.fc3 = nn.Linear(64, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.dropout(torch.relu(self.fc2(x)))
        x = self.fc3(x)
        return x


def cifar_net_builder() -> torch.nn.Module:
    return CifarNet().eval()


def cifar_net_deep_builder() -> torch.nn.Module:
    return CifarNetDeep().eval()


def resnet50_builder() -> torch.nn.Module:
    return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).eval()


def resnet18_builder() -> torch.nn.Module:
    return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()


def mobilenet_v2_builder() -> torch.nn.Module:
    return models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1).eval()


def efficientnet_b0_builder() -> torch.nn.Module:
    return models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1).eval()


def squeezenet_1_1_builder() -> torch.nn.Module:
    return models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.IMAGENET1K_V1).eval()


def hymenoptera_resnet18_builder() -> torch.nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Sequential(
        torch.nn.Linear(num_ftrs, 256),
        torch.nn.ReLU(inplace=True),
        torch.nn.Dropout(p=0.5),
        torch.nn.Linear(256, 2),
        torch.nn.Dropout(p=0.5),
    )
    return model.eval()


MODEL_SPECS: Dict[str, ModelSpec] = {
    "resnet50_fp32": ModelSpec(
        model_id="resnet50_fp32",
        name="ResNet50 (FP32)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=resnet50_builder,
        quantized=False,
    ),
    "resnet50_int8": ModelSpec(
        model_id="resnet50_int8",
        name="ResNet50 (INT8 dynamic)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=resnet50_builder,
        quantized=True,
        quantize_on_load=True,
    ),
    "resnet18_fp32": ModelSpec(
        model_id="resnet18_fp32",
        name="ResNet18 (FP32)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=resnet18_builder,
        quantized=False,
    ),
    "resnet18_int8": ModelSpec(
        model_id="resnet18_int8",
        name="ResNet18 (INT8 dynamic)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=resnet18_builder,
        quantized=True,
        quantize_on_load=True,
    ),
    "mobilenet_v2_fp32": ModelSpec(
        model_id="mobilenet_v2_fp32",
        name="MobileNetV2 (FP32)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=mobilenet_v2_builder,
        quantized=False,
    ),
    "mobilenet_v2_int8": ModelSpec(
        model_id="mobilenet_v2_int8",
        name="MobileNetV2 (INT8 dynamic)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=mobilenet_v2_builder,
        quantized=True,
        quantize_on_load=True,
    ),
    "efficientnet_b0_fp32": ModelSpec(
        model_id="efficientnet_b0_fp32",
        name="EfficientNet-B0 (FP32)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=efficientnet_b0_builder,
        quantized=False,
    ),
    "efficientnet_b0_int8": ModelSpec(
        model_id="efficientnet_b0_int8",
        name="EfficientNet-B0 (INT8 dynamic)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=efficientnet_b0_builder,
        quantized=True,
        quantize_on_load=True,
    ),
    "squeezenet1_1_fp32": ModelSpec(
        model_id="squeezenet1_1_fp32",
        name="SqueezeNet 1.1 (FP32)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=squeezenet_1_1_builder,
        quantized=False,
    ),
    "squeezenet1_1_int8": ModelSpec(
        model_id="squeezenet1_1_int8",
        name="SqueezeNet 1.1 (INT8 dynamic)",
        task="imagenet",
        labels=IMAGENET_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=squeezenet_1_1_builder,
        quantized=True,
        quantize_on_load=True,
    ),
    "hymenoptera_resnet18_fp32": ModelSpec(
        model_id="hymenoptera_resnet18_fp32",
        name="Hymenoptera ResNet18 (FP32)",
        task="hymenoptera",
        labels=HYMENOPTERA_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=hymenoptera_resnet18_builder,
        weights_path=MODELS_DIR / "hymenoptera_resnet18_fp32.pt",
        quantized=False,
    ),
    "hymenoptera_resnet18_int8": ModelSpec(
        model_id="hymenoptera_resnet18_int8",
        name="Hymenoptera ResNet18 (INT8 dynamic)",
        task="hymenoptera",
        labels=HYMENOPTERA_LABELS,
        preprocess=IMAGENET_PREPROCESS,
        builder=hymenoptera_resnet18_builder,
        weights_path=MODELS_DIR / "hymenoptera_resnet18_fp32.pt",
        quantized=True,
        quantize_on_load=True,
    ),
    "cifar_cnn_basic": ModelSpec(
        model_id="cifar_cnn_basic",
        name="CIFAR10 CNN (Basic)",
        task="cifar10",
        labels=CIFAR10_LABELS,
        preprocess=CIFAR10_PREPROCESS,
        builder=cifar_net_builder,
        weights_path=MODELS_DIR / "model_cifar.pt",
        quantized=False,
    ),
    "cifar_cnn_deep": ModelSpec(
        model_id="cifar_cnn_deep",
        name="CIFAR10 CNN (Deep)",
        task="cifar10",
        labels=CIFAR10_LABELS,
        preprocess=CIFAR10_PREPROCESS,
        builder=cifar_net_deep_builder,
        weights_path=MODELS_DIR / "model2_cifar.pt",
        quantized=False,
    ),
    "cifar_cnn_deep_int8": ModelSpec(
        model_id="cifar_cnn_deep_int8",
        name="CIFAR10 CNN (Deep, INT8)",
        task="cifar10",
        labels=CIFAR10_LABELS,
        preprocess=CIFAR10_PREPROCESS,
        builder=cifar_net_deep_builder,
        weights_path=MODELS_DIR / "quantized_model2_cifar.pt",
        quantized=True,
        quantize_on_load=False,
    ),
}


def list_models() -> List[Dict[str, object]]:
    results = []
    for spec in MODEL_SPECS.values():
        if spec.weights_path is not None and not spec.weights_path.exists():
            available = False
            reason = f"Missing weights: {spec.weights_path.name}"
        else:
            available = True
            reason = ""

        results.append(
            {
                "id": spec.model_id,
                "name": spec.name,
                "task": spec.task,
                "quantized": spec.quantized,
                "labels_count": len(spec.labels),
                "available": available,
                "unavailable_reason": reason,
                "size_mb": spec.size_mb,
            }
        )

    return results


def get_model(model_id: str) -> Optional[ModelSpec]:
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        return None

    model = spec.load()
    if model is None:
        return spec

    return spec


def load_labels(spec: ModelSpec) -> List[str]:
    return spec.labels


def preprocess_image(image_bytes: bytes, preprocess: Callable[[Image.Image], torch.Tensor]) -> torch.Tensor:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = preprocess(image)
    return tensor.unsqueeze(0)


def predict_topk(spec: ModelSpec, image_bytes: bytes, top_k: int = 5):
    model = spec.load()
    if model is None:
        raise RuntimeError(spec.unavailable_reason)

    input_tensor = preprocess_image(image_bytes, spec.preprocess)

    start = time.perf_counter()
    outputs = model(input_tensor)
    probs = torch.nn.functional.softmax(outputs, dim=1)
    k = min(top_k, probs.shape[1])
    values, indices = torch.topk(probs, k=k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    results = []
    for score, idx in zip(values[0].tolist(), indices[0].tolist()):
        label = spec.labels[idx] if idx < len(spec.labels) else f"class_{idx}"
        results.append({"label": label, "score": score})

    return results, round(elapsed_ms, 2)


def estimate_model_size_mb(model: torch.nn.Module) -> Optional[float]:
    try:
        with io.BytesIO() as buffer:
            torch.save(model.state_dict(), buffer)
            size_mb = buffer.getbuffer().nbytes / 1e6
            return round(size_mb, 2)
    except Exception:
        return None
