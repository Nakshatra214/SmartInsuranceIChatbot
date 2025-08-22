import os
import json
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms

# -------------------------------
# ----- Model + Transforms -----
# -------------------------------

class CNNModel(nn.Module):
    def __init__(self, num_classes):
        super(CNNModel, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 32 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)

# Shared image transform for both models
transform_type = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ------------------------------
# ----- Labels -----
# ------------------------------

damage_type_labels = {
    0: "crack",
    1: "scratch",
    2: "tire flat",
    3: "dent",
    4: "glass shatter",
    5: "lamp broken"
}

severity_labels = {0: "minor", 1: "moderate", 2: "severe"}

# ----------------------------
# ----- Insurance Logic -----
# ----------------------------

cost_estimates = {
    "crack": {"minor": (500, 1000), "moderate": (2000, 5000), "severe": (10000, 15000)},
    "scratch": {"minor": (200, 800), "moderate": (1000, 3000), "severe": (4000, 6000)},
    "tire flat": {"minor": (300, 800), "moderate": (1000, 2500), "severe": (3500, 5000)},
    "dent": {"minor": (500, 2000), "moderate": (3000, 6000), "severe": (10000, 15000)},
    "glass shatter": {"minor": (1500, 4000), "moderate": (5000, 8000), "severe": (10000, 20000)},
    "lamp broken": {"minor": (800, 1500), "moderate": (2000, 4000), "severe": (5000, 10000)}
}

depreciation_rates = [
    (0, 0.5, 0.05),
    (0.5, 1, 0.15),
    (1, 2, 0.20),
    (2, 3, 0.30),
    (3, 4, 0.40),
    (4, 5, 0.50),
    (5, 100, 0.60)
]

def get_depreciation_rate(car_age_years):
    for min_age, max_age, rate in depreciation_rates:
        if min_age <= car_age_years < max_age:
            return rate
    return 0.60

def estimate_repair_cost(damage_type, severity, car_age_years):
    damage_type = damage_type.lower()
    severity = severity.lower()
    if damage_type not in cost_estimates or severity not in cost_estimates[damage_type]:
        return "Unknown damage or severity"
    min_cost, max_cost = cost_estimates[damage_type][severity]
    avg_cost = (min_cost + max_cost) / 2
    depreciation = get_depreciation_rate(car_age_years)
    estimated_payout = avg_cost * (1 - depreciation)
    return round(estimated_payout, 2)

# ------------------------------
# ----- Pointer Utilities -----
# ------------------------------

DEFAULT_POINTER_PATH = 'model_pointer.json'


def write_model_pointer(damage_model_path: str, severity_model_path: str, pointer_path: str = DEFAULT_POINTER_PATH):
    pointer = {
        "damage_type_model": os.path.abspath(damage_model_path),
        "severity_model": os.path.abspath(severity_model_path)
    }
    with open(pointer_path, 'w', encoding='utf-8') as f:
        json.dump(pointer, f, indent=2)


def read_model_pointer(pointer_path: str = DEFAULT_POINTER_PATH):
    if not os.path.exists(pointer_path):
        return None
    with open(pointer_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# Note: Training code has been intentionally removed from module import path.
# Create and run a dedicated script (e.g., train_models.py) to train and save models,
# then use write_model_pointer to record the saved weights for inference time. 