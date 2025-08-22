import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import torchvision.models as models

# Constants
IMAGE_SIZE = (224, 224)
SEVERITY_IMAGE_SIZE = (224, 224)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Damage type labels
DAMAGE_TYPE_LABELS = {
    0: "crack",
    1: "scratch",
    2: "tire flat",
    3: "dent",
    4: "glass shatter",
    5: "lamp broken"
}

# Severity labels
SEVERITY_LABELS = {
    0: "minor",
    1: "moderate",
    2: "severe"
}

# Cost estimates for different damage types and severities
COST_ESTIMATES = {
    "crack": {"minor": (500, 1000), "moderate": (2000, 5000), "severe": (10000, 15000)},
    "scratch": {"minor": (200, 800), "moderate": (1000, 3000), "severe": (4000, 6000)},
    "tire flat": {"minor": (300, 800), "moderate": (1000, 2500), "severe": (3500, 5000)},
    "dent": {"minor": (500, 2000), "moderate": (3000, 6000), "severe": (10000, 15000)},
    "glass shatter": {"minor": (1500, 4000), "moderate": (5000, 8000), "severe": (10000, 20000)},
    "lamp broken": {"minor": (800, 1500), "moderate": (2000, 4000), "severe": (5000, 10000)}
}

# Depreciation rates based on car age
DEPRECIATION_RATES = [
    (0, 0.5, 0.05),
    (0.5, 1, 0.15),
    (1, 2, 0.20),
    (2, 3, 0.30),
    (3, 4, 0.40),
    (4, 5, 0.50),
    (5, 100, 0.60)
]

class CNNModel(nn.Module):
    def __init__(self, num_classes=6):
        super(CNNModel, self).__init__()
        
        # Load pretrained ResNet50
        self.base_model = models.resnet50(pretrained=True)
        
        # Freeze early layers
        for param in list(self.base_model.parameters())[:-20]:
            param.requires_grad = False
            
        # Modify the final layer
        num_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights for the new layers
        for m in self.base_model.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.base_model(x)

def get_depreciation_rate(car_age_years):
    for min_age, max_age, rate in DEPRECIATION_RATES:
        if min_age <= car_age_years < max_age:
            return rate
    return 0.60

def estimate_repair_cost(damage_type, severity, car_age_years):
    damage_type = damage_type.lower()
    severity = severity.lower()
    if damage_type not in COST_ESTIMATES or severity not in COST_ESTIMATES[damage_type]:
        return "Unknown damage or severity"
    min_cost, max_cost = COST_ESTIMATES[damage_type][severity]
    avg_cost = (min_cost + max_cost) / 2
    depreciation = get_depreciation_rate(car_age_years)
    estimated_payout = avg_cost * (1 - depreciation)
    return round(estimated_payout, 2)

def load_model(model_path, num_classes=6):
    model = CNNModel(num_classes=num_classes)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()
    return model

def predict_damage_and_severity(image_path, car_age_months, damage_type_model, severity_model):
    """Predict damage type, severity and estimate repair cost"""
    # Transform for damage type model
    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor()
    ])

    # --- Prepare input for damage type model (PyTorch) ---
    image_type = Image.open(image_path).convert('RGB')
    image_type = transform(image_type).unsqueeze(0).to(DEVICE)

    # Damage Type Prediction
    with torch.no_grad():
        outputs_type = damage_type_model(image_type)
        _, predicted_type = torch.max(outputs_type, 1)
        damage_type = DAMAGE_TYPE_LABELS[predicted_type.item()]

    # --- Prepare input for severity model (TensorFlow) ---
    image_severity = Image.open(image_path).convert('RGB')
    image_severity = image_severity.resize(SEVERITY_IMAGE_SIZE)
    image_severity = np.array(image_severity) / 255.0
    image_severity = np.expand_dims(image_severity, axis=0)

    severity_pred = severity_model.predict(image_severity)
    severity_class = np.argmax(severity_pred, axis=1)[0]
    severity = SEVERITY_LABELS[severity_class]

    # Car age in years
    car_age_years = car_age_months / 12

    # Estimate cost
    estimated_cost = estimate_repair_cost(damage_type, severity, car_age_years)

    return {
        "damage_type": damage_type,
        "severity": severity,
        "car_age_months": car_age_months,
        "estimated_cost": estimated_cost
    } 