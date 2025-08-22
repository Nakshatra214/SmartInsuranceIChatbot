import os
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

from model_training import CNNModel, transform_type, write_model_pointer


def train_damage_type(csv_path: str, images_folder: str, num_epochs: int = 20, device: str | torch.device = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")
    if not os.path.exists(images_folder):
        raise FileNotFoundError(f"Images folder not found at: {images_folder}")

    df = pd.read_csv(csv_path)
    if len(df) == 0:
        raise ValueError("The damage type dataset is empty. Please check your CSV file.")

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

    class ImageDataset(Dataset):
        def __init__(self, dataframe, image_folder, transform=None):
            self.data = dataframe
            self.image_folder = image_folder
            self.transform = transform

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            row = self.data.iloc[index]
            image_path = os.path.join(self.image_folder, row['filename'])
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
            image = Image.open(image_path).convert('RGB')
            label = int(row['label']) - 1
            if self.transform:
                image = self.transform(image)
            return image, label

    train_dataset = ImageDataset(train_df, images_folder, transform=transform_type)
    val_dataset = ImageDataset(val_df, images_folder, transform=transform_type)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = CNNModel(num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Training Damage Type Model...")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}")

    # Simple validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Validation Accuracy (Damage Type): {100 * correct / total:.2f}%")

    save_path = 'damage_type_model.pth'
    torch.save(model.state_dict(), save_path)
    return save_path


def train_severity(severity_data_path: str, num_epochs: int = 20, device: str | torch.device = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(severity_data_path):
        print(f"Warning: Severity data directory not found at: {severity_data_path}")
        print("Creating a simple severity model with random weights...")
        model = CNNModel(num_classes=3).to(device)
        save_path = 'severity_model.pth'
        torch.save(model.state_dict(), save_path)
        return save_path

    def create_severity_dataset(data_path):
        images = []
        labels = []
        severity_folders = {
            '01-minor': 0,
            '02-moderate': 1,
            '03-severe': 2
        }
        for folder, label in severity_folders.items():
            folder_path = os.path.join(data_path, folder)
            if os.path.exists(folder_path):
                for img_name in os.listdir(folder_path):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        images.append(os.path.join(folder_path, img_name))
                        labels.append(label)
        return pd.DataFrame({'filename': images, 'label': labels})

    df = create_severity_dataset(severity_data_path)
    if len(df) == 0:
        print("Warning: No severity images found. Creating a simple severity model with random weights...")
        model = CNNModel(num_classes=3).to(device)
        save_path = 'severity_model.pth'
        torch.save(model.state_dict(), save_path)
        return save_path

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

    class SeverityDataset(Dataset):
        def __init__(self, dataframe, transform=None):
            self.data = dataframe
            self.transform = transform

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            row = self.data.iloc[index]
            image = Image.open(row['filename']).convert('RGB')
            label = row['label']
            if self.transform:
                image = self.transform(image)
            return image, label

    train_dataset = SeverityDataset(train_df, transform=transform_type)
    val_dataset = SeverityDataset(val_df, transform=transform_type)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = CNNModel(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    print("Training Severity Model...")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}")

    # Simple validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Validation Accuracy (Severity): {100 * correct / total:.2f}%")

    save_path = 'severity_model.pth'
    torch.save(model.state_dict(), save_path)
    return save_path


if __name__ == "__main__":
    # Update these paths for your environment
    damage_csv = r'C:\Users\Nilima Gautam\Desktop\Project\training and testing\train\train\train.csv'
    damage_images = r'C:\Users\Nilima Gautam\Desktop\Project\training and testing\train\train\images'
    severity_data = r'C:\Users\Nilima Gautam\Desktop\Project\test\data3a\training'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    damage_model_path = train_damage_type(damage_csv, damage_images, num_epochs=20, device=device)
    severity_model_path = train_severity(severity_data, num_epochs=20, device=device)

    write_model_pointer(damage_model_path, severity_model_path)
    print("Saved model pointer to model_pointer.json") 