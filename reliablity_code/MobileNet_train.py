import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import numpy as np
from PIL import Image

data_dir = # Add your dataset to here
batch_size = 32
num_workers = 4
num_classes = 3
split_ratio = 0.8   # 80% train, 20% val
seed        = 42


train_tfm = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(p=0.0),
    transforms.RandomVerticalFlip(p=0.0),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tfm = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

full_dataset = datasets.ImageFolder(data_dir, transform=None)
num_samples  = len(full_dataset)
indices      = torch.randperm(num_samples, generator=torch.Generator().manual_seed(seed))


train_size = int(split_ratio * num_samples)
val_size   = num_samples - train_size

train_idx, val_idx = indices[:train_size], indices[train_size:]


train_dataset = Subset(
    datasets.ImageFolder(data_dir, transform=train_tfm),
    train_idx.tolist()
)
val_dataset = Subset(
    datasets.ImageFolder(data_dir, transform=val_tfm),
    val_idx.tolist()
)

train_loader = DataLoader(train_dataset,
                          batch_size=batch_size,
                          shuffle=True,
                          num_workers=num_workers)
val_loader   = DataLoader(val_dataset,
                          batch_size=batch_size,
                          shuffle=False,
                          num_workers=num_workers)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = models.mobilenet_v2(pretrained=True)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
epochs    = 5000

best_val_loss = float('inf')
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    running_correct = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        running_correct += (outputs.argmax(1) == labels).sum().item()
    train_loss = running_loss / train_size
    train_acc  = running_correct / train_size

    model.eval()
    val_running_loss = 0.0
    val_running_correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            val_running_loss += loss.item() * imgs.size(0)
            val_running_correct += (outputs.argmax(1) == labels).sum().item()
    val_loss = val_running_loss / val_size
    val_acc  = val_running_correct / val_size

    print(
        f"Epoch {epoch+1}/{epochs} — "
        f"Train loss: {train_loss:.4f}, acc: {train_acc:.4f} | "
        f"Val loss: {val_loss:.4f}, acc: {val_acc:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_mobilenet_v2.pt")

torch.save(model.state_dict(), "MobileNet_last.pt")