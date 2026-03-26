# train_and_save_model.py

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader

# Import model + device + classes
from model_def import SimpleCNN, device, classes

# -------------------------
# 1. TRANSFORMS
# -------------------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# -------------------------
# 2. LOAD CIFAR-10 SAFELY
# -------------------------
trainset = CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

trainloader = DataLoader(trainset, batch_size=64, shuffle=True)

# -------------------------
# 3. MODEL + LOSS + OPTIM
# -------------------------
model = SimpleCNN(num_classes=len(classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------------------------
# 4. TRAINING LOOP
# -------------------------
num_epochs = 15
for epoch in range(num_epochs):
    running_loss = 0
    correct = 0
    total = 0

    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {running_loss/len(trainloader):.4f} - Accuracy: {100*correct/total:.2f}%")

# -------------------------
# 5. SAVE MODEL
# -------------------------
torch.save(model.state_dict(), "image_classifier.pth")
print("✅ Model saved successfully as image_classifier.pth")