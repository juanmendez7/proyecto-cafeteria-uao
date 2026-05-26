import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ============================================
# TRANSFORMACIONES
# ============================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

# ============================================
# DATASET
# ============================================

dataset = datasets.ImageFolder(
    root="dataset",
    transform=transform
)

print(dataset.class_to_idx)

dataloader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

# ============================================
# MODELO
# ============================================

model = models.resnet18(pretrained=True)

# Cambiar última capa
model.fc = nn.Sequential(

    nn.Dropout(0.5),

    nn.Linear(
        model.fc.in_features,
        2
    )
)

# ============================================
# CONFIGURACIÓN
# ============================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

# ============================================
# ENTRENAMIENTO
# ============================================

epochs = 20

for epoch in range(epochs):

    running_loss = 0.0

    for images, labels in dataloader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss:.4f}")

# ============================================
# GUARDAR MODELO
# ============================================

torch.save(
    model.state_dict(),
    "models/cafeteria_model.pth"
)

print("\nModelo guardado correctamente.")

#Epoch [1/20] - Loss: 10.4860
#Epoch [2/20] - Loss: 7.0701
#Epoch [3/20] - Loss: 3.3498
#Epoch [4/20] - Loss: 4.6351
#Epoch [5/20] - Loss: 2.0210
#Epoch [6/20] - Loss: 2.4951
#Epoch [7/20] - Loss: 1.8862
#Epoch [8/20] - Loss: 2.6641
#Epoch [9/20] - Loss: 2.1587
#Epoch [10/20] - Loss: 2.0972
#Epoch [11/20] - Loss: 2.7317
#Epoch [12/20] - Loss: 2.6269
#Epoch [13/20] - Loss: 1.7497
#Epoch [14/20] - Loss: 1.1791
#Epoch [15/20] - Loss: 1.2019
#Epoch [16/20] - Loss: 0.8644
#Epoch [17/20] - Loss: 3.8915
#Epoch [18/20] - Loss: 1.6289
#Epoch [19/20] - Loss: 1.3761
#Epoch [20/20] - Loss: 0.8565
