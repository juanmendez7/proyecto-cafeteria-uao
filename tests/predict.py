import torch
import torch.nn as nn

from torchvision import transforms, models
from PIL import Image

# ============================================
# TRANSFORMACIONES
# ============================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ============================================
# CARGAR MODELO
# ============================================

model = models.resnet18(pretrained=False)

model.fc = nn.Linear(
    model.fc.in_features,
    2
)

model.load_state_dict(
    torch.load("cafeteria_model.pth")
)

model.eval()

# ============================================
# CARGAR IMAGEN
# ============================================

image = Image.open("test3.jpg")

image = transform(image)

image = image.unsqueeze(0)

# ============================================
# PREDICCIÓN
# ============================================

with torch.no_grad():

    outputs = model(image)

    predicted = torch.argmax(outputs, 1)

# ============================================
# CLASES
# ============================================

classes = ["Llena", "Vacia"]

print("\nPredicción:")

print(classes[predicted.item()])