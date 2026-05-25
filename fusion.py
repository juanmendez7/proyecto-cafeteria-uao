import torch
import torch.nn as nn

from torchvision import transforms, models
from PIL import Image

from ultralytics import YOLO

import cv2

# ============================================
# CARGAR CNN
# ============================================

cnn_model = models.resnet18(pretrained=False)

cnn_model.fc = nn.Linear(
    cnn_model.fc.in_features,
    2
)

cnn_model.load_state_dict(
    torch.load("models/cafeteria_model.pth")
)

cnn_model.eval()

# ============================================
# TRANSFORMACIONES CNN
# ============================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

# ============================================
# CARGAR YOLO
# ============================================

yolo_model = YOLO("models/yolov8m.pt")

# ============================================
# CARGAR IMAGEN
# ============================================

image_path = "test_images/test2.jpg"

# Imagen OpenCV (YOLO)
frame = cv2.imread(image_path)

# Imagen PIL (CNN)
pil_image = Image.open(image_path)

# ============================================
# YOLO DETECCIÓN
# ============================================

results = yolo_model(
    frame,
    conf=0.16,
    classes=[0]
)

person_count = 0

for box in results[0].boxes:

    class_id = int(box.cls[0])

    # Clase 0 = persona
    if class_id == 0:
        person_count += 1

# Dibujar detecciones
annotated_frame = results[0].plot(
    line_width=5
)

# ============================================
# CALCULAR OCUPACIÓN
# ============================================

capacidad_maxima = 40

ocupacion = (
    person_count / capacidad_maxima
) * 100

ocupacion = min(ocupacion, 100)

# ============================================
# CNN CLASIFICACIÓN
# ============================================

cnn_input = transform(pil_image)

cnn_input = cnn_input.unsqueeze(0)

with torch.no_grad():

    outputs = cnn_model(cnn_input)

    predicted = torch.argmax(outputs, 1)

# ============================================
# CLASES CNN
# ============================================

classes = ["Llena", "Vacia"]

estado_cnn = classes[predicted.item()]

# ============================================
# CONFIANZA CNN
# ============================================

probabilities = torch.softmax(
    outputs,
    dim=1
)

confidence = probabilities[
    0
][predicted.item()].item()

# ============================================
# MOSTRAR RESULTADOS
# ============================================

cv2.putText(
    annotated_frame,
    f"Personas: {person_count}",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.putText(
    annotated_frame,
    f"Ocupacion: {ocupacion:.1f}%",
    (20, 80),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.putText(
    annotated_frame,
    f"Estado CNN: {estado_cnn}",
    (20, 120),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.putText(
    annotated_frame,
    f"Confianza CNN: {confidence*100:.1f}%",
    (20, 160),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

# ============================================
# REDIMENSIONAR
# ============================================

display_frame = cv2.resize(
    annotated_frame,
    (1280, 720)
)

# ============================================
# MOSTRAR VENTANA
# ============================================

cv2.imshow(
    "Sistema Inteligente Cafeteria",
    display_frame
)

cv2.waitKey(0)

cv2.destroyAllWindows()