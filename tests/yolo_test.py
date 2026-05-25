from ultralytics import YOLO
import cv2

# ============================================
# CARGAR MODELO YOLO
# ============================================

model = YOLO("yolov8m.pt")

# ============================================
# CARGAR IMAGEN
# ============================================

image = cv2.imread("test1.jpg")

# ============================================
# DETECCIÓN
# ============================================

results = model(
    image,
    conf=0.15
)

# ============================================
# CONTAR PERSONAS
# ============================================

person_count = 0

for box in results[0].boxes:

    class_id = int(box.cls[0])

    # Clase 0 = persona
    if class_id == 0:
        person_count += 1

# ============================================
# DIBUJAR RESULTADOS
# ============================================

annotated_image = results[0].plot()

# Mostrar contador
cv2.putText(
    annotated_image,
    f"Personas: {person_count}",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

# ============================================
# MOSTRAR IMAGEN
# ============================================

cv2.imshow(
    "YOLO Personas",
    annotated_image
)

cv2.waitKey(0)

cv2.destroyAllWindows()