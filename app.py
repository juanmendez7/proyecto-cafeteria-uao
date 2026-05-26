import streamlit as st

import torch
import torch.nn as nn

from torchvision import transforms, models
from PIL import Image

from ultralytics import YOLO

import cv2
import numpy as np

# ============================================
# CONFIGURACIÓN PÁGINA
# ============================================

st.set_page_config(
    page_title="Sistema Cafeteria UAO",
    layout="wide"
)

# ============================================
# ESTILOS CSS
# ============================================

st.markdown("""
<style>

.main {
    background-color: #f5f5f5;
}

h1 {
    color: #8B0000;
    text-align: center;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    border-left: 8px solid #8B0000;
    margin-bottom: 20px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
}

.metric-title {
    font-size: 20px;
    color: #555;
}

.metric-value {
    font-size: 35px;
    font-weight: bold;
    color: #8B0000;
}

</style>
""", unsafe_allow_html=True)

# ============================================
# TÍTULO
# ============================================

st.title(
    "Sistema Inteligente de Monitoreo Cafetería UAO"
)

st.markdown("---")

# ============================================
# CARGAR CNN
# ============================================

cnn_model = models.resnet18(
    pretrained=False
)

cnn_model.fc = nn.Sequential(

    nn.Dropout(0.5),

    nn.Linear(
        cnn_model.fc.in_features,
        2
    )
)
cnn_model.load_state_dict(
    torch.load(
        "models/cafeteria_model.pth",
        map_location=torch.device("cpu")
    )
)

cnn_model.eval()

# ============================================
# TRANSFORMACIONES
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

yolo_model = YOLO(
    "models/yolov8m.pt"
)

# ============================================
# SUBIR IMAGEN
# ============================================

uploaded_file = st.file_uploader(
    "Sube una imagen de la cafetería",
    type=["jpg", "jpeg", "png"]
)

# ============================================
# PROCESAMIENTO
# ============================================

if uploaded_file is not None:

    # PIL
    pil_image = Image.open(
        uploaded_file
    ).convert("RGB")

    # OpenCV
    frame = np.array(pil_image)

    frame = cv2.cvtColor(
        frame,
        cv2.COLOR_RGB2BGR
    )

    # ========================================
    # YOLO
    # ========================================

    results = yolo_model(
        frame,
        conf=0.16,
        classes=[0]
    )

    person_count = 0

    for box in results[0].boxes:

        class_id = int(box.cls[0])

        if class_id == 0:
            person_count += 1

    annotated_frame = results[0].plot(
        line_width=5
    )

    # ========================================
    # OCUPACIÓN
    # ========================================

    capacidad_maxima = 40

    ocupacion = (
        person_count / capacidad_maxima
    ) * 100

    ocupacion = min(
        ocupacion,
        100
    )

    # ========================================
    # CNN
    # ========================================

    cnn_input = transform(
        pil_image
    )

    cnn_input = cnn_input.unsqueeze(0)

    with torch.no_grad():

        outputs = cnn_model(
            cnn_input
        )

        predicted = torch.argmax(
            outputs,
            1
        )

    classes = ["Llena", "Vacia"]

    estado_cnn = classes[
        predicted.item()
    ]

    # ========================================
    # DECISIÓN FINAL
    # ========================================

    if ocupacion >= 50:

        estado_final = "Llena"

    else:

        estado_final = "Vacia"

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    confidence = probabilities[
        0
    ][predicted.item()].item()

    # ========================================
    # COLUMNAS
    # ========================================

    col1, col2 = st.columns([2, 1])

    # ========================================
    # IMAGEN IZQUIERDA
    # ========================================

    with col1:

        st.subheader("Resultado Visual")

        annotated_frame = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            annotated_frame,
            use_container_width=True
        )

    # ========================================
    # PANEL DERECHO
    # ========================================

    with col2:

        st.subheader("Resultados")

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Personas Detectadas
            </div>
            <div class="metric-value">
                {person_count}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Ocupación Estimada
            </div>
            <div class="metric-value">
                {ocupacion:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Estado CNN
            </div>
            <div class="metric-value">
                {estado_cnn}
            </div>
        </div>
        """, unsafe_allow_html=True)


        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Estado Final
            </div>
            <div class="metric-value">
                {estado_final}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
                Confianza CNN
            </div>
            <div class="metric-value">
                {confidence*100:.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)
