# Sistema Inteligente de Monitoreo de Cafetería UAO

Proyecto de Procesamiento Digital de Imágenes enfocado en el monitoreo inteligente del flujo de personas en la cafetería de la Universidad Autónoma de Occidente (UAO).

El sistema utiliza:

- YOLOv8 para detección y conteo de personas.
- ResNet18 para clasificación de ocupación de la cafetería.
- Streamlit para la interfaz web interactiva.

---

# Características

- Detección de personas en imágenes.
- Conteo automático de personas.
- Estimación de ocupación.
- Clasificación inteligente:
  - Llena
  - Vacía
- Visualización interactiva de resultados.

---

# Estructura del Proyecto

```text
proyecto_cafeteria/
│
├── dataset/
│   ├── Llena/
│   └── Vacia/
│
├── models/
│   ├── cafeteria_model.pth
│   └── yolov8m.pt
│
├── test_images/
│
├── tests/
│   ├── predict.py
│   └── yolo_test.py
│
├── app.py
├── fusion.py
├── train.py
├── requirements.txt
├── README.md
```

---

# Dataset

El dataset utilizado para entrenar el modelo no está incluido en este repositorio debido a su tamaño.

Puedes descargarlo desde Google Drive:

https://drive.google.com/drive/folders/1LmHIVNqyDhgAexvcqmCRd946dgiug2ln?usp=sharing

El dataset contiene:

- Clase **Llena** (~200 imágenes)
- Clase **Vacia** (~200 imágenes)

---

# Requisitos Previos

Antes de ejecutar el proyecto asegúrate de tener:

- Python 3.10 o superior
- Git instalado

Verificar instalación:

```bash
python --version
pip --version
```

---

# Instalación

## 1. Clonar el repositorio

```bash
git clone <URL_DEL_REPOSITORIO>
cd proyecto_cafeteria
```

---

## 2. Crear entorno virtual

```bash
python -m venv venv
```

---

## 3. Activar entorno virtual

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

---

## 4. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

# Ejecución del Proyecto

## Ejecutar aplicación Streamlit

```bash
streamlit run app.py
```

Luego abre el enlace que aparece en terminal (normalmente http://localhost:8501).

---

# Uso del Sistema

1. Ejecuta la aplicación con Streamlit
2. Abre la interfaz en el navegador
3. Sube una imagen de la cafetería
4. El sistema mostrará:
   - Personas detectadas (YOLO)
   - Ocupación estimada (%)
   - Estado de la cafetería (CNN)
   - Confianza del modelo
5. Se visualizará la imagen con detecciones

---

# Tecnologías Utilizadas

- Python
- PyTorch
- Torchvision
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- NumPy

---

# Notas Importantes

- El dataset NO está incluido en el repositorio por tamaño
- El modelo `.pth` debe estar en la carpeta `/models`
- YOLO usa el modelo preentrenado `yolov8m.pt`

---

# Autores

- Juan Esteban Méndez Tobar - 2210385
- Nicolás Donneys Alvarado - 2211348
- Bryan Andres Peñaranda Soto - 2215928
- Juan Manuel Santos Gallego - 2210308