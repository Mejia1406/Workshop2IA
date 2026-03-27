# Proyecto de Machine Learning — Introducción a la IA (2026-01)
**Universidad EAFIT**

## Equipo

| Nombre |
|--------|
| Samuel Moncada Mejía |
| Emily Cardona Castañeda |
| Mateo Sans |
| Jose Miguel Sánchez |

---

## Descripción general

Este repositorio contiene la solución a dos problemas de aprendizaje automático supervisado, cada uno abordado con un enfoque distinto según la naturaleza de la tarea: clasificación y regresión. Ambos notebooks siguen un flujo completo que va desde la carga y exploración de los datos hasta la evaluación final del modelo y una prueba con muestras nuevas.

---

## Problema 1 — Clasificación: Detección de Fatiga Muscular en Ciclismo

**Notebook:** `clasificacion.ipynb`

El objetivo de este problema es construir un clasificador binario capaz de distinguir entre una condición muscular **normal** y **desgaste muscular**, a partir de señales electromiográficas (EMG) registradas en 8 músculos durante sprints en bicicleta.

### Dataset

Se utiliza el dataset público `YominE/Muscle_Fatigue_Cycling`, disponible en Hugging Face. Las señales están muestreadas a 1000 Hz y la variable objetivo original se recodifica en dos clases: `0` (normal) y `1` (fatiga).

### Enfoque metodológico

Dado que los modelos tabulares no operan directamente sobre señales en crudo, el dataset original se transforma en ventanas de 1 segundo (1000 muestras), sobre las cuales se extraen características del dominio del tiempo (RMS, varianza, MAV, zero crossings, pendiente media) y del dominio de la frecuencia (potencia espectral total, frecuencia media, frecuencia mediana). Esto reduce el volumen de datos y hace el problema abordable con clasificadores clásicos.

### Modelos entrenados

Se entrenaron y compararon cinco modelos mediante búsqueda de hiperparámetros (GridSearchCV y RandomizedSearchCV con validación cruzada de 5 pliegues):

- k-Nearest Neighbors (kNN)
- Árbol de Decisión
- Random Forest
- Gradient Boosting
- Red Neuronal Profunda (DNN)

La selección del modelo final se basó en el F1-score sobre el conjunto de validación. La evaluación reporta accuracy, precision, recall y F1, y se analiza la presencia de overfitting o underfitting comparando las métricas entre train, validación y test.

---

## Problema 2 — Regresión: Estimación de Edad a partir de Imágenes Faciales

**Notebook:** `regresion.ipynb`

El objetivo de este problema es entrenar una Red Neuronal Convolucional (CNN) que, dada una imagen facial, estime la **edad de la persona** como un valor numérico continuo.

### Dataset

Se utiliza el dataset **UTKFace** (`arashnic/faces-age-detection-dataset`), disponible en Kaggle, que contiene más de 20 000 imágenes faciales. La edad de cada persona está codificada directamente en el nombre del archivo, lo que permite extraer el target de forma directa y confiable.

### Enfoque metodológico

Las imágenes se redimensionan a 128×128 píxeles y se normalizan al rango [-1, 1]. Durante el entrenamiento se aplica data augmentation (volteo horizontal, rotación leve, variación de brillo) para mejorar la generalización. La CNN propuesta sigue una arquitectura de 4 bloques convolucionales con Batch Normalization y MaxPooling, seguidos de 3 capas completamente conectadas que producen una única salida continua.

El entrenamiento usa la función de pérdida MAE (L1Loss), el optimizador Adam con regularización L2, y un scheduler ReduceLROnPlateau que reduce el learning rate cuando la pérdida de validación se estanca.

### Métricas de evaluación

El modelo final se evalúa con MAE (error absoluto medio en años), RMSE y R² sobre los conjuntos de entrenamiento, validación y test. Se incluye también un análisis del error por grupo de edad para identificar en qué rangos el modelo presenta mayor dificultad.

---

## Estructura del repositorio

```
├── clasificacion.ipynb   # Problema 1: clasificación de fatiga muscular
├── regresion.ipynb       # Problema 2: regresión de edad facial
└── README.md             # Este archivo
```

---

## Tecnologías utilizadas

- Python 3
- scikit-learn, pandas, numpy, scipy, seaborn, matplotlib
- TensorFlow / Keras (clasificación — DNN)
- PyTorch, torchvision (regresión — CNN)
- Hugging Face Datasets, KaggleHub
