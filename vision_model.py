# ============================================================
# TPMBot - Proyecto Final
# Archivo: vision_model.py
# Clasificador visual de condiciones de mantenimiento
# Autor: Apolinar Arguelles
# ============================================================

from pathlib import Path
from functools import lru_cache
from io import BytesIO
import json

import numpy as np
import tensorflow as tf
from PIL import Image


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RUTA_MODELO = BASE_DIR / "models" / "tpmbot_modelo_visual_v2.keras"
RUTA_CLASES = BASE_DIR / "models" / "clases_imagen.json"

TAMANO_IMAGEN = (224, 224)

NOMBRES_VISIBLES = {
    "fuga": "Fuga",
    "corrosion": "Corrosión",
    "desgaste_dano": "Desgaste/daño",
    "condicion_normal": "Condición normal",
}


# ============================================================
# 2. CARGAR CLASES
# ============================================================

@lru_cache(maxsize=1)
def cargar_clases():

    if not RUTA_CLASES.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {RUTA_CLASES}"
        )

    with open(RUTA_CLASES, "r", encoding="utf-8") as archivo:
        configuracion = json.load(archivo)

    clases = configuracion["orden_modelo"]

    if len(clases) != 4:
        raise ValueError("Se esperaban cuatro clases visuales.")

    if len(set(clases)) != len(clases):
        raise ValueError("Hay clases duplicadas.")

    return clases


# ============================================================
# 3. CARGAR MODELO RESNET50
# ============================================================

@lru_cache(maxsize=1)
def cargar_modelo_visual():

    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {RUTA_MODELO}"
        )

    modelo = tf.keras.models.load_model(
        RUTA_MODELO,
        compile=False
    )

    if modelo.output_shape[-1] != len(cargar_clases()):
        raise ValueError(
            "El número de salidas no coincide con las clases."
        )

    return modelo


# ============================================================
# 4. PREPROCESAMIENTO DE IMAGEN
# ============================================================

def preparar_imagen(imagen):
    """
    Recibe una ruta, bytes o imagen PIL.
    Convierte a RGB y redimensiona a 224x224.

    IMPORTANTE:
    El modelo de Colab debe recibir exactamente
    el mismo preprocesamiento que durante
    su entrenamiento.
    """

    if isinstance(imagen, (str, Path)):
        with Image.open(imagen) as original:
            imagen_pil = original.convert("RGB")

    elif isinstance(imagen, bytes):
        with Image.open(BytesIO(imagen)) as original:
            imagen_pil = original.convert("RGB")

    elif isinstance(imagen, Image.Image):
        imagen_pil = imagen.convert("RGB")

    else:
        raise TypeError(
            "La imagen debe ser una ruta, bytes o imagen PIL."
        )

    imagen_pil = imagen_pil.resize(
        TAMANO_IMAGEN,
        Image.Resampling.BILINEAR
    )

    matriz = np.asarray(
        imagen_pil,
        dtype=np.float32
    )

    # ResNet50 incluye una función de preprocesamiento.
    # Enviamos los valores RGB originales (0 a 255)
    lote = np.expand_dims(matriz, axis=0)

    return lote


# ============================================================
# 5. CLASIFICACIÓN VISUAL
# ============================================================

def clasificar_imagen(imagen):

    modelo = cargar_modelo_visual()
    clases = cargar_clases()

    lote = preparar_imagen(imagen)

    predicciones = modelo.predict(
        lote,
        verbose=0
    )[0]

    if len(predicciones) != len(clases):
        raise ValueError(
            "La salida del modelo no coincide con las clases."
        )

    indice = int(np.argmax(predicciones))

    clase = clases[indice]

    confianza = float(predicciones[indice])

    probabilidades = {
        clases[i]: round(float(predicciones[i]), 4)
        for i in range(len(clases))
    }

    return {
        "clase": clase,
        "nombre_visible": NOMBRES_VISIBLES.get(clase, clase),
        "confianza": round(confianza, 4),
        "confianza_porcentaje": round(confianza * 100, 2),
        "probabilidades": probabilidades,
    }


# ============================================================
# 6. PRUEBA LOCAL
# =======================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       TPMBot - Modelo Visual")
    print("====================================\n")

    print("Clases:", cargar_clases())

    modelo = cargar_modelo_visual()

    print("Modelo cargado correctamente.")
    print("Entrada:", modelo.input_shape)
    print("Salida:", modelo.output_shape)

    print("\nComponente visual listo.")