# ============================================================
# TPMBot - Proyecto Final
# Archivo: vision_model.py
# Clasificador visual ResNet50 V2
# Autor: Apolinar Arguelles
# ============================================================

from pathlib import Path
from functools import lru_cache
from io import BytesIO

import json
import os
import hashlib

import numpy as np
import requests
import tensorflow as tf

from PIL import Image, UnidentifiedImageError


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODELOS_DIR = BASE_DIR / "models"

RUTA_MODELO = (
    MODELOS_DIR / "tpmbot_modelo_visual_v2.keras"
)

RUTA_CLASES = (
    MODELOS_DIR / "clases_imagen_v2.json"
)

URL_MODELO = (
    "https://github.com/apolo010774-arch/"
    "TPMBot-Proyecto-Final/releases/download/"
    "v1.0.0/tpmbot_modelo_visual_v2.keras"
)

TAMANO_IMAGEN = (224, 224)

# Tamaño máximo de imagen de entrada: 10 MB
MAX_IMAGEN_BYTES = 10 * 1024 * 1024

# SHA-256 del modelo publicado en GitHub Releases.
# Se puede configurar mediante la variable de entorno.
MODELO_SHA256 = os.getenv(
    "TPMBOT_MODEL_SHA256",
    "47ad8edfccd229558ed48619dc20a6c04b886decbd7c146f911a6e2bb705debd"
).strip().lower()

CLASES_ESPERADAS = [
    "fuga",
    "corrosion",
    "desgaste_dano",
    "condicion_normal"
]

NOMBRES_VISIBLES = {
    "fuga": "Fuga",
    "corrosion": "Corrosión",
    "desgaste_dano": "Desgaste/daño",
    "condicion_normal": "Condición normal"
}


# ============================================================
# 2. CARGAR LAS CLASES
# ============================================================

@lru_cache(maxsize=1)
def cargar_clases():
    """
    Lee el orden de las clases utilizado
    durante el entrenamiento de ResNet50 V2.
    """

    if not RUTA_CLASES.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {RUTA_CLASES}"
        )

    with open(
        RUTA_CLASES,
        "r",
        encoding="utf-8"
    ) as archivo:

        configuracion = json.load(archivo)

    clases = configuracion.get("orden_modelo")

    if clases != CLASES_ESPERADAS:
        raise ValueError(
            "El orden de las clases no coincide "
            "con el modelo ResNet50 V2."
        )

    return clases


# ============================================================
# 3. VERIFICAR INTEGRIDAD DEL MODELO
# ============================================================

def calcular_sha256(ruta):
    """
    Calcula el hash SHA-256 de un archivo.
    """

    sha256 = hashlib.sha256()

    with open(ruta, "rb") as archivo:

        for bloque in iter(
            lambda: archivo.read(1024 * 1024),
            b""
        ):
            sha256.update(bloque)

    return sha256.hexdigest()


def verificar_modelo(ruta):
    """
    Comprueba que el archivo exista y
    verifica su SHA-256 cuando está configurado.
    """

    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {ruta}"
        )

    if ruta.stat().st_size < 1024 * 1024:
        raise ValueError(
            "El archivo del modelo es demasiado pequeño."
        )

    if MODELO_SHA256:

        hash_actual = calcular_sha256(ruta)

        if hash_actual != MODELO_SHA256:
            raise ValueError(
                "El SHA-256 del modelo no coincide "
                "con el archivo publicado."
            )

    return True


# ============================================================
# 4. DESCARGAR MODELO DESDE GITHUB
# ============================================================

def descargar_modelo_visual():
    """
    Descarga ResNet50 V2 desde GitHub Releases
    cuando el archivo no existe localmente.

    Utiliza un archivo temporal para evitar
    conservar descargas incompletas.
    """

    if RUTA_MODELO.exists():

        verificar_modelo(RUTA_MODELO)

        print("Modelo visual encontrado localmente.")

        return RUTA_MODELO

    print("Descargando ResNet50 V2 desde GitHub Releases...")

    MODELOS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_temporal = (
        MODELOS_DIR / "tpmbot_modelo_visual_v2.download"
    )

    try:

        with requests.get(
            URL_MODELO,
            stream=True,
            timeout=(15, 120),
            allow_redirects=True
        ) as respuesta:

            respuesta.raise_for_status()

            with open(ruta_temporal, "wb") as archivo:

                for bloque in respuesta.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if bloque:
                        archivo.write(bloque)

        verificar_modelo(ruta_temporal)

        os.replace(
            ruta_temporal,
            RUTA_MODELO
        )

        print("Modelo descargado correctamente.")

        return RUTA_MODELO

    except Exception:

        ruta_temporal.unlink(
            missing_ok=True
        )

        raise


# ============================================================
# 5. CARGAR MODELO RESNET50 V2
# ============================================================

@lru_cache(maxsize=1)
def cargar_modelo_visual():
    """
    Carga el modelo entrenado de ResNet50 V2.

    Si no existe localmente, lo descarga
    desde GitHub Releases.
    """

    if not RUTA_MODELO.exists():

        descargar_modelo_visual()

    verificar_modelo(RUTA_MODELO)

    print("Cargando modelo ResNet50 V2...")

    modelo = tf.keras.models.load_model(
        RUTA_MODELO,
        compile=False
    )

    clases = cargar_clases()

    if modelo.output_shape[-1] != len(clases):

        raise ValueError(
            "El número de salidas del modelo "
            "no coincide con las clases."
        )

    print("Modelo ResNet50 V2 cargado correctamente.")

    return modelo


# ============================================================
# 6. PREPROCESAMIENTO DE IMÁGENES
# ============================================================

def preparar_imagen(imagen):
    """
    Recibe:
        - Ruta de archivo
        - Bytes
        - Imagen PIL

    Devuelve:
        Tensor NumPy con dimensiones
        (1, 224, 224, 3).

    IMPORTANTE:
    ResNet50 V2 ya contiene preprocess_input
    dentro de su arquitectura.

    Por lo tanto, NO se aplica nuevamente aquí.
    """

    if isinstance(imagen, (str, Path)):

        ruta = Path(imagen)

        if not ruta.exists():
            raise FileNotFoundError(
                f"No se encontró la imagen: {ruta}"
            )

        if ruta.stat().st_size > MAX_IMAGEN_BYTES:
            raise ValueError(
                "La imagen supera el límite de 10 MB."
            )

        with Image.open(ruta) as original:
            imagen_pil = original.convert("RGB")

    elif isinstance(imagen, bytes):

        if len(imagen) > MAX_IMAGEN_BYTES:
            raise ValueError(
                "La imagen supera el límite de 10 MB."
            )

        with Image.open(BytesIO(imagen)) as original:
            imagen_pil = original.convert("RGB")

    elif isinstance(imagen, Image.Image):

        imagen_pil = imagen.convert("RGB")

    else:

        raise TypeError(
            "La imagen debe ser una ruta, "
            "bytes o una imagen PIL."
        )

    imagen_pil = imagen_pil.resize(
        TAMANO_IMAGEN,
        Image.Resampling.BILINEAR
    )

    matriz = np.asarray(
        imagen_pil,
        dtype=np.float32
    )

    # No aplicar preprocess_input aquí.
    # El modelo ya realiza ese procesamiento.

    lote = np.expand_dims(
        matriz,
        axis=0
    )

    return lote


# ============================================================
# 7. CLASIFICAR IMAGEN
# ============================================================

def clasificar_imagen(imagen):
    """
    Analiza una imagen y devuelve:

    - Clase identificada
    - Nombre visible
    - Confianza
    - Confianza porcentual
    - Probabilidades de las cuatro categorías
    """

    modelo = cargar_modelo_visual()

    clases = cargar_clases()

    lote = preparar_imagen(imagen)

    predicciones = modelo.predict(
        lote,
        verbose=0
    )[0]

    if len(predicciones) != len(clases):

        raise ValueError(
            "La salida del modelo no coincide "
            "con las categorías configuradas."
        )

    if not np.all(np.isfinite(predicciones)):

        raise ValueError(
            "El modelo devolvió probabilidades inválidas."
        )

    indice = int(
        np.argmax(predicciones)
    )

    clase = clases[indice]

    confianza = float(
        predicciones[indice]
    )

    probabilidades = {
        clases[i]: round(
            float(predicciones[i]),
            4
        )
        for i in range(len(clases))
    }

    resultado = {
        "clase": clase,
        "nombre_visible": NOMBRES_VISIBLES.get(
            clase,
            clase
        ),
        "confianza": round(
            confianza,
            4
        ),
        "confianza_porcentaje": round(
            confianza * 100,
            2
        ),
        "probabilidades": probabilidades
    }

    return resultado


# ============================================================
# 8. PRUEBA LOCAL
# ============================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       TPMBot - Modelo Visual V2")
    print("====================================\n")

    print("Clases disponibles:")

    for clase in cargar_clases():
        print("-", clase)

    print("\nVerificando modelo...")

    modelo = cargar_modelo_visual()

    print("\nEntrada:", modelo.input_shape)

    print("Salida:", modelo.output_shape)

    print("\nComponente visual listo.")

    ruta_prueba = (
        BASE_DIR / "assets" / "prueba_fuga.jpg"
    )

    if ruta_prueba.exists():

        print("\nEjecutando prueba visual...")

        resultado = clasificar_imagen(
            ruta_prueba
        )

        print("\nResultado:")

        print(
            "Clase:",
            resultado["nombre_visible"]
        )

        print(
            "Confianza:",
            resultado["confianza_porcentaje"],
            "%"
        )

        print("\nProbabilidades:")

        for clase, probabilidad in (
            resultado["probabilidades"].items()
        ):

            print(
                f"{clase}: {probabilidad * 100:.2f}%"
            )

    else:

        print(
            "\nNo se encontró una imagen de prueba."
        )

    print("\nPrueba finalizada.")