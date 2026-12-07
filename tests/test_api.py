# ============================================================
# TPMBot - Proyecto Final
# Archivo: tests/test_api.py
# Pruebas automatizadas de Flask
# Autor: Apolinar Arguelles
# ============================================================

import sys
from pathlib import Path
from io import BytesIO
from unittest.mock import patch

import pytest

# Permitir importar api.py desde la carpeta principal
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from api import app


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

@pytest.fixture
def cliente():
    app.config["TESTING"] = True

    with app.test_client() as cliente:
        yield cliente


# ============================================================
# 2. VERIFICAR API
# ============================================================

def test_health(cliente):

    respuesta = cliente.get("/health")

    assert respuesta.status_code == 200

    datos = respuesta.get_json()

    assert datos["status"] == "ok"
    assert datos["application"] == "TPMBot"


# ============================================================
# 3. CLASIFICACIÓN TEXTUAL
# ============================================================

def test_clasificacion_textual(cliente):

    respuesta = cliente.post(
        "/predict/text",
        json={
            "texto": "Tengo una fuga de aceite"
        }
    )

    assert respuesta.status_code == 200

    datos = respuesta.get_json()

    assert datos["nlp"]["intencion"] == "anomalia_fuga"

    assert datos["vision"] is None


# ============================================================
# 4. CONSULTA VACÍA
# ============================================================

def test_consulta_vacia(cliente):

    respuesta = cliente.post(
        "/predict/text",
        json={
            "texto": ""
        }
    )

    assert respuesta.status_code == 400


# ============================================================
# 5. JSON INVÁLIDO
# ============================================================

def test_json_invalido(cliente):

    respuesta = cliente.post(
        "/predict/text",
        data="contenido invalido",
        content_type="application/json"
    )

    assert respuesta.status_code == 400


# ============================================================
# 6. ANÁLISIS MULTIMODAL REAL
# ============================================================

def test_multimodal(cliente):

    ruta_imagen = BASE_DIR / "assets" / "prueba_fuga.jpg"

    assert ruta_imagen.exists(), (
        "No se encontró assets/prueba_fuga.jpg"
    )

    with open(ruta_imagen, "rb") as imagen:

        respuesta = cliente.post(
            "/predict/multimodal",
            data={
                "texto": "Tengo una fuga de aceite",
                "imagen": (
                    imagen,
                    "prueba_fuga.jpg"
                )
            },
            content_type="multipart/form-data"
        )

    assert respuesta.status_code == 200

    datos = respuesta.get_json()

    assert datos["nlp"]["intencion"] == "anomalia_fuga"

    assert datos["vision"]["clase"] in [
        "fuga",
        "corrosion",
        "desgaste_dano",
        "condicion_normal"
    ]

    assert 0 <= datos["vision"]["confianza"] <= 1

    assert datos["seguridad"]["revision_humana"] is True


# ============================================================
# 7. IMAGEN NO PROPORCIONADA
# ============================================================

def test_imagen_faltante(cliente):

    respuesta = cliente.post(
        "/predict/multimodal",
        data={
            "texto": "Analiza esta imagen"
        }
    )

    assert respuesta.status_code == 400


# ============================================================
# 8. IMAGEN INVÁLIDA
# ============================================================

def test_imagen_invalida(cliente):

    respuesta = cliente.post(
        "/predict/multimodal",
        data={
            "texto": "Analiza esta imagen",
            "imagen": (
                BytesIO(b"archivo no valido"),
                "imagen.jpg"
            )
        },
        content_type="multipart/form-data"
    )

    assert respuesta.status_code == 400


# ============================================================
# 9. ARCHIVO DEMASIADO GRANDE
# ============================================================

def test_archivo_grande(cliente):

    contenido = BytesIO(
        b"x" * (11 * 1024 * 1024)
    )

    respuesta = cliente.post(
        "/predict/multimodal",
        data={
            "texto": "Analiza esta imagen",
            "imagen": (
                contenido,
                "imagen.jpg"
            )
        },
        content_type="multipart/form-data"
    )

    assert respuesta.status_code == 413


# ============================================================
# 10. DISCREPANCIA TEXTO-IMAGEN
# ============================================================

def test_discrepancia_multimodal(cliente):

    resultado_simulado = {
        "consulta": "Tengo una fuga de aceite",
        "nlp": {
            "intencion": "anomalia_fuga",
            "estado": "ok"
        },
        "vision": {
            "clase": "condicion_normal",
            "confianza": 0.68
        },
        "seguridad": {
            "nivel": "revision",
            "revision_humana": True,
            "motivo": "Texto e imagen no coinciden."
        },
        "respuesta": "Solicita revisión humana."
    }

    with patch(
        "api.ejecutar_agente",
        return_value=resultado_simulado
    ):

        respuesta = cliente.post(
            "/predict/multimodal",
            data={
                "texto": "Tengo una fuga de aceite",
                "imagen": (
                    BytesIO(b"imagen simulada"),
                    "imagen.jpg"
                )
            },
            content_type="multipart/form-data"
        )

        # La API debe rechazar imágenes inválidas,
        # incluso si el agente está simulado.
        assert respuesta.status_code == 400