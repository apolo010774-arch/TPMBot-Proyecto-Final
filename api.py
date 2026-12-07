# ============================================================
# TPMBot - Proyecto Final
# Archivo: api.py
# API REST con Flask
# Autor: Apolinar Arguelles
# ============================================================

from flask import Flask, request, jsonify
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from agent import ejecutar_agente

app = Flask(__name__)

# Tamaño máximo de solicitud: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ============================================================
# 1. ESTADO DE LA API
# ============================================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "application": "TPMBot",
        "version": "2.0"
    }), 200


# ============================================================
# 2. CLASIFICACIÓN TEXTUAL
# ============================================================

@app.route("/predict/text", methods=["POST"])
def predict_text():

    datos = request.get_json(silent=True)

    if not isinstance(datos, dict):
        return jsonify({
            "error": "Se requiere un JSON válido."
        }), 400

    texto = datos.get("texto", "")

    if not isinstance(texto, str) or not texto.strip():
        return jsonify({
            "error": "Debes proporcionar una consulta."
        }), 400

    try:
        resultado = ejecutar_agente(texto=texto)

        return jsonify(resultado), 200

    except Exception:
        app.logger.exception("Error en clasificación textual")
        return jsonify({
            "error": "No fue posible procesar la consulta."
        }), 500


# ============================================================
# 3. CLASIFICACIÓN MULTIMODAL
# ============================================================

@app.route("/predict/multimodal", methods=["POST"])
def predict_multimodal():

    texto = request.form.get("texto", "")

    if not texto.strip():
        return jsonify({
            "error": "Debes proporcionar una descripción."
        }), 400

    if "imagen" not in request.files:
        return jsonify({
            "error": "No se recibió una imagen."
        }), 400

    archivo = request.files["imagen"]

    if not archivo.filename:
        return jsonify({
            "error": "No se seleccionó ningún archivo."
        }), 400

    if not archivo.filename.lower().endswith(
        (".jpg", ".jpeg", ".png")
    ):
        return jsonify({
            "error": "Formato no permitido. Usa JPG o PNG."
        }), 400

    try:
        contenido = archivo.read()

        if not contenido:
            return jsonify({
                "error": "La imagen está vacía."
            }), 400

        with Image.open(BytesIO(contenido)) as img:
            if img.format not in ("JPEG", "PNG"):
                return jsonify({
                    "error": "El archivo no es una imagen JPG o PNG válida."
                }), 400

            imagen = img.convert("RGB")

        resultado = ejecutar_agente(
            texto=texto,
            imagen=imagen
        )

        return jsonify(resultado), 200

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({
            "error": "No se pudo interpretar la imagen."
        }), 400

    except Exception:
        app.logger.exception("Error en análisis multimodal")
        return jsonify({
            "error": "No fue posible completar el análisis."
        }), 500


# ============================================================
# 4. MANEJO DE ERRORES
# ============================================================

@app.errorhandler(413)
def archivo_demasiado_grande(error):
    return jsonify({
        "error": "El archivo supera el límite de 10 MB."
    }), 413


# ============================================================
# 5. EJECUTAR SERVIDOR
# ============================================================

if __name__ == "__main__":

    print("Iniciando API TPMBot...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )