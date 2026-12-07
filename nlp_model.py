# ============================================================
# TPMBot - Proyecto Final
# Archivo: nlp_model.py
# Clasificador de intenciones con TF-IDF + SVM
# Autor: Apolinar Arguelles
# ============================================================

from pathlib import Path
from functools import lru_cache
import re
import unicodedata
import warnings

import joblib
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RUTA_MODELO = (
    BASE_DIR / "models" / "tpmbot_modelo_texto.joblib"
)

tokenizador = RegexpTokenizer(r"[a-z0-9ñ]+")
stemmer = SnowballStemmer("spanish")

PALABRAS_A_CONSERVAR = {
    "no",
    "sin",
    "que",
    "como",
    "cuando",
    "donde",
    "cual",
}

# Lista de respaldo utilizada en el proyecto original.
STOPWORDS_RESPALDO = {
    "a", "al", "algo", "algunas", "algunos",
    "ante", "antes", "con", "contra",
    "de", "del", "desde", "durante",
    "e", "el", "ella", "ellas", "ellos",
    "en", "entre", "era", "erais", "eran",
    "es", "esa", "esas", "ese", "eso",
    "esos", "esta", "estaba", "estaban",
    "estado", "estas", "este", "esto",
    "estos", "fue", "ha", "han", "hasta",
    "hay", "la", "las", "le", "les",
    "lo", "los", "mas", "me", "mi",
    "mis", "mucho", "muy", "o", "os",
    "otra", "otras", "otro", "otros",
    "para", "pero", "por", "porque",
    "que", "se", "sea", "ser", "si",
    "sin", "sobre", "su", "sus",
    "tambien", "te", "tiene", "tienen",
    "tu", "tus", "un", "una", "uno",
    "unos", "y", "ya",
}


# ============================================================
# 2. STOPWORDS
# ============================================================

def cargar_stopwords():

    try:
        palabras = set(stopwords.words("spanish"))

    except LookupError:

        warnings.warn(
            "No se encontró el corpus stopwords de NLTK. "
            "Se utilizará la lista de respaldo. "
            "Para reproducir el entrenamiento original, "
            "instala el corpus stopwords."
        )

        palabras = STOPWORDS_RESPALDO.copy()

    return palabras - PALABRAS_A_CONSERVAR


STOPWORDS_ES = cargar_stopwords()


# ============================================================
# 3. NORMALIZACIÓN
# ============================================================

def normalizar_texto(texto):
    """
    Convierte el texto a minúsculas,
    elimina acentos, signos y espacios repetidos.
    """

    texto = str(texto).lower().strip()

    texto = unicodedata.normalize("NFD", texto)

    texto = "".join(
        caracter
        for caracter in texto
        if unicodedata.category(caracter) != "Mn"
    )

    texto = re.sub(
        r"[^a-z0-9ñ\s]",
        " ",
        texto
    )

    texto = re.sub(
        r"\s+",
        " ",
        texto
    ).strip()

    return texto


# ============================================================
# 4. TOKENIZACIÓN
# ============================================================

def tokenizar_texto(texto_normalizado):
    """
    Divide el texto en tokens.
    """

    return tokenizador.tokenize(texto_normalizado)


# ============================================================
# 5. ELIMINACIÓN DE STOPWORDS
# ============================================================

def eliminar_stopwords(tokens):
    """
    Elimina palabras frecuentes con poco
    valor discriminativo.
    """

    return [
        token
        for token in tokens
        if token not in STOPWORDS_ES
        and len(token) > 1
    ]


# ============================================================
# 6. STEMMING
# ============================================================

def aplicar_stemming(tokens):
    """
    Reduce variantes morfológicas utilizando
    SnowballStemmer en español.
    """

    return [
        stemmer.stem(token)
        for token in tokens
    ]


# ============================================================
# 7. PIPELINE DE PREPROCESAMIENTO
# ============================================================

def preprocesar_texto(texto):
    """
    Aplica el mismo orden de procesamiento
    utilizado durante el entrenamiento en Colab.
    """

    normalizado = normalizar_texto(texto)

    tokens = tokenizar_texto(normalizado)

    sin_stopwords = eliminar_stopwords(tokens)

    stems = aplicar_stemming(sin_stopwords)

    return " ".join(stems)


# ============================================================
# 8. CARGAR MODELO ENTRENADO
# ============================================================

@lru_cache(maxsize=1)
def cargar_modelo_texto():
    """
    Carga el pipeline TF-IDF + SVM.
    """

    if not RUTA_MODELO.exists():

        raise FileNotFoundError(
            f"No se encontró el modelo: {RUTA_MODELO}"
        )

    # Cargar únicamente modelos de origen confiable.
    modelo = joblib.load(RUTA_MODELO)

    return modelo


# ============================================================
# 9. CLASIFICAR INTENCIÓN
# ============================================================

def clasificar_intencion(texto):
    """
    Recibe una consulta en español y devuelve
    la intención identificada por el modelo.
    """

    if not isinstance(texto, str) or not texto.strip():

        return {
            "texto_original": texto,
            "texto_procesado": "",
            "intencion": "entrada_vacia",
            "estado": "error",
        }

    texto_procesado = preprocesar_texto(texto)

    if not texto_procesado:

        return {
            "texto_original": texto,
            "texto_procesado": "",
            "intencion": "no_identificada",
            "estado": "revision",
        }

    modelo = cargar_modelo_texto()

    prediccion = modelo.predict(
        [texto_procesado]
    )[0]

    return {
        "texto_original": texto,
        "texto_procesado": texto_procesado,
        "intencion": str(prediccion),
        "estado": "ok",
    }


# ============================================================
# 10. LISTAR INTENCIONES
# ============================================================

def obtener_intenciones():
    """
    Devuelve las intenciones disponibles.
    """

    modelo = cargar_modelo_texto()

    return list(modelo.classes_)


# ============================================================
# 11. PRUEBAS LOCALES
# ============================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       TPMBot - Modelo NLP")
    print("====================================\n")

    preguntas = [
        "Hola",
        "¿Qué es TPM?",
        "Tengo una fuga de aceite",
        "La máquina presenta vibraciones",
        "¿Cómo realizo una inspección?",
        "Adiós",
    ]

    for pregunta in preguntas:

        resultado = clasificar_intencion(pregunta)

        print("Pregunta:", resultado["texto_original"])

        print(
            "Texto procesado:",
            resultado["texto_procesado"]
        )

        print(
            "Intención:",
            resultado["intencion"]
        )

        print("------------------------------------")

    print("\nIntenciones disponibles:")

    for intencion in obtener_intenciones():

        print("-", intencion)