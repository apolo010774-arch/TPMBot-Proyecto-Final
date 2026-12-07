# ============================================================
# TPMBot - Proyecto Final
# Archivo: agent.py
# Agente inteligente híbrido para mantenimiento TPM
# Autor: Apolinar Arguelles
# ============================================================

from nlp_model import clasificar_intencion
from vision_model import clasificar_imagen


# ============================================================
# 1. CONFIGURACIÓN DEL AGENTE
# ============================================================

UMBRAL_CONFIANZA_VISUAL = 0.75

CLASES_ANOMALIA = {
    "fuga",
    "corrosion",
    "desgaste_dano",
}

INTENCIONES_ANOMALIA = {
    "anomalia_fuga",
    "anomalia_ruido",
    "anomalia_temperatura",
    "anomalia_vibracion",
}

# Relación entre intención textual y condición visual.
# Solo algunas intenciones tienen equivalencia directa.

RELACION_INTENCION_IMAGEN = {
    "anomalia_fuga": "fuga",
}


# ============================================================
# 2. BASE DE CONOCIMIENTO TPM
# ============================================================

RESPUESTAS_TPM = {

    "saludo":
        "Hola, soy TPMBot. Puedo ayudarte con consultas "
        "de mantenimiento, inspecciones y análisis de imágenes.",

    "despedida":
        "Hasta luego. Recuerda registrar cualquier anomalía "
        "detectada en los equipos.",

    "definicion_tpm":
        "TPM significa Total Productive Maintenance. "
        "Es una metodología enfocada en mejorar la "
        "disponibilidad y confiabilidad de los equipos.",

    "objetivo_tpm":
        "El objetivo de TPM es reducir pérdidas, "
        "prevenir fallas y mejorar la eficiencia de los equipos.",

    "mantenimiento_autonomo":
        "El mantenimiento autónomo incluye actividades "
        "autorizadas de limpieza, inspección y detección "
        "temprana de anomalías.",

    "mantenimiento_preventivo":
        "El mantenimiento preventivo consiste en realizar "
        "inspecciones y actividades programadas para "
        "reducir la probabilidad de fallas.",

    "mantenimiento_correctivo":
        "El mantenimiento correctivo se realiza cuando "
        "se identifica una falla que requiere reparación.",

    "inspeccion":
        "Durante una inspección se deben revisar las "
        "condiciones visibles del equipo, fugas, corrosión, "
        "ruidos anormales y otros puntos establecidos "
        "en el procedimiento autorizado.",

    "lubricacion":
        "La lubricación debe realizarse siguiendo "
        "las especificaciones del fabricante y los "
        "procedimientos autorizados.",

    "oee":
        "OEE significa Overall Equipment Effectiveness. "
        "Evalúa disponibilidad, rendimiento y calidad.",

    "5s":
        "Las 5S permiten mejorar la organización, "
        "limpieza y control del área de trabajo.",

    "seguridad":
        "Antes de intervenir un equipo, sigue los "
        "procedimientos de seguridad y bloqueo de "
        "energías peligrosas aplicables.",

    "anomalia_fuga":
        "Una posible fuga debe registrarse y reportarse "
        "al personal de mantenimiento.",

    "anomalia_ruido":
        "Un ruido anormal puede indicar una condición "
        "que requiere inspección técnica.",

    "anomalia_temperatura":
        "Una temperatura fuera de lo normal debe "
        "verificarse mediante los métodos autorizados.",

    "anomalia_vibracion":
        "Una vibración anormal puede indicar desgaste, "
        "desalineación u otra condición que requiere revisión.",

    "paro_maquina":
        "Si el equipo presenta una condición insegura, "
        "sigue el procedimiento de paro y escalamiento "
        "establecido por la planta.",

    "reporte_anomalia":
        "Registra la ubicación, equipo, fecha, descripción "
        "de la anomalía y evidencia disponible.",

    "analizar_imagen":
        "Puedes proporcionar una fotografía para analizar "
        "posibles condiciones anormales del equipo.",

    "ayuda":
        "Puedo responder preguntas de TPM, mantenimiento, "
        "inspecciones, seguridad y analizar fotografías.",

}


# ============================================================
# 3. RECOMENDACIONES VISUALES
# ============================================================

RECOMENDACIONES_VISUALES = {

    "fuga":
        "Se identificó una posible fuga. Registra la "
        "ubicación, el tipo de fluido si se conoce y "
        "reporta la condición al personal autorizado.",

    "corrosion":
        "Se identificó posible corrosión. Registra "
        "la ubicación y solicita una evaluación "
        "del componente afectado.",

    "desgaste_dano":
        "Se identificó posible desgaste o daño físico. "
        "Solicita una inspección técnica antes de "
        "realizar cualquier intervención.",

    "condicion_normal":
        "No se identificó una anomalía visual predominante. "
        "Esto no confirma que el equipo esté libre de fallas.",

}


# ============================================================
# 4. EVALUACIÓN DE SEGURIDAD
# ============================================================

def evaluar_seguridad(resultado_texto, resultado_visual):

    """
    Evalúa la coincidencia entre texto e imagen.

    No autoriza reparaciones ni determina que un
    equipo es seguro basándose únicamente en IA.
    """

    if resultado_visual is None:

        return {
            "nivel": "informativo",
            "revision_humana": False,
            "motivo": "No se proporcionó imagen.",
        }

    intencion = resultado_texto["intencion"]
    clase = resultado_visual["clase"]
    confianza = resultado_visual["confianza"]

    if intencion in INTENCIONES_ANOMALIA:

        clase_esperada = RELACION_INTENCION_IMAGEN.get(
            intencion
        )

        if clase_esperada and clase != clase_esperada:

            return {
                "nivel": "revision",
                "revision_humana": True,
                "motivo":
                    "La consulta reporta una anomalía, "
                    "pero la clasificación visual no coincide.",
            }

        return {
            "nivel": "precaucion",
            "revision_humana": True,
            "motivo":
                "El usuario reporta una posible anomalía.",
        }

    if confianza < UMBRAL_CONFIANZA_VISUAL:

        return {
            "nivel": "revision",
            "revision_humana": True,
            "motivo":
                "La confianza visual es inferior al umbral "
                "definido para el prototipo.",
        }

    if clase in CLASES_ANOMALIA:

        return {
            "nivel": "precaucion",
            "revision_humana": True,
            "motivo":
                "El clasificador visual detectó "
                "una posible anomalía.",
        }

    return {
        "nivel": "informativo",
        "revision_humana": False,
        "motivo":
            "No se detectó una anomalía predominante. "
            "La clasificación no garantiza seguridad.",
    }


# ============================================================
# 5. GENERAR RESPUESTA DEL AGENTE
# ============================================================

def generar_respuesta(resultado_texto, resultado_visual=None):

    intencion = resultado_texto["intencion"]

    respuesta = RESPUESTAS_TPM.get(
        intencion,
        "No pude identificar claramente la consulta. "
        "Por favor, proporciona más información."
    )

    seguridad = evaluar_seguridad(
        resultado_texto,
        resultado_visual
    )

    if resultado_visual is not None:

        clase = resultado_visual["clase"]
        confianza = resultado_visual["confianza_porcentaje"]

        recomendacion = RECOMENDACIONES_VISUALES.get(
            clase,
            "Se requiere una revisión adicional."
        )

        respuesta += (
            f"\n\nResultado visual: "
            f"{resultado_visual['nombre_visible']} "
            f"({confianza:.2f}% de confianza)."
        )

        respuesta += f"\n\n{recomendacion}"

    if seguridad["revision_humana"]:

        respuesta += (
            "\n\nRecomendación de seguridad: "
            "solicita validación del personal autorizado "
            "antes de tomar decisiones sobre el equipo."
        )

    return respuesta, seguridad


# ============================================================
# 6. AGENTE MULTIMODAL
# ============================================================

def ejecutar_agente(texto, imagen=None):

    """
    Integra NLP, visión artificial y reglas de decisión.

    Parámetros:
        texto: consulta del usuario.
        imagen: ruta, bytes o imagen PIL (opcional).

    Retorna:
        Resultados del análisis multimodal.
    """

    resultado_texto = clasificar_intencion(texto)

    resultado_visual = None

    if imagen is not None:

        resultado_visual = clasificar_imagen(imagen)

    respuesta, seguridad = generar_respuesta(
        resultado_texto,
        resultado_visual
    )

    return {
        "consulta": texto,
        "nlp": resultado_texto,
        "vision": resultado_visual,
        "seguridad": seguridad,
        "respuesta": respuesta,
    }


# ============================================================
# 7. PRUEBA LOCAL
# ============================================================

if __name__ == "__main__":

    print("\n====================================")
    print("       TPMBot - Agente Inteligente")
    print("====================================\n")

    consulta = "Tengo una fuga de aceite"

    imagen = "assets/prueba_fuga.jpg"

    resultado = ejecutar_agente(
        consulta,
        imagen
    )

    print("Consulta:", resultado["consulta"])

    print("\nIntención:")
    print(resultado["nlp"]["intencion"])

    print("\nResultado visual:")
    print(resultado["vision"])

    print("\nEvaluación de seguridad:")
    print(resultado["seguridad"])

    print("\nRespuesta TPMBot:")
    print(resultado["respuesta"])