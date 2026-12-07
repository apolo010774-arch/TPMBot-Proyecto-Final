# ============================================================
# TPMBot - Proyecto Final
# Archivo: app.py
# Interfaz web con Streamlit
# Autor: Apolinar Arguelles
# ============================================================

import streamlit as st
from PIL import Image

from agent import ejecutar_agente


# ============================================================
# 1. CONFIGURACIÓN DE LA PÁGINA
# ============================================================

st.set_page_config(
    page_title="TPMBot | Asistente Inteligente",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. ESTILOS
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #087E8B;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #64748B;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    .info-box {
        background-color: #E8F5F7;
        border-left: 5px solid #087E8B;
        padding: 15px;
        border-radius: 8px;
        color: #17324D;
    }

    .footer {
        text-align: center;
        color: #64748B;
        font-size: 0.85rem;
        margin-top: 35px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. ESTADO DE LA SESIÓN
# ============================================================

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

if "ultimo_resultado" not in st.session_state:
    st.session_state.ultimo_resultado = None


# ============================================================
# 4. PANEL LATERAL
# ============================================================

with st.sidebar:

    st.title("🤖 TPMBot")

    st.caption("Proyecto Final | Inteligencia Artificial")

    st.divider()

    st.subheader("Componentes")

    st.success("NLP: TF-IDF + SVM")
    st.success("Visión: ResNet50")
    st.success("Agente inteligente híbrido")

    st.divider()

    st.subheader("Funciones disponibles")

    st.markdown(
        """
        - Consultas sobre TPM
        - Mantenimiento preventivo
        - Mantenimiento autónomo
        - Inspecciones
        - Detección visual de anomalías
        - Recomendaciones de seguridad
        """
    )

    st.divider()

    if st.button(
        "🗑️ Limpiar conversación",
        use_container_width=True
    ):
        st.session_state.mensajes = []
        st.session_state.ultimo_resultado = None
        st.rerun()

    st.info(
        "TPMBot es un prototipo académico. "
        "No sustituye la evaluación de personal "
        "técnico autorizado."
    )


# ============================================================
# 5. ENCABEZADO
# ============================================================

st.markdown(
    '<div class="main-title">TPMBot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Asistente inteligente para mantenimiento industrial'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="info-box">
        Consulta información sobre TPM o carga una fotografía
        para identificar posibles anomalías en equipos.
        El agente combina los resultados de texto e imagen
        y proporciona recomendaciones preventivas.
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# ============================================================
# 6. PESTAÑAS PRINCIPALES
# ============================================================

tab_chat, tab_imagen, tab_resultados = st.tabs(
    [
        "💬 Chatbot TPM",
        "📷 Análisis de imágenes",
        "📊 Resultados",
    ]
)


# ============================================================
# 7. CHATBOT
# ============================================================

with tab_chat:

    st.subheader("Consulta con TPMBot")

    st.caption(
        "Escribe una pregunta sobre mantenimiento, "
        "seguridad o condiciones de equipos."
    )

    for mensaje in st.session_state.mensajes:

        with st.chat_message(mensaje["rol"]):
            st.write(mensaje["contenido"])

    consulta = st.chat_input(
        "Escribe tu pregunta sobre TPM..."
    )

    if consulta:

        st.session_state.mensajes.append(
            {
                "rol": "user",
                "contenido": consulta,
            }
        )

        with st.spinner("TPMBot está analizando tu consulta..."):

            try:

                resultado = ejecutar_agente(
                    texto=consulta
                )

                respuesta = resultado["respuesta"]

                st.session_state.ultimo_resultado = resultado

            except Exception as error:

                respuesta = (
                    "No fue posible procesar la consulta. "
                    "Verifica que los modelos estén disponibles."
                )

                st.error(f"Detalle técnico: {error}")

        st.session_state.mensajes.append(
            {
                "rol": "assistant",
                "contenido": respuesta,
            }
        )

        st.rerun()


# ============================================================
# 8. ANÁLISIS DE IMÁGENES
# ============================================================

with tab_imagen:

    st.subheader("Análisis visual de equipos")

    st.write(
        "Carga una fotografía para identificar posibles "
        "fugas, corrosión, desgaste o condición normal."
    )

    archivo_imagen = st.file_uploader(
        "Selecciona una fotografía",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        key="imagen_equipo",
    )

    consulta_imagen = st.text_area(
        "Describe la condición del equipo",
        value="",
        placeholder="Ejemplo: Tengo una fuga de aceite en mi máquina",
        height=100,
    )

    if archivo_imagen is not None:

        try:

            imagen_pil = Image.open(archivo_imagen).convert("RGB")

            st.image(
                imagen_pil,
                caption="Fotografía seleccionada",
                use_container_width=True,
            )

        except Exception:

            imagen_pil = None

            st.error(
                "No se pudo abrir la imagen. "
                "Selecciona un archivo válido."
            )

        if imagen_pil is not None:

            if st.button(
                "🔍 Analizar imagen",
                type="primary",
                use_container_width=True,
            ):

                with st.spinner(
                    "ResNet50 está analizando la fotografía..."
                ):

                    try:

                        resultado = ejecutar_agente(
                            texto=consulta_imagen,
                            imagen=imagen_pil,
                        )

                        st.session_state.ultimo_resultado = resultado

                        vision = resultado["vision"]
                        seguridad = resultado["seguridad"]

                        st.success("Análisis completado")

                        col1, col2 = st.columns(2)

                        with col1:

                            st.metric(
                                "Condición identificada",
                                vision["nombre_visible"],
                            )

                        with col2:

                            st.metric(
                                "Confianza visual",
                                f'{vision["confianza_porcentaje"]:.2f}%',
                            )

                        st.subheader("Interpretación de TPMBot")

                        st.write(resultado["respuesta"])

                        if seguridad["revision_humana"]:

                            st.warning(
                                "Se recomienda revisión por "
                                "personal autorizado."
                            )

                        else:

                            st.info(
                                "Resultado informativo. "
                                "La clasificación no garantiza "
                                "que el equipo esté libre de fallas."
                            )

                    except Exception as error:

                        st.error(
                            "No fue posible completar "
                            "el análisis visual."
                        )

                        st.error(f"Detalle técnico: {error}")


# ============================================================
# 9. RESULTADOS DE LA ÚLTIMA CONSULTA
# ============================================================

with tab_resultados:

    st.subheader("Resultados del análisis")

    resultado = st.session_state.ultimo_resultado

    if resultado is None:

        st.info(
            "Todavía no hay resultados. "
            "Realiza una consulta o analiza una imagen."
        )

    else:

        st.markdown("### Clasificación textual")

        nlp = resultado["nlp"]

        st.write(
            "**Consulta:**",
            resultado["consulta"]
        )

        st.write(
            "**Texto procesado:**",
            nlp["texto_procesado"]
        )

        st.write(
            "**Intención identificada:**",
            nlp["intencion"]
        )

        st.divider()

        vision = resultado["vision"]

        if vision is not None:

            st.markdown("### Clasificación visual")

            st.metric(
                "Condición",
                vision["nombre_visible"],
            )

            st.metric(
                "Confianza",
                f'{vision["confianza_porcentaje"]:.2f}%',
            )

            st.markdown("#### Probabilidades por categoría")

            probabilidades = vision["probabilidades"]

            for clase, probabilidad in probabilidades.items():

                st.write(
                    f"{clase}: {probabilidad * 100:.2f}%"
                )

                st.progress(
                    min(max(float(probabilidad), 0.0), 1.0)
                )

        else:

            st.info(
                "Esta consulta no incluyó una fotografía."
            )

        st.divider()

        st.markdown("### Evaluación del agente")

        seguridad = resultado["seguridad"]

        st.write(
            "**Nivel:**",
            seguridad["nivel"]
        )

        st.write(
            "**Motivo:**",
            seguridad["motivo"]
        )

        st.write(
            "**Revisión humana:**",
            "Sí" if seguridad["revision_humana"] else "No"
        )

        st.divider()

        st.markdown("### Respuesta de TPMBot")

        st.write(resultado["respuesta"])


# ============================================================
# 10. PIE DE PÁGINA
# ============================================================

st.markdown(
    """
    <div class="footer">
        TPMBot | Proyecto Final de Inteligencia Artificial<br>
        Apolinar Arguelles | Prototipo académico
    </div>
    """,
    unsafe_allow_html=True
)