# TPMBot - Proyecto Final

**Autor:** Apolinar Arguelles

## Descripción

TPMBot es una aplicación web inteligente para apoyar
consultas de mantenimiento industrial mediante
procesamiento de lenguaje natural y visión artificial.

El proyecto integra tres componentes:

1. Clasificador de intenciones con TF-IDF y SVM.
2. Clasificador visual ResNet50 V2.
3. Agente inteligente híbrido con reglas de seguridad.

## Tecnologías

- Python 3.11
- Streamlit
- Flask
- TensorFlow / Keras
- scikit-learn
- NLTK
- ResNet50

## Funcionalidades

- Chatbot con 20 intenciones.
- Clasificación de imágenes en cuatro categorías:
  - Fuga
  - Corrosión
  - Desgaste/daño
  - Condición normal
- Integración multimodal.
- Recomendaciones de mantenimiento.
- Escalamiento a revisión humana.
- API REST.

## Estructura principal

- app.py: interfaz Streamlit.
- api.py: API Flask.
- agent.py: agente inteligente.
- nlp_model.py: clasificador textual.
- vision_model.py: clasificador visual.
- models/: modelos entrenados.
- data/: conjuntos de datos.
- tests/: pruebas automatizadas.
- results/: resultados del proyecto.

## Ejecución local

Crear y activar un entorno Python 3.11.

Instalar dependencias:

    python -m pip install -r requirements.txt

Iniciar Streamlit:

    python -m streamlit run app.py

Iniciar Flask en otra terminal:

    python api.py

## API REST

GET /health

POST /predict/text

POST /predict/multimodal

## Pruebas

Ejecutar:

    python -m pytest tests/test_api.py -v

Resultado local registrado:

9 pruebas aprobadas de 9 ejecutadas.

## Resultados preliminares

ResNet50 V1:
- Accuracy de prueba: 50%.

ResNet50 V2:
- Accuracy de validación interna: 85%.
- Reconocimiento de la fotografía de fuga: correcto.

Estas métricas corresponden a evaluaciones diferentes
y no representan una comparación directa.

## Limitaciones

El dataset visual contiene 200 imágenes sintéticas.

Se requieren fotografías reales e independientes
para evaluar la capacidad de generalización.

TPMBot no sustituye inspecciones técnicas,
procedimientos de seguridad ni decisiones
de personal autorizado.

## Despliegue

La publicación pública está pendiente.

Los modelos entrenados no se incluyen directamente
en el repositorio debido a su tamaño.

Será necesario configurar su distribución antes
del despliegue.