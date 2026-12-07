# ============================================================
# TPMBot - Proyecto Final
# Entrenamiento ResNet50 V2
# Autor: Apolinar Arguelles
# ============================================================

from pathlib import Path
import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset_visual_v2"
MODELOS_DIR = BASE_DIR / "models"
RESULTADOS_DIR = BASE_DIR / "results"

MODELOS_DIR.mkdir(exist_ok=True)
RESULTADOS_DIR.mkdir(exist_ok=True)

RUTA_MODELO_V2 = (
    MODELOS_DIR / "tpmbot_modelo_visual_v2.keras"
)

CLASES = [
    "fuga",
    "corrosion",
    "desgaste_dano",
    "condicion_normal"
]

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
SEED = 42
EPOCAS = 20

tf.keras.utils.set_random_seed(SEED)


# ============================================================
# 2. VALIDAR DATASET
# ============================================================

print("\nVerificando dataset TPMBot V2...")

for clase in CLASES:

    carpeta = DATASET_DIR / clase

    if not carpeta.exists():
        raise FileNotFoundError(
            f"No existe la carpeta: {carpeta}"
        )

    imagenes = list(carpeta.glob("*.jpg"))

    print(f"{clase}: {len(imagenes)} imágenes")

    if len(imagenes) < 12:
        raise ValueError(
            f"Imágenes insuficientes en {clase}"
        )


# ============================================================
# 3. CARGAR ENTRENAMIENTO Y VALIDACIÓN
# ============================================================

train_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASES,
    label_mode="int"
)

val_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASES,
    label_mode="int"
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)


# ============================================================
# 4. AUMENTO DE DATOS
# ============================================================

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10)
])


# ============================================================
# 5. MODELO RESNET50
# ============================================================

print("\nPreparando ResNet50 V2...")

base_model = keras.applications.ResNet50(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)

base_model.trainable = False

inputs = keras.Input(
    shape=(224, 224, 3)
)

x = data_augmentation(inputs)

# Preprocesamiento dentro del modelo.
x = keras.applications.resnet50.preprocess_input(x)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.35)(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.20)(x)

outputs = layers.Dense(
    len(CLASES),
    activation="softmax"
)(x)

modelo = keras.Model(
    inputs,
    outputs,
    name="TPMBot_ResNet50_V2"
)


# ============================================================
# 6. COMPILAR
# ============================================================

modelo.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 7. CALLBACKS
# ============================================================

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    keras.callbacks.ModelCheckpoint(
        filepath=str(RUTA_MODELO_V2),
        monitor="val_loss",
        save_best_only=True
    )
]


# ============================================================
# 8. ENTRENAMIENTO
# ============================================================

print("\nIniciando entrenamiento TPMBot V2...")

historial = modelo.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCAS,
    callbacks=callbacks
)


# ============================================================
# 9. EVALUACIÓN INTERNA
# ============================================================

print("\nEvaluando modelo V2...")

loss, accuracy = modelo.evaluate(
    val_ds,
    verbose=1
)

print(f"Loss validación: {loss:.4f}")
print(f"Accuracy validación: {accuracy:.4f}")


# ============================================================
# 10. GUARDAR MODELO Y CLASES
# ============================================================

modelo.save(RUTA_MODELO_V2)

RUTA_CLASES_V2 = (
    MODELOS_DIR / "clases_imagen_v2.json"
)

with open(
    RUTA_CLASES_V2,
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        {
            "orden_modelo": CLASES
        },
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("\nModelo V2 guardado correctamente.")


# ============================================================
# 11. GRÁFICAS DE ENTRENAMIENTO
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    historial.history["accuracy"],
    label="Entrenamiento"
)

plt.plot(
    historial.history["val_accuracy"],
    label="Validación"
)

plt.title("Accuracy ResNet50 V2")
plt.xlabel("Época")
plt.ylabel("Accuracy")
plt.legend()


plt.subplot(1, 2, 2)

plt.plot(
    historial.history["loss"],
    label="Entrenamiento"
)

plt.plot(
    historial.history["val_loss"],
    label="Validación"
)

plt.title("Loss ResNet50 V2")
plt.xlabel("Época")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

RUTA_GRAFICA = (
    RESULTADOS_DIR / "entrenamiento_resnet50_v2.png"
)

plt.savefig(
    RUTA_GRAFICA,
    dpi=150
)

plt.close()


# ============================================================
# 12. RESUMEN
# ============================================================

print("\n====================================")
print("       TPMBot ResNet50 V2")
print("====================================")

print("Modelo:", RUTA_MODELO_V2)
print("Clases:", CLASES)

print(
    f"Accuracy validación: {accuracy * 100:.2f}%"
)

print("Gráfica:", RUTA_GRAFICA)

print("\nEntrenamiento finalizado.")