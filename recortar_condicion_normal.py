from pathlib import Path
from PIL import Image

# ==================================================
# CONFIGURACIÓN
# ==================================================

IMAGEN_COLLAGE = "collage_condicion_normal.png"

CARPETA_SALIDA = Path("dataset_visual_v2/condicion_normal")

COLUMNAS = 8
FILAS = 5

CANTIDAD_IMAGENES = 38
NUMERO_INICIAL = 13

# ==================================================
# RECORTAR COLLAGE
# ==================================================

def procesar_collage():

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    with Image.open(IMAGEN_COLLAGE) as imagen:

        imagen = imagen.convert("RGB")

        ancho, alto = imagen.size

        contador = 0

        for fila in range(FILAS):

            for columna in range(COLUMNAS):

                if contador >= CANTIDAD_IMAGENES:
                    break

                izquierda = round(
                    columna * ancho / COLUMNAS
                )

                derecha = round(
                    (columna + 1) * ancho / COLUMNAS
                )

                superior = round(
                    fila * alto / FILAS
                )

                inferior = round(
                    (fila + 1) * alto / FILAS
                )

                recorte = imagen.crop(
                    (
                        izquierda,
                        superior,
                        derecha,
                        inferior
                    )
                )

                numero = NUMERO_INICIAL + contador

                nombre = f"condicion_normal_{numero:02d}.jpg"

                destino = CARPETA_SALIDA / nombre

                if destino.exists():
                    raise FileExistsError(
                        f"El archivo ya existe: {destino}"
                    )

                recorte.save(
                    destino,
                    format="JPEG",
                    quality=95
                )

                contador += 1

    print("Recorte completado correctamente.")
    print(f"Imágenes creadas: {contador}")
    print(f"Carpeta: {CARPETA_SALIDA}")


# ==================================================
# EJECUTAR
# ==================================================

if __name__ == "__main__":
    procesar_collage()