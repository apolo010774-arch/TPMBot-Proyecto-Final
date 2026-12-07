from pathlib import Path
from PIL import Image

CARPETA = Path("dataset_visual_v2")

CLASES = [
    "fuga",
    "corrosion",
    "desgaste_dano",
    "condicion_normal"
]

total = 0
errores = []

for clase in CLASES:

    carpeta_clase = CARPETA / clase

    imagenes = list(carpeta_clase.glob("*.jpg"))

    print(f"{clase}: {len(imagenes)} imagenes")

    total += len(imagenes)

    for archivo in imagenes:

        try:
            with Image.open(archivo) as imagen:
                imagen.verify()

        except Exception as error:
            errores.append(f"{archivo}: {error}")

print("\n========== RESULTADOS ==========")

print(f"Total de imagenes: {total}")
print(f"Archivos con errores: {len(errores)}")

if errores:
    for error in errores:
        print(error)
else:
    print("Todas las imagenes son validas")