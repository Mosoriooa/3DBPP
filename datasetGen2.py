import pandas as pd
import random

DESTINOS = [
    "Chimbote",
    "Trujillo",
    "Chiclayo",
    "Piura",
    "Sullana",
    "Talara"
]

TIPOS = [
    "caja_pequena",
    "caja_mediana",
    "caja_grande",
    "pallet",
    "carga_industrial"
]

def generate_item(i):

    tipo = random.choices(
        TIPOS,
        weights=[25, 40, 20, 10, 5],  # distribucion mas realista
        k=1
    )[0]

    orientation_fixed = 0
    stackable = 1

    # -----------------------------
    # CAJAS PEQUEÑAS
    # -----------------------------
    if tipo == "caja_pequena":

        width = random.randint(20,40)
        height = random.randint(15,40)
        depth = random.randint(20,45)

        weight = random.uniform(2,12)

        fragility = random.uniform(0.6,1.0)

    # -----------------------------
    # CAJAS MEDIANAS
    # -----------------------------
    elif tipo == "caja_mediana":

        width = random.randint(40,65)
        height = random.randint(30,60)
        depth = random.randint(40,70)

        weight = random.uniform(10,35)

        fragility = random.uniform(0.4,0.8)

    # -----------------------------
    # CAJAS GRANDES
    # -----------------------------
    elif tipo == "caja_grande":

        width = random.randint(60,100)
        height = random.randint(50,100)
        depth = random.randint(60,110)

        weight = random.uniform(30,120)

        fragility = random.uniform(0.2,0.6)

    # -----------------------------
    # PALLETS
    # -----------------------------
    elif tipo == "pallet":

        width = random.randint(100,125)
        height = random.randint(20,50)
        depth = random.randint(100,140)

        weight = random.uniform(80,500)

        fragility = random.uniform(0.0,0.3)

        orientation_fixed = 1
        stackable = 0

    # -----------------------------
    # CARGA INDUSTRIAL PESADA
    # -----------------------------
    else:

        width = random.randint(100,220)
        height = random.randint(100,220)
        depth = random.randint(80,160)

        weight = random.uniform(300,1800)

        fragility = random.uniform(0.0,0.2)

        orientation_fixed = 1
        stackable = 0

    # -----------------------------
    # PRIORIDAD DE DESCARGA
    # -----------------------------

    destino = random.choice(DESTINOS)

    prioridad_descarga = {
        "Chimbote": 1,
        "Trujillo": 2,
        "Chiclayo": 3,
        "Piura": 4,
        "Sullana": 5,
        "Talara": 6
    }[destino]

    return {

        "id": i,

        "tipo": tipo,

        "width": round(width,2),   # cm
        "height": round(height,2),
        "depth": round(depth,2),

        "volume_cm3": round(width * height * depth,2),

        "weight": round(weight,2), # kg

        "fragility": round(fragility,2),

        "destination": destino,

        "unloading_priority": prioridad_descarga,

        "stackable": stackable,

        "orientation_fixed": orientation_fixed
    }


def generate_dataset(n=200):

    data = [generate_item(i) for i in range(n)]

    return pd.DataFrame(data)


df = generate_dataset(200)

df.to_csv(
    r"D:\Universidad\TESIS\dataset_estiba2.csv",
    index=False
)

print(df.head())