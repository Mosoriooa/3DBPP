import pandas as pd
from tqdm import tqdm

# =============================
# CARGA DE DATOS
# =============================

# leo el dataset de items
df = pd.read_csv("dataset_estiba.csv")

# lo paso a lista de diccionarios porque es más fácil de manejar
items = df.to_dict(orient="records")

# leo dataset de camiones
df_trucks = pd.read_csv("dataset_camiones.csv")

# agarro un camión (por ahora el primero)
truck_data = df_trucks.iloc[0]

# guardo sus datos en un diccionario
truck = {
    "id": truck_data["truck_id"],
    "width": truck_data["width"],     # cm
    "height": truck_data["height"],   # cm
    "depth": truck_data["depth"],     # cm
    "max_weight": truck_data["max_payload"]  # kg
}

# =============================
# FUNCIONES BASE
# =============================

def fits_in_truck(x, y, z, w, h, d):
    # verifica que la caja no se salga del camión
    return (
        x + w <= truck["width"] and
        y + h <= truck["height"] and
        z + d <= truck["depth"]
    )

def boxes_overlap(a, b):
    # revisa si dos cajas se chocan en el espacio
    return (
        a["x"] < b["x"] + b["w"] and a["x"] + a["w"] > b["x"] and
        a["y"] < b["y"] + b["h"] and a["y"] + a["h"] > b["y"] and
        a["z"] < b["z"] + b["d"] and a["z"] + a["d"] > b["z"]
    )

def has_support(box, placed):
    # si está en el piso, todo bien
    if box["y"] <= 2:  # dejo una pequeña tolerancia
        return True

    # si está arriba, reviso que esté apoyado en otra caja
    for other in placed:
        if (
            abs(box["y"] - (other["y"] + other["h"])) < 5 and
            box["x"] < other["x"] + other["w"] and
            box["x"] + box["w"] > other["x"] and
            box["z"] < other["z"] + other["d"] and
            box["z"] + box["d"] > other["z"]
        ):
            return True

    return False

# =============================
# ALGORITMO DE ESTIBA
# =============================

def pack_items():
    placed = []      # lo que sí entra
    unplaced = []    # lo que no entra
    total_weight = 0

    # ordeno por peso (primero los más pesados)
    sorted_items = sorted(items, key=lambda x: -x["weight"])

    print(f"\n--- CAMIÓN {truck['id']} ---")
    print(f"Dimensiones: {truck['width']} x {truck['height']} x {truck['depth']} cm")

    step = 1  # tamaño del "grid" en cm (mientras más chico, más preciso pero más lento)

    for item in tqdm(sorted_items, desc="Colocando items"):

        # si ya no aguanta peso, lo descarto
        if total_weight + item["weight"] > truck["max_weight"]:
            unplaced.append(item)
            continue

        w, h, d = item["width"], item["height"], item["depth"]
        placed_flag = False

        # recorro el espacio del camión
        for z in range(0, int(truck["depth"]), step):   # fondo → salida
            for x in range(0, int(truck["width"]), step):
                for y in range(0, int(truck["height"]), step):

                    new_box = {
                        "id": item["id"],
                        "tipo": item["tipo"],
                        "x": x, "y": y, "z": z,
                        "w": w, "h": h, "d": d,
                        "weight": item["weight"],
                        "fragility": item["fragility"],
                        "destination": item["destination"]
                    }

                    # no cabe
                    if not fits_in_truck(x, y, z, w, h, d):
                        continue

                    # choca con otra
                    if any(boxes_overlap(new_box, other) for other in placed):
                        continue

                    # no tiene soporte
                    if not has_support(new_box, placed):
                        continue

                    # si pasa todo, lo meto
                    placed.append(new_box)
                    total_weight += item["weight"]
                    placed_flag = True
                    break

                if placed_flag:
                    break
            if placed_flag:
                break

        # si no encontré lugar, lo mando a no colocados
        if not placed_flag:
            unplaced.append(item)

    return placed, unplaced

# =============================
# EJECUCIÓN
# =============================

placed, unplaced = pack_items()

# =============================
# EXPORTACIÓN
# =============================

# guardo los que sí entraron
df_placed = pd.DataFrame(placed)

# agrego info del camión (sirve después para visualización)
df_placed["truck_id"] = truck["id"]
df_placed["truck_width"] = truck["width"]
df_placed["truck_height"] = truck["height"]
df_placed["truck_depth"] = truck["depth"]

df_placed.to_csv("estiba_resultado.csv", index=False)

# debug por si algo sale raro
print("DEBUG")
print("Colocados:", len(placed))
print("No colocados:", len(unplaced))

if len(placed) == 0:
    print("⚠️ No se colocó nada, revisar restricciones")

# guardo los que no entraron
df_unplaced = pd.DataFrame(unplaced)
df_unplaced.to_csv("no_colocados.csv", index=False)

print("\nItems colocados:", len(placed))
print("Items no colocados:", len(unplaced))