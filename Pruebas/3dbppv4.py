import pandas as pd
from tqdm import tqdm

# =============================
# CARGA DE DATOS
# =============================

# Leer dataset de items
df = pd.read_csv("dataset_estiba.csv")
items = df.to_dict(orient="records")

# Leer dataset de camiones
df_trucks = pd.read_csv("dataset_camiones.csv")
truck_data = df_trucks.iloc[0]

# Definir camión (en cm)
truck = {
    "id": truck_data["truck_id"],
    "width": truck_data["width"],
    "height": truck_data["height"],
    "depth": truck_data["depth"],
    "max_weight": truck_data["max_payload"]
}

# =============================
# CONFIGURACIÓN LOGÍSTICA
# =============================

# Ruta Lima → Norte
# La última parada debe ir primero al fondo del camión

delivery_order = {
    "Chimbote": 0,
    "Trujillo": 1,
    "Chiclayo": 2,
    "Piura": 3,
    "Sullana": 4,
    "Talara": 5
}

# =============================
# PREPROCESAMIENTO
# =============================

for item in items:

    # Volumen
    item["volume"] = (
        item["width"] *
        item["height"] *
        item["depth"]
    )

    # Prioridad de descarga
    item["delivery_priority"] = delivery_order.get(
        item["destination"],
        0
    )

# =============================
# FUNCIONES BASE
# =============================

# Verifica si una caja cabe dentro del camión
def fits_in_truck(x, y, z, w, h, d):
    return (
        x + w <= truck["width"] and
        y + h <= truck["height"] and
        z + d <= truck["depth"]
    )

# Verifica colisión entre dos cajas
def boxes_overlap(a, b):
    return (
        a["x"] < b["x"] + b["w"] and a["x"] + a["w"] > b["x"] and
        a["y"] < b["y"] + b["h"] and a["y"] + a["h"] > b["y"] and
        a["z"] < b["z"] + b["d"] and a["z"] + a["d"] > b["z"]
    )

# Verifica si la caja tiene soporte
def has_support(box, placed):

    # Si está en el piso
    if box["y"] <= 2:
        return True

    # Si está apoyada sobre otra caja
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

# Genera orientaciones posibles
def get_orientations(w, h, d):

    return list(set([
        (w, h, d),
        (w, d, h),
        (h, w, d),
        (h, d, w),
        (d, w, h),
        (d, h, w)
    ]))

# =============================
# ALGORITMO DE ESTIBA
# =============================

def pack_items():

    placed = []
    unplaced = []

    total_weight = 0

    # =====================================
    # PRIORIDAD LOGÍSTICA
    # =====================================

    # 1. Última entrega primero
    # 2. Más pesado primero
    # 3. Más grande primero
    # 4. Menos frágil primero

    sorted_items = sorted(
        items,
        key=lambda x: (
            -x["delivery_priority"],
            -x["weight"],
            -x["volume"],
            x["fragility"]
        )
    )

    print(f"\n--- CAMIÓN {truck['id']} ---")
    print(f"Dimensiones: {truck['width']} x {truck['height']} x {truck['depth']} cm")
    print(f"Capacidad máxima: {truck['max_weight']} kg")

    step = 5

    for item in tqdm(sorted_items, desc="Colocando items"):

        # Restricción de peso total
        if total_weight + item["weight"] > truck["max_weight"]:
            unplaced.append(item)
            continue

        orientations = get_orientations(
            item["width"],
            item["height"],
            item["depth"]
        )

        # =====================================
        # FRÁGILES ARRIBA
        # =====================================

        # Fragilidad alta:
        # buscar posiciones altas primero

        if item["fragility"] > 0.7:

            y_positions = range(
                int(truck["height"] - item["height"]),
                -1,
                -step
            )

        else:

            # Pesados y resistentes abajo

            y_positions = range(
                0,
                int(truck["height"]),
                step
            )

        placed_flag = False

        # =====================================
        # BARRIDO ESPACIAL
        # =====================================

        for ow, oh, od in orientations:

            for y in y_positions:

                # =====================================
                # ORDEN DE DESCARGA
                # =====================================

                # Última parada:
                # buscar al fondo del camión

                z_positions = range(
                    0,
                    int(truck["depth"]),
                    step
                )

                for z in z_positions:

                    for x in range(
                        0,
                        int(truck["width"]),
                        step
                    ):

                        new_box = {
                            "id": item["id"],
                            "tipo": item["tipo"],

                            "x": x,
                            "y": y,
                            "z": z,

                            "w": ow,
                            "h": oh,
                            "d": od,

                            "weight": item["weight"],
                            "fragility": item["fragility"],

                            "destination": item["destination"]
                        }

                        # Restricción 1
                        if not fits_in_truck(
                            x, y, z,
                            ow, oh, od
                        ):
                            continue

                        # Restricción 2
                        if any(
                            boxes_overlap(new_box, other)
                            for other in placed
                        ):
                            continue

                        # Restricción 3
                        if not has_support(
                            new_box,
                            placed
                        ):
                            continue

                        # Colocar caja
                        placed.append(new_box)

                        total_weight += item["weight"]

                        placed_flag = True
                        break

                    if placed_flag:
                        break

                if placed_flag:
                    break

            if placed_flag:
                break

        # No se pudo colocar
        if not placed_flag:
            unplaced.append(item)

    return placed, unplaced

# =============================
# EJECUCIÓN
# =============================

placed, unplaced = pack_items()

print("\n--- RESULTADOS ---")
print("Colocados:", len(placed))
print("No colocados:", len(unplaced))

# =============================
# EXPORTACIÓN
# =============================

df_placed = pd.DataFrame(placed)

if len(df_placed) > 0:

    df_placed["truck_id"] = truck["id"]
    df_placed["truck_width"] = truck["width"]
    df_placed["truck_height"] = truck["height"]
    df_placed["truck_depth"] = truck["depth"]

    df_placed.to_csv(
        "estiba_resultado.csv",
        index=False
    )

    print("Archivo guardado: estiba_resultado.csv")

else:
    print("⚠️ No se colocó ningún item.")

# No colocados
df_unplaced = pd.DataFrame(unplaced)

if len(df_unplaced) > 0:

    df_unplaced.to_csv(
        "no_colocados.csv",
        index=False
    )

    print("Archivo guardado: no_colocados.csv")

else:
    print("Todos los items fueron colocados.")