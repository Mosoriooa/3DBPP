import pandas as pd
import random
from tqdm import tqdm
from datetime import datetime
import time

# =============================
# CARGA DE DATOS
# =============================

# Dataset de items
# Debe contener:
# id, tipo, width, height, depth,
# weight, fragility, destination

items_df = pd.read_csv("dataset_estiba.csv")
items = items_df.to_dict(orient="records")

# Dataset de camiones
trucks_df = pd.read_csv("dataset_camiones.csv")
truck_data = trucks_df.iloc[0]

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

# Ruta Lima -> Norte
# Última parada al fondo del camión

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

    item["volume"] = (
        item["width"] *
        item["height"] *
        item["depth"]
    )

    item["delivery_priority"] = delivery_order.get(
        item["destination"],
        0
    )

# =============================
# FUNCIONES BASE
# =============================

def fits_in_truck(x, y, z, w, h, d):

    return (
        x + w <= truck["width"] and
        y + h <= truck["height"] and
        z + d <= truck["depth"]
    )


def boxes_overlap(a, b):

    return (
        a["x"] < b["x"] + b["w"] and
        a["x"] + a["w"] > b["x"] and
        a["y"] < b["y"] + b["h"] and
        a["y"] + a["h"] > b["y"] and
        a["z"] < b["z"] + b["d"] and
        a["z"] + a["d"] > b["z"]
    )


def has_support(box, placed):

    # Piso
    if box["y"] <= 2:
        return True

    # Soporte sobre otra caja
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
# FUNCIÓN DE ESTIBA
# =============================

# Esta función es evaluada por el GA


def pack_items(sequence):

    placed = []
    unplaced = []

    total_weight = 0

    step = 5

    for idx in sequence:

        item = items[idx]

        # Restricción de peso
        if total_weight + item["weight"] > truck["max_weight"]:
            unplaced.append(item)
            continue

        orientations = get_orientations(
            item["width"],
            item["height"],
            item["depth"]
        )

        # =============================
        # FRÁGILES ARRIBA
        # =============================

        if item["fragility"] > 0.7:

            y_positions = range(
                int(truck["height"] - item["height"]),
                -1,
                -step
            )

        else:

            y_positions = range(
                0,
                int(truck["height"]),
                step
            )

        placed_flag = False

        # =============================
        # PROBAR ORIENTACIONES
        # =============================

        for ow, oh, od in orientations:

            for y in y_positions:

                # =============================
                # PRIORIDAD DE DESCARGA
                # =============================

                priority = item["delivery_priority"]

                max_priority = max(delivery_order.values())

                # Destinos más lejanos al fondo
                normalized = priority / max_priority

                # Calcular zona objetivo
                target_z = int(
                    normalized * (truck["depth"] * 0.8)
                )

                # Explorar primero cerca de esa zona
                z_positions = list(range(
                    target_z,
                    int(truck["depth"]),
                    step
                )) + list(range(
                    0,
                    target_z,
                    step
                ))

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

                        # Cabe
                        if not fits_in_truck(
                            x, y, z,
                            ow, oh, od
                        ):
                            continue

                        # Colisión
                        if any(
                            boxes_overlap(new_box, other)
                            for other in placed
                        ):
                            continue

                        # Soporte
                        if not has_support(
                            new_box,
                            placed
                        ):
                            continue

                        # Colocar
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

        if not placed_flag:
            unplaced.append(item)

    return placed, unplaced

# =============================
# FITNESS
# =============================

# Evalúa calidad de la solución


def fitness(sequence):

    placed, unplaced = pack_items(sequence)

    total_volume = (
        truck["width"] *
        truck["height"] *
        truck["depth"]
    )

    used_volume = sum(
        box["w"] * box["h"] * box["d"]
        for box in placed
    )

    volume_utilization = used_volume / total_volume

    placement_ratio = len(placed) / len(items)

    # Penalización por fragilidad
    fragility_penalty = sum(
        box["fragility"]
        for box in placed
        if box["y"] < truck["height"] * 0.3
    )

    score = (
        volume_utilization * 0.5 +
        placement_ratio * 0.4 -
        fragility_penalty * 0.1
    )

    return score

# =============================
# OPERADORES GENÉTICOS
# =============================


def create_individual():

    individual = list(range(len(items)))
    random.shuffle(individual)

    return individual


def crossover(parent1, parent2):

    size = len(parent1)

    start = random.randint(0, size - 2)
    end = random.randint(start + 1, size - 1)

    child = [-1] * size

    # Copiar segmento
    child[start:end] = parent1[start:end]

    # Completar con padre2
    ptr = 0

    for gene in parent2:

        if gene not in child:

            while child[ptr] != -1:
                ptr += 1

            child[ptr] = gene

    return child


def mutate(individual, mutation_rate=0.1):

    individual = individual.copy()

    if random.random() < mutation_rate:

        i, j = random.sample(
            range(len(individual)),
            2
        )

        individual[i], individual[j] = (
            individual[j],
            individual[i]
        )

    return individual


def tournament_selection(population, scores, k=3):

    selected = random.sample(
        list(zip(population, scores)),
        k
    )

    selected.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return selected[0][0]

# =============================
# ALGORITMO GENÉTICO
# =============================

POPULATION_SIZE = 8
GENERATIONS = 5
MUTATION_RATE = 0.15
ELITISM = 2


population = [
    create_individual()
    for _ in range(POPULATION_SIZE)
]

best_solution = None
best_score = -999


# =============================
# TIEMPOS DE EJECUCIÓN
# =============================

start_time = time.time()
start_datetime = datetime.now()

print("\n===================================")
print(" INICIO DEL ALGORITMO GENÉTICO ")
print("===================================")

print(f"Hora inicio: {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")

# =============================
# BARRA DE PROGRESO DEL GA
# =============================

generation_bar = tqdm(
    range(GENERATIONS),
    desc="Evolucionando generaciones",
    colour="green"
)

for generation in generation_bar:

    # =============================
    # EVALUAR POBLACIÓN
    # =============================

    scores = [
        fitness(ind)
        for ind in population
    ]

    generation_best = max(scores)
    generation_avg = sum(scores) / len(scores)

    # =============================
    # MEJOR SOLUCIÓN GLOBAL
    # =============================

    if generation_best > best_score:

        best_score = generation_best

        best_solution = population[
            scores.index(generation_best)
        ]

    # =============================
    # ACTUALIZAR BARRA
    # =============================

    generation_bar.set_postfix({
        "Gen": generation + 1,
        "Best": round(generation_best, 4),
        "Avg": round(generation_avg, 4)
    })

    # =============================
    # ELITISMO
    # =============================

    ranked = sorted(
        zip(population, scores),
        key=lambda x: x[1],
        reverse=True
    )

    new_population = [
        ranked[i][0]
        for i in range(ELITISM)
    ]

    # =============================
    # NUEVA GENERACIÓN
    # =============================

    while len(new_population) < POPULATION_SIZE:

        parent1 = tournament_selection(
            population,
            scores
        )

        parent2 = tournament_selection(
            population,
            scores
        )

        child = crossover(
            parent1,
            parent2
        )

        child = mutate(
            child,
            MUTATION_RATE
        )

        new_population.append(child)

    population = new_population

# =============================
# RESULTADO FINAL
# =============================

print("\n=== MEJOR SOLUCIÓN ENCONTRADA ===")
print(f"Fitness: {best_score:.4f}")

placed, unplaced = pack_items(best_solution)

print(f"Items colocados: {len(placed)}")
print(f"Items no colocados: {len(unplaced)}")

# =============================
# TIEMPOS FINALES
# =============================

end_time = time.time()
end_datetime = datetime.now()

total_seconds = end_time - start_time

hours = int(total_seconds // 3600)
minutes = int((total_seconds % 3600) // 60)
seconds = total_seconds % 60

print("\n===================================")
print(" FINALIZACIÓN ")
print("===================================")

print(f"Hora finalización: {end_datetime.strftime('%Y-%m-%d %H:%M:%S')}")

print(
    f"Tiempo total: "
    f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"
)

# =============================
# EXPORTAR RESULTADOS
# =============================

placed_df = pd.DataFrame(placed)

if len(placed_df) > 0:

    placed_df["truck_id"] = truck["id"]
    placed_df["truck_width"] = truck["width"]
    placed_df["truck_height"] = truck["height"]
    placed_df["truck_depth"] = truck["depth"]

    
    placed_df.to_csv(
        f"estiba_resultado_{end_datetime.strftime('%Y-%m-%d %H:%M:%S')}.csv",
        index=False
    )

    print("Archivo guardado: estiba_resultado.csv")

else:
    print("No se colocó ningún item")

unplaced_df = pd.DataFrame(unplaced)

if len(unplaced_df) > 0:

    unplaced_df.to_csv(
        "no_colocados.csv",
        index=False
    )

    print("Archivo guardado: no_colocados.csv")

else:
    print("Todos los items fueron colocados")

