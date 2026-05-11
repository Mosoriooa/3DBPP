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

def is_blocking_earlier_stop(new_box, placed):
    """
    Retorna True si new_box (destino más lejano) quedaría bloqueando
    el acceso a una caja de destino más cercano ya colocada.
    
    Eje Z: 0 = puerta del camión, truck_depth = fondo.
    Una caja de Talara no puede estar a menor Z que una de Trujillo
    si se superponen en X-Y, porque habría que mover la de Talara
    para descargar la de Trujillo primero.
    """
    for other in placed:
        # Solo importa si 'other' se descarga ANTES (prioridad menor = parada anterior)
        if other["delivery_priority"] < new_box["delivery_priority"]:
            # new_box está más cerca de la puerta → bloquea a other
            if new_box["z"] < other["z"]:
                # Superposición en XY (proyección vertical de acceso)
                overlap_x = (
                    new_box["x"] < other["x"] + other["w"] and
                    new_box["x"] + new_box["w"] > other["x"]
                )
                overlap_y = (
                    new_box["y"] < other["y"] + other["h"] and
                    new_box["y"] + new_box["h"] > other["y"]
                )
                if overlap_x and overlap_y:
                    return True
    return False

# =============================
# FUNCIÓN DE ESTIBA
# =============================

# Esta función es evaluada por el GA

step = 15
def pack_items(sequence):

    placed = []
    unplaced = []

    total_weight = 0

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
                n_destinations = len(delivery_order)  # 6
                zone_size = int(truck["depth"] / n_destinations)

                # Zona Z exclusiva para este destino
                z_min = priority * zone_size
                z_max = (priority + 1) * zone_size

                # Solo explorar dentro de su zona, sin fallback a zonas ajenas
                z_positions = list(range(z_min, min(z_max, int(truck["depth"])), step))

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
                            "destination": item["destination"],
                            "delivery_priority": item["delivery_priority"]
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

                        if is_blocking_earlier_stop(new_box, placed):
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

    if not placed:
        return -1.0

    total_volume = truck["width"] * truck["height"] * truck["depth"]

    used_volume = sum(
        box["w"] * box["h"] * box["d"]
        for box in placed
    )

    volume_utilization = used_volume / total_volume
    placement_ratio = len(placed) / len(items)
    max_priority = max(delivery_order.values())

    # Penalización por fragilidad en zona baja
    fragility_penalty = sum(
        box["fragility"]
        for box in placed
        if box["y"] < truck["height"] * 0.3
    ) / max(len(placed), 1)

    # ← NUEVO: Penalización por desviación de zona Z objetivo
    # Cajas que debería estar al fondo pero están cerca de la puerta
    # tienen mayor penalidad que al revés
    zone_penalty = 0.0
    for box in placed:
        priority = box["delivery_priority"]
        normalized = priority / max_priority if max_priority > 0 else 0
        target_z = normalized * truck["depth"] * 0.8
        z_error = (box["z"] - target_z) / truck["depth"]

        # Penalizar más fuertemente si está del lado equivocado
        # (caja de destino lejano cerca de la puerta es peor que al revés)
        if priority > 0 and box["z"] < target_z:
            zone_penalty += abs(z_error) * (priority / max_priority)
        else:
            zone_penalty += abs(z_error) * 0.1

    zone_penalty /= max(len(placed), 1)

    score = (
        volume_utilization  * 0.35 +
        placement_ratio     * 0.40 -
        fragility_penalty   * 0.10 -
        zone_penalty        * 0.15   # ← presión real sobre destinos
    )

    return score

# =============================
# OPERADORES GENÉTICOS
# =============================


def create_individual():
    """
    50% individuos ordenados por prioridad de destino (más lejano primero)
    con mutación leve para mantener diversidad.
    50% totalmente aleatorios para exploración.
    """
    if random.random() < 0.5:
        # Orden lógico de carga: fondo → puerta
        # (Talara al fondo, Chimbote cerca de la puerta)
        individual = sorted(
            range(len(items)),
            key=lambda i: items[i]["delivery_priority"],
            reverse=True   # mayor prioridad (más lejano) se carga primero
        )
        # Perturbación leve para no clonar la población
        n_swaps = max(1, len(individual) // 8)
        for _ in range(n_swaps):
            i, j = random.sample(range(len(individual)), 2)
            individual[i], individual[j] = individual[j], individual[i]
    else:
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

POPULATION_SIZE = 5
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

print(
    "DETALLES DE ALGORITMO: "
    f"Population size: {POPULATION_SIZE} | "
    f"Generations: {GENERATIONS} | "
    f"Mutation rate: {MUTATION_RATE} | "
    f"Elitism: {ELITISM} | "
    f"Step: {step}"
)

print(f"Hora finalización: {end_datetime.strftime('%Y-%m-%d %H:%M:%S')}")

print(
    f"Tiempo total: "
    f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"
)

# =============================
# EXPORTAR RESULTADOS
# =============================

nombre_archivo = (
    f"estiba_resultado_{end_datetime.strftime('%Y-%m-%d_%H-%M-%S')}"
    f"_PS{POPULATION_SIZE}_G{GENERATIONS}_MR{MUTATION_RATE}_E{ELITISM}_ST{step}.csv"
)

placed_df = pd.DataFrame(placed)

if len(placed_df) > 0:

    placed_df["truck_id"]     = truck["id"]
    placed_df["truck_width"]  = truck["width"]
    placed_df["truck_height"] = truck["height"]
    placed_df["truck_depth"]  = truck["depth"]

    placed_df.to_csv(nombre_archivo, index=False)
    print(f"Archivo guardado: {nombre_archivo}")

else:
    print("No se colocó ningún item")

unplaced_df = pd.DataFrame(unplaced)

if len(unplaced_df) > 0:

    unplaced_df.to_csv("no_colocados.csv", index=False)
    print("Archivo guardado: no_colocados.csv")

else:
    print("Todos los items fueron colocados")

# =============================
# RESUMEN DE MÉTRICAS
# =============================

total_volume = truck["width"] * truck["height"] * truck["depth"]

used_volume = sum(
    box["w"] * box["h"] * box["d"]
    for box in placed
)

volume_utilization = (used_volume / total_volume) * 100
empty_space        = total_volume - used_volume

print("\n===================================")
print(" RESUMEN DE MÉTRICAS ")
print("===================================")
print(f"{'Métrica':<30} {'Valor':>20}")
print("-" * 52)
print(f"{'Artículos colocados':<30} {f'{len(placed)} / {len(items)}':>20}")
print(f"{'Artículos no colocados':<30} {len(unplaced):>20}")
print(f"{'Utilización volumétrica':<30} {f'{volume_utilization:.2f} %':>20}")
print(f"{'Espacio vacío residual':<30} {f'{empty_space:,.0f} cm³':>20}")
print(f"{'Tiempo de ejecución':<30} {f'{hours:02d}:{minutes:02d}:{seconds:05.2f}':>20}")
print(f"{'Mejor fitness alcanzado':<30} {f'{best_score:.4f}':>20}")
print("-" * 52)

print(f"\nVolumen camión:  {total_volume:,} cm³")
print(f"Volumen usado:   {used_volume:,} cm³")
print(f"Cajas en placed: {len(placed)}")

# Verificar superposiciones
colisiones = 0
for i, a in enumerate(placed):
    for j, b in enumerate(placed):
        if i != j and boxes_overlap(a, b):
            colisiones += 1

print(f"Colisiones detectadas: {colisiones // 2}")

# =============================
# HISTORIAL DE RUNS
# =============================

log_path = "historial_runs.csv"

log_entry = {
    "fecha":               end_datetime.strftime('%Y-%m-%d'),
    "hora":                end_datetime.strftime('%H:%M:%S'),
    "archivo_resultado":   nombre_archivo,
    "population_size":     POPULATION_SIZE,
    "generations":         GENERATIONS,
    "mutation_rate":       MUTATION_RATE,
    "elitism":             ELITISM,
    "step":                step,
    "items_total":         len(items),
    "items_colocados":     len(placed),
    "items_no_colocados":  len(unplaced),
    "items_colocados_pct": round((len(placed) / len(items)) * 100, 2),
    "utilizacion_vol_pct": round(volume_utilization, 2),
    "espacio_vacio_cm3":   round(empty_space, 2),
    "mejor_fitness":       round(best_score, 6),
    "tiempo_segundos":     round(total_seconds, 2),
    "truck_id":            truck["id"],
    "truck_ancho":         truck["width"],
    "truck_alto":          truck["height"],
    "truck_profundidad":   truck["depth"],
}

log_df = pd.DataFrame([log_entry])

try:
    existing = pd.read_csv(log_path)
    log_df   = pd.concat([existing, log_df], ignore_index=True)
    log_df.to_csv(log_path, index=False)
    print(f"\nHistorial actualizado: {log_path} ({len(log_df)} runs)")
except FileNotFoundError:
    log_df.to_csv(log_path, index=False)
    print(f"\nHistorial creado: {log_path}")
except PermissionError:
    log_path_alt = f"historial_runs_{end_datetime.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    log_df.to_csv(log_path_alt, index=False)
    print(f"\nArchivo en uso. Historial guardado como: {log_path_alt}")
except Exception as e:
    print(f"\nError al guardar historial: {e}")