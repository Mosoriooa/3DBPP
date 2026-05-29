import pandas as pd
import random
import copy
from tqdm import tqdm
from datetime import datetime
import time

# ============================================================
# CARGA DE DATOS
# ============================================================

items_df = pd.read_csv("dataset_estiba2.csv")
items    = items_df.to_dict(orient="records")

trucks_df  = pd.read_csv("dataset_camiones.csv")
truck_data = trucks_df.iloc[0]

truck = {
    "id":         truck_data["truck_id"],
    "width":      truck_data["width"],
    "height":     truck_data["height"],
    "depth":      truck_data["depth"],
    "max_weight": truck_data["max_payload"],
}

# ============================================================
# CONFIGURACIÓN LOGÍSTICA
# Eje Z: 0 = puerta del camión / último en cargar
#         truck_depth = fondo / primero en cargar
#
# Orden de descarga (primera parada = menor Z = cerca de puerta):
#   Chimbote → Trujillo → Chiclayo → Piura → Sullana → Talara
# ============================================================

DELIVERY_ORDER = {
    "Chimbote": 0,
    "Trujillo": 1,
    "Chiclayo": 2,
    "Piura":    3,
    "Sullana":  4,
    "Talara":   5,
}
N_DESTINATIONS = len(DELIVERY_ORDER)

# ============================================================
# PARÁMETROS DE BÚSQUEDA TABÚ
# ============================================================

TABU_TENURE        = 20    # Cuántas iteraciones un movimiento permanece tabú
MAX_ITERATIONS     = 500   # Iteraciones máximas del loop principal
MAX_NO_IMPROVE     = 80    # Parar si no mejora en X iteraciones consecutivas
NEIGHBORHOOD_SIZE  = 40    # Vecinos evaluados por iteración
STEP               = 10    # Resolución espacial en cm (menor = más fino)

# ============================================================
# PREPROCESAMIENTO
# ============================================================

for item in items:
    item["volume"]            = item["width"] * item["height"] * item["depth"]
    item["delivery_priority"] = DELIVERY_ORDER.get(item["destination"], 0)

# ============================================================
# FUNCIONES DE GEOMETRÍA 3D
# ============================================================

def fits_in_truck(x, y, z, w, h, d):
    return (
        x + w <= truck["width"]  and
        y + h <= truck["height"] and
        z + d <= truck["depth"]
    )


def boxes_overlap(a, b):
    return (
        a["x"] < b["x"] + b["w"] and a["x"] + a["w"] > b["x"] and
        a["y"] < b["y"] + b["h"] and a["y"] + a["h"] > b["y"] and
        a["z"] < b["z"] + b["d"] and a["z"] + a["d"] > b["z"]
    )


def has_support(box, placed):
    """Caja descansa en el piso o sobre otra caja."""
    if box["y"] <= 2:
        return True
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
        (w, h, d), (w, d, h),
        (h, w, d), (h, d, w),
        (d, w, h), (d, h, w),
    ]))


def is_blocking_earlier_stop(new_box, placed):
    """
    Retorna True si new_box (destino lejano) bloquea el acceso
    a una caja de destino más cercano ya colocada.
    """
    for other in placed:
        if other["delivery_priority"] < new_box["delivery_priority"]:
            if new_box["z"] < other["z"]:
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

# ============================================================
# FUNCIÓN DE ESTIBA
# Igual que en GA pero acepta una secuencia de índices.
# ============================================================

def pack_items(sequence):
    """
    Intenta colocar los ítems en el orden dado por `sequence`.
    Retorna (placed, unplaced).
    """
    placed       = []
    unplaced     = []
    total_weight = 0.0

    zone_size = int(truck["depth"] / N_DESTINATIONS)

    for idx in sequence:
        item = items[idx]

        if total_weight + item["weight"] > truck["max_weight"]:
            unplaced.append(item)
            continue

        orientations = get_orientations(
            item["width"], item["height"], item["depth"]
        )

        # Frágiles buscan posiciones altas primero
        if item["fragility"] > 0.7:
            y_positions = range(
                int(truck["height"] - item["height"]), -1, -STEP
            )
        else:
            y_positions = range(0, int(truck["height"]), STEP)

        priority  = item["delivery_priority"]
        z_min     = priority * zone_size
        z_max     = min((priority + 1) * zone_size, int(truck["depth"]))
        z_positions = range(z_min, z_max, STEP)

        placed_flag = False

        for ow, oh, od in orientations:
            for y in y_positions:
                for z in z_positions:
                    for x in range(0, int(truck["width"]), STEP):

                        new_box = {
                            "id":                item["id"],
                            "tipo":              item["tipo"],
                            "x": x, "y": y, "z": z,
                            "w": ow, "h": oh, "d": od,
                            "weight":            item["weight"],
                            "fragility":         item["fragility"],
                            "destination":       item["destination"],
                            "delivery_priority": item["delivery_priority"],
                        }

                        if not fits_in_truck(x, y, z, ow, oh, od):
                            continue
                        if any(boxes_overlap(new_box, p) for p in placed):
                            continue
                        if not has_support(new_box, placed):
                            continue
                        if is_blocking_earlier_stop(new_box, placed):
                            continue

                        placed.append(new_box)
                        total_weight += item["weight"]
                        placed_flag   = True
                        break

                    if placed_flag: break
                if placed_flag: break
            if placed_flag: break

        if not placed_flag:
            unplaced.append(item)

    return placed, unplaced

# ============================================================
# FUNCIÓN FITNESS
# ============================================================

def fitness(sequence):
    placed, unplaced = pack_items(sequence)

    if not placed:
        return -1.0

    total_volume       = truck["width"] * truck["height"] * truck["depth"]
    used_volume        = sum(b["w"] * b["h"] * b["d"] for b in placed)
    volume_utilization = used_volume / total_volume
    placement_ratio    = len(placed) / len(items)
    max_priority       = max(DELIVERY_ORDER.values())

    # Penalización frágiles en zona baja
    fragility_penalty = sum(
        b["fragility"] for b in placed
        if b["y"] < truck["height"] * 0.3
    ) / max(len(placed), 1)

    # Penalización por desviación de zona Z objetivo
    zone_penalty = 0.0
    for box in placed:
        priority   = box["delivery_priority"]
        normalized = priority / max_priority if max_priority > 0 else 0
        target_z   = normalized * truck["depth"] * 0.8
        z_error    = (box["z"] - target_z) / truck["depth"]
        if priority > 0 and box["z"] < target_z:
            zone_penalty += abs(z_error) * (priority / max_priority)
        else:
            zone_penalty += abs(z_error) * 0.1
    zone_penalty /= max(len(placed), 1)

    return (
        volume_utilization * 0.35 +
        placement_ratio    * 0.40 -
        fragility_penalty  * 0.10 -
        zone_penalty       * 0.15
    )

# ============================================================
# SOLUCIÓN INICIAL PARA BÚSQUEDA TABÚ
#
# Estrategia: orden greedy por destino (más lejano primero)
# con perturbación leve intra-destino para diversidad.
# ============================================================

def build_initial_solution():
    """
    Ordena ítems por destino de más lejano a más cercano
    (Talara → Sullana → ... → Chimbote).
    Dentro de cada destino, ordena por volumen descendente
    (cajas grandes primero para aprovechar el espacio del fondo).
    """
    solution = sorted(
        range(len(items)),
        key=lambda i: (
            -items[i]["delivery_priority"],   # más lejano primero
            -items[i]["volume"],              # más grande dentro del grupo
        )
    )
    return solution

# ============================================================
# GENERADOR DE VECINDAD
#
# Tres tipos de movimiento, todos preservan la estructura
# de destino tanto como sea posible:
#
#   1. SWAP_SAME_DEST   — intercambio entre dos ítems del mismo destino.
#                         Nunca rompe el orden entre destinos.
#   2. SWAP_ADJACENT    — intercambio entre ítems de destinos contiguos
#                         (ej. Trujillo ↔ Chiclayo). Pequeño riesgo,
#                         gran ganancia de empaquetado.
#   3. RELOCATE         — mueve un ítem a la mejor posición dentro
#                         de su propio bloque de destino.
# ============================================================

def get_neighbors(solution, n_neighbors):
    """
    Genera hasta `n_neighbors` movimientos vecinos.
    Retorna lista de (nueva_solución, descripción_movimiento).
    La descripción es la clave tabú: (tipo, idx_i, idx_j).
    """
    neighbors = []
    size      = len(solution)

    # Índices agrupados por destino
    by_dest = {}
    for pos, item_idx in enumerate(solution):
        dest = items[item_idx]["delivery_priority"]
        by_dest.setdefault(dest, []).append(pos)

    dest_keys = sorted(by_dest.keys())  # 0..5

    attempts = 0
    while len(neighbors) < n_neighbors and attempts < n_neighbors * 20:
        attempts += 1
        move_type = random.choices(
            ["swap_same", "swap_adj", "relocate"],
            weights=[0.50, 0.30, 0.20]
        )[0]

        # ── SWAP dentro del mismo destino ───────────────────
        if move_type == "swap_same":
            dest = random.choice(dest_keys)
            positions = by_dest[dest]
            if len(positions) < 2:
                continue
            pi, pj = random.sample(positions, 2)
            new_sol          = solution.copy()
            new_sol[pi], new_sol[pj] = new_sol[pj], new_sol[pi]
            move_key         = ("swap_same", min(pi, pj), max(pi, pj))
            neighbors.append((new_sol, move_key))

        # ── SWAP entre destinos adyacentes ──────────────────
        elif move_type == "swap_adj":
            if len(dest_keys) < 2:
                continue
            d_idx = random.randint(0, len(dest_keys) - 2)
            d1, d2 = dest_keys[d_idx], dest_keys[d_idx + 1]
            if not by_dest[d1] or not by_dest[d2]:
                continue
            pi = random.choice(by_dest[d1])
            pj = random.choice(by_dest[d2])
            new_sol          = solution.copy()
            new_sol[pi], new_sol[pj] = new_sol[pj], new_sol[pi]
            move_key         = ("swap_adj", min(pi, pj), max(pi, pj))
            neighbors.append((new_sol, move_key))

        # ── RELOCATE dentro del bloque de destino ───────────
        elif move_type == "relocate":
            dest = random.choice(dest_keys)
            positions = by_dest[dest]
            if len(positions) < 2:
                continue
            pi        = random.choice(positions)
            pj        = random.choice(positions)
            if pi == pj:
                continue
            new_sol   = solution.copy()
            # Extraer y reinserta en posición pj
            item      = new_sol.pop(pi)
            new_sol.insert(pj, item)
            move_key  = ("relocate", min(pi, pj), max(pi, pj))
            neighbors.append((new_sol, move_key))

    return neighbors

# ============================================================
# BÚSQUEDA TABÚ PRINCIPAL
# ============================================================

def tabu_search():

    # ── Solución inicial ─────────────────────────────────────
    current_solution = build_initial_solution()
    current_score    = fitness(current_solution)

    best_solution    = current_solution.copy()
    best_score       = current_score

    # ── Lista tabú: dict {move_key: iteración_de_expiración} ─
    tabu_list        = {}

    no_improve_count = 0
    history          = []   # (iteración, best_score, current_score)

    # ── Barra de progreso ─────────────────────────────────────
    bar = tqdm(
        range(MAX_ITERATIONS),
        desc="Búsqueda Tabú",
        colour="cyan"
    )

    for iteration in bar:

        # Limpiar movimientos expirados
        tabu_list = {
            k: v for k, v in tabu_list.items()
            if v > iteration
        }

        # Generar vecindad
        neighbors = get_neighbors(current_solution, NEIGHBORHOOD_SIZE)

        best_neighbor      = None
        best_neighbor_key  = None
        best_neighbor_score = -999.0

        for neighbor_sol, move_key in neighbors:

            score = fitness(neighbor_sol)

            is_tabu   = move_key in tabu_list
            aspiraton = score > best_score   # Criterio de aspiración

            if (not is_tabu) or aspiraton:
                if score > best_neighbor_score:
                    best_neighbor       = neighbor_sol
                    best_neighbor_key   = move_key
                    best_neighbor_score = score

        # Si no hay vecino admisible (todos tabú y ninguno aspira),
        # tomamos el mejor vecino tabú de todos modos
        if best_neighbor is None and neighbors:
            best_neighbor, best_neighbor_key = max(
                neighbors, key=lambda x: fitness(x[0])
            )
            best_neighbor_score = fitness(best_neighbor)

        if best_neighbor is None:
            break  # Sin vecinos posibles

        # Moverse al mejor vecino admisible
        current_solution = best_neighbor
        current_score    = best_neighbor_score

        # Marcar movimiento como tabú
        tabu_list[best_neighbor_key] = iteration + TABU_TENURE

        # Actualizar mejor global
        if current_score > best_score:
            best_score    = current_score
            best_solution = current_solution.copy()
            no_improve_count = 0
        else:
            no_improve_count += 1

        history.append((iteration + 1, best_score, current_score))

        bar.set_postfix({
            "Iter":      iteration + 1,
            "Best":      round(best_score, 4),
            "Current":   round(current_score, 4),
            "No improv": no_improve_count,
            "Tabú list": len(tabu_list),
        })

        # Criterio de parada anticipada
        if no_improve_count >= MAX_NO_IMPROVE:
            print(f"\n  → Parada anticipada: {MAX_NO_IMPROVE} iters sin mejora.")
            break

    return best_solution, best_score, history

# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

print("\n" + "=" * 50)
print("  BÚSQUEDA TABÚ — ESTIBA 3D INTERPROVINCIAL")
print("=" * 50)
print(f"  Ítems totales   : {len(items)}")
print(f"  Destinos        : {list(DELIVERY_ORDER.keys())}")
print(f"  Camión          : {truck['width']}×{truck['height']}×{truck['depth']} cm")
print(f"  Carga máx.      : {truck['max_weight']} kg")
print("-" * 50)
print(f"  Tenure tabú     : {TABU_TENURE}")
print(f"  Max iteraciones : {MAX_ITERATIONS}")
print(f"  Parada sin mej. : {MAX_NO_IMPROVE}")
print(f"  Tamaño vecindad : {NEIGHBORHOOD_SIZE}")
print(f"  Step espacial   : {STEP} cm")
print("=" * 50 + "\n")

start_time     = time.time()
start_datetime = datetime.now()

best_solution, best_score, history = tabu_search()

end_time     = time.time()
end_datetime = datetime.now()
total_seconds = end_time - start_time

hours   = int(total_seconds // 3600)
minutes = int((total_seconds % 3600) // 60)
seconds = total_seconds % 60

# ============================================================
# RESULTADO FINAL
# ============================================================

placed, unplaced = pack_items(best_solution)

total_volume      = truck["width"] * truck["height"] * truck["depth"]
used_volume       = sum(b["w"] * b["h"] * b["d"] for b in placed)
volume_utilization = (used_volume / total_volume) * 100
empty_space        = total_volume - used_volume

print("\n" + "=" * 50)
print("  RESULTADO FINAL")
print("=" * 50)
print(f"{'Ítems colocados':<30} {f'{len(placed)} / {len(items)}':>18}")
print(f"{'Ítems no colocados':<30} {len(unplaced):>18}")
print(f"{'Utilización volumétrica':<30} {f'{volume_utilization:.2f} %':>18}")
print(f"{'Espacio vacío':<30} {f'{empty_space:,.0f} cm³':>18}")
print(f"{'Mejor fitness':<30} {f'{best_score:.6f}':>18}")
print(f"{'Iteraciones ejecutadas':<30} {len(history):>18}")
print(f"{'Tiempo de ejecución':<30} {f'{hours:02d}:{minutes:02d}:{seconds:05.2f}':>18}")
print("=" * 50)

# Verificar colisiones
colisiones = sum(
    1
    for i, a in enumerate(placed)
    for j, b in enumerate(placed)
    if i < j and boxes_overlap(a, b)
)
print(f"\nColisiones detectadas: {colisiones}")

# Distribución por destino
print("\nDistribución por destino:")
print(f"  {'Destino':<12} {'Colocados':>10} {'% sobre total':>14}")
print("  " + "-" * 38)
dest_count = {}
for box in placed:
    dest_count[box["destination"]] = dest_count.get(box["destination"], 0) + 1
for dest, priority in sorted(DELIVERY_ORDER.items(), key=lambda x: x[1]):
    count = dest_count.get(dest, 0)
    pct   = (count / len(placed) * 100) if placed else 0
    print(f"  {dest:<12} {count:>10}   {pct:>10.1f} %")

# ============================================================
# EXPORTAR RESULTADOS
# ============================================================

nombre_archivo = (
    f"estiba_tabu_{end_datetime.strftime('%Y-%m-%d_%H-%M-%S')}"
    f"_TT{TABU_TENURE}_ITER{MAX_ITERATIONS}_NI{MAX_NO_IMPROVE}"
    f"_NS{NEIGHBORHOOD_SIZE}_ST{STEP}.csv"
)

placed_df = pd.DataFrame(placed)
if len(placed_df) > 0:
    placed_df["truck_id"]     = truck["id"]
    placed_df["truck_width"]  = truck["width"]
    placed_df["truck_height"] = truck["height"]
    placed_df["truck_depth"]  = truck["depth"]
    placed_df.to_csv(nombre_archivo, index=False)
    print(f"\nArchivo de resultados: {nombre_archivo}")

unplaced_df = pd.DataFrame(unplaced)
if len(unplaced_df) > 0:
    unplaced_df.to_csv("no_colocados_tabu.csv", index=False)
    print("Archivo no colocados : no_colocados_tabu.csv")
else:
    print("Todos los ítems fueron colocados.")

# ============================================================
# HISTORIAL DE CONVERGENCIA
# ============================================================

history_df = pd.DataFrame(history, columns=["iteracion", "best_score", "current_score"])
history_csv = f"convergencia_tabu_{end_datetime.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
history_df.to_csv(history_csv, index=False)
print(f"Convergencia exportada: {history_csv}")

# ============================================================
# HISTORIAL DE RUNS
# ============================================================

log_path  = "historial_runs_tabu.csv"
log_entry = {
    "fecha":               end_datetime.strftime('%Y-%m-%d'),
    "hora":                end_datetime.strftime('%H:%M:%S'),
    "metaheuristica":      "Tabu Search",
    "archivo_resultado":   nombre_archivo,
    "tabu_tenure":         TABU_TENURE,
    "max_iterations":      MAX_ITERATIONS,
    "max_no_improve":      MAX_NO_IMPROVE,
    "neighborhood_size":   NEIGHBORHOOD_SIZE,
    "step":                STEP,
    "iters_ejecutadas":    len(history),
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
    print(f"Historial actualizado: {log_path} ({len(log_df)} runs)")
except FileNotFoundError:
    log_df.to_csv(log_path, index=False)
    print(f"Historial creado: {log_path}")
except PermissionError:
    alt = f"historial_runs_tabu_{end_datetime.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    log_df.to_csv(alt, index=False)
    print(f"Historial (alt): {alt}")
except Exception as e:
    print(f"Error al guardar historial: {e}")