import pandas as pd
import random
import hashlib
from tqdm import tqdm
from datetime import datetime
import time

# ============================================================
# CARGA DE DATOS
# ============================================================

items_df = pd.read_csv("dataset_estiba.csv")
items    = items_df.to_dict(orient="records")

trucks_df  = pd.read_csv("dataset_camiones.csv")
truck_data = trucks_df.iloc[0]

truck = {
    "id":         truck_data["truck_id"],
    "width":      int(truck_data["width"]),
    "height":     int(truck_data["height"]),
    "depth":      int(truck_data["depth"]),
    "max_weight": float(truck_data["max_payload"]),
}

# ============================================================
# CONFIGURACIÓN LOGÍSTICA
#
# Eje Z (= "Largo" en tu gráfico):
#   Z = 0              → PUERTA del camión (último en cargar)
#   Z = TRUCK_D (1000) → FONDO del camión  (primero en cargar)
#
# Orden de DESCARGA (quién sale primero = debe estar cerca de la puerta):
#   Chimbote → Trujillo → Chiclayo → Piura → Sullana → Talara
#
# Por tanto, en el eje Z:
#   Chimbote ocupa Z ≈ 0..166   (cerca de la puerta)
#   Trujillo ocupa Z ≈ 167..333
#   ...
#   Talara   ocupa Z ≈ 833..1000 (fondo)
#
# DELIVERY_PRIORITY = número de parada (0 = primera = Chimbote)
# ============================================================

DELIVERY_ORDER = {
    "Chimbote": 0,   # primera parada → zona más cercana a la puerta
    "Trujillo": 1,
    "Chiclayo": 2,
    "Piura":    3,
    "Sullana":  4,
    "Talara":   5,   # última parada  → zona más al fondo
}
N_DESTINATIONS = len(DELIVERY_ORDER)

# ============================================================
# PARÁMETROS
# ============================================================

TABU_TENURE       = 15
MAX_ITERATIONS    = 30
MAX_NO_IMPROVE    = 30
NEIGHBORHOOD_SIZE = 10
STEP              = 5   # cm; bajar a 10 para mayor precisión

# ============================================================
# PREPROCESAMIENTO
# ============================================================

for item in items:
    item["volume"]            = item["width"] * item["height"] * item["depth"]
    item["delivery_priority"] = DELIVERY_ORDER.get(item["destination"], 0)

TRUCK_W = truck["width"]
TRUCK_H = truck["height"]
TRUCK_D = truck["depth"]
MAX_W   = truck["max_weight"]

# ── Zonas Z por destino ──────────────────────────────────────
# BUG CORREGIDO #1:
# Antes: zona de Chimbote (prio=0) quedaba en Z=0..166 (correcto),
#        pero la zona de Talara (prio=5) quedaba en Z=833..1000 (correcto también).
# El bug real era que `z + od > TRUCK_D` descartaba cajas cuyo od
# sobresalía del límite de su zona, pero NO del camión.
# Ahora: z_max de cada zona se recorta tanto por el límite de zona
#        como por TRUCK_D, y la condición de colocación verifica
#        que la caja ENTERA quepa dentro de su zona (z + od <= z1).

ZONE_SIZE   = TRUCK_D // N_DESTINATIONS          # e.g. 1000//6 = 166
ZONE_RANGES = {}
for p in range(N_DESTINATIONS):
    z0 = p * ZONE_SIZE
    z1 = (p + 1) * ZONE_SIZE if p < N_DESTINATIONS - 1 else TRUCK_D
    ZONE_RANGES[p] = (z0, z1)

# ── Rangos de X e Y pre-calculados ──────────────────────────
X_RANGE     = list(range(0, TRUCK_W, STEP))
Y_RANGE     = list(range(0, TRUCK_H, STEP))
Y_RANGE_INV = list(range(TRUCK_H - STEP, -1, -STEP))

# ============================================================
# CACHÉ DE FITNESS
# ============================================================

_fitness_cache: dict[str, float] = {}

def seq_key(sequence: list[int]) -> str:
    return hashlib.md5(bytes(sequence)).hexdigest()

# ============================================================
# GEOMETRÍA 3D
# ============================================================

def get_orientations(w, h, d):
    # BUG CORREGIDO #2:
    # Antes se permitían las 6 rotaciones libremente.
    # Si una caja mide 200 cm de profundidad (d) y la zona Z tiene
    # solo 166 cm, ninguna orientación que ponga esa dimensión en Z
    # cabe en la zona → pero el código lo intentaba igual y fallaba
    # dentro del loop. Ahora get_orientations no filtra (es correcto),
    # pero pack_items verifica z + od <= z1 (ver abajo).
    return list({(w,h,d),(w,d,h),(h,w,d),
                 (h,d,w),(d,w,h),(d,h,w)})


def _ov(a0, a1, b0, b1):
    return a0 < b1 and a1 > b0


def boxes_overlap(a, b):
    return (
        _ov(a["x"], a["x"]+a["w"], b["x"], b["x"]+b["w"]) and
        _ov(a["y"], a["y"]+a["h"], b["y"], b["y"]+b["h"]) and
        _ov(a["z"], a["z"]+a["d"], b["z"], b["z"]+b["d"])
    )


def has_support(bx, by, bz, bw, bd, placed_coords):
    """Caja apoyada en el piso (y≈0) o sobre otra caja."""
    if by <= 2:
        return True
    for (ox, oy, oz, ow, oh, od) in placed_coords:
        if (
            abs(by - (oy + oh)) < 5 and
            _ov(bx, bx+bw, ox, ox+ow) and
            _ov(bz, bz+bd, oz, oz+od)
        ):
            return True
    return False


def causes_overload(bx, by, bz, bw, bd, placed_coords,
                    SUPPORT_LIMIT: float = 0.50):
    """
    Restricción de sobrecarga superficial.

    Retorna True (→ posición INVÁLIDA) si alguna caja ya colocada
    tendría más del SUPPORT_LIMIT (50 % por defecto) de su cara
    superior cubierta por la nueva caja que se quiere colocar encima.

    Lógica:
      - La cara superior de 'other' es un rectángulo (ow × od).
      - La nueva caja toca esa cara si está exactamente encima
        (by ≈ oy + oh) y sus proyecciones en X-Z se solapan.
      - El área de solapamiento en X-Z es la intersección de los
        dos rectángulos vistos desde arriba.
      - Si esa área supera el 50 % de la cara superior de 'other',
        la nueva caja la aplasta demasiado → posición rechazada.

    Parámetros:
      bx, by, bz   — esquina inferior-frontal de la nueva caja
      bw, bd       — ancho y profundidad de la nueva caja (en X y Z)
      placed_coords — lista de tuplas (x,y,z,w,h,d) ya colocadas
      SUPPORT_LIMIT — fracción máxima permitida (0.50 = 50 %)
    """
    for (ox, oy, oz, ow, oh, od) in placed_coords:

        # ¿La nueva caja está justo encima de 'other'?
        if abs(by - (oy + oh)) >= 5:
            continue

        # Intersección en X
        ix0 = max(bx, ox)
        ix1 = min(bx + bw, ox + ow)
        if ix1 <= ix0:
            continue          # sin solapamiento en X

        # Intersección en Z
        iz0 = max(bz, oz)
        iz1 = min(bz + bd, oz + od)
        if iz1 <= iz0:
            continue          # sin solapamiento en Z

        overlap_area = (ix1 - ix0) * (iz1 - iz0)
        top_area     = ow * od                    # cara superior de 'other'

        if top_area > 0 and (overlap_area / top_area) > SUPPORT_LIMIT:
            return True       # sobrecarga → posición inválida

    return False              # ninguna caja debajo es aplastada en exceso


def is_blocking(new_box, placed):
    """
    BUG CORREGIDO #3 — la función original estaba bien escrita pero
    se aplicaba DESPUÉS de construir el dict. Aquí se mantiene igual
    pero ahora sí se llama consistentemente para todas las cajas.

    Retorna True si new_box (parada X) bloquea el acceso a una caja
    de parada anterior (Y < X) que ya está colocada más al fondo.

    Ejemplo de bloqueo:
      - Caja de Talara (prio=5) en Z=100 (cerca de puerta)
      - Caja de Chimbote (prio=0) en Z=200 (más al fondo)
      → Para descargar Chimbote habría que mover Talara primero. INVÁLIDO.

    La condición correcta es:
      new_box.prio > other.prio  (new_box es parada MÁS LEJANA)
      AND new_box.z < other.z    (new_box está MÁS CERCA de la puerta)
      AND solapan en XY          (bloqueo físico real)
    """
    np_  = new_box["delivery_priority"]
    nx0  = new_box["x"];  nx1 = nx0 + new_box["w"]
    ny0  = new_box["y"];  ny1 = ny0 + new_box["h"]
    nz   = new_box["z"]
    nz1  = nz + new_box["d"]

    for other in placed:
        op_ = other["delivery_priority"]
        if op_ >= np_:
            # other se descarga igual o después → no hay problema
            continue
        oz  = other["z"]
        oz1 = oz + other["d"]

        # new_box está completamente más cerca de la puerta que other
        # (cualquier solapamiento Z entre ellas ya es físicamente imposible
        #  porque están en zonas distintas; lo que importa es que new_box
        #  obstruya el ACCESO a other al abrir la puerta)
        if nz1 > oz:
            # new_box se mete dentro o detrás de other → no bloquea
            continue

        # Solapamiento en XY (proyección de la "sombra" de acceso)
        if _ov(nx0, nx1, other["x"], other["x"]+other["w"]) and \
           _ov(ny0, ny1, other["y"], other["y"]+other["h"]):
            return True

    return False

# ============================================================
# PACK_ITEMS
# ============================================================

def pack_items(sequence):
    placed        = []
    placed_coords = []
    unplaced      = []
    total_weight  = 0.0

    for idx in sequence:
        item  = items[idx]
        iw    = item["width"]
        ih    = item["height"]
        id_   = item["depth"]
        ifrag = item["fragility"]
        iprio = item["delivery_priority"]
        iwt   = item["weight"]

        if total_weight + iwt > MAX_W:
            unplaced.append(item)
            continue

        orients     = get_orientations(iw, ih, id_)
        z0, z1      = ZONE_RANGES[iprio]
        y_iter      = Y_RANGE_INV if ifrag > 0.7 else Y_RANGE
        placed_flag = False

        for (ow, oh, od) in orients:
            if placed_flag: break

            # Descarte temprano de orientaciones que no caben en el camión
            if ow > TRUCK_W or oh > TRUCK_H or od > TRUCK_D:
                continue

            # BUG CORREGIDO #2 (clave):
            # La profundidad od debe caber DENTRO de la zona del destino.
            # Si od > (z1 - z0), esta orientación jamás cabrá en la zona.
            if od > (z1 - z0):
                continue

            for y in y_iter:
                if placed_flag: break
                if y + oh > TRUCK_H: continue

                # Iterar Z solo dentro de la zona del destino
                # y verificar que la caja ENTERA quepa en la zona (z + od <= z1)
                for z in range(z0, z1, STEP):
                    if placed_flag: break
                    if z + od > z1:       # caja sobresale de su zona → skip
                        continue

                    for x in X_RANGE:
                        if x + ow > TRUCK_W: continue

                        # Colisión
                        collision = False
                        for (ox,oy,oz,ow2,oh2,od2) in placed_coords:
                            if (
                                _ov(x, x+ow, ox, ox+ow2) and
                                _ov(y, y+oh, oy, oy+oh2) and
                                _ov(z, z+od, oz, oz+od2)
                            ):
                                collision = True
                                break
                        if collision:
                            continue

                        # Soporte gravitacional
                        if not has_support(x, y, z, ow, od, placed_coords):
                            continue

                        # Restricción de sobrecarga superficial:
                        # ninguna caja debajo puede tener más del 50 %
                        # de su cara superior cubierta por esta nueva caja.
                        if causes_overload(x, y, z, ow, od, placed_coords):
                            continue

                        new_box = {
                            "id":                item["id"],
                            "tipo":              item["tipo"],
                            "x": x, "y": y, "z": z,
                            "w": ow, "h": oh, "d": od,
                            "weight":            iwt,
                            "fragility":         ifrag,
                            "destination":       item["destination"],
                            "delivery_priority": iprio,
                        }

                        if is_blocking(new_box, placed):
                            continue

                        placed.append(new_box)
                        placed_coords.append((x, y, z, ow, oh, od))
                        total_weight += iwt
                        placed_flag   = True
                        break

        if not placed_flag:
            unplaced.append(item)

    return placed, unplaced

# ============================================================
# FITNESS
# ============================================================

def fitness(sequence):
    key = seq_key(sequence)
    if key in _fitness_cache:
        return _fitness_cache[key]

    placed, _ = pack_items(sequence)

    if not placed:
        _fitness_cache[key] = -1.0
        return -1.0

    total_vol   = TRUCK_W * TRUCK_H * TRUCK_D
    used_vol    = sum(b["w"]*b["h"]*b["d"] for b in placed)
    vol_util    = used_vol / total_vol
    place_ratio = len(placed) / len(items)
    max_prio    = max(DELIVERY_ORDER.values())

    # Penalización frágiles en zona baja
    frag_pen = sum(
        b["fragility"] for b in placed
        if b["y"] < TRUCK_H * 0.3
    ) / max(len(placed), 1)

    # Penalización por desviación de zona Z objetivo
    # BUG CORREGIDO #3 en fitness:
    # target_z ahora usa el CENTRO de la zona del destino,
    # no una fórmula lineal que no coincidía con ZONE_RANGES.
    zone_pen = 0.0
    for box in placed:
        prio     = box["delivery_priority"]
        z0, z1   = ZONE_RANGES[prio]
        center_z = (z0 + z1) / 2
        z_err    = abs(box["z"] + box["d"]/2 - center_z) / TRUCK_D
        zone_pen += z_err
    zone_pen /= max(len(placed), 1)

    score = (
        vol_util    * 0.35 +
        place_ratio * 0.40 -
        frag_pen    * 0.10 -
        zone_pen    * 0.15
    )
    _fitness_cache[key] = score
    return score

# ============================================================
# SOLUCIÓN INICIAL GREEDY
# ============================================================

def build_initial_solution():
    """
    Orden lógico de carga:
    - Más lejano primero (Talara → ... → Chimbote)
    - Dentro de cada destino, más grande primero
    """
    return sorted(
        range(len(items)),
        key=lambda i: (
            -items[i]["delivery_priority"],
            -items[i]["volume"],
        )
    )

# ============================================================
# VECINDAD
# ============================================================

def get_neighbors(solution, n_neighbors):
    neighbors = []
    by_dest   = {}
    for pos, item_idx in enumerate(solution):
        dest = items[item_idx]["delivery_priority"]
        by_dest.setdefault(dest, []).append(pos)
    dest_keys = sorted(by_dest.keys())

    attempts = 0
    while len(neighbors) < n_neighbors and attempts < n_neighbors * 15:
        attempts += 1
        move_type = random.choices(
            ["swap_same", "swap_adj", "relocate"],
            weights=[0.50, 0.30, 0.20]
        )[0]

        if move_type == "swap_same":
            dest = random.choice(dest_keys)
            pos  = by_dest[dest]
            if len(pos) < 2: continue
            pi, pj   = random.sample(pos, 2)
            ns       = solution.copy()
            ns[pi], ns[pj] = ns[pj], ns[pi]
            neighbors.append((ns, ("ss", min(pi,pj), max(pi,pj))))

        elif move_type == "swap_adj":
            if len(dest_keys) < 2: continue
            di     = random.randint(0, len(dest_keys)-2)
            d1, d2 = dest_keys[di], dest_keys[di+1]
            if not by_dest[d1] or not by_dest[d2]: continue
            pi     = random.choice(by_dest[d1])
            pj     = random.choice(by_dest[d2])
            ns     = solution.copy()
            ns[pi], ns[pj] = ns[pj], ns[pi]
            neighbors.append((ns, ("sa", min(pi,pj), max(pi,pj))))

        elif move_type == "relocate":
            dest = random.choice(dest_keys)
            pos  = by_dest[dest]
            if len(pos) < 2: continue
            pi, pj = random.sample(pos, 2)
            ns     = solution.copy()
            val    = ns.pop(pi)
            ns.insert(pj, val)
            neighbors.append((ns, ("rl", min(pi,pj), max(pi,pj))))

    return neighbors

# ============================================================
# BÚSQUEDA TABÚ
# ============================================================

def tabu_search():
    current_sol   = build_initial_solution()
    current_score = fitness(current_sol)
    best_sol      = current_sol.copy()
    best_score    = current_score
    tabu_list     = {}
    no_imp        = 0
    history       = []

    bar = tqdm(range(MAX_ITERATIONS), desc="Búsqueda Tabú", colour="cyan")

    for iteration in bar:
        tabu_list = {k: v for k, v in tabu_list.items() if v > iteration}
        neighbors = get_neighbors(current_sol, NEIGHBORHOOD_SIZE)

        best_nbr       = None
        best_nbr_key   = None
        best_nbr_score = -999.0

        for nbr_sol, move_key in neighbors:
            score    = fitness(nbr_sol)
            is_tabu  = move_key in tabu_list
            aspires  = score > best_score

            if (not is_tabu) or aspires:
                if score > best_nbr_score:
                    best_nbr       = nbr_sol
                    best_nbr_key   = move_key
                    best_nbr_score = score

        if best_nbr is None and neighbors:
            scored = [(fitness(s), s, k) for s, k in neighbors]
            best_nbr_score, best_nbr, best_nbr_key = max(scored, key=lambda x: x[0])

        if best_nbr is None:
            break

        current_sol   = best_nbr
        current_score = best_nbr_score
        tabu_list[best_nbr_key] = iteration + TABU_TENURE

        if current_score > best_score:
            best_score = current_score
            best_sol   = current_sol.copy()
            no_imp     = 0
        else:
            no_imp += 1

        history.append((iteration + 1, best_score, current_score))

        bar.set_postfix({
            "Best":  round(best_score, 4),
            "Cur":   round(current_score, 4),
            "NoImp": no_imp,
            "Cache": len(_fitness_cache),
        })

        if no_imp >= MAX_NO_IMPROVE:
            print(f"\n  → Parada anticipada ({MAX_NO_IMPROVE} iters sin mejora).")
            break

    return best_sol, best_score, history

# ============================================================
# EJECUCIÓN
# ============================================================

print("\n" + "="*54)
print("  BÚSQUEDA TABÚ — ESTIBA 3D INTERPROVINCIAL")
print("="*54)
print(f"  Ítems          : {len(items)}")
print(f"  Destinos       : {list(DELIVERY_ORDER.keys())}")
print(f"  Camión         : {TRUCK_W}×{TRUCK_H}×{TRUCK_D} cm | {MAX_W} kg")
print(f"  Zonas Z        :", end="")
for dest, prio in sorted(DELIVERY_ORDER.items(), key=lambda x: x[1]):
    z0, z1 = ZONE_RANGES[prio]
    print(f"  {dest}:{z0}-{z1}", end="")
print()
print(f"  Tenure={TABU_TENURE} | MaxIter={MAX_ITERATIONS} | NoImp={MAX_NO_IMPROVE} | Vecindad={NEIGHBORHOOD_SIZE} | Step={STEP}")
print("="*54 + "\n")

start_time     = time.time()
start_datetime = datetime.now()

best_sol, best_score, history = tabu_search()

end_time      = time.time()
end_datetime  = datetime.now()
total_secs    = end_time - start_time
hours   = int(total_secs // 3600)
minutes = int((total_secs % 3600) // 60)
secs    = total_secs % 60

placed, unplaced = pack_items(best_sol)

total_vol   = TRUCK_W * TRUCK_H * TRUCK_D
used_vol    = sum(b["w"]*b["h"]*b["d"] for b in placed)
vol_pct     = (used_vol / total_vol) * 100
empty_space = total_vol - used_vol

print("\n" + "="*54)
print("  RESULTADO FINAL")
print("="*54)
print(f"{'Ítems colocados':<30} {f'{len(placed)} / {len(items)}':>22}")
print(f"{'Ítems no colocados':<30} {len(unplaced):>22}")
print(f"{'Utilización volumétrica':<30} {f'{vol_pct:.2f} %':>22}")
print(f"{'Espacio vacío':<30} {f'{empty_space:,.0f} cm³':>22}")
print(f"{'Mejor fitness':<30} {f'{best_score:.6f}':>22}")
print(f"{'Iters ejecutadas':<30} {len(history):>22}")
print(f"{'Evaluaciones cacheadas':<30} {len(_fitness_cache):>22}")
print(f"{'Tiempo':<30} {f'{hours:02d}:{minutes:02d}:{secs:05.2f}':>22}")
print("="*54)

# Verificar colisiones
colisiones = sum(
    1 for i, a in enumerate(placed)
    for j, b in enumerate(placed)
    if i < j and boxes_overlap(a, b)
)
print(f"\nColisiones detectadas: {colisiones}")

# Verificar orden de descarga
print("\nVerificación de zonas Z por destino:")
print(f"  {'Destino':<12} {'Zona esperada':>16} {'Z real min':>12} {'Z real max':>12} {'OK?':>6}")
print("  " + "-"*60)
violaciones = 0
for dest, prio in sorted(DELIVERY_ORDER.items(), key=lambda x: x[1]):
    z0, z1   = ZONE_RANGES[prio]
    cajas    = [b for b in placed if b["destination"] == dest]
    if not cajas:
        print(f"  {dest:<12} {f'{z0}–{z1}':>16} {'—':>12} {'—':>12} {'—':>6}")
        continue
    zmin_real = min(b["z"] for b in cajas)
    zmax_real = max(b["z"] + b["d"] for b in cajas)
    ok        = zmin_real >= z0 and zmax_real <= z1
    if not ok:
        violaciones += 1
    print(f"  {dest:<12} {f'{z0}–{z1}':>16} {zmin_real:>12} {zmax_real:>12} {'✓' if ok else '✗ FUERA':>6}")
print(f"\n  Destinos con violación de zona: {violaciones}")

print("\nDistribución por destino:")
print(f"  {'Destino':<12} {'Colocados':>10} {'%':>8}")
print("  " + "-"*34)
dest_count = {}
for box in placed:
    dest_count[box["destination"]] = dest_count.get(box["destination"], 0) + 1
for dest, prio in sorted(DELIVERY_ORDER.items(), key=lambda x: x[1]):
    cnt = dest_count.get(dest, 0)
    pct = (cnt / len(placed) * 100) if placed else 0
    print(f"  {dest:<12} {cnt:>10}   {pct:>5.1f} %")

# ── Exportar ─────────────────────────────────────────────────
ts = end_datetime.strftime('%Y-%m-%d_%H-%M-%S')
nombre_archivo = (
    f"estiba_tabu_{ts}"
    f"_TT{TABU_TENURE}_IT{MAX_ITERATIONS}"
    f"_NI{MAX_NO_IMPROVE}_NS{NEIGHBORHOOD_SIZE}_ST{STEP}.csv"
)

placed_df = pd.DataFrame(placed)
if len(placed_df) > 0:
    placed_df["truck_id"]     = truck["id"]
    placed_df["truck_width"]  = TRUCK_W
    placed_df["truck_height"] = TRUCK_H
    placed_df["truck_depth"]  = TRUCK_D
    placed_df.to_csv(nombre_archivo, index=False)
    print(f"\nResultados    : {nombre_archivo}")

if unplaced:
    pd.DataFrame(unplaced).to_csv("no_colocados_tabu.csv", index=False)
    print("No colocados  : no_colocados_tabu.csv")
else:
    print("Todos los ítems fueron colocados.")

history_csv = f"convergencia_tabu_{ts}.csv"
pd.DataFrame(
    history, columns=["iteracion","best_score","current_score"]
).to_csv(history_csv, index=False)
print(f"Convergencia  : {history_csv}")

# ── Historial de runs ─────────────────────────────────────────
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
    "cache_evaluaciones":  len(_fitness_cache),
    "violaciones_zona":    violaciones,
    "colisiones":          colisiones,
    "items_total":         len(items),
    "items_colocados":     len(placed),
    "items_no_colocados":  len(unplaced),
    "items_colocados_pct": round(len(placed)/len(items)*100, 2),
    "utilizacion_vol_pct": round(vol_pct, 2),
    "espacio_vacio_cm3":   round(empty_space, 2),
    "mejor_fitness":       round(best_score, 6),
    "tiempo_segundos":     round(total_secs, 2),
    "truck_id":            truck["id"],
    "truck_ancho":         TRUCK_W,
    "truck_alto":          TRUCK_H,
    "truck_profundidad":   TRUCK_D,
}

log_df = pd.DataFrame([log_entry])
try:
    existing = pd.read_csv(log_path)
    log_df   = pd.concat([existing, log_df], ignore_index=True)
    log_df.to_csv(log_path, index=False)
    print(f"Historial     : {log_path} ({len(log_df)} runs)")
except FileNotFoundError:
    log_df.to_csv(log_path, index=False)
    print(f"Historial     : {log_path} (creado)")
except PermissionError:
    alt = f"historial_runs_tabu_{ts}.csv"
    log_df.to_csv(alt, index=False)
    print(f"Historial     : {alt}")
except Exception as e:
    print(f"Error historial: {e}")