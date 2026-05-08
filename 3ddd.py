import pandas as pd
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# =============================
# CARGA DATOS
# =============================

df = pd.read_csv("dataset_estiba.csv")
items = df.to_dict(orient="records")

df_trucks = pd.read_csv("dataset_camiones.csv")
truck_data = df_trucks.iloc[0]

truck = {
    "width": truck_data["width"],
    "height": truck_data["height"],
    "depth": truck_data["depth"],
    "max_weight": truck_data["max_payload"]
}

# =============================
# FUNCIONES FÍSICAS
# =============================

def fits_in_truck(x, y, z, w, h, d):
    return (
        x + w <= truck["width"] and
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
    if box["y"] == 0:
        return True

    for other in placed:
        if (
            abs(box["y"] - (other["y"] + other["h"])) < 1 and
            box["x"] < other["x"] + other["w"] and
            box["x"] + box["w"] > other["x"] and
            box["z"] < other["z"] + other["d"] and
            box["z"] + box["d"] > other["z"]
        ):
            return True

    return False

# =============================
# GENERAR SOLUCIÓN
# =============================

def generate_solution():
    placed = []
    unplaced = []

    sorted_items = sorted(items, key=lambda x: -x["weight"])

    step = 10  # cm

    for item in sorted_items:
        w, h, d = item["width"], item["height"], item["depth"]

        placed_flag = False

        for x in range(0, int(truck["width"]), step):
            for z in range(0, int(truck["depth"]), step):
                for y in range(0, int(truck["height"]), step):

                    new_box = {
                        "x": x, "y": y, "z": z,
                        "w": w, "h": h, "d": d,
                        "weight": item["weight"],
                        "fragility": item["fragility"],
                        "destination": item["destination"],
                        "id": item["id"]
                    }

                    if not fits_in_truck(x, y, z, w, h, d):
                        continue

                    if any(boxes_overlap(new_box, b) for b in placed):
                        continue

                    if not has_support(new_box, placed):
                        continue

                    placed.append(new_box)
                    placed_flag = True
                    break

                if placed_flag:
                    break
            if placed_flag:
                break

        if not placed_flag:
            unplaced.append(item)

    return {"placed": placed, "unplaced": unplaced}

# =============================
# EVALUACIÓN MULTIOBJETIVO
# =============================

def evaluate_solution(solution):
    placed = solution["placed"]
    unplaced = solution["unplaced"]

    volume = 0
    frag_penalty = 0
    weight = 0

    for i in range(len(placed)):
        a = placed[i]

        volume += a["w"] * a["h"] * a["d"]
        weight += a["weight"]

        for j in range(len(placed)):
            if i == j:
                continue
            b = placed[j]

            if b["y"] > a["y"] and b["weight"] > a["weight"]:
                if a["fragility"] > 0.6:
                    frag_penalty += 1

    weight_penalty = 0
    if weight > truck["max_weight"]:
        weight_penalty = 10000

    unplaced_penalty = len(unplaced) * 5000

    return (
        volume,
        -frag_penalty,
        -weight_penalty,
        -unplaced_penalty
    )

# =============================
# PARETO
# =============================

def dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

def pareto_front(population, evaluations):
    front = []
    for i in range(len(population)):
        if not any(dominates(evaluations[j], evaluations[i]) for j in range(len(population)) if j != i):
            front.append(population[i])
    return front

# =============================
# GA SIMPLIFICADO (REGENERACIÓN)
# =============================

def genetic_algorithm(generations=20, pop_size=10):
    population = [generate_solution() for _ in range(pop_size)]

    for _ in tqdm(range(generations), desc="Evolución"):
        evaluations = [evaluate_solution(sol) for sol in population]

        front = pareto_front(population, evaluations)

        # regenerar población desde Pareto (más estable)
        new_population = front.copy()

        while len(new_population) < pop_size:
            new_population.append(generate_solution())

        population = new_population

    final_eval = [evaluate_solution(sol) for sol in population]
    return pareto_front(population, final_eval)

# =============================
# VISUALIZACIÓN
# =============================

def draw_box(ax, box, color):
    x, y, z = box["x"], box["y"], box["z"]
    dx, dy, dz = box["w"], box["h"], box["d"]

    vertices = [
        [(x,y,z), (x+dx,y,z), (x+dx,y+dy,z), (x,y+dy,z)],
        [(x,y,z+dz), (x+dx,y,z+dz), (x+dx,y+dy,z+dz), (x,y+dy,z+dz)],
        [(x,y,z), (x,y,z+dz), (x,y+dy,z+dz), (x,y+dy,z)],
        [(x+dx,y,z), (x+dx,y,z+dz), (x+dx,y+dy,z+dz), (x+dx,y+dy,z)],
        [(x,y,z), (x+dx,y,z), (x+dx,y,z+dz), (x,y,z+dz)],
        [(x,y+dy,z), (x+dx,y+dy,z), (x+dx,y+dy,z+dz), (x,y+dy,z+dz)]
    ]

    ax.add_collection3d(Poly3DCollection(vertices, alpha=0.5, facecolor=color))

def visualize_solution(solution):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    for box in solution["placed"]:
        frag = box["fragility"]

        if frag > 0.7:
            color = "red"
        elif frag > 0.4:
            color = "orange"
        else:
            color = "green"

        draw_box(ax, box, color)

    ax.set_xlim(0, truck["width"])
    ax.set_ylim(0, truck["height"])
    ax.set_zlim(0, truck["depth"])

    ax.set_xlabel("Width (cm)")
    ax.set_ylabel("Height (cm)")
    ax.set_zlabel("Depth (cm)")

    plt.title("Estiba del Camión")
    plt.show()

# =============================
# EJECUCIÓN
# =============================

pareto_solutions = genetic_algorithm()

print("\nSoluciones Pareto:", len(pareto_solutions))

if pareto_solutions:
    visualize_solution(pareto_solutions[0])