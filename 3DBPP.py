#Importar y leer CSV
import pandas as pd
import random
from tqdm import tqdm

# Cargar dataset
df = pd.read_csv("dataset_estiba.csv")

# Convertir a lista de diccionarios
items = df.to_dict(orient="records")

df_trucks = pd.read_csv("dataset_camiones.csv")

# elegir uno (o probar varios)
truck_data = df_trucks.iloc[0]

truck = {
    "width": truck_data["width"],
    "height": truck_data["height"],
    "depth": truck_data["depth"],
    "max_weight": truck_data["max_payload"]
}

#Generar soluciones
def generate_solution_valid():
    placed = []

    sorted_items = sorted(items, key=lambda x: -x["weight"])

    print("Ordenando: ", len(sorted_items), " objetos.")
    print("\n--- CAMIÓN SELECCIONADO ---")
    print(f"ID: {truck_data['truck_id']}")
    print(f"Dimensiones: {truck['width']} x {truck['height']} x {truck['depth']} cm")
    print(f"Capacidad máxima: {truck['max_weight']} kg")

    for item in tqdm(sorted_items, desc="Colocando items"):
        w, h, d = item["width"], item["height"], item["depth"]

        placed_flag = False

        step = 10  # cm

        for x in range(0, int(truck["width"]), step):
            for z in range(0, int(truck["depth"]), step):
                for y in range(0, int(truck["height"]), step):

                    new_box = {
                        "x": x, "y": y, "z": z,
                        "w": w, "h": h, "d": d,
                        "weight": item["weight"],
                        "fragility": item["fragility"],
                        "destination": item["destination"]
                    }

                    if not fits_in_truck(x, y, z, w, h, d):
                        continue

                    collision = False
                    for other in placed:
                        if boxes_overlap(new_box, other):
                            collision = True
                            break
                    if collision:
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

        unplaced = []

        if not placed_flag:
            unplaced.append(item)

    return placed

#Evaluacion multiobjetivo
def evaluate_solution(solution):
    placed = solution["placed"]
    unplaced = solution["unplaced"]

    volume_used = 0
    fragility_penalty = 0
    order_penalty = 0
    weight_penalty = 0

    total_weight = 0

    for i in range(len(placed)):
        box_i = placed[i]

        volume_used += box_i["w"] * box_i["h"] * box_i["d"]
        total_weight += box_i["w"]  # ⚠️ aquí deberías usar weight real si lo guardas

        for j in range(len(placed)):
            if i == j:
                continue

            box_j = placed[j]

            # Fragilidad (simplificada)
            if box_j["y"] > box_i["y"]:
                fragility_penalty += 1

    # penalizar lo que NO se cargó
    unplaced_penalty = len(unplaced) * 1000

    if total_weight > truck["max_weight"]:
        weight_penalty += 5000

    return (
        volume_used,
        -fragility_penalty,
        -order_penalty,
        -weight_penalty,
        -unplaced_penalty   
    )

def genetic_algorithm(generations=50, pop_size=30):
    population = [generate_solution_valid() for _ in range(pop_size)]

    for gen in tqdm(range(generations), desc="Evolución GA"):
        evaluations = [evaluate_solution(sol) for sol in population]

        front = pareto_front(population, evaluations)

        new_population = front.copy()

        while len(new_population) < pop_size:
            p1, p2 = random.sample(front, 2)
            child = crossover(p1, p2)

            if random.random() < 0.1:
                child = mutate(child)

            new_population.append(child)

        population = new_population

    final_eval = [evaluate_solution(sol) for sol in population]
    return pareto_front(population, final_eval)

#DOMINANCIA DE PARETO
def dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))

#FRENTE DE PARETO
def pareto_front(population, evaluations):
    front = []

    for i in range(len(population)):
        dominated = False
        for j in range(len(population)):
            if dominates(evaluations[j], evaluations[i]):
                dominated = True
                break
        if not dominated:
            front.append(population[i])

    return front

#OPERADORES GENETICOS 
def crossover(p1, p2):
    point = random.randint(1, len(p1)-1)
    return p1[:point] + p2[point:]


def mutate(solution):
    new_sol = solution.copy()
    i = random.randint(0, len(solution)-1)

    step = 10

    new_sol[i] = (
        random.randrange(0, int(truck["width"]), step),
        random.randrange(0, int(truck["height"]), step),
        random.randrange(0, int(truck["depth"]), step)
    )
    return new_sol

# #ALGORITMOS GENETICOS MULTIOBJETIVO
# def genetic_algorithm(generations=30, pop_size=15):
#     population = [generate_solution_valid() for _ in range(pop_size)]

#     for gen in range(generations):
#         evaluations = [evaluate_solution(sol) for sol in population]

#         front = pareto_front(population, evaluations)

#         new_population = front.copy()

#         while len(new_population) < pop_size:
#             p1, p2 = random.sample(front, 2)
#             child = crossover(p1, p2)

#             if random.random() < 0.1:
#                 child = mutate(child)

#             new_population.append(child)

#         population = new_population

#         print(f"Generación {gen} - soluciones Pareto: {len(front)}")

#     final_eval = [evaluate_solution(sol) for sol in population]
#     return pareto_front(population, final_eval)


#COLISIONES
def boxes_overlap(a, b):
    return (
        a["x"] < b["x"] + b["w"] and a["x"] + a["w"] > b["x"] and
        a["y"] < b["y"] + b["h"] and a["y"] + a["h"] > b["y"] and
        a["z"] < b["z"] + b["d"] and a["z"] + a["d"] > b["z"]
    )

#ENTRA EN EL CAMION
def fits_in_truck(x, y, z, w, h, d):
    return (
        x + w <= truck["width"] and
        y + h <= truck["height"] and
        z + d <= truck["depth"]
    )

#TIENE SOPORTE
def has_support(box, placed):
    # si está en el suelo
    if box["y"] == 0:
        return True

    # verificar si está sobre otra caja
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

#EXECUTE
pareto_solutions = genetic_algorithm()

print("\nNúmero de soluciones óptimas (Pareto):", len(pareto_solutions))



# =============================
# VISUALIZACIÓN 3D
# =============================

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def draw_box(ax, x, y, z, dx, dy, dz, color):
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

    # Dibujar items
    for i, item in enumerate(items):
        x, y, z = solution[i]

        w = item["width"]
        h = item["height"]
        d = item["depth"]
        frag = item["fragility"]
        dest = item["destination"]

        # 🎨 Color por fragilidad
        if frag > 0.7:
            color = "red"
        elif frag > 0.4:
            color = "orange"
        else:
            color = "green"

        draw_box(ax, x, y, z, w, h, d, color)

    # Dibujar camión (wireframe visual)
    draw_box(ax, 0, 0, 0,
             truck["width"],
             truck["height"],
             truck["depth"],
             "blue")

    # Límites
    ax.set_xlim(0, truck["width"])
    ax.set_ylim(0, truck["height"])
    ax.set_zlim(0, truck["depth"])

    ax.set_xlabel("Width (cm)")
    ax.set_ylabel("Height (cm)")
    ax.set_zlabel("Depth (cm)")

    plt.title("Visualización 3D - Estiba del Camión")
    plt.show()

    # Mostrar la primera solución de Pareto
if len(pareto_solutions) > 0:
    visualize_solution(pareto_solutions[0])

for i in range(min(3, len(pareto_solutions))):
    print(f"\nMostrando solución {i+1}")
    visualize_solution(pareto_solutions[i])


#otra vis
import plotly.graph_objects as go

def visualize_interactive(solution):
    fig = go.Figure()

    # Dibujar cada item
    for i, item in enumerate(items):
        x, y, z = solution[i]
        w = item["width"]
        h = item["height"]
        d = item["depth"]
        frag = item["fragility"]

        # Color por fragilidad
        if frag > 0.7:
            color = "red"
        elif frag > 0.4:
            color = "orange"
        else:
            color = "green"

        fig.add_trace(go.Mesh3d(
            x=[x, x+w, x+w, x, x, x+w, x+w, x],
            y=[y, y, y+h, y+h, y, y, y+h, y+h],
            z=[z, z, z, z, z+d, z+d, z+d, z+d],
            opacity=0.5,
            color=color,
            hovertext=f"""
            ID: {item['id']}
            Tipo: {item['tipo']}
            Peso: {item['weight']}
            Fragilidad: {item['fragility']}
            Destino: {item['destination']}
            """,
            hoverinfo="text",
            name=f'Item {i}'
        ))

    # Dibujar contenedor (wireframe)
    fig.add_trace(go.Mesh3d(
        x=[0, truck["width"], truck["width"], 0, 0, truck["width"], truck["width"], 0],
        y=[0, 0, truck["height"], truck["height"], 0, 0, truck["height"], truck["height"]],
        z=[0, 0, 0, 0, truck["depth"], truck["depth"], truck["depth"], truck["depth"]],
        opacity=0.1,
        color='blue',
        name='Camión'
    ))

    fig.update_layout(
        title="Estiba 3D Interactiva",
        scene=dict(
            xaxis_title='Width',
            yaxis_title='Height',
            zaxis_title='Depth'
        )
    )

    fig.show()
    

    visualize_interactive(pareto_solutions[0])