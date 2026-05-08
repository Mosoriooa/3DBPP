import pandas as pd
import random

def generate_item(i):
    tipo = random.choice([
        "caja_pequena",
        "caja_mediana",
        "caja_grande",
        "bulto",
        "pallet",
        "irregular"
    ])

    if tipo == "caja_pequena":
        w, h, d = random.randint(20,40), random.randint(20,40), random.randint(20,40)
        weight = random.uniform(2,10)
        fragility = random.uniform(0.6,1.0)

    elif tipo == "caja_mediana":
        w, h, d = random.randint(40,70), random.randint(40,70), random.randint(40,70)
        weight = random.uniform(10,25)
        fragility = random.uniform(0.4,0.8)

    elif tipo == "caja_grande":
        w, h, d = random.randint(70,120), random.randint(70,120), random.randint(70,120)
        weight = random.uniform(25,60)
        fragility = random.uniform(0.2,0.6)

    elif tipo == "bulto":
        w, h, d = random.randint(50,100), random.randint(30,80), random.randint(50,100)
        weight = random.uniform(15,40)
        fragility = random.uniform(0.3,0.7)

    elif tipo == "pallet":
        w, h, d = random.randint(100,120), random.randint(100,150), random.randint(100,120)
        weight = random.uniform(80,300)
        fragility = random.uniform(0.0,0.3)

    else:  # irregular
        w, h, d = random.randint(30,120), random.randint(30,120), random.randint(30,120)
        weight = random.uniform(5,80)
        fragility = random.uniform(0.2,0.9)

    return {
        "id": i,
        "tipo": tipo,
        "width": w,     # cm
        "height": h,    # cm
        "depth": d,     # cm
        "weight": round(weight,2),  # kg
        "fragility": round(fragility,2),
        "destination": random.choice(["Chimbote","Trujillo","Chiclayo","Piura", "Sullana",  "Talara"]),
        "stackable": random.choice([0,1])
    }


def generate_dataset(n=100):
    data = [generate_item(i) for i in range(n)]
    return pd.DataFrame(data)


df = generate_dataset(200)

# 🔥 IMPORTANTE: usar raw string para evitar error de rutas
df.to_csv(r"D:\Universidad\TESIS\dataset_estiba.csv", index=False)

print(df.head())