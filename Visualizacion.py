import pandas as pd
import plotly.graph_objects as go

# =============================
# CARGA
# =============================

nombrecsv= "estiba_tabu_2026-05-28_11-52-38_TT5_IT30_NI10_NS15_ST10.csv"
df = pd.read_csv(nombrecsv)

if df.empty:
    print("Archivo vacío")
    exit()

truck = {
    "width": df["truck_width"].iloc[0],
    "height": df["truck_height"].iloc[0],
    "depth": df["truck_depth"].iloc[0]
}

# =============================
# FUNCIÓN CAJA 3D
# =============================

def create_box_mesh(x, y, z, w, h, d):
    vertices = [
        [x, y, z],
        [x+w, y, z],
        [x+w, y+h, z],
        [x, y+h, z],
        [x, y, z+d],
        [x+w, y, z+d],
        [x+w, y+h, z+d],
        [x, y+h, z+d]
    ]

    x_v = [v[0] for v in vertices]
    y_v = [v[1] for v in vertices]
    z_v = [v[2] for v in vertices]

    I = [0,0,0,1,1,2,2,3,4,4,5,6]
    J = [1,2,3,2,5,3,6,7,5,6,6,7]
    K = [2,3,1,5,6,6,7,4,6,7,4,4]

    return x_v, y_v, z_v, I, J, K

# =============================
# FIGURA
# =============================

fig = go.Figure()

# =============================
# COLORES CAJAS
# =============================

def get_color(city):
    # if frag > 0.7:
    #     return "#d62728"  
    # elif frag > 0.4:
    #     return "#ff7f0e"  
    # else:
    #     return "#2ca02c"  

    colors = {
        "Chimbote": "blue",
        "Trujillo": "red",
        "Chiclayo": "green",
        "Piura":    "yellow",
        "Sullana":  "purple",
        "Talara":   "orange"
    }
    return colors.get(city, "gray")


# =============================
# DIBUJAR ITEMS
# =============================

for _, item in df.iterrows():

    x, y, z = item["x"], item["y"], item["z"]
    w, h, d = item["w"], item["h"], item["d"]

    color = get_color(item["destination"])

    x_v, y_v, z_v, I, J, K = create_box_mesh(x, y, z, w, h, d)

    fig.add_trace(go.Mesh3d(
        x=x_v,
        y=y_v,
        z=z_v,
        i=I,
        j=J,
        k=K,
        color=color,
        opacity=0.95,
        flatshading=False,  
        lighting=dict(
            ambient=0.5,
            diffuse=0.8,
            roughness=0.9,
            specular=0.2
        ),
        name=f'Item {item["id"]}',
        hovertext=f"""
        ID: {item["id"]}
        Tipo: {item["tipo"]}
        Peso: {item["weight"]}
        Fragilidad: {item["fragility"]}
        Destino: {item["destination"]}
        """,
        hoverinfo="text"
    ))

# =============================
# BORDES (para realismo tipo CAD)
# =============================

def draw_edges(x, y, z, w, h, d):
    lines = [
        # base
        [(x,y,z),(x+w,y,z)],
        [(x+w,y,z),(x+w,y,z+d)],
        [(x+w,y,z+d),(x,y,z+d)],
        [(x,y,z+d),(x,y,z)],

        # top
        [(x,y+h,z),(x+w,y+h,z)],
        [(x+w,y+h,z),(x+w,y+h,z+d)],
        [(x+w,y+h,z+d),(x,y+h,z+d)],
        [(x,y+h,z+d),(x,y+h,z)],

        # verticales
        [(x,y,z),(x,y+h,z)],
        [(x+w,y,z),(x+w,y+h,z)],
        [(x+w,y,z+d),(x+w,y+h,z+d)],
        [(x,y,z+d),(x,y+h,z+d)]
    ]

    for l in lines:
        fig.add_trace(go.Scatter3d(
            x=[l[0][0], l[1][0]],
            y=[l[0][1], l[1][1]],
            z=[l[0][2], l[1][2]],
            mode='lines',
            line=dict(color='black', width=2),
            showlegend=False
        ))

# Bordes de cada caja
for _, item in df.iterrows():
    draw_edges(item["x"], item["y"], item["z"],
               item["w"], item["h"], item["d"])

# =============================
# PISO 
# =============================

fig.add_trace(go.Surface(
    x=[[0, truck["width"]], [0, truck["width"]]],
    y=[[0, 0], [0, 0]],
    z=[[0, 0], [truck["depth"], truck["depth"]],
    ],
    showscale=False,
    opacity=0.5
))

# =============================
# AJUSTES VISUALES
# =============================

fig.update_layout(
    title="Guia de Estiba",

    scene=dict(
        xaxis_title="Ancho (cm)",
        yaxis_title="Alto (cm)",
        zaxis_title="Largo (cm)",

        aspectmode='manual',
        aspectratio=dict(x=1, y=1, z=4),

        camera=dict(
            eye=dict(x=2.5, y=2.5, z=1.8)
        )
    ),

    margin=dict(l=0, r=0, b=0, t=40)
)

# =============================
# OUTPUT
# =============================

fig.show()
fig.write_html("estiba_realista.html")

print("✅ Archivo generado: ", nombrecsv)