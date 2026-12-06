"""Generates the v3 Session 01 notebooks: 6 worked notebooks, 9 exercises and their solutions.

Run from the repo root:  python tools/generadores/gen_s01_v3_notebooks.py
Then add the badges:     python tools/add_open_in_badges.py

Edit the notebooks here, not in the .ipynb: an exercise is a copy of its worked notebook with
one cell replaced (marked ✎), and its solution is the same copy with that cell solved, so all
three are built from the same cells below. Plan: course/plans/v3_S01_plan.md, section 6.
"""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[2]
NB = RAIZ / "sessions/01_learning/notebooks"
RAW = "https://raw.githubusercontent.com/EAFIT-IA/si7011-DeepLearning/main"
FIG = RAW + "/sessions/01_learning/figures/"
AUTOR = "**Juan David Martínez Vargas · Universidad EAFIT**"
ATRIB = ("*Adaptado de* S. Raschka y Lightning AI, "
         "[Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/) "
         "· código original: [Lightning-AI/dl-fundamentals](https://github.com/Lightning-AI/dl-fundamentals).")


class Celda:
    def __init__(self, tipo, fuente, clave=None):
        self.tipo, self.fuente, self.clave = tipo, fuente.strip("\n").replace("@RAW@", RAW), clave


def md(s, clave=None):
    return Celda("md", s, clave)


def py(s, clave=None):
    return Celda("py", s, clave)


def fig(nombre, ancho=520):
    return f'<img src="{FIG}{nombre}" width="{ancho}">'


def seccion(n):
    return md({1: "## 1) Librerías", 2: "## 2) Cargar los datos", 3: "## 3) Visualizar los datos",
               4: "## 4) Implementar el modelo", 5: "## 5) DataLoader", 6: "## 6) Ciclo de entrenamiento",
               7: "## 7) Evaluar", 8: "## 8) Opcional: frontera de decisión"}[n])


def no_se_usa(n, razon):
    return [seccion(n), md(f"*No se usa en este notebook: {razon}*")]


def titulo(num, nombre, resumen, atribucion=False):
    t = f"# SI7011 · Sesión 01 · {num} {nombre}\n{AUTOR}\n\n{resumen}"
    if atribucion:
        t += "\n\n" + ATRIB
    return md(t, "titulo")


# ---------------------------------------------------------------- shared cells

LIBRERIAS = """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

plt.style.use("@RAW@/tools/si7011.mplstyle")   # el estilo de las diapositivas
AZUL, NARANJA, TEAL, ROJO, GRIS = "#1f6fb4", "#d9631e", "#167d78", "#c0392b", "#9aa0a6"
DATOS = "@RAW@/sessions/01_learning/data/"
torch.__version__
"""

LIBRERIAS_PYTORCH = """
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

plt.style.use("@RAW@/tools/si7011.mplstyle")   # el estilo de las diapositivas
AZUL, NARANJA, TEAL, ROJO, GRIS = "#1f6fb4", "#d9631e", "#167d78", "#c0392b", "#9aa0a6"
DATOS = "@RAW@/sessions/01_learning/data/"
torch.__version__
"""

GRAFICAR_DATOS = """
def graficar_datos(X, y, ax=None):
    ax = ax or plt.gca()
    ax.plot(X[y == 0, 0], X[y == 0, 1], "D", color=AZUL, markersize=7, label="clase 0")
    ax.plot(X[y == 1, 0], X[y == 1, 1], "^", color=NARANJA, markersize=8, label="clase 1")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="upper left")
"""

GRAFICAR_FRONTERA = """
def graficar_frontera(w, b, ax=None, **estilo):
    # P1-10: la frontera es donde z = w₁x₁ + w₂x₂ + b = 0, es decir x₂ = −(w₁x₁ + b) / w₂
    ax = ax or plt.gca()
    w1, w2, b = float(w[0]), float(w[1]), float(b)
    x1 = np.array([-5.0, 5.0])
    ax.plot(x1, -(w1 * x1 + b) / w2, **{"color": TEAL, "lw": 3, **estilo})
"""

DATOS_JUGUETE_PLOT = """
plt.figure(figsize=(5, 5))
graficar_datos(X, y)
plt.xlim(-5, 5)
plt.ylim(-5, 5)
plt.show()
"""

LUNAS = """
X, y = make_moons(n_samples=640, noise=0.2, random_state=1)
X.shape, y.shape
"""

PARTIR = """
# P2-21: separar ANTES de entrenar; la validación no se toca durante el entrenamiento
X_ent, X_val, y_ent, y_val = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
X_ent.shape, X_val.shape
"""

TENSORES = """
X_ent_t = torch.tensor(X_ent, dtype=torch.float32)
y_ent_t = torch.tensor(y_ent, dtype=torch.float32).view(-1, 1)   # forma (n, 1), como los logits
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
"""

ENTRENAR_EPOCA = """
def entrenar_epoca(modelo, cargador, optimizador):
    modelo.train()
    for x, y in cargador:                                         # un mini-lote a la vez
        logits = modelo(x)                                        # 1. forward
        perdida = F.binary_cross_entropy_with_logits(logits, y)   # 2. costo del lote
        optimizador.zero_grad()                                   #    borrar las pendientes viejas
        perdida.backward()                                        # 3. una pendiente por parámetro
        optimizador.step()                                        # 4. w ← w − η ∂L/∂w
"""

CALCULAR_EXACTITUD = """
@torch.no_grad()   # evaluar no necesita pendientes
def calcular_exactitud(modelo, cargador):
    modelo.eval()
    correctos, total = 0, 0
    for x, y in cargador:
        pred = (modelo(x) > 0).float()   # z > 0  ⇔  ŷ = σ(z) > 0.5
        correctos += (pred == y).sum().item()
        total += len(y)
    return correctos / total
"""

FRONTERA_MALLA = """
@torch.no_grad()
def graficar_frontera_malla(modelo, X, y, ax=None):
    # pinta cada punto del plano con la clase que predice el modelo
    ax = ax or plt.gca()
    x1, x2 = np.meshgrid(np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200),
                         np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 200))
    malla = torch.tensor(np.c_[x1.ravel(), x2.ravel()], dtype=torch.float32)
    clase = (modelo.eval()(malla) > 0).reshape(x1.shape).numpy()
    ax.contourf(x1, x2, clase, levels=[-0.5, 0.5, 1.5], colors=[AZUL, NARANJA], alpha=0.15)
    ax.contour(x1, x2, clase, levels=[0.5], colors=TEAL, linewidths=2.5)
    graficar_datos(X, y, ax)
"""

MLP_COMPLETA = """
class MLP(nn.Module):
    def __init__(self, num_entradas, num_ocultas):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(num_entradas, num_ocultas),   # capa oculta: W₁ (ocultas × entradas), b₁
            nn.ReLU(),                              # φ
            nn.Linear(num_ocultas, 1),              # salida: W₂ (1 × ocultas), b₂
        )

    def forward(self, x):
        return self.capas(x)   # logits
"""

# ---------------------------------------------------------------- 1.1 La neurona artificial


def nb_1_1():
    return [
        titulo("1.1", "La neurona artificial",
               "Una neurona calcula un **puntaje** z = w·x + b y decide la clase por su signo. "
               "Aquí no hay entrenamiento: los pesos los elegimos a mano. Diapositivas P1-06 a P1-11.",
               atribucion=True),
        seccion(1), py(LIBRERIAS),
        seccion(2),
        md("Los **datos de juguete**: 20 ejemplos, dos características (x₁, x₂) y una etiqueta, 0 o 1."),
        py('df = pd.read_csv(DATOS + "datos_juguete.tsv", sep="\\t")\ndf'),
        py('X = df[["x1", "x2"]].values\ny = df["label"].values'),
        py("X.shape   # (ejemplos, características)"),
        py("y"),
        py("np.bincount(y)   # ejemplos por clase"),
        seccion(3), py(GRAFICAR_DATOS), py(DATOS_JUGUETE_PLOT),
        seccion(4),
        md(f"{fig('s01_f22e_numbers.svg')}\n\nLa neurona multiplica cada entrada por su peso, suma y añade el sesgo b (P1-06). "
           "La construimos paso a paso."),
        md("### Paso 1: los parámetros"),
        py("""
class Neurona:
    def __init__(self, w, b):
        self.w = torch.tensor(w)   # un peso por entrada
        self.b = torch.tensor(b)   # el sesgo
"""),
        py("neurona = Neurona(w=[0.5, -1.0, 2.0], b=0.5)   # los números de P1-07"),
        py("neurona.w"),
        py("neurona.b"),
        md("### Paso 2: el puntaje z, con un ciclo"),
        py("""
class Neurona:
    def __init__(self, w, b):
        self.w = torch.tensor(w)
        self.b = torch.tensor(b)

    def forward(self, x):
        z = self.b
        for i in range(len(self.w)):
            z = z + self.w[i] * x[i]   # P1-06: w₁x₁ + w₂x₂ + w₃x₃ + b
        return z
"""),
        py("neurona = Neurona(w=[0.5, -1.0, 2.0], b=0.5)\nx = torch.tensor([2.0, 1.0, -1.0])\nneurona.forward(x)   # P1-07: z = −1.5"),
        md(f"### El producto punto\n\n{fig('s01_f36_dot_product.svg')}\n\n"
           "La suma de productos wᵢxᵢ es el **producto punto** `w @ x`: grande si x apunta como w, "
           "cero si son perpendiculares, negativo si apuntan en sentidos opuestos (P1-08)."),
        py("w = torch.tensor([1.0, 1.0])"),
        py("w @ torch.tensor([2.0, 2.0])     # misma dirección → positivo"),
        py("w @ torch.tensor([1.0, -1.0])    # perpendiculares → cero"),
        py("w @ torch.tensor([-2.0, -2.0])   # sentidos opuestos → negativo"),
        md("### Paso 3: el puntaje con el producto punto"),
        py("""
class Neurona:
    def __init__(self, w, b):
        self.w = torch.tensor(w)
        self.b = torch.tensor(b)

    def forward(self, x):
        return self.w @ x + self.b   # P1-06: z = w·x + b
"""),
        py("neurona = Neurona(w=[0.5, -1.0, 2.0], b=0.5)\nneurona.forward(x)   # el mismo −1.5, sin ciclo"),
        md("### Paso 4: predecir la clase\nClase 1 si z > 0; clase 0 si no."),
        py("""
class Neurona:
    def __init__(self, w, b):
        self.w = torch.tensor(w)
        self.b = torch.tensor(b)

    def forward(self, x):
        return self.w @ x + self.b

    def predecir(self, x):
        return int(self.forward(x) > 0)
"""),
        md("**Revisa tu respuesta de la diapositiva P1-11:** w = (1, 1), b = −1. ¿Qué puntos son de la clase 1?"),
        py("""
neurona = Neurona(w=[1.0, 1.0], b=-1.0)
puntos = {"P": [2.0, 1.0], "Q": [0.0, 0.0], "R": [1.0, 0.5]}
for nombre, p in puntos.items():
    x = torch.tensor(p)
    print(nombre, " z =", neurona.forward(x).item(), " → clase", neurona.predecir(x))
"""),
        md("### La neurona sobre los datos de juguete\nAhora hay dos entradas, así que dos pesos. Los elegimos a mano."),
        py("neurona = Neurona(w=[1.0, 1.0], b=0.0)"),
        py("X_t = torch.tensor(X, dtype=torch.float32)   # de NumPy a PyTorch\nX_t[0], y[0]"),
        py("neurona.forward(X_t[0]), neurona.predecir(X_t[0])"),
        *no_se_usa(5, "todavía no entrenamos."),
        *no_se_usa(6, "los pesos los elegimos a mano. En la parte 2 la neurona los aprende."),
        seccion(7),
        py("""
def calcular_exactitud(modelo, X, y):
    correctos = 0
    for x_i, y_i in zip(X, y):
        correctos += int(modelo.predecir(x_i) == y_i)
    return correctos / len(y)
"""),
        py('print(f"Exactitud: {calcular_exactitud(neurona, X_t, y):.0%}")', "exactitud"),
        seccion(8),
        md(f"{fig('s01_f37_decision_boundary.svg')}\n\nLa frontera es la recta donde z = 0. "
           "De un lado la neurona dice *clase 1*; del otro, *clase 0* (P1-10)."),
        py(GRAFICAR_FRONTERA),
        py("""
plt.figure(figsize=(5, 5))
graficar_datos(X, y)
graficar_frontera(neurona.w, neurona.b)
plt.xlim(-5, 5)
plt.ylim(-5, 5)
plt.show()
""", "frontera"),
        md("## Tu turno\nCambia w y b hasta que **todos** los puntos queden del lado correcto (exactitud 100 %). "
           "Pista: w apunta hacia el lado de la clase 1; b mueve la recta sin girarla (P1-09).", "tu_turno"),
        py("""
neurona = Neurona(w=[1.0, 1.0], b=0.0)   # ← cambia estos números
print(f"Exactitud: {calcular_exactitud(neurona, X_t, y):.0%}")
plt.figure(figsize=(5, 5))
graficar_datos(X, y)
graficar_frontera(neurona.w, neurona.b)
plt.xlim(-5, 5)
plt.ylim(-5, 5)
plt.show()
""", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 1.2 La capa lineal


def nb_1_2():
    return [
        titulo("1.2", "La capa lineal",
               "**Lo nuevo:** muchas neuronas a la vez. Apiladas, sus pesos forman una matriz W: "
               "cada fila es una neurona. Diapositivas P1-13 a P1-20.", atribucion=True),
        seccion(1), py(LIBRERIAS + "\nfrom torch import nn"),
        seccion(2),
        md("Los mismos datos de juguete del notebook 1.1, ahora directamente como tensores."),
        py('df = pd.read_csv(DATOS + "datos_juguete.tsv", sep="\\t")\n'
           'X = torch.tensor(df[["x1", "x2"]].values, dtype=torch.float32)\n'
           'y = torch.tensor(df["label"].values)'),
        py("X.shape, y.shape"),
        py("torch.bincount(y)"),
        seccion(3), py(GRAFICAR_DATOS), py(DATOS_JUGUETE_PLOT),
        seccion(4),
        md("### La neurona del notebook 1.1"),
        py("""
class Neurona:
    def __init__(self, w, b):
        self.w = torch.tensor(w)
        self.b = torch.tensor(b)

    def forward(self, x):
        return self.w @ x + self.b   # z = w·x + b

    def predecir(self, x):
        return int(self.forward(x) > 0)
"""),
        md("### Tres neuronas sobre el mismo ejemplo"),
        py("""
n1 = Neurona(w=[2.0, 1.0], b=-1.5)
n2 = Neurona(w=[1.0, 1.0], b=0.0)
n3 = Neurona(w=[0.0, 1.0], b=-1.0)
"""),
        py("x = X[0]\nx"),
        py("[n1.forward(x), n2.forward(x), n3.forward(x)]   # tres puntajes, uno por neurona"),
        md(f"{fig('s01_f30e_all.svg')}\n\nApilamos los pesos: **la fila i de W es la neurona i** (P1-13, P1-14)."),
        py("W = torch.stack([n1.w, n2.w, n3.w])\nW"),
        py("W.shape   # (neuronas, entradas)"),
        py("b = torch.stack([n1.b, n2.b, n3.b])\nb"),
        py("z = W @ x + b   # P1-14: z = W x + b\nz"),
        md("Los mismos tres puntajes, en una sola operación."),
        md("### La clase `CapaLineal`, paso a paso"),
        py("""
class CapaLineal:
    def __init__(self, W, b):
        self.W = W   # forma (m, d): m neuronas, d entradas
        self.b = b   # forma (m,): un sesgo por neurona
"""),
        py("""
class CapaLineal:
    def __init__(self, W, b):
        self.W = W
        self.b = b

    def forward(self, x):
        return self.W @ x + self.b   # P1-14: un ejemplo
"""),
        py("capa = CapaLineal(W, b)\ncapa.forward(x)"),
        md(f"{fig('s01_f38_layer_dimensions.svg')}\n\nW (m × d) · x (d) + b (m) = z (m) (P1-15)."),
        py("W.shape, x.shape, b.shape, capa.forward(x).shape"),
        md(f"### Un lote de ejemplos\n\n{fig('s01_f39_batch.svg')}\n\n"
           "Con un lote X de forma (n, d): Z = X Wᵀ + b. Una fila por ejemplo, una columna por neurona (P1-16)."),
        py("""
class CapaLineal:
    def __init__(self, W, b):
        self.W = W
        self.b = b

    def forward(self, X):
        return X @ self.W.T + self.b   # P1-16: Z = X Wᵀ + b, un lote
"""),
        py("capa = CapaLineal(W, b)\nZ = capa.forward(X)"),
        py("X.shape, capa.W.T.shape, Z.shape   # (n, d) · (d, m) → (n, m)"),
        py("Z[0], z   # la fila 0 de Z es el ejemplo 0"),
        md("### `nn.Linear`: la capa de PyTorch"),
        py("""
torch.manual_seed(0)
capa = nn.Linear(3, 4)    # 3 entradas, 4 neuronas
X5 = torch.randn(5, 3)    # un lote: 5 ejemplos, 3 características
Z5 = capa(X5)
Z5.shape                  # P1-17: una fila por ejemplo, una columna por neurona
"""),
        md("**Revisa tu respuesta de la diapositiva P1-18:** ¿cuántos números aprende `nn.Linear(3, 4)`?"),
        py("capa.weight.shape   # una fila por neurona"),
        py("capa.bias.shape     # un sesgo por neurona"),
        py("sum(p.numel() for p in capa.parameters())   # 4·3 pesos + 4 sesgos"),
        md("### Nuestra capa y `nn.Linear` calculan lo mismo\nCopiamos nuestra W y nuestra b en un `nn.Linear(2, 3)`."),
        py("""
lineal = nn.Linear(2, 3)
with torch.no_grad():   # copiar no es entrenar
    lineal.weight.copy_(W)
    lineal.bias.copy_(b)
torch.allclose(lineal(X), Z)
"""),
        *no_se_usa(5, "todavía no entrenamos."),
        *no_se_usa(6, "los pesos los elegimos a mano."),
        *no_se_usa(7, "no hay una sola predicción: cada neurona da su propio puntaje."),
        seccion(8),
        md("Cada neurona, es decir cada fila de W, tiene su propia frontera."),
        py(GRAFICAR_FRONTERA),
        py("""
plt.figure(figsize=(5, 5))
graficar_datos(X, y)
for i, linea in enumerate(["-", "--", ":"]):
    graficar_frontera(W[i], b[i], ls=linea, label=f"fila {i} de W")
plt.legend(loc="lower right")
plt.xlim(-5, 5)
plt.ylim(-5, 5)
plt.show()
"""),
        md("## Tu turno\nAñade una cuarta neurona con los pesos que quieras. **Antes de correr la celda**, "
           "escribe la forma que esperas para W, b y Z.", "tu_turno"),
        py("""
n4 = Neurona(w=[-1.0, 0.5], b=0.0)   # ← tu neurona
W4 = torch.stack([n1.w, n2.w, n3.w, n4.w])
b4 = torch.stack([n1.b, n2.b, n3.b, n4.b])
Z4 = CapaLineal(W4, b4).forward(X)
W4.shape, b4.shape, Z4.shape
""", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 1.3 Autograd y descenso de gradiente

ENTRENAR_1_3 = """
def entrenar(modelo, eta, pasos):
    costos = []
    for paso in range(pasos):
        y_hat = modelo.forward(X)        # 1. forward
        L = costo_bce(y_hat, y)          # 2. costo
        L.backward()                     # 3. backward: una pendiente por parámetro
        with torch.no_grad():            # 4. el paso no se registra en el grafo
            modelo.w -= eta * modelo.w.grad   # P2-10: w ← w − η ∂L/∂w
            modelo.b -= eta * modelo.b.grad
        modelo.w.grad.zero_()            # borrar las pendientes para el próximo paso
        modelo.b.grad.zero_()
        costos.append(L.item())
    return costos
"""


def nb_1_3():
    return [
        titulo("1.3", "Autograd y descenso de gradiente",
               "**Lo nuevo:** los parámetros **aprenden**. PyTorch calcula la pendiente del costo "
               "(autograd) y el descenso de gradiente da un paso contra ella. Diapositivas P2-02 a P2-16.",
               atribucion=True),
        seccion(1), py(LIBRERIAS),
        seccion(2),
        md("Los datos de juguete de 1.1 y 1.2. La etiqueta y es ahora un número real (0.0 o 1.0) porque entra en el costo."),
        py('df = pd.read_csv(DATOS + "datos_juguete.tsv", sep="\\t")\n'
           'X = torch.tensor(df[["x1", "x2"]].values, dtype=torch.float32)\n'
           'y = torch.tensor(df["label"].values, dtype=torch.float32)'),
        py("X.shape, y.shape"),
        py("y"),
        seccion(3), py(GRAFICAR_DATOS), py(DATOS_JUGUETE_PLOT),
        seccion(4),
        md(f"### 4a) La pendiente con autograd\n\n{fig('s01_f20b_slope.svg')}\n\n"
           "Primero un costo de **un solo** parámetro: L(w) = (w − 3)². Su mínimo está en w = 3 y su pendiente es 2(w − 3)."),
        py("w = torch.tensor(1.0, requires_grad=True)   # PyTorch registra cada operación con w"),
        py("L = (w - 3) ** 2\nL"),
        py("L.backward()   # calcula la pendiente dL/dw\nw.grad         # 2·(1 − 3) = −4"),
        md("La pendiente es negativa: si w sube, el costo baja. El descenso de gradiente da un paso **contra** "
           "la pendiente, de tamaño η (P2-10)."),
        py("""
def descenso(eta, pasos=10):
    w = torch.tensor(1.0, requires_grad=True)
    historia = [w.item()]
    for paso in range(pasos):
        L = (w - 3) ** 2
        L.backward()              # w.grad = dL/dw
        with torch.no_grad():     # el paso no se registra en el grafo
            w -= eta * w.grad     # P2-10: w ← w − η ∂L/∂w
        w.grad.zero_()            # borrar la pendiente vieja
        historia.append(w.item())
    return historia
"""),
        py("descenso(eta=0.1, pasos=2)   # P2-10: 1 → 1.4 → 1.72"),
        md("**Revisa tu respuesta de la diapositiva P2-11:** η = 0.05, 0.4 y 1.1."),
        py("""
plt.figure(figsize=(8, 4))
for eta, color in [(0.05, AZUL), (0.4, TEAL), (1.1, ROJO)]:
    plt.plot(descenso(eta), "o-", color=color, label=f"η = {eta}")
plt.axhline(3, color=GRIS, ls="--")   # el mínimo
plt.xlabel("paso")
plt.ylabel("w")
plt.legend()
plt.show()
"""),
        md("El ejemplo de la diapositiva P2-13: una neurona con x = 2, b = −2 y etiqueta y = 1."),
        py("""
w = torch.tensor(1.0, requires_grad=True)
z = w * 2 - 2                             # z = w·x + b
L = -torch.nn.functional.logsigmoid(z)    # la pérdida binaria cuando y = 1
L.backward()
w.grad                                    # P2-13: tensor(-1.)
"""),
        md(f"### 4b) La neurona con sigmoide\n\n{fig('s01_f40_logistic_regression.svg')}\n\n"
           "La neurona de 1.1 con σ como activación: ŷ = σ(z) es la probabilidad de la clase 1 (P2-02, P2-03). "
           "Arranca con una neurona que apunta al lado equivocado: w = (1, −1), b = 0."),
        py("""
class NeuronaSigmoide:
    def __init__(self, w, b):
        self.w = torch.tensor(w, requires_grad=True)   # ahora PyTorch sigue a w y b
        self.b = torch.tensor(b, requires_grad=True)
"""),
        py("""
class NeuronaSigmoide:
    def __init__(self, w, b):
        self.w = torch.tensor(w, requires_grad=True)
        self.b = torch.tensor(b, requires_grad=True)

    def forward(self, X):
        z = X @ self.w + self.b    # un puntaje por ejemplo
        return torch.sigmoid(z)    # P2-02: σ(z) = 1 / (1 + e^(−z))
"""),
        py("modelo = NeuronaSigmoide(w=[1.0, -1.0], b=0.0)\nmodelo.forward(X[:3])   # tres probabilidades"),
        md("### El costo: entropía cruzada binaria\nUna pérdida por ejemplo (P2-05); el costo L es su promedio (P2-07)."),
        py("""
def costo_bce(y_hat, y):
    perdidas = -(y * torch.log(y_hat) + (1 - y) * torch.log(1 - y_hat))   # P2-05
    return perdidas.mean()                                              # P2-07: L = promedio
"""),
        py("costo_bce(modelo.forward(X), y)"),
        py("torch.nn.functional.binary_cross_entropy(modelo.forward(X), y)   # la versión de PyTorch: el mismo número"),
        *no_se_usa(5, "cada paso usa los 20 ejemplos a la vez. El DataLoader llega en el notebook 1.4."),
        seccion(6),
        md("Los cuatro pasos de cada iteración: forward, costo, backward y el paso de descenso."),
        py(ENTRENAR_1_3),
        py("modelo = NeuronaSigmoide(w=[1.0, -1.0], b=0.0)\ncostos = entrenar(modelo, eta=@ETA@, pasos=30)", "entrenar"),
        py("""
plt.figure(figsize=(8, 4))
plt.plot(costos, color=AZUL)
plt.xlabel("paso")
plt.ylabel("costo L (BCE)")
plt.show()
""", "curva"),
        py("modelo.w, modelo.b   # los pesos aprendidos"),
        py("modelo.w.grad.shape == modelo.w.shape   # P2-16: una pendiente por peso"),
        seccion(7),
        py("""
with torch.no_grad():
    y_hat = modelo.forward(X)
pred = (y_hat > 0.5).float()   # ŷ > 0.5  ⇔  z > 0 (P2-03)
print(f"Exactitud: {(pred == y).float().mean():.0%}")
"""),
        seccion(8),
        md("La frontera antes (gris) y después de entrenar (teal)."),
        py(GRAFICAR_FRONTERA),
        py("""
plt.figure(figsize=(5, 5))
graficar_datos(X, y)
graficar_frontera([1.0, -1.0], 0.0, color=GRIS, ls="--", lw=2)   # antes
graficar_frontera(modelo.w.detach(), modelo.b.detach())          # después
plt.xlim(-5, 5)
plt.ylim(-5, 5)
plt.show()
"""),
        md("## Tu turno\nEntrena con 5, 30 y 100 pasos. ¿Desde qué paso la exactitud llega al 100 %? "
           "¿Sigue bajando el costo después? ¿Por qué entrenamos con el costo y no con la exactitud (P2-04)?", "tu_turno"),
        py("""
for pasos in [5, 30, 100]:
    modelo = NeuronaSigmoide(w=[1.0, -1.0], b=0.0)
    costos = entrenar(modelo, eta=@ETA@, pasos=pasos)
    with torch.no_grad():
        exactitud = ((modelo.forward(X) > 0.5).float() == y).float().mean()
    print(f"{pasos:4d} pasos: costo {costos[-1]:.3f}, exactitud {exactitud:.0%}")
""", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 1.4 Regresión logística en PyTorch

ENTRENAR_1_4 = """
@torch.no_grad()
def calcular_costo(modelo, X, y):
    modelo.eval()
    return F.binary_cross_entropy_with_logits(modelo(X), y).item()


def entrenar(tam_lote, num_epocas=15, eta=0.5):
    torch.manual_seed(1)   # el mismo punto de partida en cada corrida
    modelo = RegresionLogistica(num_entradas=X.shape[1])
    optimizador = torch.optim.SGD(modelo.parameters(), lr=eta)
    cargador = DataLoader(datos_ent, batch_size=tam_lote, shuffle=True)
    costos = [calcular_costo(modelo, X_ent_t, y_ent_t)]
    for epoca in range(num_epocas):
        entrenar_epoca(modelo, cargador, optimizador)
        costos.append(calcular_costo(modelo, X_ent_t, y_ent_t))   # costo en TODO el entrenamiento
    return modelo, costos
"""


def nb_1_4():
    return [
        titulo("1.4", "Regresión logística en PyTorch",
               "**Lo nuevo:** el paso escrito a mano de 1.3 se vuelve **el ciclo de PyTorch**: `nn.Module`, "
               "`DataLoader`, optimizador y mini-lotes. Es el mismo ciclo de todo el curso. Diapositivas P2-18 a P2-23.",
               atribucion=True),
        seccion(1), py(LIBRERIAS_PYTORCH),
        seccion(2),
        md(f"Las **medias lunas**: dos clases que ninguna recta separa del todo. 640 ejemplos: "
           f"512 para entrenar y 128 para validar (P2-21).\n\n{fig('s01_f43_data_split.svg')}"),
        py(LUNAS, "datos"),
        py("np.bincount(y)"),
        py(PARTIR),
        py("np.bincount(y_ent), np.bincount(y_val)"),
        seccion(3),
        py(GRAFICAR_DATOS),
        py("""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
graficar_datos(X_ent, y_ent, ax1)
graficar_datos(X_val, y_val, ax2)
ax1.set_title("entrenamiento")
ax2.set_title("validación")
plt.show()
""", "ver_datos"),
        seccion(4),
        md(f"{fig('s01_f40_logistic_regression.svg')}\n\nLa neurona de 1.3, ahora como `nn.Module`. Paso a paso."),
        py("""
class RegresionLogistica(nn.Module):
    def __init__(self, num_entradas):
        super().__init__()
        self.lineal = nn.Linear(num_entradas, 1)   # una neurona: z = w·x + b
"""),
        py("torch.manual_seed(1)\nmodelo = RegresionLogistica(num_entradas=X.shape[1])\nmodelo.lineal.weight, modelo.lineal.bias"),
        py("""
class RegresionLogistica(nn.Module):
    def __init__(self, num_entradas):
        super().__init__()
        self.lineal = nn.Linear(num_entradas, 1)

    def forward(self, x):
        return self.lineal(x)   # el puntaje z (los «logits»), sin σ
"""),
        md("`forward` devuelve el puntaje z. La sigmoide va dentro del costo `binary_cross_entropy_with_logits`, "
           "que así es más estable; para ver probabilidades usamos `torch.sigmoid`."),
        py("""
torch.manual_seed(1)
modelo = RegresionLogistica(num_entradas=X.shape[1])
with torch.no_grad():
    z = modelo(torch.tensor(X[:3], dtype=torch.float32))
z, torch.sigmoid(z)
"""),
        seccion(5),
        py(TENSORES),
        py("X_ent_t.shape, y_ent_t.shape"),
        py("datos_ent = TensorDataset(X_ent_t, y_ent_t)\ndatos_val = TensorDataset(X_val_t, y_val_t)\nlen(datos_ent)"),
        py("datos_ent[0]   # un ejemplo: (x, y)"),
        py("cargador_ent = DataLoader(datos_ent, batch_size=32, shuffle=True)   # orden nuevo en cada época\n"
           "cargador_val = DataLoader(datos_val, batch_size=128)"),
        py("len(cargador_ent)   # 512 / 32 = 16 iteraciones por época (P2-18)"),
        py("x_lote, y_lote = next(iter(cargador_ent))\nx_lote.shape, y_lote.shape"),
        seccion(6),
        md(f"{fig('s01_f28_training_loop.svg')}\n\nLos cuatro pasos de P2-20 dentro de una función, "
           "`entrenar_epoca`, que usarán todos los notebooks del curso."),
        py(ENTRENAR_EPOCA),
        md("Para comparar, una función que entrena desde el mismo punto de partida y anota el costo "
           "sobre todo el entrenamiento al final de cada época."),
        py(ENTRENAR_1_4),
        py("modelo_completo, costos_completo = entrenar(tam_lote=512)   # lote completo: 1 paso por época\n"
           "modelo, costos_32 = entrenar(tam_lote=32)                   # mini-lotes de 32: 16 pasos por época",
           "entrenar"),
        py("""
plt.figure(figsize=(8, 4))
plt.plot(costos_completo, color=GRIS, ls="--", lw=2, label="lote completo")
plt.plot(costos_32, color=TEAL, lw=3, label="mini-lotes de 32")
plt.xlabel("época")
plt.ylabel("costo de entrenamiento (BCE)")
plt.legend()
plt.show()
""", "curva"),
        seccion(7),
        py(CALCULAR_EXACTITUD),
        py('exactitud_val = calcular_exactitud(modelo, cargador_val)\nprint(f"Exactitud de validación: {exactitud_val:.1%}")'),
        py("""
resultados = {
    "datos": "medias lunas: make_moons(640, noise=0.2), 512 entrenamiento / 128 validación",
    "eta": 0.5, "epocas": 15,
    "costo_lote_completo": costos_completo,
    "costo_mini_lote_32": costos_32,
    "exactitud_val": exactitud_val,
    "w": modelo.lineal.weight.flatten().tolist(),
    "b": modelo.lineal.bias.item(),
}
with open("resultados_1_4.json", "w") as f:
    json.dump(resultados, f, indent=1)
""", "guardar"),
        seccion(8),
        md("Una sola neurona solo puede trazar una recta (P2-23)."),
        py(GRAFICAR_FRONTERA),
        py("""
plt.figure(figsize=(6, 4.5))
graficar_datos(X_val, y_val)
graficar_frontera(modelo.lineal.weight[0].detach(), modelo.lineal.bias.detach())
plt.xlim(-1.7, 2.7)
plt.ylim(-1.3, 1.8)
plt.title(f"validación: {exactitud_val:.0%}")
plt.show()
""", "frontera"),
        md("## Tu turno\n**Revisa tu respuesta de la diapositiva P2-19:** el mismo modelo y el mismo η durante "
           "diez épocas, con lotes de 8 y de 128. ¿Cuál llega a un costo más bajo? ¿Cuál hace más pasos por época?",
           "tu_turno"),
        py("""
plt.figure(figsize=(8, 4))
for tam_lote, color in [(8, TEAL), (128, GRIS)]:
    _, costos = entrenar(tam_lote, num_epocas=10)
    plt.plot(costos, color=color, lw=2.5, label=f"lotes de {tam_lote}")
plt.xlabel("época")
plt.ylabel("costo de entrenamiento (BCE)")
plt.legend()
plt.show()
""", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 1.5 MLP: XOR y media luna

CARGADORES = """
def crear_cargadores(X_ent, y_ent, X_val, y_val, tam_lote=32):
    a_tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    datos_ent = TensorDataset(a_tensor(X_ent), a_tensor(y_ent).view(-1, 1))
    datos_val = TensorDataset(a_tensor(X_val), a_tensor(y_val).view(-1, 1))
    return (DataLoader(datos_ent, batch_size=tam_lote, shuffle=True),
            DataLoader(datos_val, batch_size=len(datos_val)))
"""

ENTRENAR_1_5 = """
def entrenar(modelo, cargador, num_epocas=@EPOCAS@, eta=@ETA_MLP@):
    optimizador = torch.optim.SGD(modelo.parameters(), lr=eta)
    for epoca in range(num_epocas):
        entrenar_epoca(modelo, cargador, optimizador)
    return modelo
"""


def nb_1_5():
    return [
        titulo("1.5", "MLP: XOR y media luna",
               "**Lo nuevo:** una **capa oculta** con ReLU. Las secciones 5 a 7 son las de 1.4, sin cambios. "
               "Diapositivas P3-02 a P3-15.", atribucion=True),
        seccion(1), py(LIBRERIAS_PYTORCH),
        seccion(2),
        md("Dos conjuntos: **XOR** (P3-02) y las medias lunas de 1.4."),
        py('xor = pd.read_csv(DATOS + "xor.csv")\nxor.head()'),
        py('X_xor = xor[["x1", "x2"]].values\ny_xor = xor["class label"].values\nX_xor.shape, np.bincount(y_xor)'),
        py("X_xor_ent, X_xor_val, y_xor_ent, y_xor_val = train_test_split(\n"
           "    X_xor, y_xor, test_size=0.2, random_state=1, stratify=y_xor)"),
        py("X, y = make_moons(n_samples=640, noise=0.2, random_state=1)   # las lunas de 1.4\n"
           "X_ent, X_val, y_ent, y_val = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)"),
        md("Estandarizamos las lunas, como en el ejercicio 2.B: así la MLP entrena de forma más fiable. "
           "La media y la desviación salen **solo** del entrenamiento."),
        py("media, desv = X_ent.mean(axis=0), X_ent.std(axis=0)\n"
           "X_ent = (X_ent - media) / desv\nX_val = (X_val - media) / desv\nmedia, desv"),
        seccion(3),
        md(fig("s01_f44_xor.svg")),
        py(GRAFICAR_DATOS),
        py("""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
graficar_datos(X_xor_ent, y_xor_ent, ax1)
graficar_datos(X_ent, y_ent, ax2)
ax1.set_title("XOR")
ax2.set_title("medias lunas")
plt.show()
"""),
        seccion(4),
        md(f"{fig('s01_f30phi_hidden.svg')}\n\nLa capa oculta: h = φ(W x + b), con φ = ReLU (P3-07)."),
        py("""
class MLP(nn.Module):
    def __init__(self, num_entradas, num_ocultas):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(num_entradas, num_ocultas),   # capa oculta: W₁ (ocultas × entradas), b₁
            nn.ReLU(),                              # φ
            nn.Linear(num_ocultas, 1),              # salida: W₂ (1 × ocultas), b₂
        )
"""),
        py("modelo = MLP(num_entradas=2, num_ocultas=8)\nmodelo.capas"),
        md(f"{fig('s01_f45_mlp_shapes.svg')}"),
        py("[(nombre, p.shape) for nombre, p in modelo.named_parameters()]"),
        py("sum(p.numel() for p in modelo.parameters())   # P3-08: 8·2 + 8 + 1·8 + 1 = 33"),
        py(MLP_COMPLETA, "modelo"),
        py("modelo = MLP(num_entradas=2, num_ocultas=8)\nmodelo(torch.tensor([[0.5, -0.2]]))   # un logit"),
        md("Para comparar, la regresión logística de 1.4: una MLP **sin** capa oculta."),
        py("""
class RegresionLogistica(nn.Module):
    def __init__(self, num_entradas):
        super().__init__()
        self.lineal = nn.Linear(num_entradas, 1)

    def forward(self, x):
        return self.lineal(x)
"""),
        seccion(5),
        md("Lo mismo de 1.4, dentro de una función porque ahora hay dos conjuntos de datos."),
        py(CARGADORES),
        py("cargador_xor_ent, cargador_xor_val = crear_cargadores(X_xor_ent, y_xor_ent, X_xor_val, y_xor_val)\n"
           "cargador_ent, cargador_val = crear_cargadores(X_ent, y_ent, X_val, y_val)\n"
           "len(cargador_xor_ent), len(cargador_ent)"),
        seccion(6),
        md("`entrenar_epoca` es la de 1.4, sin cambios."),
        py(ENTRENAR_EPOCA),
        py(ENTRENAR_1_5),
        md("### XOR: una recta contra una capa oculta"),
        py("""
torch.manual_seed(1)
lineal_xor = entrenar(RegresionLogistica(2), cargador_xor_ent)
torch.manual_seed(1)
mlp_xor = entrenar(MLP(2, @OCULTAS_XOR@), cargador_xor_ent)
"""),
        md("### Medias lunas: 1, 2 y 8 unidades ocultas"),
        py("""
modelos = {}
torch.manual_seed(1)
modelos["regresión logística"] = entrenar(RegresionLogistica(2), cargador_ent)
for h in [1, 2, 8]:
    torch.manual_seed(1)
    modelos[f"ocultas = {h}"] = entrenar(MLP(2, h), cargador_ent)
""", "entrenar_lunas"),
        seccion(7),
        py(CALCULAR_EXACTITUD),
        py('print(f"XOR, regresión logística: {calcular_exactitud(lineal_xor, cargador_xor_val):.0%}")\n'
           'print(f"XOR, MLP con @OCULTAS_XOR@ ocultas:    {calcular_exactitud(mlp_xor, cargador_xor_val):.0%}")'),
        md("**Revisa tu respuesta de la diapositiva P3-10:** ¿cuántas unidades ocultas necesitan las medias lunas?"),
        py("""
exactitudes = {nombre: calcular_exactitud(m, cargador_val) for nombre, m in modelos.items()}
for nombre, exactitud in exactitudes.items():
    print(f"{nombre:20s} {exactitud:.1%}")
""", "exactitudes"),
        py("""
with open("resultados_1_5.json", "w") as f:
    json.dump({"exactitud_val_lunas": exactitudes,
               "exactitud_val_xor": {"regresión logística": calcular_exactitud(lineal_xor, cargador_xor_val),
                                     "MLP": calcular_exactitud(mlp_xor, cargador_xor_val)}}, f, indent=1)
""", "guardar"),
        seccion(8),
        py(FRONTERA_MALLA),
        py("""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
graficar_frontera_malla(lineal_xor, X_xor_val, y_xor_val, ax1)
graficar_frontera_malla(mlp_xor, X_xor_val, y_xor_val, ax2)
ax1.set_title("XOR · regresión logística")
ax2.set_title("XOR · MLP")
plt.show()
"""),
        py("""
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
for ax, (nombre, m) in zip(axes, modelos.items()):
    graficar_frontera_malla(m, X_val, y_val, ax)
    ax.set_title(f"{nombre}: {exactitudes[nombre]:.0%}")
    ax.get_legend().remove()
plt.show()
""", "fronteras_lunas"),
        md("## Tu turno\nPrueba 3 y 32 unidades ocultas. ¿Mejora la exactitud de validación? ¿Cambia la forma de la frontera?",
           "tu_turno"),
        py("""
for h in [3, 32]:   # ← prueba otros valores
    torch.manual_seed(1)
    m = entrenar(MLP(2, h), cargador_ent)
    print(f"ocultas = {h}: {calcular_exactitud(m, cargador_val):.1%}")
""", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 1.6 Del entrenamiento a la predicción

PREPARAR = """
# la preparación se calcula SOLO con el entrenamiento y se aplica igual a todo lo demás
media, desv = X_ent.mean(axis=0), X_ent.std(axis=0)

def preparar(X):
    return (X - media) / desv

media, desv
"""


def nb_1_6():
    return [
        titulo("1.6", "Del entrenamiento a la predicción",
               "**Lo nuevo:** el modelo entrenado **sale del notebook**. Se guarda en un archivo, se carga en un "
               "modelo nuevo y predice sobre datos que nunca vio. Diapositivas P3-16 y P3-17."),
        seccion(1), py(LIBRERIAS_PYTORCH),
        seccion(2),
        md("Las medias lunas de 1.4 y 1.5."),
        py(LUNAS, "datos"),
        py(PARTIR),
        md("Estandarizamos las características (como en el ejercicio 2.B). Lo que importa aquí: un punto nuevo "
           "tendrá que pasar por **la misma** `preparar` antes de llegar al modelo."),
        py(PREPARAR),
        seccion(3),
        py(GRAFICAR_DATOS),
        py("""
plt.figure(figsize=(6, 4.5))
graficar_datos(X_ent, y_ent)
plt.show()
""", "ver_datos"),
        seccion(4),
        md("La MLP de 1.5, completa."),
        py(MLP_COMPLETA),
        seccion(5),
        py(CARGADORES),
        py("cargador_ent, cargador_val = crear_cargadores(preparar(X_ent), y_ent, preparar(X_val), y_val)"),
        seccion(6),
        py(ENTRENAR_EPOCA),
        py("""
torch.manual_seed(1)
modelo = MLP(num_entradas=X.shape[1], num_ocultas=8)
optimizador = torch.optim.SGD(modelo.parameters(), lr=@ETA_MLP@)
for epoca in range(@EPOCAS@):
    entrenar_epoca(modelo, cargador_ent, optimizador)
"""),
        seccion(7),
        py(CALCULAR_EXACTITUD),
        py('print(f"Exactitud de validación: {calcular_exactitud(modelo, cargador_val):.1%}")'),
        md(f"### Guardar\n\n{fig('s01_f46_pipeline.svg', 640)}\n\n"
           "Lo que aprendió el modelo son sus parámetros: `state_dict` los reúne, uno por cada W y cada b (P3-17)."),
        py("modelo.state_dict().keys()"),
        py('torch.save(modelo.state_dict(), "mlp.pt")                     # el modelo\n'
           'torch.save({"media": media, "desv": desv}, "preparacion.pt")   # la preparación de los datos'),
        md("### Cargar en un modelo nuevo\nImagina otro programa: allí se crea una MLP nueva, con pesos al azar, "
           "y `load_state_dict` le pone los que guardamos."),
        py(f"nuevo = MLP(num_entradas=X.shape[1], num_ocultas=8)\n"
           f'nuevo.load_state_dict(torch.load("mlp.pt"))\n'
           f'prep = torch.load("preparacion.pt", weights_only=False)\n'
           f"nuevo.eval()"),
        py("x_val = torch.tensor(preparar(X_val), dtype=torch.float32)\n"
           "with torch.no_grad():\n    iguales = torch.allclose(modelo(x_val), nuevo(x_val))\n"
           "iguales   # el mismo modelo: las mismas salidas"),
        md("### Predecir\nUn punto nuevo llega **sin preparar**: primero la misma preparación, luego el modelo, luego σ."),
        py("""
def predecir(modelo, x_nuevo):
    x = (np.array(x_nuevo) - prep["media"]) / prep["desv"]       # la misma preparación
    x = torch.tensor(x, dtype=torch.float32).view(1, -1)          # un ejemplo → un lote de 1
    with torch.no_grad():
        p = torch.sigmoid(modelo(x)).item()                       # probabilidad de la clase 1
    return int(p > 0.5), p
"""),
        py("predecir(nuevo, [0.5, -0.2])   # (clase, probabilidad)", "prediccion"),
        seccion(8),
        md("La frontera del modelo cargado, en las unidades originales de los datos."),
        py("""
@torch.no_grad()
def graficar_frontera_malla(modelo, X, y, ax=None):
    ax = ax or plt.gca()
    x1, x2 = np.meshgrid(np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200),
                         np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 200))
    malla = np.c_[x1.ravel(), x2.ravel()]
    clase = np.array([predecir(modelo, p)[0] for p in malla]).reshape(x1.shape)
    ax.contourf(x1, x2, clase, levels=[-0.5, 0.5, 1.5], colors=[AZUL, NARANJA], alpha=0.15)
    ax.contour(x1, x2, clase, levels=[0.5], colors=TEAL, linewidths=2.5)
    graficar_datos(X, y, ax)
""", "frontera_def"),
        py("plt.figure(figsize=(6, 4.5))\ngraficar_frontera_malla(nuevo, X_val, y_val)\nplt.show()", "frontera"),
        md("## Tu turno\nEscribe cinco puntos a mano. Antes de correr la celda, adivina la clase de cada uno "
           "mirando la figura de arriba.", "tu_turno"),
        py("""
puntos = [[0.0, 0.5], [1.0, 0.0], [2.0, 0.5], [-1.0, 0.5], [0.5, -0.5]]   # ← tus cinco puntos
for p in puntos:
    clase, prob = predecir(nuevo, p)
    print(p, "→ clase", clase, f"(probabilidad de la clase 1: {prob:.2f})")
""", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- exercises

def marca(eid, texto):
    return md(f"### ✎ Ejercicio {eid}\n{texto}")


def ejercicio(eid, carpeta, base, nombre_base, tit, tarea, pregunta, cambios_ej, cambios_sol,
              quitar=("tu_turno", "tu_turno_codigo")):
    """cambios_*: {clave: [celdas]} — la celda con esa clave se reemplaza por esas celdas;
    la clave "_fin" añade celdas al final."""
    def construir(cambios, solucion):
        celdas = []
        for c in base():
            if c.clave == "titulo":
                pie = "Solución del ejercicio" if solucion else "Ejercicio"
                celdas.append(md(f"# SI7011 · Sesión 01 · {pie} {eid}: {tit}\n{AUTOR}\n\n"
                                 f"Parte del notebook **{nombre_base}**. {tarea}\n\n"
                                 f"Busca la celda marcada con ✎: es la única que cambia."
                                 + ("\n\n" + ATRIB if ATRIB in c.fuente else "")))
                continue
            if c.clave in quitar:
                continue
            celdas.extend(cambios.get(c.clave, [c]))
        celdas.extend(cambios.get("_fin", []))
        celdas.append(md(f"### Pregunta\n{pregunta}"))
        return celdas
    return dict(id=eid, carpeta=carpeta, titulo=tit, tarea=tarea, base=nombre_base,
                ejercicio=construir(cambios_ej, False), solucion=construir(cambios_sol, True))


def ejercicios():
    lista = []

    # 1.A Pesos aleatorios (desde 1.1)
    plantilla_1a = """
fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharey=True)
for semilla, ax in zip(range(5), axes):
    torch.manual_seed(semilla)
    w = {W}
    b = {B}
    neurona = Neurona(w=w, b=b)
    exactitud = calcular_exactitud(neurona, X_t, y)
    graficar_datos(X, y, ax)
    graficar_frontera(neurona.w, neurona.b, ax)
    ax.set(xlim=(-5, 5), ylim=(-5, 5), title=f"semilla {{semilla}}: {{exactitud:.0%}}")
    ax.get_legend().remove()
plt.show()
"""
    m = marca("1.A", "En lugar de elegir w y b a mano, tómalos **al azar** con `torch.randn`, para cinco semillas.")
    lista.append(ejercicio(
        "1.A", "1A_pesos_aleatorios", nb_1_1, "1.1 La neurona artificial", "Pesos aleatorios",
        "Inicializa w y b al azar (cinco semillas) y compara las fronteras y las exactitudes.",
        "¿Alguna semilla clasifica bien todos los puntos? ¿Por qué necesitamos que la neurona *aprenda* sus pesos?",
        {"_fin": [m, py(plantilla_1a.format(W="...   # TODO: dos pesos al azar: torch.randn(2).tolist()",
                                             B="...   # TODO: un sesgo al azar: torch.randn(1).item()"))]},
        {"_fin": [m, py(plantilla_1a.format(W="torch.randn(2).tolist()   # dos pesos al azar",
                                             B="torch.randn(1).item()     # un sesgo al azar"))]}))

    # 1.B Una capa a mano (desde 1.2)
    plantilla_1b = """
def capa(X, W, b):
    n, m = X.shape[0], W.shape[0]
    Z = torch.zeros(n, m)
    for i in range(n):        # cada ejemplo
        for j in range(m):    # cada neurona
            Z[i, j] = {Z}
    return Z

torch.allclose(capa(X, W, b), lineal(X))   # ¿lo mismo que nn.Linear con los mismos pesos?
"""
    m = marca("1.B", "Escribe `capa(X, W, b)` para un lote **con dos ciclos**, sin `@`: "
                     "un puntaje por cada pareja (ejemplo i, neurona j). Compáralo con `nn.Linear`.")
    lista.append(ejercicio(
        "1.B", "1B_capa_a_mano", nb_1_2, "1.2 La capa lineal", "Una capa a mano",
        "Escribe `capa(X, W, b)` para un lote y compárala con `nn.Linear` con los mismos pesos.",
        "¿Qué fila de W usa la neurona j? ¿Por qué en PyTorch escribimos `X @ W.T + b` y no dos ciclos?",
        {"_fin": [m, py(plantilla_1b.format(Z="...   # TODO: el puntaje de la neurona j para el ejemplo i (fila j de W)"))]},
        {"_fin": [m, py(plantilla_1b.format(Z="X[i] @ W[j] + b[j]   # la neurona j es la fila j de W"))]}))

    # 1.C Contar parámetros (desde 1.2)
    plantilla_1c = """
# 1) Por fórmula: nn.Linear(d, m) tiene m·d pesos y m sesgos
parametros_capa = {P1}
parametros_pila = {P2}

# 2) Comprobar con numel()
capa = nn.Linear(784, 10)
capa1, capa2 = nn.Linear(784, 128), nn.Linear(128, 10)
print(parametros_capa, sum(p.numel() for p in capa.parameters()))
print(parametros_pila, sum(p.numel() for p in capa1.parameters()) + sum(p.numel() for p in capa2.parameters()))
"""
    m = marca("1.C", "Una imagen de 28 × 28 píxeles es un vector de 784 números. Cuenta los parámetros de "
                     "`nn.Linear(784, 10)` y de dos capas 784 → 128 → 10, **primero con la fórmula** y luego con `numel()`.")
    lista.append(ejercicio(
        "1.C", "1C_contar_parametros", nb_1_2, "1.2 La capa lineal", "Contar parámetros",
        "Cuenta los parámetros de `nn.Linear(784, 10)` y de dos capas 784 → 128 → 10, por fórmula y con `numel()`.",
        "¿Qué capa tiene casi todos los parámetros de la pila? ¿Qué forma tiene `capa1.weight`?",
        {"_fin": [m, py(plantilla_1c.format(P1="...   # TODO: 10·784 + 10", P2="...   # TODO: las dos capas"))]},
        {"_fin": [m, py(plantilla_1c.format(P1="10 * 784 + 10", P2="(128 * 784 + 128) + (10 * 128 + 10)"))]}))

    # 2.A La tasa de aprendizaje (desde 1.3, sección 4a)
    plantilla_2a = """
etas = {ETAS}
plt.figure(figsize=(8, 4))
for eta, color in zip(etas, [AZUL, TEAL, ROJO]):
    plt.plot(descenso(eta, pasos=20), "o-", color=color, label=f"η = {{eta}}")
plt.axhline(3, color=GRIS, ls="--")   # el mínimo
plt.xlabel("paso")
plt.ylabel("w")
plt.ylim(-5, 11)
plt.legend()
plt.show()
"""
    m = marca("2.A", "Con el costo L(w) = (w − 3)² de la sección 4a, prueba **tres** tasas de aprendizaje y busca "
                     "la η más grande con la que w todavía llega al mínimo.")
    lista.append(ejercicio(
        "2.A", "2A_tasa_aprendizaje", nb_1_3, "1.3 Autograd y descenso de gradiente", "La tasa de aprendizaje",
        "Encuentra la η más grande que todavía converge en L(w) = (w − 3)²; grafica w paso a paso para tres valores.",
        "¿Cuál es la η más grande que converge? ¿Qué pasa exactamente en ese valor? ¿Qué le pasa a w por encima de él?",
        {"_fin": [m, py(plantilla_2a.format(ETAS="[..., ..., ...]   # TODO: tres valores de η, de pequeño a grande"))]},
        {"_fin": [m, py(plantilla_2a.format(ETAS="@ETAS_2A@"))]}))

    # 2.B Estandarización (desde 1.4)
    plantilla_2b = """
media = {MEDIA}
desv = {DESV}
X_ent_t = torch.tensor((X_ent - media) / desv, dtype=torch.float32)   # entrenar() usa estas variables
datos_ent = TensorDataset(X_ent_t, y_ent_t)
_, costos_estandar = entrenar(tam_lote=512)   # lote completo, como costos_completo

plt.figure(figsize=(8, 4))
plt.plot(costos_completo, color=GRIS, ls="--", lw=2, label="sin estandarizar")
plt.plot(costos_estandar, color=TEAL, lw=3, label="estandarizadas")
plt.xlabel("época")
plt.ylabel("costo de entrenamiento (BCE)")
plt.legend()
plt.show()
"""
    m = marca("2.B", "**Estandariza** las características: a cada columna réstale su media y divídela por su "
                     "desviación estándar, calculadas **solo con el entrenamiento**. Entrena con lote completo y "
                     "compara con `costos_completo`.")
    lista.append(ejercicio(
        "2.B", "2B_estandarizacion", nb_1_4, "1.4 Regresión logística en PyTorch", "Estandarización",
        "Entrena sin y con características estandarizadas y compara las curvas de costo.",
        "¿Qué curva baja más rápido? ¿Por qué la media y la desviación se calculan solo con el entrenamiento?",
        {"_fin": [m, py(plantilla_2b.format(MEDIA="...   # TODO: la media de cada columna de X_ent (axis=0)",
                                             DESV="...    # TODO: la desviación estándar de cada columna de X_ent"))]},
        {"_fin": [m, py(plantilla_2b.format(MEDIA="X_ent.mean(axis=0)", DESV="X_ent.std(axis=0)"))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar")))

    # 2.C Billetes (desde 1.4)
    plantilla_2c = """
datos = pd.read_csv(DATOS + "billetes.txt", header=None)   # 4 medidas de la imagen de cada billete + la clase
X = {X}
y = {Y}
X.shape, y.shape
"""
    m = marca("2.C", "Cambia las medias lunas por los **billetes**: 1372 billetes, 4 características "
                     "(medidas de la imagen) y la clase en la última columna (0 o 1). El resto del notebook no cambia.")
    lista.append(ejercicio(
        "2.C", "2C_billetes", nb_1_4, "1.4 Regresión logística en PyTorch", "Autenticación de billetes",
        "Cambia las medias lunas por los datos de billetes (4 características) y reporta la exactitud de validación.",
        "¿Qué exactitud de validación obtienes? ¿Basta una sola neurona para estos datos?",
        {"datos": [m, py(plantilla_2c.format(X="...   # TODO: las 4 primeras columnas: datos.iloc[:, :4].values",
                                              Y="...   # TODO: la última columna"))]},
        {"datos": [m, py(plantilla_2c.format(X="datos.iloc[:, :4].values", Y="datos.iloc[:, 4].values"))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar", "frontera")))

    # 3.A Cambiar las capas (desde 1.5)
    capas_3a = """
class MLP(nn.Module):
    def __init__(self, num_entradas, num_ocultas):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(num_entradas, num_ocultas),   # primera capa oculta
            nn.ReLU(),
{EXTRA}
            nn.Linear(num_ocultas, 1),              # salida
        )

    def forward(self, x):
        return self.capas(x)
"""
    m = marca("3.A", "Añade una **segunda capa oculta** (otro `nn.Linear` de `num_ocultas` a `num_ocultas` y otra ReLU). "
                     "El resto del notebook no cambia.")
    lista.append(ejercicio(
        "3.A", "3A_cambiar_capas", nb_1_5, "1.5 MLP: XOR y media luna", "Cambiar las capas",
        "Usa dos capas ocultas en lugar de una y compara la frontera y la exactitud.",
        "¿Mejora la exactitud con 1, 2 y 8 unidades por capa? ¿Cuántos parámetros tiene ahora `MLP(2, 8)`?",
        {"modelo": [m, py(capas_3a.format(EXTRA="            # TODO: la segunda capa oculta: nn.Linear(...), nn.ReLU(),"))]},
        {"modelo": [m, py(capas_3a.format(EXTRA="            nn.Linear(num_ocultas, num_ocultas),    # segunda capa oculta\n"
                                                "            nn.ReLU(),"))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar")))

    # 3.B Otra activación (desde 1.5)
    plantilla_3b = """
activaciones = {ACTS}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
for ax, (nombre, phi) in zip(axes, activaciones.items()):
    torch.manual_seed(1)
    m = MLP(2, 8)
    m.capas[1] = phi   # cambiar φ: la capa 1 del Sequential
    entrenar(m, cargador_ent)
    graficar_frontera_malla(m, X_val, y_val, ax)
    ax.set_title(f"{{nombre}}: {{calcular_exactitud(m, cargador_val):.0%}}")
    ax.get_legend().remove()
plt.show()
"""
    m = marca("3.B", "Entrena la MLP de 8 unidades ocultas con **tanh** y con **sigmoide** en lugar de ReLU "
                     "(`nn.Tanh()`, `nn.Sigmoid()`) y compara las fronteras.")
    lista.append(ejercicio(
        "3.B", "3B_otra_activacion", nb_1_5, "1.5 MLP: XOR y media luna", "Otra activación",
        "Cambia ReLU por tanh y por sigmoide; compara las fronteras y la exactitud.",
        "¿Con qué activación aprende mejor en el mismo número de épocas? ¿Cómo se ve la frontera con ReLU frente a tanh?",
        {"_fin": [m, py(plantilla_3b.format(ACTS='{"ReLU": nn.ReLU(), "tanh": ..., "sigmoide": ...}   # TODO'))]},
        {"_fin": [m, py(plantilla_3b.format(ACTS='{"ReLU": nn.ReLU(), "tanh": nn.Tanh(), "sigmoide": nn.Sigmoid()}'))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar")))

    # 3.C Datos tabulares (desde 1.6)
    plantilla_3c = """
from sklearn.datasets import load_breast_cancer
datos = load_breast_cancer()   # 569 tumores, 30 medidas de cada uno; clase 1 = benigno
X, y = {X}, {Y}
X.shape, np.bincount(y)
"""
    tu_turno_3c = """
# cinco filas de validación que el modelo no vio, tal como vienen (sin preparar)
for x_nuevo, y_real in zip(X_val[:5], y_val[:5]):
    clase, prob = predecir(nuevo, x_nuevo)
    print("predicción", clase, f"(prob. {prob:.2f})", " real", y_real)
"""
    m = marca("3.C", "Cambia las medias lunas por el conjunto **breast cancer** de scikit-learn (30 características). "
                     "Entrena, guarda, carga y predice cinco filas de validación. El resto del notebook no cambia.")
    lista.append(ejercicio(
        "3.C", "3C_datos_tabulares", nb_1_6, "1.6 Del entrenamiento a la predicción", "Datos tabulares",
        "Usa el conjunto breast cancer (30 características): entrena, guarda, vuelve a cargar y predice cinco filas que el modelo no vio.",
        "¿Qué exactitud de validación obtienes? ¿Qué pasaría si `predecir` olvidara la preparación?",
        {"datos": [m, py(plantilla_3c.format(X="...", Y="...   # TODO: datos.data y datos.target"))],
         "_fin": [py(tu_turno_3c)]},
        {"datos": [m, py(plantilla_3c.format(X="datos.data", Y="datos.target"))], "_fin": [py(tu_turno_3c)]},
        quitar=("tu_turno", "tu_turno_codigo", "ver_datos", "prediccion", "frontera_def", "frontera")))
    return lista


# ---------------------------------------------------------------- write

VALORES = {"@ETA@": "1.0", "@ETAS_2A@": "[0.4, 0.9, 1.1]   # η < 1 converge; η = 1 rebota sin parar; η > 1 diverge", "@EPOCAS@": "100", "@ETA_MLP@": "1.0", "@OCULTAS_XOR@": "4"}


def a_notebook(celdas):
    nb = nbf.v4.new_notebook()
    for c in celdas:
        f = c.fuente
        for k, v in VALORES.items():
            f = f.replace(k, v)
        nb.cells.append(nbf.v4.new_markdown_cell(f) if c.tipo == "md" else nbf.v4.new_code_cell(f))
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    return nb


def lineas(nb):
    return sum(len(c.source.splitlines()) for c in nb.cells)


TRABAJADOS = [("sesion_01_1_neurona.ipynb", nb_1_1), ("sesion_01_2_capa.ipynb", nb_1_2),
              ("sesion_01_3_autograd.ipynb", nb_1_3), ("sesion_01_4_regresion_logistica.ipynb", nb_1_4),
              ("sesion_01_5_mlp.ipynb", nb_1_5), ("sesion_01_6_prediccion.ipynb", nb_1_6)]

README_EJERCICIO = """# Ejercicio {id} · {titulo}

**Parte del notebook:** {base} · **Tiempo:** unos 5 minutos

## La tarea

{tarea}

Abre [`{archivo}`]({archivo}). Es una copia del notebook {base_corto} con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
{codigo}
```

La solución está en [`soluciones/{solucion}`](../../soluciones/{solucion}).
"""


def principal():
    def guardar(nb, ruta):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        if ruta.exists():   # conservar la celda de badges si ya existe
            viejo = nbf.read(ruta, as_version=4)
            if viejo.cells and "open-in-badges" in viejo.cells[0].source:
                nb.cells.insert(0, viejo.cells[0])
        nbf.write(nb, ruta)
        print(f"{lineas(nb):4d} líneas  {ruta.relative_to(RAIZ)}")

    for nombre, f in TRABAJADOS:
        guardar(a_notebook(f()), NB / nombre)
    for e in ejercicios():
        archivo = f"ejercicio_{e['id'].replace('.', '')}.ipynb"
        solucion = f"ejercicio_{e['id'].replace('.', '')}_solucion.ipynb"
        nb_ej = a_notebook(e["ejercicio"])
        guardar(nb_ej, NB / "ejercicios" / e["carpeta"] / archivo)
        guardar(a_notebook(e["solucion"]), NB / "soluciones" / solucion)
        marcada = next(i for i, c in enumerate(nb_ej.cells) if c.source.startswith("### ✎"))
        (NB / "ejercicios" / e["carpeta"] / "README.md").write_text(README_EJERCICIO.format(
            id=e["id"], titulo=e["titulo"], base=e["base"], base_corto=e["base"].split()[0], tarea=e["tarea"],
            archivo=archivo, solucion=solucion, codigo=nb_ej.cells[marcada + 1].source), encoding="utf-8")


if __name__ == "__main__":
    principal()
