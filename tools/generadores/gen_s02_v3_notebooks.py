"""Generates the v3 Session 02 notebooks: 6 worked notebooks, 9 exercises and their solutions.

Run from the repo root:  python tools/generadores/gen_s02_v3_notebooks.py
Then add the badges:     python tools/add_open_in_badges.py  (badge only the new files)

Edit the notebooks here, not in the .ipynb: an exercise is a copy of its worked notebook with
one cell replaced (marked ✎), and its solution is the same copy with that cell solved.
Plan: course/plans/v3_S02_plan.md, section 6. Data is never committed: each notebook looks for
the Kaggle dataset under /kaggle/input and otherwise downloads it (CLAUDE.md, decided 2026-12-06).
"""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[2]
NB = RAIZ / "sessions/02_deep_training/notebooks"
RAW = "https://raw.githubusercontent.com/EAFIT-IA/si7011-DeepLearning/main"
FIG = RAW + "/sessions/02_deep_training/figures/"
AUTOR = "**Juan David Martínez Vargas · Universidad EAFIT**"
ATRIB = ("*Adaptado de* S. Raschka y Lightning AI, "
         "[Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/) "
         "· código original: [Lightning-AI/dl-fundamentals](https://github.com/Lightning-AI/dl-fundamentals).")
DATOS_FMNIST = ("**Datos.** En **Kaggle**, agrega el dataset "
                "[`zalando-research/fashionmnist`](https://www.kaggle.com/datasets/zalando-research/fashionmnist) "
                "con *Add Input*. En **Colab** se descarga solo (unos 30 MB).")


class Celda:
    def __init__(self, tipo, fuente, clave=None):
        self.tipo, self.fuente, self.clave = tipo, fuente.strip("\n").replace("@RAW@", RAW), clave


def md(s, clave=None):
    return Celda("md", s, clave)


def py(s, clave=None):
    return Celda("py", s, clave)


def fig(nombre, ancho=520):
    return f'<img src="{FIG}{nombre}" width="{ancho}">'


SECCIONES = {1: "Librerías", 2: "Cargar los datos", 3: "Visualizar los datos", 4: "Implementar el modelo",
             5: "DataLoader", 6: "Ciclo de entrenamiento", 7: "Evaluar"}


def seccion(n, opcional=None):
    if n == 8:
        return md(f"## 8) Opcional: {opcional}")
    return md(f"## {n}) {SECCIONES[n]}")


def no_se_usa(n, razon):
    return [seccion(n), md(f"*No se usa en este notebook: {razon}*")]


def titulo(num, nombre, resumen, atribucion=False):
    t = f"# SI7011 · Sesión 02 · {num} {nombre}\n{AUTOR}\n\n{resumen}"
    if atribucion:
        t += "\n\n" + ATRIB
    return md(t, "titulo")


# ---------------------------------------------------------------- shared cells

LIBRERIAS = """
import copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, TensorDataset, DataLoader

plt.style.use("@RAW@/tools/si7011.mplstyle")   # el estilo de las diapositivas
AZUL, NARANJA, TEAL, ROJO, GRIS = "#1f6fb4", "#d9631e", "#167d78", "#c0392b", "#9aa0a6"
torch.__version__
"""

CARGAR = """
def cargar_fashion_mnist():
    # Kaggle: el dataset agregado con «Add Input» (CSV); Colab: descarga con torchvision
    csv = list(Path("/kaggle/input").glob("**/fashion-mnist_train.csv"))
    if csv:
        ent, pru = pd.read_csv(csv[0]), pd.read_csv(csv[0].with_name("fashion-mnist_test.csv"))
        separar = lambda df: (df.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8), df["label"].values)
        return *separar(ent), *separar(pru)
    from torchvision import datasets
    ent = datasets.FashionMNIST("data", train=True, download=True)
    pru = datasets.FashionMNIST("data", train=False, download=True)
    return ent.data.numpy(), ent.targets.numpy(), pru.data.numpy(), pru.targets.numpy()
"""

SUBCONJUNTO = """
imagenes, etiquetas, imagenes_pru, etiquetas_pru = cargar_fashion_mnist()
rng = np.random.default_rng(0)                    # la misma partición para todos
orden = rng.permutation(len(imagenes))
X_ent, y_ent = imagenes[orden[:10_000]], etiquetas[orden[:10_000]]
X_val, y_val = imagenes[orden[10_000:12_000]], etiquetas[orden[10_000:12_000]]
orden_pru = rng.permutation(len(imagenes_pru))[:2_000]
X_pru, y_pru = imagenes_pru[orden_pru], etiquetas_pru[orden_pru]   # prueba: se usa UNA vez, al final
CLASES = ["camiseta", "pantalón", "suéter", "vestido", "abrigo",
          "sandalia", "camisa", "tenis", "bolso", "botín"]
media, desv = X_ent.mean(), X_ent.std()   # estadísticas SOLO del entrenamiento (sesión 01)
"""

PREPARAR = """
def preparar(imagen):
    # P1-03: 28 × 28 → un vector de 784; estandarizado con la media y la desviación del entrenamiento
    x = imagen.reshape(-1).astype(np.float32)
    return torch.tensor((x - media) / desv, dtype=torch.float32)
"""

DATASET = """
class Prendas(Dataset):
    def __init__(self, X, y, transformar):
        self.X, self.y, self.transformar = X, y, transformar

    def __getitem__(self, i):
        return self.transformar(self.X[i]), int(self.y[i])

    def __len__(self):
        return len(self.y)
"""

GRILLA = """
fig, axes = plt.subplots(2, 10, figsize=(15, 3.4))
for k in range(10):
    for fila, i in enumerate(np.where(y_ent == k)[0][:2]):
        axes[fila, k].imshow(X_ent[i], cmap="gray_r")
        axes[fila, k].axis("off")
    axes[0, k].set_title(CLASES[k], fontsize=11)
plt.show()
"""

ENTRENAR_EPOCA = """
def entrenar_epoca(modelo, cargador, optimizador):
    modelo.train()
    for x, y in cargador:                         # un mini-lote a la vez
        logits = modelo(x)                        # 1. forward: (lote, 10) puntajes
        perdida = F.cross_entropy(logits, y)      # 2. entropía cruzada del lote (P1-13)
        optimizador.zero_grad()
        perdida.backward()                        # 3. una pendiente por parámetro
        optimizador.step()                        # 4. el paso del optimizador
"""

EVALUAR = """
@torch.no_grad()
def evaluar(modelo, cargador):
    modelo.eval()                                 # P2-15: dropout apagado
    perdida, correctos, total = 0.0, 0, 0
    for x, y in cargador:
        logits = modelo(x)
        perdida += F.cross_entropy(logits, y, reduction="sum").item()
        correctos += (logits.argmax(dim=1) == y).sum().item()   # P1-14: la clase con el mayor puntaje
        total += len(y)
    return perdida / total, correctos / total
"""

AJUSTAR = """
def ajustar(modelo, optimizador, epocas, archivo="mejor.pt"):
    historia = {"perdida_ent": [], "perdida_val": [], "exactitud_val": []}
    mejor = float("inf")
    for epoca in range(epocas):
        entrenar_epoca(modelo, cargador_ent, optimizador)
        perdida_ent, _ = evaluar(modelo, cargador_ent_eval)
        perdida_val, exactitud_val = evaluar(modelo, cargador_val)
        historia["perdida_ent"].append(perdida_ent)
        historia["perdida_val"].append(perdida_val)
        historia["exactitud_val"].append(exactitud_val)
        if perdida_val < mejor:                   # P2-08: guardar el mejor modelo
            mejor = perdida_val
            torch.save(modelo.state_dict(), archivo)
    return historia
"""

CARGADORES_PARTE2 = """
torch.manual_seed(0)
cargador_ent = DataLoader(Prendas(X_ent, y_ent, preparar), batch_size=16, shuffle=True)
cargador_ent_eval = DataLoader(Prendas(X_ent, y_ent, preparar), batch_size=2_000)   # para medir, sin mezclar
cargador_val = DataLoader(Prendas(X_val, y_val, preparar), batch_size=2_000)
cargador_pru = DataLoader(Prendas(X_pru, y_pru, preparar), batch_size=2_000)
len(cargador_ent)
"""

GRAFICAR_CURVAS = """
def graficar_curvas(historias, clave="perdida_val", ax=None, ylabel="pérdida de validación"):
    ax = ax or plt.gca()
    estilos = [dict(color=GRIS, ls="--", lw=2), dict(color=TEAL, lw=3), dict(color=AZUL, lw=2.5), dict(color=NARANJA, lw=2.5)]
    for (nombre, h), estilo in zip(historias.items(), estilos):
        ax.plot(range(1, len(h[clave]) + 1), h[clave], label=nombre, **estilo)
    ax.set_xlabel("época")
    ax.set_ylabel(ylabel)
    ax.legend()
"""

# ---------------------------------------------------------------- 2.1 Regresión softmax


def nb_2_1():
    return [
        titulo("2.1", "Regresión softmax",
               "**Lo nuevo:** de dos clases a **diez**. El modelo da un puntaje por clase, la softmax los vuelve "
               "probabilidades y la entropía cruzada mide el error. El ciclo es el de la sesión 01. "
               "Diapositivas P1-02 a P1-16.", atribucion=True),
        seccion(1), py(LIBRERIAS),
        seccion(2),
        md(f"**Fashion-MNIST:** imágenes de 28 × 28 píxeles de 10 tipos de prenda (P1-02). Usamos 10 000 para "
           f"entrenar, 2 000 para validar y 2 000 de prueba.\n\n{DATOS_FMNIST}"),
        py(CARGAR),
        py(SUBCONJUNTO, "datos"),
        py("imagenes.shape, X_ent.shape, X_val.shape, X_pru.shape"),
        py("X_ent[0].min(), X_ent[0].max()   # píxeles de 0 (blanco) a 255 (negro)"),
        py("np.bincount(y_ent)   # ejemplos por clase"),
        seccion(3),
        py(GRILLA, "ver_datos"),
        md("Para la red, una imagen es un **vector de 784 números** (P1-03)."),
        py("X_ent[0].shape, X_ent[0].reshape(-1).shape"),
        py(PREPARAR),
        py("""
X_ent_t = torch.stack([preparar(img) for img in X_ent])
X_val_t = torch.stack([preparar(img) for img in X_val])
y_ent_t, y_val_t = torch.tensor(y_ent), torch.tensor(y_val)   # enteros 0…9: el índice de la clase
X_ent_t.shape, y_ent_t.shape, y_ent_t.dtype
"""),
        seccion(4),
        md("Una capa lineal con **10 salidas**: un puntaje (logit) por clase (P1-04, P1-09). Paso a paso."),
        py("""
class RegresionSoftmax(nn.Module):
    def __init__(self, num_entradas, num_clases):
        super().__init__()
        self.lineal = nn.Linear(num_entradas, num_clases)   # W: (10 × 784), b: (10)
"""),
        py("""
class RegresionSoftmax(nn.Module):
    def __init__(self, num_entradas, num_clases):
        super().__init__()
        self.lineal = nn.Linear(num_entradas, num_clases)

    def forward(self, x):
        return self.lineal(x)   # logits, sin softmax: la pérdida la aplica por dentro
"""),
        py("torch.manual_seed(0)\nmodelo = RegresionSoftmax(num_entradas=784, num_clases=10)\n"
           "sum(p.numel() for p in modelo.parameters())   # 784·10 + 10 = 7 850 (P1-09)"),
        md("### De puntajes a probabilidades: la softmax (P1-05)"),
        py("with torch.no_grad():\n    z = modelo(X_ent_t[:3])   # tres imágenes\nz.shape"),
        py("z[0]"),
        py("p = torch.exp(z) / torch.exp(z).sum(dim=1, keepdim=True)   # P1-05: e^zₖ / Σⱼ e^zⱼ\np[0]"),
        py("p.sum(dim=1)   # cada fila suma 1"),
        py("torch.allclose(p, torch.softmax(z, dim=1))   # la versión de PyTorch: lo mismo"),
        md("**Revisa tu respuesta de P1-07:** ¿qué pasa si sumamos 10 a todos los puntajes?"),
        py("torch.allclose(torch.softmax(z + 10, dim=1), p)   # nada: solo importan las diferencias", "p107"),
        md("### La entropía cruzada (P1-10)\nLa pérdida de un ejemplo es −log de la probabilidad de su clase verdadera."),
        py("y_ent_t[:3], [CLASES[k] for k in y_ent_t[:3]]"),
        py("p[torch.arange(3), y_ent_t[:3]]   # la probabilidad que el modelo da a la clase correcta"),
        py("-torch.log(p[torch.arange(3), y_ent_t[:3]])   # P1-10: loss = −log p_y"),
        py("-torch.log(p[torch.arange(3), y_ent_t[:3]]).mean(), F.cross_entropy(z, y_ent_t[:3])   # el mismo número"),
        md("**Revisa tu respuesta de P1-12:** la pérdida de un modelo **sin entrenar**, sobre todo el entrenamiento."),
        py("with torch.no_grad():\n    print(F.cross_entropy(modelo(X_ent_t), y_ent_t).item(), np.log(10))   # ≈ ln 10", "p112"),
        seccion(5),
        md("Como en la sesión 01: `TensorDataset` + `DataLoader`. En el notebook 2.2 escribimos nuestro propio `Dataset`."),
        py("cargador_ent = DataLoader(TensorDataset(X_ent_t, y_ent_t), batch_size=64, shuffle=True)\n"
           "cargador_val = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=2_000)\nlen(cargador_ent)"),
        py("x, y = next(iter(cargador_ent))\nx.shape, y.shape"),
        seccion(6),
        md("El ciclo de la sesión 01 con **un solo cambio**: `F.cross_entropy` en lugar de la BCE."),
        py(ENTRENAR_EPOCA),
        py(EVALUAR),
        py("""
cargador_ent_eval = DataLoader(TensorDataset(X_ent_t, y_ent_t), batch_size=2_000)   # para medir, sin mezclar
torch.manual_seed(0)
modelo = RegresionSoftmax(784, 10)
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.02)
historia = {"perdida_ent": [], "perdida_val": [], "exactitud_val": []}
for epoca in range(15):
    entrenar_epoca(modelo, cargador_ent, optimizador)
    historia["perdida_ent"].append(evaluar(modelo, cargador_ent_eval)[0])
    perdida_val, exactitud_val = evaluar(modelo, cargador_val)
    historia["perdida_val"].append(perdida_val)
    historia["exactitud_val"].append(exactitud_val)
print(f"época 15 · exactitud de validación {historia['exactitud_val'][-1]:.1%}")
""", "entrenar"),
        py("""
plt.figure(figsize=(8, 4))
plt.plot(range(1, 16), historia["perdida_ent"], color=AZUL, lw=2.5, label="entrenamiento")
plt.plot(range(1, 16), historia["perdida_val"], color=NARANJA, lw=2.5, label="validación")
plt.xlabel("época")
plt.ylabel("entropía cruzada")
plt.legend()
plt.show()
""", "curva"),
        seccion(7),
        md("La **matriz de confusión** (P1-16): fila = clase real, columna = clase predicha."),
        py("""
with torch.no_grad():
    prediccion = modelo(X_val_t).argmax(dim=1).numpy()
matriz = np.zeros((10, 10), dtype=int)
for real, pred in zip(y_val, prediccion):
    matriz[real, pred] += 1
(prediccion == y_val).mean()
""", "matriz"),
        py("""
plt.figure(figsize=(7, 6))
plt.imshow(matriz, cmap="Blues")
plt.xticks(range(10), CLASES, rotation=60)
plt.yticks(range(10), CLASES)
plt.xlabel("predicha")
plt.ylabel("real")
plt.colorbar()
plt.show()
""", "matriz_plot"),
        py("""
resultados = {"datos": "Fashion-MNIST 10 000 / 2 000, semilla 0", "eta": 0.02, "lote": 64, "epocas": 15,
              **historia, "matriz_confusion": matriz.tolist(), "clases": CLASES}
with open("resultados_2_1.json", "w") as f:
    json.dump(resultados, f, indent=1)
""", "guardar"),
        seccion(8, "imágenes mal clasificadas"),
        py("""
errores = np.where(prediccion != y_val)[0][:8]
fig, axes = plt.subplots(1, 8, figsize=(15, 2.4))
for ax, i in zip(axes, errores):
    ax.imshow(X_val[i], cmap="gray_r")
    ax.set_title(f"{CLASES[prediccion[i]]}\\n(real: {CLASES[y_val[i]]})", fontsize=9)
    ax.axis("off")
plt.show()
""", "errores"),
        md("## Tu turno\nEn la matriz de confusión, ¿qué par de clases se confunde más? Mira las imágenes de la "
           "sección 8: ¿por qué crees que a un modelo **lineal** le cuesta separarlas?", "tu_turno"),
    ]


# ---------------------------------------------------------------- 2.2 Dataset y DataLoader


def nb_2_2():
    return [
        titulo("2.2", "Dataset y DataLoader",
               "**Lo nuevo:** los datos llegan por **nuestra propia clase `Dataset`**, que prepara cada ejemplo "
               "cuando se pide. El modelo y el ciclo son los de 2.1. Diapositivas P1-17 y P1-18.", atribucion=True),
        seccion(1), py(LIBRERIAS),
        seccion(2), md(DATOS_FMNIST), py(CARGAR), py(SUBCONJUNTO, "datos"),
        py("X_ent.shape, X_val.shape"),
        seccion(3), py(GRILLA, "ver_datos"),
        seccion(4),
        md("El modelo de 2.1, sin cambios. Su tamaño sale de los datos."),
        py("""
class RegresionSoftmax(nn.Module):
    def __init__(self, num_entradas, num_clases):
        super().__init__()
        self.lineal = nn.Linear(num_entradas, num_clases)

    def forward(self, x):
        return self.lineal(x)

num_entradas, num_clases = X_ent[0].size, len(CLASES)
torch.manual_seed(0)
modelo = RegresionSoftmax(num_entradas, num_clases)
num_entradas, num_clases
""", "modelo"),
        seccion(5),
        md("### La preparación, ejemplo por ejemplo\nUna función que recibe **un** ejemplo crudo y devuelve el tensor "
           "que espera el modelo. La media y la desviación son las del entrenamiento (sesión 01)."),
        py(PREPARAR),
        py("preparar(X_ent[0]).shape, preparar(X_ent[0]).mean()"),
        md("### Nuestra clase `Dataset`, paso a paso (P1-17)\nPaso 1: guardar los datos y la preparación."),
        py("""
class Prendas(Dataset):
    def __init__(self, X, y, transformar):
        self.X = X                          # los ejemplos crudos
        self.y = y                          # las etiquetas
        self.transformar = transformar      # la preparación, por ejemplo
"""),
        md("Paso 2: `__getitem__` entrega **un** ejemplo ya preparado."),
        py("""
class Prendas(Dataset):
    def __init__(self, X, y, transformar):
        self.X, self.y, self.transformar = X, y, transformar

    def __getitem__(self, i):
        return self.transformar(self.X[i]), int(self.y[i])
"""),
        py("datos_ent = Prendas(X_ent, y_ent, preparar)\nx, y = datos_ent[0]\nx.shape, y"),
        md("Paso 3: `__len__` dice cuántos ejemplos hay."),
        py(DATASET),
        py("datos_ent = Prendas(X_ent, y_ent, preparar)\ndatos_val = Prendas(X_val, y_val, preparar)\nlen(datos_ent), len(datos_val)"),
        md(f"### El `DataLoader` arma los lotes (P1-18)\nPide ejemplos al `Dataset`, los apila en lotes y "
           f"cambia el orden en cada época."),
        py("cargador_ent = DataLoader(datos_ent, batch_size=64, shuffle=True)\n"
           "cargador_val = DataLoader(datos_val, batch_size=2_000)\nlen(cargador_ent)   # ⌈10 000 / 64⌉ = 157 iteraciones por época"),
        py("x, y = next(iter(cargador_ent))\nx.shape, y.shape, y[:10]"),
        seccion(6), py(ENTRENAR_EPOCA), py(EVALUAR),
        py("""
cargador_ent_eval = DataLoader(datos_ent, batch_size=2_000)   # para medir la pérdida de entrenamiento
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.02)
historia = {"perdida_ent": [], "perdida_val": [], "exactitud_val": []}
for epoca in range(15):
    entrenar_epoca(modelo, cargador_ent, optimizador)
    historia["perdida_ent"].append(evaluar(modelo, cargador_ent_eval)[0])
    perdida_val, exactitud_val = evaluar(modelo, cargador_val)
    historia["perdida_val"].append(perdida_val)
    historia["exactitud_val"].append(exactitud_val)
print(f"época 15 · exactitud de validación {exactitud_val:.1%}")
""", "entrenar"),
        md("Las **curvas de aprendizaje** (P2-03): la pérdida por época en entrenamiento y en validación."),
        py("""
plt.figure(figsize=(8, 4))
plt.plot(range(1, 16), historia["perdida_ent"], color=AZUL, lw=2.5, label="entrenamiento")
plt.plot(range(1, 16), historia["perdida_val"], color=NARANJA, lw=2.5, label="validación")
plt.xlabel("época")
plt.ylabel("entropía cruzada")
plt.legend()
plt.show()
""", "curva"),
        seccion(7),
        py('perdida_val, exactitud_val = evaluar(modelo, cargador_val)\nprint(f"Exactitud de validación: {exactitud_val:.1%}")'),
        py("""
with open("resultados_2_2.json", "w") as f:
    json.dump({"datos": "Fashion-MNIST 10 000 / 2 000, semilla 0", "eta": 0.02, "lote": 64, **historia}, f, indent=1)
""", "guardar"),
        seccion(8, "ver un lote"),
        py("""
x, y = next(iter(cargador_ent))
fig, axes = plt.subplots(1, 8, figsize=(15, 2.2))
for ax, xi, yi in zip(axes, x, y):
    ax.imshow(xi.reshape(28, 28), cmap="gray_r")   # ya estandarizada: el tono cambia, la prenda no
    ax.set_title(CLASES[yi], fontsize=10)
    ax.axis("off")
plt.show()
""", "lote"),
        md("## Tu turno\nCon `batch_size=256`, ¿cuántas iteraciones tiene una época? Escríbelo antes de correr la celda.",
           "tu_turno"),
        py("len(DataLoader(datos_ent, batch_size=256, shuffle=True))", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 2.3 Sobreajuste y early stopping

MLP_ANCHA = """
class MLP(nn.Module):
    def __init__(self, p_dropout=0.0):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(784, 512), nn.ReLU(), nn.Dropout(p_dropout),   # P2-16: dropout tras cada capa oculta
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(p_dropout),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.capas(x)
"""


def nb_2_3():
    return [
        titulo("2.3", "Sobreajuste y early stopping",
               "**Lo nuevo:** medimos la **validación en cada época** y **guardamos el mejor modelo**. "
               "Para ver el sobreajuste usamos una red ancha y pocos datos. Diapositivas P2-02 a P2-10.",
               atribucion=True),
        seccion(1), py(LIBRERIAS),
        seccion(2), md(DATOS_FMNIST), py(CARGAR), py(SUBCONJUNTO, "datos"),
        md("Solo **2 000** imágenes de entrenamiento: con pocos datos, una red grande memoriza."),
        py("N_ENT = 2_000\nX_ent, y_ent = X_ent[:N_ENT], y_ent[:N_ENT]\nX_ent.shape, np.bincount(y_ent)", "n_ent"),
        *no_se_usa(3, "son las imágenes de 2.1"),
        seccion(4),
        md("Una MLP **ancha**: 784 → 512 → 512 → 10, con más de 600 000 parámetros para 2 000 imágenes. Paso a paso."),
        py("""
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(784, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 10),
        )
"""),
        py("""
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(784, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.capas(x)
"""),
        py("sum(p.numel() for p in MLP().parameters())"),
        seccion(5), py(PREPARAR), py(DATASET), py(CARGADORES_PARTE2),
        seccion(6), py(ENTRENAR_EPOCA), py(EVALUAR),
        md("### El cambio: validar en cada época y guardar el mejor (P2-07, P2-08)\n"
           "`ajustar` anota las pérdidas de cada época y, cuando la validación mejora, guarda los pesos en `mejor.pt`."),
        py(AJUSTAR),
        py("""
torch.manual_seed(0)
modelo = MLP()
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.01)
historia = ajustar(modelo, optimizador, epocas=60)   # unos 10 s en CPU
""", "entrenar"),
        py("""
mejor_epoca = int(np.argmin(historia["perdida_val"])) + 1
plt.figure(figsize=(9, 4.5))
plt.plot(range(1, 61), historia["perdida_ent"], color=AZUL, lw=2.5, label="entrenamiento")
plt.plot(range(1, 61), historia["perdida_val"], color=NARANJA, lw=2.5, label="validación")
plt.axvline(mejor_epoca, color=GRIS, ls="--")
plt.xlabel("época")
plt.ylabel("entropía cruzada")
plt.legend()
plt.show()
mejor_epoca
""", "curva"),
        md("El entrenamiento sigue bajando; la validación baja, toca fondo y **sube**: el modelo empieza a memorizar "
           "las 2 000 imágenes (P2-04)."),
        md("### Early stopping con paciencia\nCon paciencia 10, paramos cuando pasan 10 épocas sin mejorar la validación."),
        py("""
paciencia, mejor, sin_mejorar = 10, float("inf"), 0
for epoca, perdida in enumerate(historia["perdida_val"], start=1):
    if perdida < mejor:
        mejor, sin_mejorar = perdida, 0
    else:
        sin_mejorar += 1
    if sin_mejorar == paciencia:
        break
print(f"se habría detenido en la época {epoca}, con el mejor modelo de la época {mejor_epoca}")
""", "paciencia"),
        seccion(7),
        md("El modelo de la **última** época frente al **mejor**, cargado desde `mejor.pt` en un modelo nuevo."),
        py('print("última época :", evaluar(modelo, cargador_val))'),
        py('mejor_modelo = MLP()\nmejor_modelo.load_state_dict(torch.load("mejor.pt"))\nprint("mejor época  :", evaluar(mejor_modelo, cargador_val))'),
        md("**Prueba, una sola vez** (P2-09), con el modelo elegido por validación."),
        py('perdida_pru, exactitud_pru = evaluar(mejor_modelo, cargador_pru)\nprint(f"Exactitud de prueba: {exactitud_pru:.1%}")'),
        py("""
with open("resultados_2_3.json", "w") as f:
    json.dump({"datos": "Fashion-MNIST 2 000 / 2 000 / 2 000, semilla 0", "modelo": "784-512-512-10",
               "eta": 0.01, "lote": 16, **historia, "mejor_epoca": mejor_epoca, "parada_paciencia_10": epoca,
               "exactitud_prueba": exactitud_pru}, f, indent=1)
""", "guardar"),
        *no_se_usa(8, "la sección 6 ya es el experimento"),
        md("## Tu turno\n¿En qué época se guardó `mejor.pt`? ¿Cuánta exactitud de validación hay entre esa época y "
           "la última? Si tuvieras que entregar un modelo, ¿cuál entregarías y por qué?", "tu_turno"),
    ]


# ---------------------------------------------------------------- 2.4 Dropout y weight decay


def nb_2_4():
    return [
        titulo("2.4", "Dropout y weight decay",
               "**Lo nuevo:** **regularizar** la red de 2.3 con dropout y con weight decay, con los mismos datos y "
               "el mismo ciclo. Diapositivas P2-11 a P2-19."),
        seccion(1), py(LIBRERIAS),
        seccion(2), md(DATOS_FMNIST), py(CARGAR), py(SUBCONJUNTO, "datos"),
        py("N_ENT = 2_000\nX_ent, y_ent = X_ent[:N_ENT], y_ent[:N_ENT]\nX_ent.shape", "n_ent"),
        *no_se_usa(3, "son las imágenes de 2.1"),
        seccion(4),
        md("La MLP de 2.3 con un `nn.Dropout(p)` después de cada capa oculta (P2-16). Con `p = 0` es la misma red de 2.3."),
        py(MLP_ANCHA),
        md("### Modo entrenamiento y modo evaluación (P2-15)"),
        py("torch.manual_seed(0)\nred = MLP(p_dropout=0.5)\nx = torch.randn(1, 784)"),
        py("red.train()\nred(x)[0, :4], red(x)[0, :4]   # dropout activo: dos llamadas, dos salidas distintas"),
        py("red.eval()\nred(x)[0, :4], red(x)[0, :4]   # dropout apagado: la misma salida"),
        md("### Weight decay: un paso a mano (P2-12)\nCada paso resta además λ·w: los pesos se encogen un poco."),
        py("""
torch.manual_seed(0)
w = torch.randn(3, requires_grad=True)
perdida = (w ** 2).sum() / 2 + w.sum()            # una pérdida cualquiera
perdida.backward()
eta, lam = 0.1, 0.01
with torch.no_grad():
    a_mano = w - eta * (w.grad + lam * w)         # P2-12: w ← w − η (∂L/∂w + λ w)
torch.optim.SGD([w], lr=eta, weight_decay=lam).step()
torch.allclose(w, a_mano)
""", "wd_mano"),
        seccion(5), py(PREPARAR), py(DATASET), py(CARGADORES_PARTE2),
        seccion(6), py(ENTRENAR_EPOCA), py(EVALUAR), py(AJUSTAR),
        md("Tres corridas, idénticas salvo **un** cambio: sin regularizar (la de 2.3), con dropout y con weight decay."),
        py("""
def correr(p_dropout=0.0, weight_decay=0.0, epocas=60):
    torch.manual_seed(0)
    modelo = MLP(p_dropout)
    optimizador = torch.optim.SGD(modelo.parameters(), lr=0.01, weight_decay=weight_decay)
    return modelo, ajustar(modelo, optimizador, epocas, archivo="tmp.pt")

modelos, historias = {}, {}
for nombre, kw in {"sin regularizar": {}, "dropout 0.5": {"p_dropout": 0.5}, "weight decay 0.01": {"weight_decay": 0.01}}.items():
    modelos[nombre], historias[nombre] = correr(**kw)   # unos 30 s en total
""", "entrenar"),
        py(GRAFICAR_CURVAS),
        py("""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
graficar_curvas(historias, "perdida_ent", ax1, "pérdida de entrenamiento")
graficar_curvas(historias, "perdida_val", ax2)
plt.show()
""", "curva"),
        md("**Revisa tu respuesta de P2-17:** con dropout, ¿la pérdida de entrenamiento sube o baja? ¿Y la brecha?"),
        seccion(7),
        py("""
for nombre, h in historias.items():
    print(f"{nombre:18s} mejor pérdida de validación {min(h['perdida_val']):.3f} "
          f"(época {np.argmin(h['perdida_val']) + 1}) · al final {h['perdida_val'][-1]:.3f}")
"""),
        md("El tamaño de los pesos (P2-12): la norma de todos los pesos de la red al final."),
        py("""
normas = {nombre: torch.sqrt(sum((p ** 2).sum() for n, p in m.named_parameters() if "weight" in n)).item()
          for nombre, m in modelos.items()}
normas
""", "normas"),
        py("""
with open("resultados_2_4.json", "w") as f:
    json.dump({"datos": "Fashion-MNIST 2 000 / 2 000, semilla 0", "eta": 0.01, "lote": 16,
               "historias": historias, "normas_pesos": normas}, f, indent=1)
""", "guardar"),
        *no_se_usa(8, "la sección 6 ya es el experimento"),
        md("## Tu turno\nUsa dropout **y** weight decay a la vez: `correr(p_dropout=0.5, weight_decay=0.01)`. "
           "¿Es mejor que cada uno por separado?", "tu_turno"),
        py("_, historias[\"ambos\"] = correr(p_dropout=0.5, weight_decay=0.01)\n"
           "graficar_curvas({k: historias[k] for k in ['sin regularizar', 'ambos']})\nplt.show()", "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 2.5 Tasa de aprendizaje y optimizadores

MLP_256 = """
class MLP(nn.Module):
    def __init__(self, ocultas=256):
        super().__init__()
        self.capas = nn.Sequential(nn.Linear(784, ocultas), nn.ReLU(), nn.Linear(ocultas, 10))

    def forward(self, x):
        return self.capas(x)
"""

CARGADORES_PARTE3 = """
torch.manual_seed(0)
cargador_ent = DataLoader(Prendas(X_ent, y_ent, preparar), batch_size=64, shuffle=True)
cargador_ent_eval = DataLoader(Prendas(X_ent, y_ent, preparar), batch_size=2_000)
cargador_val = DataLoader(Prendas(X_val, y_val, preparar), batch_size=2_000)
len(cargador_ent)
"""

ENTRENAR_CON = """
def entrenar_con(crear_optimizador, epocas=10, crear_programador=None, crear_modelo=MLP):
    torch.manual_seed(0)
    modelo = crear_modelo()
    optimizador = crear_optimizador(modelo.parameters())
    programador = crear_programador(optimizador) if crear_programador else None
    historia = {"perdida_ent": [], "perdida_val": [], "exactitud_val": [], "eta": []}
    for epoca in range(epocas):
        historia["eta"].append(optimizador.param_groups[0]["lr"])
        entrenar_epoca(modelo, cargador_ent, optimizador)
        if programador:
            programador.step()                    # P3-10: una vez por época, después de los lotes
        historia["perdida_ent"].append(evaluar(modelo, cargador_ent_eval)[0])
        perdida_val, exactitud_val = evaluar(modelo, cargador_val)
        historia["perdida_val"].append(perdida_val)
        historia["exactitud_val"].append(exactitud_val)
    return historia
"""


def nb_2_5():
    return [
        titulo("2.5", "Tasa de aprendizaje y optimizadores",
               "**Lo nuevo:** cambiamos **la línea del optimizador**: SGD con distintas η, momentum, Adam y Adam con "
               "un programa coseno. Volvemos a las 10 000 imágenes: aquí la pregunta es la velocidad, no el "
               "sobreajuste. Diapositivas P3-02 a P3-12.", atribucion=True),
        seccion(1), py(LIBRERIAS),
        seccion(2), md(DATOS_FMNIST), py(CARGAR), py(SUBCONJUNTO, "datos"),
        *no_se_usa(3, "son las imágenes de 2.1"),
        seccion(4), md("Una MLP 784 → 256 → 10, la misma para todos los optimizadores."), py(MLP_256),
        md("### Momentum: dos pasos a mano (P3-04)\nLa velocidad v acumula las pendientes: v ← β v + ∂L/∂w ; w ← w − η v."),
        py("""
torch.manual_seed(0)
w = torch.randn(3, requires_grad=True)
w_mano, v = w.detach().clone(), torch.zeros(3)
opt = torch.optim.SGD([w], lr=0.1, momentum=0.9)
for paso in range(2):
    opt.zero_grad()
    ((w ** 2).sum() / 2).backward()               # una pérdida cualquiera: ∂L/∂w = w
    opt.step()
    v = 0.9 * v + w_mano                          # P3-04: v ← β v + ∂L/∂w
    w_mano = w_mano - 0.1 * v                     #        w ← w − η v
torch.allclose(w.detach(), w_mano)
""", "momentum_mano"),
        seccion(5), py(PREPARAR), py(DATASET), py(CARGADORES_PARTE3),
        seccion(6), py(ENTRENAR_EPOCA), py(EVALUAR), py(ENTRENAR_CON),
        md("### La tasa de aprendizaje (P3-02)"),
        py("""
curvas_eta = {eta: entrenar_con(lambda p, eta=eta: torch.optim.SGD(p, lr=eta)) for eta in [0.001, 0.03, 1.0]}
plt.figure(figsize=(8, 4))
for (eta, h), color in zip(curvas_eta.items(), [AZUL, TEAL, ROJO]):
    plt.plot(range(1, 11), h["perdida_ent"], color=color, lw=2.5, label=f"η = {eta}")
plt.xlabel("época")
plt.ylabel("pérdida de entrenamiento")
plt.legend()
plt.show()
""", "curvas_eta"),
        md("### SGD → momentum → Adam (P3-08)\nMismo modelo, mismo punto de partida, 10 épocas; solo cambia el optimizador."),
        py("""
optimizadores = {
    "SGD": lambda p: torch.optim.SGD(p, lr=0.01),
    "momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "Adam": lambda p: torch.optim.Adam(p, lr=1e-3),
}
historias = {nombre: entrenar_con(crear) for nombre, crear in optimizadores.items()}
""", "optimizadores"),
        md("### Adam con un programa coseno (P3-09, P3-10)\nη empieza en 10⁻³ y baja suave hasta casi cero en la última época."),
        py("""
historias["Adam + coseno"] = entrenar_con(
    optimizadores["Adam"],
    crear_programador=lambda opt: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10))
[f"{eta:.1e}" for eta in historias["Adam + coseno"]["eta"]]
""", "coseno"),
        py(GRAFICAR_CURVAS),
        py("graficar_curvas(historias)\nplt.show()", "curva"),
        seccion(7),
        py("""
for nombre, h in historias.items():
    print(f"{nombre:14s} pérdida de validación {h['perdida_val'][-1]:.3f} · exactitud {h['exactitud_val'][-1]:.1%}")
"""),
        md("**Revisa tu respuesta de P3-08.**"),
        seccion(8, "búsqueda de la tasa de aprendizaje"),
        md("Valores de η separados por un factor de ~3, tres épocas cada uno (P3-02a)."),
        py("""
etas = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
busqueda = [entrenar_con(lambda p, eta=eta: torch.optim.SGD(p, lr=eta), epocas=3)["perdida_val"][-1] for eta in etas]
plt.figure(figsize=(7, 4))
plt.plot(etas, busqueda, "o-", color=TEAL, lw=2.5)
plt.xscale("log")
plt.xlabel("η")
plt.ylabel("pérdida de validación (3 épocas)")
plt.show()
""", "busqueda"),
        py("""
with open("resultados_2_5.json", "w") as f:
    json.dump({"datos": "Fashion-MNIST 10 000 / 2 000, semilla 0", "modelo": "784-256-10", "lote": 64,
               "curvas_eta": {str(k): v for k, v in curvas_eta.items()}, "historias": historias,
               "busqueda": {"etas": etas, "perdida_val": busqueda}}, f, indent=1)
""", "guardar"),
        md("## Tu turno\n¿Cuál es la η más grande con la que Adam todavía aprende? Prueba 0.01, 0.1 y 1.", "tu_turno"),
        py("for eta in [0.01, 0.1, 1.0]:\n    print(eta, entrenar_con(lambda p: torch.optim.Adam(p, lr=eta), epocas=3)['perdida_val'][-1])",
           "tu_turno_codigo"),
    ]


# ---------------------------------------------------------------- 2.6 Depurar y reproducir


def nb_2_6():
    return [
        titulo("2.6", "Depurar y reproducir",
               "**Lo nuevo:** **chequeos antes de entrenar**. Antes de una corrida larga, unos segundos de "
               "verificación encuentran la mayoría de los errores. Diapositivas P3-17 a P3-19.", atribucion=True),
        seccion(1), py(LIBRERIAS),
        seccion(2), md(DATOS_FMNIST), py(CARGAR), py(SUBCONJUNTO, "datos"),
        *no_se_usa(3, "son las imágenes de 2.1"),
        seccion(4), py(MLP_256),
        seccion(5), py(PREPARAR), py(DATASET), py(CARGADORES_PARTE3),
        py("x, y = next(iter(cargador_ent))\nx.shape, y.shape, y.dtype"),
        seccion(6),
        md("El ciclo de siempre; aquí lo usamos solo al final, en la sección 8."),
        py(ENTRENAR_EPOCA), py(EVALUAR),
        md("### Chequeo 1 · Formas y número de parámetros"),
        py("torch.manual_seed(0)\nmodelo = MLP()\nmodelo"),
        py("for nombre, p in modelo.named_parameters():\n    print(f\"{nombre:16s} {tuple(p.shape)}\")\n"
           "sum(p.numel() for p in modelo.parameters())"),
        py("modelo(x).shape   # (lote, 10): un puntaje por clase"),
        md("### Chequeo 2 · La pérdida inicial ≈ ln C (P1-12)"),
        py("with torch.no_grad():\n    print(F.cross_entropy(modelo(x), y).item(), np.log(10))"),
        md("### Chequeo 3 · Memorizar un solo lote (P3-17)\nCualquier red razonable lleva la pérdida de 64 ejemplos "
           "casi a cero. Si no lo logra, hay un error: no sirve entrenar más tiempo."),
        py("""
def memorizar_lote(modelo, x, y, pasos=200):
    optimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    perdidas = []
    for paso in range(pasos):
        perdida = F.cross_entropy(modelo(x), y)
        optimizador.zero_grad()
        perdida.backward()
        optimizador.step()
        perdidas.append(perdida.item())
    return perdidas
"""),
        py("torch.manual_seed(0)\nbien = memorizar_lote(MLP(), x, y)\nbien[0], bien[-1]", "memorizar"),
        md("### Chequeo 4 · Pendientes finitas y distintas de cero, capa por capa"),
        py("""
torch.manual_seed(0)
modelo = MLP()
F.cross_entropy(modelo(x), y).backward()
for nombre, p in modelo.named_parameters():
    print(f"{nombre:16s} norma de la pendiente {p.grad.norm():.4f}   finita: {torch.isfinite(p.grad).all().item()}")
"""),
        md("### Un error plantado\nEsta red aplica **softmax** al final y luego `cross_entropy`, que ya la aplica por "
           "dentro: softmax dos veces. Es un error común. ¿Qué chequeo lo detecta?"),
        py("""
class MLPConError(nn.Module):
    def __init__(self):
        super().__init__()
        self.capas = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10),
                                   nn.Softmax(dim=1))      # ✗ el error

    def forward(self, x):
        return self.capas(x)
"""),
        py("torch.manual_seed(0)\nwith torch.no_grad():\n    print(F.cross_entropy(MLPConError()(x), y).item())   # chequeo 2: ≈ ln 10, pasa"),
        py("torch.manual_seed(0)\nmal = memorizar_lote(MLPConError(), x, y)\nmal[0], mal[-1]   # chequeo 3: no baja de ≈ 1.46", "memorizar_mal"),
        py("""
plt.figure(figsize=(8, 4))
plt.plot(bien, color=TEAL, lw=3, label="MLP")
plt.plot(mal, color=ROJO, lw=2.5, label="MLP con softmax de más")
plt.xlabel("paso")
plt.ylabel("pérdida del lote de 64")
plt.legend()
plt.show()
""", "curva"),
        md("Con softmax de más, los «logits» que ve la pérdida están entre 0 y 1: la probabilidad de la clase "
           "correcta nunca pasa de e/(e + 9) ≈ 0.23, y la pérdida no baja de −log 0.23 ≈ 1.46."),
        *no_se_usa(7, "aquí no entrenamos un modelo final"),
        py("""
with open("resultados_2_6.json", "w") as f:
    json.dump({"lote": 64, "pasos": 200, "optimizador": "Adam 1e-3",
               "perdida_mlp": bien, "perdida_softmax_de_mas": mal}, f, indent=1)
""", "guardar"),
        seccion(8, "reproducibilidad"),
        md("Fijar la semilla antes de crear el modelo y el `DataLoader` hace que dos corridas den **el mismo número** "
           "(P3-19). Sin semilla, cada corrida empieza con otros pesos y otro orden de lotes."),
        py("""
def una_epoca(semilla=None):
    if semilla is not None:
        torch.manual_seed(semilla)
    modelo = MLP()
    cargador = DataLoader(Prendas(X_ent, y_ent, preparar), batch_size=64, shuffle=True)
    entrenar_epoca(modelo, cargador, torch.optim.SGD(modelo.parameters(), lr=0.01))
    return evaluar(modelo, cargador_val)[0]
""", "reproducir_def"),
        py("una_epoca(semilla=0), una_epoca(semilla=0)   # iguales", "reproducir"),
        py("una_epoca(), una_epoca()                     # distintas"),
        md("## Tu turno\nBorra `optimizador.zero_grad()` en `memorizar_lote` y vuelve a correr el chequeo 3. "
           "¿Qué pasa con la pérdida? ¿Habrías visto el error con el chequeo 2?", "tu_turno"),
    ]


# ---------------------------------------------------------------- exercises

def marca(eid, texto):
    return md(f"### ✎ Ejercicio {eid}\n{texto}")


def ejercicio(eid, carpeta, base, nombre_base, tit, tarea, pregunta, cambios_ej, cambios_sol,
              quitar=("tu_turno", "tu_turno_codigo", "guardar")):
    """cambios_*: {clave: [celdas]} — la celda con esa clave se reemplaza; "_fin" añade al final."""
    def construir(cambios, solucion):
        celdas = []
        for c in base():
            if c.clave == "titulo":
                pie = "Solución del ejercicio" if solucion else "Ejercicio"
                celdas.append(md(f"# SI7011 · Sesión 02 · {pie} {eid}: {tit}\n{AUTOR}\n\n"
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

    # 1.A Softmax a mano (desde 2.1)
    p1a = """
def softmax(z):
    return {SOFTMAX}

def entropia_cruzada(z, y):
    p = softmax(z)
    return {CE}

with torch.no_grad():
    z = modelo(X_val_t[:100])
print(torch.allclose(softmax(z), torch.softmax(z, dim=1), atol=1e-6))
print(entropia_cruzada(z, y_val_t[:100]).item(), F.cross_entropy(z, y_val_t[:100]).item())
"""
    m = marca("1.A", "Escribe tu propia `softmax(z)` y tu `entropia_cruzada(z, y)` para un **lote** de puntajes "
                     "(una fila por ejemplo) y compáralas con las de PyTorch.")
    lista.append(ejercicio(
        "1.A", "1A_softmax_a_mano", nb_2_1, "2.1 Regresión softmax", "Softmax a mano",
        "Escribe `softmax` y `entropia_cruzada` para un lote y compáralas con `torch.softmax` y `F.cross_entropy`.",
        "¿Dan lo mismo? ¿Qué pasaría con tu softmax si un puntaje fuera 1000? Pruébalo con `softmax(torch.tensor([[1000.0, 0.0]]))`.",
        {"_fin": [m, py(p1a.format(SOFTMAX="...   # TODO: e^z dividido por la suma de cada fila (dim=1, keepdim=True)",
                                   CE="...   # TODO: −log de p en la clase verdadera, promediado: p[torch.arange(len(y)), y]"))]},
        {"_fin": [m, py(p1a.format(SOFTMAX="torch.exp(z) / torch.exp(z).sum(dim=1, keepdim=True)",
                                   CE="-torch.log(p[torch.arange(len(y)), y]).mean()"))]},
        quitar=("tu_turno", "guardar", "errores")))

    # 1.B Fríjoles (desde 2.2)
    p1b = """
import io, urllib.request, zipfile
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())) as z:
    texto = z.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode()
datos = pd.read_csv(io.StringIO(texto.split("@DATA")[1]), header=None)   # 16 medidas + la variedad

CLASES = sorted(datos[16].unique())
X = datos.iloc[:, :16].values.astype(np.float32)
y = np.array([CLASES.index(c) for c in datos[16]])
X_ent, X_val, y_ent, y_val = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
media, desv = {MEDIA}, {DESV}
X_ent.shape, CLASES
"""
    m = marca("1.B", "Cambia Fashion-MNIST por **Dry Bean**: 13 611 granos de fríjol, 16 medidas de cada uno "
                     "(área, perímetro, forma…) y 7 variedades. El `Dataset`, el modelo y el ciclo no cambian.")
    lista.append(ejercicio(
        "1.B", "1B_frijoles", nb_2_2, "2.2 Dataset y DataLoader", "Fríjoles (datos tabulares)",
        "Cambia Fashion-MNIST por Dry Bean (16 medidas, 7 variedades) y reporta la exactitud de validación.",
        "¿Qué exactitud de validación obtienes? Las 16 medidas tienen escalas muy distintas: ¿por qué aquí la media "
        "y la desviación son **por columna** y en Fashion-MNIST eran un solo número?",
        {"datos": [m, py(p1b.format(MEDIA="...", DESV="...   # TODO: media y desviación de cada columna de X_ent (axis=0)"))]},
        {"datos": [m, py(p1b.format(MEDIA="X_ent.mean(axis=0)", DESV="X_ent.std(axis=0)"))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar", "ver_datos", "lote")))

    # 1.C Una capa oculta (desde 2.2)
    p1c = """
class MLP(nn.Module):
    def __init__(self, num_entradas, num_clases):
        super().__init__()
        self.capas = nn.Sequential(
{CAPAS}
        )

    def forward(self, x):
        return self.capas(x)

num_entradas, num_clases = X_ent[0].size, len(CLASES)
torch.manual_seed(0)
modelo = MLP(num_entradas, num_clases)
sum(p.numel() for p in modelo.parameters())
"""
    m = marca("1.C", "Cambia la regresión softmax por una MLP con **una capa oculta de 128** unidades y ReLU. "
                     "El resto del notebook no cambia.")
    lista.append(ejercicio(
        "1.C", "1C_capa_oculta", nb_2_2, "2.2 Dataset y DataLoader", "Una capa oculta",
        "Usa una capa oculta de 128 unidades en lugar de la regresión softmax; compara exactitud y número de parámetros.",
        "¿Cuántas veces más parámetros tiene? Con el mismo SGD y 15 épocas, ¿mejora la exactitud de validación? Mira la "
        "curva de entrenamiento: ¿terminó de bajar? En la parte 3 veremos cómo entrenar más rápido.",
        {"modelo": [m, py(p1c.format(CAPAS="            # TODO: nn.Linear(num_entradas, 128), nn.ReLU(), nn.Linear(128, num_clases)"))]},
        {"modelo": [m, py(p1c.format(CAPAS="            nn.Linear(num_entradas, 128), nn.ReLU(),\n"
                                           "            nn.Linear(128, num_clases),"))]}))

    # 2.A Probabilidad de dropout (desde 2.4)
    p2a = """
ps = {PS}
dropout = {{f"p = {{p}}": correr(p_dropout=p)[1] for p in ps}}   # unos 40 s
graficar_curvas(dropout)
plt.show()
for nombre, h in dropout.items():
    print(f"{{nombre:24s}} pérdida de validación: mejor {{min(h['perdida_val']):.3f}} · al final {{h['perdida_val'][-1]:.3f}}")
"""
    m = marca("2.A", "Entrena la red con **tres** probabilidades de dropout y compara las curvas de validación.")
    lista.append(ejercicio(
        "2.A", "2A_probabilidad_dropout", nb_2_4, "2.4 Dropout y weight decay", "Probabilidad de dropout",
        "Entrena con p = 0.2, 0.5 y 0.8 y compara las curvas de validación.",
        "¿Con qué p es más baja la mejor pérdida de validación? ¿Qué le pasa a la red con p = 0.8?",
        {"_fin": [m, py(p2a.format(PS="[..., ..., ...]   # TODO: 0.2, 0.5 y 0.8"))]},
        {"_fin": [m, py(p2a.format(PS="[0.2, 0.5, 0.8]"))]}))

    # 2.B Más datos (desde 2.3)
    p2b = """
N_ENT = {N}
X_ent, y_ent = X_ent[:N_ENT], y_ent[:N_ENT]
X_ent.shape, np.bincount(y_ent)
"""
    m = marca("2.B", "Entrena la misma red con **8 000** imágenes en lugar de 2 000. Tardará unas cuatro veces más.")
    lista.append(ejercicio(
        "2.B", "2B_mas_datos", nb_2_3, "2.3 Sobreajuste y early stopping", "Más datos",
        "Entrena la misma red con 8 000 imágenes en lugar de 2 000 y compara las curvas.",
        "**Revisa tu respuesta de P2-05.** Con 2 000 imágenes la mejor época fue la 23 y la validación terminó en ≈ 0.68. "
        "¿Qué pasa ahora con la brecha entre entrenamiento y validación? ¿Y con la mejor época?",
        {"n_ent": [m, py(p2b.format(N="...   # TODO: 8_000"))]},
        {"n_ent": [m, py(p2b.format(N="8_000"))]}))

    # 2.C Olvidar model.eval() (desde 2.4)
    p2c = """
modelo = modelos["dropout 0.5"]
x, y = next(iter(cargador_val))
modelo.{MODO}()
with torch.no_grad():
    for intento in range(3):
        print(f"exactitud de validación: {{(modelo(x).argmax(dim=1) == y).float().mean():.2%}}")
"""
    m = marca("2.C", "Evalúa tres veces el modelo con dropout **sin** `model.eval()`, es decir, en modo `train()`, "
                     "y luego en modo `eval()`.")
    lista.append(ejercicio(
        "2.C", "2C_olvidar_eval", nb_2_4, "2.4 Dropout y weight decay", "Olvidar model.eval()",
        "Evalúa el modelo con dropout en modo `train()` y en modo `eval()` y compara.",
        "¿Por qué en modo `train()` cambia la exactitud de una vez a otra? ¿Qué le pasaría a un modelo en producción "
        "si nadie llamara a `model.eval()`?",
        {"_fin": [m, py(p2c.format(MODO="train"), "c1"), py(p2c.format(MODO="...   # TODO: el modo correcto para evaluar"))]},
        {"_fin": [m, py(p2c.format(MODO="train"), "c1"), py(p2c.format(MODO="eval"))]}))

    # 3.A Warmup + coseno (desde 2.5)
    p3a = """
def warmup_coseno(opt):
    calentar = {WARMUP}
    coseno = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)
    return torch.optim.lr_scheduler.SequentialLR(opt, [calentar, coseno], milestones=[2])

historias["Adam + warmup + coseno"] = entrenar_con(optimizadores["Adam"], crear_programador=warmup_coseno)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
for nombre in ["Adam + coseno", "Adam + warmup + coseno"]:
    ax1.plot(range(1, 11), historias[nombre]["eta"], "o-", label=nombre)
ax1.set(xlabel="época", ylabel="η")
ax1.legend()
graficar_curvas({{k: historias[k] for k in ["Adam + coseno", "Adam + warmup + coseno"]}}, ax=ax2)
plt.show()
for nombre, h in {{k: historias[k] for k in ["Adam + coseno", "Adam + warmup + coseno"]}}.items():
    print(f"{{nombre:24s}} pérdida de validación: mejor {{min(h['perdida_val']):.3f}} · al final {{h['perdida_val'][-1]:.3f}}")
"""
    m = marca("3.A", "Antes del coseno, **calienta** η durante 2 épocas: empieza en el 10 % y sube hasta 10⁻³ "
                     "(`LinearLR`). Los Transformers de la sesión 06 se entrenan así.")
    lista.append(ejercicio(
        "3.A", "3A_warmup_coseno", nb_2_5, "2.5 Tasa de aprendizaje y optimizadores", "Warmup + coseno",
        "Añade 2 épocas de calentamiento lineal antes del coseno y grafica η por época.",
        "¿Cómo se ve η época a época? En este modelo pequeño, ¿cambia algo la pérdida de validación? ¿Para qué sirve "
        "empezar con pasos pequeños?",
        {"_fin": [m, py(p3a.format(WARMUP="...   # TODO: torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=2)"))]},
        {"_fin": [m, py(p3a.format(WARMUP="torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=2)"))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar", "busqueda")))

    # 3.B AdamW (desde 2.5)
    p3b = """
historias["AdamW"] = entrenar_con(lambda p: {OPT})
graficar_curvas({{k: historias[k] for k in ["Adam", "AdamW"]}})
plt.show()
for nombre, h in {{k: historias[k] for k in ["Adam", "AdamW"]}}.items():
    print(f"{{nombre:24s}} pérdida de validación: mejor {{min(h['perdida_val']):.3f}} · al final {{h['perdida_val'][-1]:.3f}}")
"""
    m = marca("3.B", "Cambia Adam por **AdamW** con `weight_decay=0.01`: Adam con el weight decay de la parte 2 "
                     "aplicado de forma correcta (P3-07).")
    lista.append(ejercicio(
        "3.B", "3B_adamw", nb_2_5, "2.5 Tasa de aprendizaje y optimizadores", "AdamW",
        "Cambia Adam por AdamW con weight decay y compara las curvas de validación.",
        "¿Cambia la pérdida de validación? ¿Esperarías más diferencia en la red ancha de 2.3, que sobreajustaba? ¿Por qué?",
        {"_fin": [m, py(p3b.format(OPT="...   # TODO: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.01)"))]},
        {"_fin": [m, py(p3b.format(OPT="torch.optim.AdamW(p, lr=1e-3, weight_decay=0.01)"))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar", "busqueda")))

    # 3.C BatchNorm (desde 2.5)
    p3c = """
class MLPConBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(784, 256),
{BN}
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.capas(x)

historias["SGD + BatchNorm"] = entrenar_con(optimizadores["SGD"], crear_modelo=MLPConBN)
graficar_curvas({{k: historias[k] for k in ["SGD", "SGD + BatchNorm"]}})
plt.show()
for nombre, h in {{k: historias[k] for k in ["SGD", "SGD + BatchNorm"]}}.items():
    print(f"{{nombre:24s}} pérdida de validación: mejor {{min(h['perdida_val']):.3f}} · al final {{h['perdida_val'][-1]:.3f}}")
"""
    m = marca("3.C", "Añade `nn.BatchNorm1d` después de la capa oculta (antes de la ReLU, P3-14) y entrena con el "
                     "mismo SGD de η = 0.01.")
    lista.append(ejercicio(
        "3.C", "3C_batchnorm", nb_2_5, "2.5 Tasa de aprendizaje y optimizadores", "BatchNorm",
        "Añade BatchNorm después de la capa oculta y compara con el mismo SGD sin BatchNorm.",
        "¿Con BatchNorm baja más rápido la pérdida de validación? ¿Por qué hay que llamar a `model.eval()` antes de "
        "evaluar una red con BatchNorm?",
        {"_fin": [m, py(p3c.format(BN="            # TODO: nn.BatchNorm1d(256),"))]},
        {"_fin": [m, py(p3c.format(BN="            nn.BatchNorm1d(256),"))]},
        quitar=("tu_turno", "tu_turno_codigo", "guardar", "busqueda")))
    return lista


# ---------------------------------------------------------------- integrador (Evento 1, Parte B)

PRIVADO = RAIZ / "evaluations/event_1/privado"   # git-ignored: la solución del integrador

TODO1 = {"ej": """
def mi_modelo():
    # TODO 1: un nn.Sequential para 54 entradas y 7 salidas, con BatchNorm1d y Dropout
    raise NotImplementedError("Completa el TODO 1")
""", "sol": """
def mi_modelo():
    return nn.Sequential(
        nn.Linear(54, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(256, C),
    )
"""}

TODO2 = {"ej": """
def mi_optimizador(modelo, epocas):
    # TODO 2: devuelve (optimizador, programador): AdamW con weight decay y CosineAnnealingLR
    raise NotImplementedError("Completa el TODO 2")
""", "sol": """
def mi_optimizador(modelo, epocas):
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=3e-3, weight_decay=0.01)
    return optimizador, torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=epocas)
"""}

TODO3 = {"ej": """
@torch.no_grad()
def predecir_crudo(ckpt, filas):
    # TODO 3: contrato → estandarizar → modelo en eval() → softmax → clase 1–7 y confianza
    raise NotImplementedError("Completa el TODO 3")
""", "sol": """
@torch.no_grad()
def predecir_crudo(ckpt, filas):
    X = validar_filas(filas, ckpt["contrato"])
    X[:, :N_NUM] = (X[:, :N_NUM] - ckpt["media"]) / ckpt["escala"]
    modelo = CONSTRUCTORES[ckpt["modelo"]]()
    modelo.load_state_dict(ckpt["state_dict"])
    modelo.eval()
    p = torch.softmax(modelo(torch.tensor(X)), dim=1)
    confianza, clase = p.max(dim=1)
    return pd.DataFrame({"Cover_Type": clase.numpy() + 1, "confianza": confianza.numpy()})
"""}

CORRIDA3 = {"ej": """
# Copia la celda de la corrida 2, cambia UNA cosa y córrela como "3-..."
""", "sol": """
def sin_bn_modelo():
    return nn.Sequential(nn.Linear(54, 256), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, C))

corrida("3-sin-batchnorm", sin_bn_modelo, mi_optimizador,
        {"arquitectura": "54-256-256-7 sin BatchNorm", "optimizador": "AdamW", "lr": 3e-3, "weight_decay": 0.01,
         "programa": "coseno", "prediccion": "sin BatchNorm baja más lento"});
"""}


def nb_integrador(solucion=False):
    k = "sol" if solucion else "ej"
    return [
        md("# SI7011 · Sesión 02 · Ejercicio integrador: una receta de entrenamiento con MLflow\n" + AUTOR + """

En los notebooks 2.1–2.6 cada pieza apareció sola, sobre Fashion-MNIST. Aquí **las combinas** sobre datos nuevos y registras cada corrida para compararlas y desplegar la mejor. No hay que inventar nada: cada TODO dice dónde está la pieza.

**Datos: Covertype.** A partir de variables cartográficas de una parcela de 30 m × 30 m en Colorado se predice cuál de **7 tipos de cobertura forestal** domina. Usamos una muestra de 100 000 parcelas con 54 variables (10 numéricas + 44 indicadores 0/1). Las clases están muy desbalanceadas.

| Etapa | Qué pasa | Artefacto |
|---|---|---|
| Datos | contrato, partición y escalado sin fuga (listo) | `ficha_datos.json` |
| Entrenamiento | tu modelo (**TODO 1**) y tu optimizador (**TODO 2**); 3 corridas en MLflow | `mejor.pt` por corrida |
| Despliegue | predecir sobre filas crudas con el modelo guardado (**TODO 3**) | `predicciones.csv` |

**Duración:** unos 60 minutos. Las tres corridas tardan un par de minutos en CPU. **Datos:** en **Kaggle**, agrega el dataset [`uciml/forest-cover-type-dataset`](https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset) con *Add Input*; en **Colab** se descarga solo (unos 11 MB)."""),
        md("## 1) Librerías"),
        py("%pip install -q mlflow"),
        py("""
import hashlib, json, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow

plt.style.use("@RAW@/tools/si7011.mplstyle")
torch.manual_seed(0)
torch.__version__, mlflow.__version__
"""),
        md("## 2) Cargar los datos: contrato y ficha (listo)\nEl **contrato** dice qué columnas y valores acepta el modelo; se valida al cargar y otra vez al predecir. "
           "La **ficha** registra de dónde salieron los datos y se guarda con cada corrida."),
        py("""
def cargar_covertype():
    csv = list(Path("/kaggle/input").glob("**/covtype.csv"))
    if csv:
        return pd.read_csv(csv[0]), str(csv[0])
    from sklearn.datasets import fetch_covtype
    return fetch_covtype(as_frame=True, data_home="data").frame, "sklearn.fetch_covtype"

completo, fuente = cargar_covertype()
_, df = train_test_split(completo, test_size=100_000, random_state=0, stratify=completo.iloc[:, -1])   # muestra fija
VARIABLES = list(df.columns[:54])
NUMERICAS, N_NUM, C = VARIABLES[:10], 10, 7
CONTRATO = {"variables": VARIABLES, "numericas": NUMERICAS, "binarias": VARIABLES[10:], "clases": list(range(1, C + 1))}

def validar_filas(filas, contrato=CONTRATO):
    faltan = [c for c in contrato["variables"] if c not in filas.columns]
    if faltan:
        raise ValueError(f"Faltan columnas: {faltan[:3]}")
    X = filas[contrato["variables"]]
    if X.isna().any().any():
        raise ValueError("Hay valores faltantes.")
    malas = [c for c in contrato["binarias"] if not X[c].isin([0, 1]).all()]
    if malas:
        raise ValueError(f"Indicadores con valores distintos de 0/1: {malas[:3]}")
    return X.to_numpy(np.float32, copy=True)

X_todo = validar_filas(df)
y_todo = df.iloc[:, -1].to_numpy().astype(np.int64) - 1      # clases 1…7 → 0…6
ficha = {"fuente": fuente, "filas": len(df), "variables": 54, "clases": C,
         "huella": hashlib.sha256(X_todo.tobytes()).hexdigest()[:16]}
ficha
"""),
        md("## 3) Visualizar los datos"),
        py("""
cuentas = np.bincount(y_todo, minlength=C)
plt.figure(figsize=(7, 3))
plt.bar(range(1, C + 1), 100 * cuentas / cuentas.sum(), color="#1f6fb4")
plt.xlabel("Cover_Type")
plt.ylabel("% de filas")
plt.show()
"""),
        md("Con este desbalance la **exactitud** engaña: un modelo que solo prediga las dos clases grandes ya pasa del 80 %. "
           "Por eso reportamos también el **F1 macro**, que promedia las 7 clases con el mismo peso."),
        md("### Partición y escalado sin fuga (listo)\nPartición estratificada 60/20/20. El escalador se ajusta **solo con entrenamiento** y "
           "**solo sobre las 10 numéricas**; los 44 indicadores 0/1 quedan como están (sesión 01, notebook 1.6)."),
        py("""
X_ent, X_resto, y_ent, y_resto = train_test_split(X_todo, y_todo, test_size=0.4, random_state=0, stratify=y_todo)
X_val, X_pru, y_val, y_pru = train_test_split(X_resto, y_resto, test_size=0.5, random_state=0, stratify=y_resto)
escalador = StandardScaler().fit(X_ent[:, :N_NUM])
for X in (X_ent, X_val, X_pru):
    X[:, :N_NUM] = escalador.transform(X[:, :N_NUM])
assert np.allclose(X_ent[:, :N_NUM].mean(0), 0, atol=1e-3) and set(np.unique(X_ent[:, N_NUM:])) <= {0.0, 1.0}
T = {k: torch.tensor(v) for k, v in dict(X_ent=X_ent, y_ent=y_ent, X_val=X_val, y_val=y_val, X_pru=X_pru, y_pru=y_pru).items()}
X_ent.shape, X_val.shape, X_pru.shape
"""),
        md("""## 4) El ciclo y MLflow (listo)
**MLflow** guarda un registro de cada **corrida**: los parámetros que elegiste, las curvas época por época y los archivos que produce (aquí, `mejor.pt`). Luego puedes buscar, comparar y recargar cualquier corrida. Todo queda en `mlflow.db` y en la carpeta `mlruns/`.

`corrida(...)` es el ciclo de la sesión 02 con tres añadidos:
- registra en MLflow los parámetros, la pérdida inicial (≈ ln 7, notebook 2.6) y las curvas;
- aplica **early stopping** sobre la pérdida de validación (notebook 2.3);
- guarda `mejor.pt` con los pesos **y** todo lo necesario para predecir: el nombre del modelo, el escalador y el contrato (notebook 1.6)."""),
        py("""
def entrenar_epoca(modelo, cargador, optimizador):
    modelo.train()
    for x, y in cargador:
        perdida = F.cross_entropy(modelo(x), y)
        optimizador.zero_grad()
        perdida.backward()
        optimizador.step()

@torch.no_grad()
def evaluar(modelo, X, y):
    modelo.eval()                                     # dropout apagado, BatchNorm con sus promedios (P2-15, P3-14)
    logits = modelo(X)
    pred = logits.argmax(dim=1)
    return {"perdida": F.cross_entropy(logits, y).item(), "exactitud": (pred == y).float().mean().item(),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}, pred.numpy()
"""),
        py("""
mlflow.set_tracking_uri("sqlite:///mlflow.db")
EXPERIMENTO = "S02-covertype"
mlflow.set_experiment(EXPERIMENTO)

def corrida(nombre, crear_modelo, crear_optimizador, params, epocas=15, paciencia=4):
    torch.manual_seed(0)
    modelo = crear_modelo()
    optimizador, programador = crear_optimizador(modelo, epocas)
    cargador = DataLoader(TensorDataset(T["X_ent"], T["y_ent"]), batch_size=512, shuffle=True)
    with mlflow.start_run(run_name=nombre):
        mlflow.log_params({**params, "epocas": epocas, "paciencia": paciencia, "semilla": 0,
                           "n_parametros": sum(p.numel() for p in modelo.parameters())})
        mlflow.log_dict(ficha, "ficha_datos.json")
        mlflow.log_metric("perdida_inicial", evaluar(modelo, T["X_val"], T["y_val"])[0]["perdida"])
        mejor, sin_mejorar = float("inf"), 0
        for epoca in range(epocas):
            entrenar_epoca(modelo, cargador, optimizador)
            if programador is not None:
                programador.step()
            ent, _ = evaluar(modelo, T["X_ent"], T["y_ent"])
            val, _ = evaluar(modelo, T["X_val"], T["y_val"])
            mlflow.log_metrics({"perdida_ent": ent["perdida"], "perdida_val": val["perdida"], "exactitud_val": val["exactitud"],
                                "f1_macro_val": val["f1_macro"], "eta": optimizador.param_groups[0]["lr"]}, step=epoca)
            if val["perdida"] < mejor:                # notebook 2.3: guardar el mejor
                mejor, sin_mejorar = val["perdida"], 0
                torch.save({"modelo": crear_modelo.__name__, "state_dict": modelo.state_dict(), "contrato": CONTRATO,
                            "media": escalador.mean_.astype(np.float32), "escala": escalador.scale_.astype(np.float32)}, "mejor.pt")
                mlflow.log_metrics({"mejor_perdida_val": val["perdida"], "mejor_exactitud_val": val["exactitud"],
                                    "mejor_f1_macro_val": val["f1_macro"], "mejor_epoca": epoca + 1})
            else:
                sin_mejorar += 1
                if sin_mejorar == paciencia:
                    break
        mlflow.log_artifact("mejor.pt")
        print(f"{nombre}: mejor pérdida de validación {mejor:.3f} en la época {epoca + 1 - sin_mejorar}")
"""),
        md("### Corrida 1 · Línea base (lista)\nUna MLP 54 → 256 → 256 → 7 con SGD sin momentum, sin BatchNorm ni dropout y sin programa de η: "
           "lo que uno escribiría sin la sesión 02. Antes de correrla, **predice** qué tan lejos llegará."),
        py("""
def base_modelo():
    return nn.Sequential(nn.Linear(54, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, C))

def base_optimizador(modelo, epocas):
    return torch.optim.SGD(modelo.parameters(), lr=0.05), None

corrida("1-linea-base", base_modelo, base_optimizador, {"arquitectura": "54-256-256-7", "optimizador": "SGD", "lr": 0.05});
"""),
        md("""## 5) TODO 1 · Tu modelo · 15 min
Escribe `mi_modelo()`: un `nn.Sequential` para 54 entradas y `C = 7` salidas que combine lo que viste:
- `nn.BatchNorm1d` después de cada `Linear` oculta, antes de la ReLU (P3-14, ejercicio 3.C);
- `nn.Dropout` después de cada ReLU (notebook 2.4); con tantos datos, una p pequeña (0.1–0.2) basta.

Escribe la arquitectura **explícita**, capa por capa. La celda siguiente aplica los chequeos del notebook 2.6."""),
        py(TODO1[k], "todo1"),
        py("""
torch.manual_seed(0)
m = mi_modelo()
print(m)
with torch.no_grad():
    m.eval()
    perdida_inicial = F.cross_entropy(m(T["X_val"]), T["y_val"]).item()
print(f"pérdida inicial {perdida_inicial:.3f} (ln 7 = {math.log(C):.3f})")
assert abs(perdida_inicial - math.log(C)) < 0.5, "La pérdida inicial está lejos de ln 7: revisa la salida del modelo."

xb, yb = T["X_ent"][:64], T["y_ent"][:64]
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
m.train()
for _ in range(300):
    perdida = F.cross_entropy(m(xb), yb)
    opt.zero_grad(); perdida.backward(); opt.step()
print(f"memorizar 64 ejemplos: pérdida {perdida.item():.4f}")
assert perdida.item() < 0.1, "El modelo no memoriza un lote: hay un error en el modelo."
"""),
        md("""## 6) TODO 2 · Tu optimizador · 10 min
Escribe `mi_optimizador(modelo, epocas)`; debe devolver `(optimizador, programador)`:
- `torch.optim.AdamW` con `weight_decay` mayor que 0 (P3-07, ejercicio 3.B);
- `CosineAnnealingLR` con `T_max=epocas` (notebook 2.5). `corrida` llama a `programador.step()` una vez por época.

Opcional: un calentamiento de 1–2 épocas antes del coseno (ejercicio 3.A)."""),
        py(TODO2[k], "todo2"),
        py("""
_opt, _prog = mi_optimizador(nn.Linear(2, 2), 15)
assert isinstance(_opt, torch.optim.AdamW) and _opt.param_groups[0]["weight_decay"] > 0
etas = []
for _ in range(15):
    etas.append(_opt.param_groups[0]["lr"]); _opt.step(); _prog.step()
assert etas[-1] < 0.1 * max(etas), "Esperaba que η bajara casi a cero al final."
plt.figure(figsize=(6, 2.5)); plt.plot(range(1, 16), etas, "o-"); plt.xlabel("época"); plt.ylabel("η"); plt.show()
"""),
        md("### Corrida 2 · Tu receta\nEscribe en `params` lo que elegiste, para que quede registrado en MLflow."),
        py("""
params = {"arquitectura": "...", "optimizador": "AdamW", "lr": ..., "weight_decay": ..., "programa": "coseno"}
corrida("2-mi-receta", mi_modelo, mi_optimizador, params);
""" if not solucion else """
params = {"arquitectura": "54-256-256-7 + BatchNorm + Dropout 0.1", "optimizador": "AdamW", "lr": 3e-3,
          "weight_decay": 0.01, "programa": "coseno"}
corrida("2-mi-receta", mi_modelo, mi_optimizador, params);
""", "corrida2"),
        md("### Corrida 3 · Cambia una sola cosa · 5 min\nElige **un** cambio a tu receta y córrelo: quitar BatchNorm, quitar el programa, "
           "otro dropout, otra η, más épocas o pesos por clase en la pérdida. Si escribes un modelo nuevo, que su nombre termine en "
           "`_modelo`. **Antes de correrlo**, escribe en `params` qué esperas que pase.\n\n_Mi cambio y mi predicción:_"),
        py(CORRIDA3[k], "corrida3"),
        md("## 7) Evaluar\n### Comparar en MLflow (listo)\n`search_runs` devuelve una tabla con una fila por corrida; "
           "`get_metric_history` devuelve la curva completa de cualquier métrica."),
        py("""
corridas = mlflow.search_runs(experiment_names=[EXPERIMENTO], order_by=["attributes.start_time ASC"])
corridas = corridas.drop_duplicates("tags.mlflow.runName", keep="last").set_index("tags.mlflow.runName")
columnas = ["metrics.perdida_inicial", "metrics.mejor_epoca", "metrics.mejor_perdida_val",
            "metrics.mejor_exactitud_val", "metrics.mejor_f1_macro_val"]
corridas[columnas].round(3)
"""),
        py("""
cliente = mlflow.MlflowClient()
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for nombre, fila in corridas.iterrows():
    for ax, clave in zip(axes, ["perdida_ent", "perdida_val", "f1_macro_val"]):
        h = cliente.get_metric_history(fila.run_id, clave)
        ax.plot([m.step + 1 for m in h], [m.value for m in h], label=nombre)
for ax, clave in zip(axes, ["perdida_ent", "perdida_val", "f1_macro_val"]):
    ax.set(title=clave, xlabel="época")
axes[0].legend()
plt.show()
"""),
        md("*Opcional:* en tu computador, `mlflow ui --backend-store-uri sqlite:///mlflow.db` abre una interfaz web en http://127.0.0.1:5000 "
           "para comparar corridas. En Kaggle o Colab, descarga `mlflow.db` y `mlruns/`."),
        md("### Prueba, una sola vez (listo)\nSe elige la corrida por `mejor_perdida_val`, **nunca** por la prueba (P2-09). Su `mejor.pt` se "
           "carga **desde MLflow**, no desde la memoria, para comprobar que el artefacto está completo."),
        py("""
elegida = corridas.sort_values("metrics.mejor_perdida_val").iloc[0]
print("Corrida elegida:", elegida.name)
ckpt = torch.load(mlflow.artifacts.download_artifacts(run_id=elegida.run_id, artifact_path="mejor.pt"), weights_only=False)
CONSTRUCTORES = {n: f for n, f in list(globals().items()) if callable(f) and n.endswith("_modelo")}
modelo = CONSTRUCTORES[ckpt["modelo"]]()
modelo.load_state_dict(ckpt["state_dict"])
metricas_prueba, pred_prueba = evaluar(modelo, T["X_pru"], T["y_pru"])
with mlflow.start_run(run_id=elegida.run_id):
    mlflow.log_metrics({f"prueba_{k}": v for k, v in metricas_prueba.items()})
{k: round(v, 4) for k, v in metricas_prueba.items()}
"""),
        md("""## 8) TODO 3 · Predecir sobre filas crudas · 10 min
Escribe `predecir_crudo(ckpt, filas)`. Recibe un `DataFrame` **crudo** con las 54 columnas en sus unidades originales (metros, grados…) y devuelve un `DataFrame` con `Cover_Type` (1–7) y `confianza`. Usa solo lo que trae `ckpt`:
1. `validar_filas(filas, ckpt["contrato"])`;
2. estandarizar las 10 numéricas con `ckpt["media"]` y `ckpt["escala"]`;
3. reconstruir el modelo con `CONSTRUCTORES[ckpt["modelo"]]()`, cargar los pesos y ponerlo en `eval()` (¿por qué? P2-15, ejercicio 2.C);
4. aplicar softmax, quedarte con la clase más probable y sumarle 1 (notebook 1.6)."""),
        py(TODO3[k], "todo3"),
        py("""
crudo = X_pru.copy()
crudo[:, :N_NUM] = escalador.inverse_transform(crudo[:, :N_NUM])       # filas de prueba en unidades originales
filas_crudas = pd.DataFrame(crudo, columns=VARIABLES)
filas_crudas[CONTRATO["binarias"]] = filas_crudas[CONTRATO["binarias"]].round().astype(int)

salida = predecir_crudo(ckpt, filas_crudas)
acuerdo = (salida["Cover_Type"].to_numpy() - 1 == pred_prueba).mean()
print(f"1. Coincide con la evaluación de prueba: {acuerdo:.2%}")
assert acuerdo > 0.999, "El artefacto no reproduce las predicciones: ¿falta eval() o el escalado?"

mala = filas_crudas.head(3).copy()
mala.loc[mala.index[0], CONTRATO["binarias"][0]] = 7
try:
    predecir_crudo(ckpt, mala)
    raise AssertionError("Una fila inválida debió ser rechazada.")
except ValueError as e:
    print("2. Contrato: fila rechazada →", e)

pd.concat([filas_crudas.head(1000), salida.head(1000)], axis=1).to_csv("predicciones.csv", index=False)
print("3. predicciones.csv escrito")
salida.head()
"""),
        md("""## Preguntas y entrega
1. ¿La línea base hizo lo que predijiste? ¿Qué número del registro de MLflow lo muestra?
2. De la línea base a tu receta, ¿qué cambio crees que pesó más? ¿Qué **una** corrida adicional lo comprobaría?
3. ¿Por qué la exactitud y el F1 macro cuentan historias distintas en estos datos?
4. ¿Qué pasaría en producción si `predecir_crudo` no llamara a `model.eval()`?

_Respuestas:_

**Entrega (evento evaluativo 1, parte B):** este notebook ejecutado, con las salidas visibles, los 3 TODO resueltos y las respuestas, en la carpeta `evento1/` del repositorio de la pareja. Detalles en [`evaluations/event_1`](../../../evaluations/event_1/README.md)."""),
    ]


# ---------------------------------------------------------------- write

def a_notebook(celdas):
    nb = nbf.v4.new_notebook()
    for c in celdas:
        nb.cells.append(nbf.v4.new_markdown_cell(c.fuente) if c.tipo == "md" else nbf.v4.new_code_cell(c.fuente))
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    return nb


def lineas(nb):
    return sum(len(c.source.splitlines()) for c in nb.cells)


TRABAJADOS = [("sesion_02_1_regresion_softmax.ipynb", nb_2_1), ("sesion_02_2_dataset.ipynb", nb_2_2),
              ("sesion_02_3_sobreajuste.ipynb", nb_2_3), ("sesion_02_4_regularizacion.ipynb", nb_2_4),
              ("sesion_02_5_optimizadores.ipynb", nb_2_5), ("sesion_02_6_depurar.ipynb", nb_2_6)]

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
    guardar(a_notebook(nb_integrador()), NB / "sesion_02_integrador_covertype.ipynb")
    guardar(a_notebook(nb_integrador(solucion=True)), PRIVADO / "sesion_02_integrador_covertype_SOLUCION.ipynb")
    for e in ejercicios():
        archivo = f"ejercicio_{e['id'].replace('.', '')}.ipynb"
        solucion = f"ejercicio_{e['id'].replace('.', '')}_solucion.ipynb"
        nb_ej = a_notebook(e["ejercicio"])
        guardar(nb_ej, NB / "ejercicios" / e["carpeta"] / archivo)
        guardar(a_notebook(e["solucion"]), NB / "soluciones" / solucion)
        marcada = next(i for i, c in enumerate(nb_ej.cells) if c.source.startswith("### ✎"))
        codigo = "\n\n".join(c.source for c in nb_ej.cells[marcada + 1:] if c.cell_type == "code" and "TODO" in c.source)
        (NB / "ejercicios" / e["carpeta"] / "README.md").write_text(README_EJERCICIO.format(
            id=e["id"], titulo=e["titulo"], base=e["base"], base_corto=e["base"].split()[0], tarea=e["tarea"],
            archivo=archivo, solucion=solucion, codigo=codigo), encoding="utf-8")


if __name__ == "__main__":
    principal()
