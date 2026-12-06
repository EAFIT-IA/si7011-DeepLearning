# Ejercicio 1.B · Fríjoles (datos tabulares)

**Parte del notebook:** 2.2 Dataset y DataLoader · **Tiempo:** unos 5 minutos

## La tarea

Cambia Fashion-MNIST por Dry Bean (16 medidas, 7 variedades) y reporta la exactitud de validación.

Abre [`ejercicio_1B.ipynb`](ejercicio_1B.ipynb). Es una copia del notebook 2.2 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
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
media, desv = ..., ...   # TODO: media y desviación de cada columna de X_ent (axis=0)
X_ent.shape, CLASES
```

La solución está en [`soluciones/ejercicio_1B_solucion.ipynb`](../../soluciones/ejercicio_1B_solucion.ipynb).
