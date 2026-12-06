# Ejercicio 3.C · Datos tabulares

**Parte del notebook:** 1.6 Del entrenamiento a la predicción · **Tiempo:** unos 5 minutos

## La tarea

Usa el conjunto breast cancer (30 características): entrena, guarda, vuelve a cargar y predice cinco filas que el modelo no vio.

Abre [`ejercicio_3C.ipynb`](ejercicio_3C.ipynb). Es una copia del notebook 1.6 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
from sklearn.datasets import load_breast_cancer
datos = load_breast_cancer()   # 569 tumores, 30 medidas de cada uno; clase 1 = benigno
X, y = ..., ...   # TODO: datos.data y datos.target
X.shape, np.bincount(y)
```

La solución está en [`soluciones/ejercicio_3C_solucion.ipynb`](../../soluciones/ejercicio_3C_solucion.ipynb).
