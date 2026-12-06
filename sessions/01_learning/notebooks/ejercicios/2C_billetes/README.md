# Ejercicio 2.C · Autenticación de billetes

**Parte del notebook:** 1.4 Regresión logística en PyTorch · **Tiempo:** unos 5 minutos

## La tarea

Cambia las medias lunas por los datos de billetes (4 características) y reporta la exactitud de validación.

Abre [`ejercicio_2C.ipynb`](ejercicio_2C.ipynb). Es una copia del notebook 1.4 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
datos = pd.read_csv(DATOS + "billetes.txt", header=None)   # 4 medidas de la imagen de cada billete + la clase
X = ...   # TODO: las 4 primeras columnas: datos.iloc[:, :4].values
y = ...   # TODO: la última columna
X.shape, y.shape
```

La solución está en [`soluciones/ejercicio_2C_solucion.ipynb`](../../soluciones/ejercicio_2C_solucion.ipynb).
