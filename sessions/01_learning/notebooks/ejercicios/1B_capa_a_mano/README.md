# Ejercicio 1.B · Una capa a mano

**Parte del notebook:** 1.2 La capa lineal · **Tiempo:** unos 5 minutos

## La tarea

Escribe `capa(X, W, b)` para un lote y compárala con `nn.Linear` con los mismos pesos.

Abre [`ejercicio_1B.ipynb`](ejercicio_1B.ipynb). Es una copia del notebook 1.2 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
def capa(X, W, b):
    n, m = X.shape[0], W.shape[0]
    Z = torch.zeros(n, m)
    for i in range(n):        # cada ejemplo
        for j in range(m):    # cada neurona
            Z[i, j] = ...   # TODO: el puntaje de la neurona j para el ejemplo i (fila j de W)
    return Z

torch.allclose(capa(X, W, b), lineal(X))   # ¿lo mismo que nn.Linear con los mismos pesos?
```

La solución está en [`soluciones/ejercicio_1B_solucion.ipynb`](../../soluciones/ejercicio_1B_solucion.ipynb).
