# Ejercicio 1.A · Softmax a mano

**Parte del notebook:** 2.1 Regresión softmax · **Tiempo:** unos 5 minutos

## La tarea

Escribe `softmax` y `entropia_cruzada` para un lote y compáralas con `torch.softmax` y `F.cross_entropy`.

Abre [`ejercicio_1A.ipynb`](ejercicio_1A.ipynb). Es una copia del notebook 2.1 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
def softmax(z):
    return ...   # TODO: e^z dividido por la suma de cada fila (dim=1, keepdim=True)

def entropia_cruzada(z, y):
    p = softmax(z)
    return ...   # TODO: −log de p en la clase verdadera, promediado: p[torch.arange(len(y)), y]

with torch.no_grad():
    z = modelo(X_val_t[:100])
print(torch.allclose(softmax(z), torch.softmax(z, dim=1), atol=1e-6))
print(entropia_cruzada(z, y_val_t[:100]).item(), F.cross_entropy(z, y_val_t[:100]).item())
```

La solución está en [`soluciones/ejercicio_1A_solucion.ipynb`](../../soluciones/ejercicio_1A_solucion.ipynb).
