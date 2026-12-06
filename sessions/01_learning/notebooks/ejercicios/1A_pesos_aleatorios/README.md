# Ejercicio 1.A · Pesos aleatorios

**Parte del notebook:** 1.1 La neurona artificial · **Tiempo:** unos 5 minutos

## La tarea

Inicializa w y b al azar (cinco semillas) y compara las fronteras y las exactitudes.

Abre [`ejercicio_1A.ipynb`](ejercicio_1A.ipynb). Es una copia del notebook 1.1 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharey=True)
for semilla, ax in zip(range(5), axes):
    torch.manual_seed(semilla)
    w = ...   # TODO: dos pesos al azar: torch.randn(2).tolist()
    b = ...   # TODO: un sesgo al azar: torch.randn(1).item()
    neurona = Neurona(w=w, b=b)
    exactitud = calcular_exactitud(neurona, X_t, y)
    graficar_datos(X, y, ax)
    graficar_frontera(neurona.w, neurona.b, ax)
    ax.set(xlim=(-5, 5), ylim=(-5, 5), title=f"semilla {semilla}: {exactitud:.0%}")
    ax.get_legend().remove()
plt.show()
```

La solución está en [`soluciones/ejercicio_1A_solucion.ipynb`](../../soluciones/ejercicio_1A_solucion.ipynb).
