# Ejercicio 3.B · Otra activación

**Parte del notebook:** 1.5 MLP: XOR y media luna · **Tiempo:** unos 5 minutos

## La tarea

Cambia ReLU por tanh y por sigmoide; compara las fronteras y la exactitud.

Abre [`ejercicio_3B.ipynb`](ejercicio_3B.ipynb). Es una copia del notebook 1.5 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
activaciones = {"ReLU": nn.ReLU(), "tanh": ..., "sigmoide": ...}   # TODO
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
for ax, (nombre, phi) in zip(axes, activaciones.items()):
    torch.manual_seed(1)
    m = MLP(2, 8)
    m.capas[1] = phi   # cambiar φ: la capa 1 del Sequential
    entrenar(m, cargador_ent)
    graficar_frontera_malla(m, X_val, y_val, ax)
    ax.set_title(f"{nombre}: {calcular_exactitud(m, cargador_val):.0%}")
    ax.get_legend().remove()
plt.show()
```

La solución está en [`soluciones/ejercicio_3B_solucion.ipynb`](../../soluciones/ejercicio_3B_solucion.ipynb).
