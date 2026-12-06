# Ejercicio 2.A · La tasa de aprendizaje

**Parte del notebook:** 1.3 Autograd y descenso de gradiente · **Tiempo:** unos 5 minutos

## La tarea

Encuentra la η más grande que todavía converge en L(w) = (w − 3)²; grafica w paso a paso para tres valores.

Abre [`ejercicio_2A.ipynb`](ejercicio_2A.ipynb). Es una copia del notebook 1.3 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
etas = [..., ..., ...]   # TODO: tres valores de η, de pequeño a grande
plt.figure(figsize=(8, 4))
for eta, color in zip(etas, [AZUL, TEAL, ROJO]):
    plt.plot(descenso(eta, pasos=20), "o-", color=color, label=f"η = {eta}")
plt.axhline(3, color=GRIS, ls="--")   # el mínimo
plt.xlabel("paso")
plt.ylabel("w")
plt.ylim(-5, 11)
plt.legend()
plt.show()
```

La solución está en [`soluciones/ejercicio_2A_solucion.ipynb`](../../soluciones/ejercicio_2A_solucion.ipynb).
