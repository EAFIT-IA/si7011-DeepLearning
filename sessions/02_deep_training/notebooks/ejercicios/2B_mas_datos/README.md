# Ejercicio 2.B · Más datos

**Parte del notebook:** 2.3 Sobreajuste y early stopping · **Tiempo:** unos 5 minutos

## La tarea

Entrena la misma red con 8 000 imágenes en lugar de 2 000 y compara las curvas.

Abre [`ejercicio_2B.ipynb`](ejercicio_2B.ipynb). Es una copia del notebook 2.3 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
N_ENT = ...   # TODO: 8_000
X_ent, y_ent = X_ent[:N_ENT], y_ent[:N_ENT]
X_ent.shape, np.bincount(y_ent)
```

La solución está en [`soluciones/ejercicio_2B_solucion.ipynb`](../../soluciones/ejercicio_2B_solucion.ipynb).
