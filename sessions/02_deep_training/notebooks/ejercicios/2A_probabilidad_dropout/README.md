# Ejercicio 2.A · Probabilidad de dropout

**Parte del notebook:** 2.4 Dropout y weight decay · **Tiempo:** unos 5 minutos

## La tarea

Entrena con p = 0.2, 0.5 y 0.8 y compara las curvas de validación.

Abre [`ejercicio_2A.ipynb`](ejercicio_2A.ipynb). Es una copia del notebook 2.4 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
ps = [..., ..., ...]   # TODO: 0.2, 0.5 y 0.8
dropout = {f"p = {p}": correr(p_dropout=p)[1] for p in ps}   # unos 40 s
graficar_curvas(dropout)
plt.show()
for nombre, h in dropout.items():
    print(f"{nombre:24s} pérdida de validación: mejor {min(h['perdida_val']):.3f} · al final {h['perdida_val'][-1]:.3f}")
```

La solución está en [`soluciones/ejercicio_2A_solucion.ipynb`](../../soluciones/ejercicio_2A_solucion.ipynb).
