# Ejercicio 3.B · AdamW

**Parte del notebook:** 2.5 Tasa de aprendizaje y optimizadores · **Tiempo:** unos 5 minutos

## La tarea

Cambia Adam por AdamW con weight decay y compara las curvas de validación.

Abre [`ejercicio_3B.ipynb`](ejercicio_3B.ipynb). Es una copia del notebook 2.5 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
historias["AdamW"] = entrenar_con(lambda p: ...   # TODO: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.01))
graficar_curvas({k: historias[k] for k in ["Adam", "AdamW"]})
plt.show()
for nombre, h in {k: historias[k] for k in ["Adam", "AdamW"]}.items():
    print(f"{nombre:24s} pérdida de validación: mejor {min(h['perdida_val']):.3f} · al final {h['perdida_val'][-1]:.3f}")
```

La solución está en [`soluciones/ejercicio_3B_solucion.ipynb`](../../soluciones/ejercicio_3B_solucion.ipynb).
