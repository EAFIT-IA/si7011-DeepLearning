# Ejercicio 3.A · Warmup + coseno

**Parte del notebook:** 2.5 Tasa de aprendizaje y optimizadores · **Tiempo:** unos 5 minutos

## La tarea

Añade 2 épocas de calentamiento lineal antes del coseno y grafica η por época.

Abre [`ejercicio_3A.ipynb`](ejercicio_3A.ipynb). Es una copia del notebook 2.5 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
def warmup_coseno(opt):
    calentar = ...   # TODO: torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=2)
    coseno = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)
    return torch.optim.lr_scheduler.SequentialLR(opt, [calentar, coseno], milestones=[2])

historias["Adam + warmup + coseno"] = entrenar_con(optimizadores["Adam"], crear_programador=warmup_coseno)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
for nombre in ["Adam + coseno", "Adam + warmup + coseno"]:
    ax1.plot(range(1, 11), historias[nombre]["eta"], "o-", label=nombre)
ax1.set(xlabel="época", ylabel="η")
ax1.legend()
graficar_curvas({k: historias[k] for k in ["Adam + coseno", "Adam + warmup + coseno"]}, ax=ax2)
plt.show()
for nombre, h in {k: historias[k] for k in ["Adam + coseno", "Adam + warmup + coseno"]}.items():
    print(f"{nombre:24s} pérdida de validación: mejor {min(h['perdida_val']):.3f} · al final {h['perdida_val'][-1]:.3f}")
```

La solución está en [`soluciones/ejercicio_3A_solucion.ipynb`](../../soluciones/ejercicio_3A_solucion.ipynb).
