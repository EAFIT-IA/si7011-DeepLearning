# Ejercicio 2.B · Estandarización

**Parte del notebook:** 1.4 Regresión logística en PyTorch · **Tiempo:** unos 5 minutos

## La tarea

Entrena sin y con características estandarizadas y compara las curvas de costo.

Abre [`ejercicio_2B.ipynb`](ejercicio_2B.ipynb). Es una copia del notebook 1.4 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
media = ...   # TODO: la media de cada columna de X_ent (axis=0)
desv = ...    # TODO: la desviación estándar de cada columna de X_ent
X_ent_t = torch.tensor((X_ent - media) / desv, dtype=torch.float32)   # entrenar() usa estas variables
datos_ent = TensorDataset(X_ent_t, y_ent_t)
_, costos_estandar = entrenar(tam_lote=512)   # lote completo, como costos_completo

plt.figure(figsize=(8, 4))
plt.plot(costos_completo, color=GRIS, ls="--", lw=2, label="sin estandarizar")
plt.plot(costos_estandar, color=TEAL, lw=3, label="estandarizadas")
plt.xlabel("época")
plt.ylabel("costo de entrenamiento (BCE)")
plt.legend()
plt.show()
```

La solución está en [`soluciones/ejercicio_2B_solucion.ipynb`](../../soluciones/ejercicio_2B_solucion.ipynb).
