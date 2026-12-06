# Ejercicio 2.C · Olvidar model.eval()

**Parte del notebook:** 2.4 Dropout y weight decay · **Tiempo:** unos 5 minutos

## La tarea

Evalúa el modelo con dropout en modo `train()` y en modo `eval()` y compara.

Abre [`ejercicio_2C.ipynb`](ejercicio_2C.ipynb). Es una copia del notebook 2.4 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
modelo = modelos["dropout 0.5"]
x, y = next(iter(cargador_val))
modelo....   # TODO: el modo correcto para evaluar()
with torch.no_grad():
    for intento in range(3):
        print(f"exactitud de validación: {(modelo(x).argmax(dim=1) == y).float().mean():.2%}")
```

La solución está en [`soluciones/ejercicio_2C_solucion.ipynb`](../../soluciones/ejercicio_2C_solucion.ipynb).
