# Ejercicio 3.C · BatchNorm

**Parte del notebook:** 2.5 Tasa de aprendizaje y optimizadores · **Tiempo:** unos 5 minutos

## La tarea

Añade BatchNorm después de la capa oculta y compara con el mismo SGD sin BatchNorm.

Abre [`ejercicio_3C.ipynb`](ejercicio_3C.ipynb). Es una copia del notebook 2.5 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
class MLPConBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(784, 256),
            # TODO: nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.capas(x)

historias["SGD + BatchNorm"] = entrenar_con(optimizadores["SGD"], crear_modelo=MLPConBN)
graficar_curvas({k: historias[k] for k in ["SGD", "SGD + BatchNorm"]})
plt.show()
for nombre, h in {k: historias[k] for k in ["SGD", "SGD + BatchNorm"]}.items():
    print(f"{nombre:24s} pérdida de validación: mejor {min(h['perdida_val']):.3f} · al final {h['perdida_val'][-1]:.3f}")
```

La solución está en [`soluciones/ejercicio_3C_solucion.ipynb`](../../soluciones/ejercicio_3C_solucion.ipynb).
