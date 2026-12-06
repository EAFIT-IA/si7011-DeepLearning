# Ejercicio 3.A · Cambiar las capas

**Parte del notebook:** 1.5 MLP: XOR y media luna · **Tiempo:** unos 5 minutos

## La tarea

Usa dos capas ocultas en lugar de una y compara la frontera y la exactitud.

Abre [`ejercicio_3A.ipynb`](ejercicio_3A.ipynb). Es una copia del notebook 1.5 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
class MLP(nn.Module):
    def __init__(self, num_entradas, num_ocultas):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(num_entradas, num_ocultas),   # primera capa oculta
            nn.ReLU(),
            # TODO: la segunda capa oculta: nn.Linear(...), nn.ReLU(),
            nn.Linear(num_ocultas, 1),              # salida
        )

    def forward(self, x):
        return self.capas(x)
```

La solución está en [`soluciones/ejercicio_3A_solucion.ipynb`](../../soluciones/ejercicio_3A_solucion.ipynb).
