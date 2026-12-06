# Ejercicio 1.C · Una capa oculta

**Parte del notebook:** 2.2 Dataset y DataLoader · **Tiempo:** unos 5 minutos

## La tarea

Usa una capa oculta de 128 unidades en lugar de la regresión softmax; compara exactitud y número de parámetros.

Abre [`ejercicio_1C.ipynb`](ejercicio_1C.ipynb). Es una copia del notebook 2.2 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
class MLP(nn.Module):
    def __init__(self, num_entradas, num_clases):
        super().__init__()
        self.capas = nn.Sequential(
            # TODO: nn.Linear(num_entradas, 128), nn.ReLU(), nn.Linear(128, num_clases)
        )

    def forward(self, x):
        return self.capas(x)

num_entradas, num_clases = X_ent[0].size, len(CLASES)
torch.manual_seed(0)
modelo = MLP(num_entradas, num_clases)
sum(p.numel() for p in modelo.parameters())
```

La solución está en [`soluciones/ejercicio_1C_solucion.ipynb`](../../soluciones/ejercicio_1C_solucion.ipynb).
