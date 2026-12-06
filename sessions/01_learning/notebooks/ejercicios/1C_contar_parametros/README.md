# Ejercicio 1.C · Contar parámetros

**Parte del notebook:** 1.2 La capa lineal · **Tiempo:** unos 5 minutos

## La tarea

Cuenta los parámetros de `nn.Linear(784, 10)` y de dos capas 784 → 128 → 10, por fórmula y con `numel()`.

Abre [`ejercicio_1C.ipynb`](ejercicio_1C.ipynb). Es una copia del notebook 1.2 con **una sola celda que cambia**, marcada con ✎. Corre todo el notebook, completa los `...` de esa celda y responde la pregunta del final.

## El código que cambias

```python
# 1) Por fórmula: nn.Linear(d, m) tiene m·d pesos y m sesgos
parametros_capa = ...   # TODO: 10·784 + 10
parametros_pila = ...   # TODO: las dos capas

# 2) Comprobar con numel()
capa = nn.Linear(784, 10)
capa1, capa2 = nn.Linear(784, 128), nn.Linear(128, 10)
print(parametros_capa, sum(p.numel() for p in capa.parameters()))
print(parametros_pila, sum(p.numel() for p in capa1.parameters()) + sum(p.numel() for p in capa2.parameters()))
```

La solución está en [`soluciones/ejercicio_1C_solucion.ipynb`](../../soluciones/ejercicio_1C_solucion.ipynb).
