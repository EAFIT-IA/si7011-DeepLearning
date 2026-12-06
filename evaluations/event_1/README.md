# SI7011 · Evento evaluativo 1 · Aprendizaje y entrenamiento (S01–S02) · 20 %

Son dos cosas: **responder unas preguntas** en clase y **completar un notebook** en casa.

| Parte | Qué hacen | Modalidad | Peso del evento |
|---|---|---|---:|
| **A · Preguntas** | seis preguntas de respuesta corta sobre figuras y números de corridas reales | individual, en clase, sin computador, 30 min | 40 % |
| **B · Notebook** | completar el ejercicio integrador de la sesión 2 | en parejas, en casa, una semana | 60 % |

## Parte A · Preguntas

Se responde en una o dos frases por literal. **Para estudiar:** las diapositivas de S01 y S02, los notebooks de las dos sesiones y sus ejercicios.

| Pregunta | Tema | Dónde lo vieron |
|---|---|---|
| 1 | formas y parámetros de una MLP; qué aporta la capa oculta | S01: notebooks 1.2 y 1.5, ejercicio 1.C |
| 2 | softmax y entropía cruzada; la pérdida inicial ≈ ln C | S02: notebooks 2.1 y 2.6, ejercicio 1.A |
| 3 | leer curvas de entrenamiento y validación; qué época guardar | S02: notebook 2.3 |
| 4 | dropout y weight decay; `model.train()` frente a `model.eval()` | S02: notebook 2.4, ejercicios 2.A y 2.C |
| 5 | tasa de aprendizaje y optimizadores | S02: notebook 2.5 |
| 6 | chequeos antes de entrenar: qué significa que uno falle | S02: notebook 2.6 |

No se pregunta por lo que solo se nombró en clase: inicialización, gradientes que se desvanecen o explotan, RMSProp, el detalle interno de BatchNorm ni el calentamiento de η.

## Parte B · Notebook

**Notebook:** el [ejercicio integrador de la sesión 2](../../sessions/02_deep_training/notebooks/sesion_02_integrador_covertype.ipynb) (Covertype + MLflow) · [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EAFIT-IA/si7011-DeepLearning/blob/main/sessions/02_deep_training/notebooks/sesion_02_integrador_covertype.ipynb) [![Abrir en Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/EAFIT-IA/si7011-DeepLearning/blob/main/sessions/02_deep_training/notebooks/sesion_02_integrador_covertype.ipynb)

1. Resuelvan los 3 TODO (su modelo, su optimizador y `predecir_crudo`) y ejecuten el notebook de principio a fin: tres corridas (la línea base, su receta y una que cambia una sola cosa).
2. Respondan las 4 preguntas del final en el mismo notebook, con números de sus corridas.
3. Súbanlo, ejecutado y con las salidas visibles, a `evento1/sesion_02_integrador_covertype.ipynb` en el **repositorio de la pareja**.

**Entrega: un solo repositorio de GitHub por pareja para todo el curso.** Cada evento va en su carpeta:

```text
si7011-<apellido1>-<apellido2>/
├── README.md      # nombres de los dos integrantes
├── evento1/
│   └── sesion_02_integrador_covertype.ipynb
├── evento2/
└── …
```

- **Privado**, con el profesor como colaborador (`jdmartinev`). Lo crean una vez, en el evento 1, y lo reutilizan.
- No suban los datos, `mlflow.db`, `mlruns/` ni los checkpoints: solo el notebook.
- Se califica el último commit antes de la fecha límite.

| Criterio | Peso |
|---|---:|
| Los 3 TODO funcionan y el notebook corre completo (incluidas las verificaciones de `predecir_crudo`) | 60 % |
| Respuestas a las preguntas del final, apoyadas en números de sus corridas | 40 % |

No se exige una exactitud mínima. Pueden consultar los notebooks del curso y la documentación de PyTorch y MLflow.
