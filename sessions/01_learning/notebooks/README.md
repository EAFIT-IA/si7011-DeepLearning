# Notebooks de la sesión 01

**¿Cómo aprende una red neuronal?** La sesión tiene tres partes. En cada una hay dos notebooks resueltos (unos 12 minutos cada uno) y tres ejercicios cortos (unos 5 minutos cada uno).

Todos los notebooks siguen el mismo esqueleto: *1) Librerías · 2) Cargar los datos · 3) Visualizar los datos · 4) Implementar el modelo · 5) DataLoader · 6) Ciclo de entrenamiento · 7) Evaluar · 8) Opcional: frontera de decisión*. Cada notebook cambia **una sola cosa** respecto al anterior. Corre las celdas en orden y mira cada resultado antes de seguir. Todos corren en CPU en menos de un minuto (Colab, Kaggle, Lightning o tu computador). Los datos se leen directamente desde este repositorio, así que no hay que descargar nada.

| Parte | Notebook | Lo nuevo |
|---|---|---|
| 1 | [1.1 La neurona artificial](sesion_01_1_neurona.ipynb) | una neurona calcula z = w·x + b y decide la clase por su signo; los pesos se eligen a mano |
| 1 | [1.2 La capa lineal](sesion_01_2_capa.ipynb) | muchas neuronas a la vez: cada fila de W es una neurona; `nn.Linear` |
| 2 | [1.3 Autograd y descenso de gradiente](sesion_01_3_autograd.ipynb) | los parámetros aprenden: PyTorch calcula la pendiente y el descenso de gradiente da el paso |
| 2 | [1.4 Regresión logística en PyTorch](sesion_01_4_regresion_logistica.ipynb) | el ciclo de entrenamiento de PyTorch, con `DataLoader`, mini-lotes y validación |
| 3 | [1.5 MLP: XOR y media luna](sesion_01_5_mlp.ipynb) | una capa oculta con ReLU: fronteras curvas |
| 3 | [1.6 Del entrenamiento a la predicción](sesion_01_6_prediccion.ipynb) | guardar el modelo, cargarlo y predecir sobre datos nuevos |

## Ejercicios

Cada ejercicio es una copia de un notebook resuelto con **una sola celda que cambia**, marcada con ✎. La carpeta de cada ejercicio tiene un `README.md` con la tarea y el código que se modifica. Las soluciones están en [`soluciones/`](soluciones/).

| Parte | Ejercicio | Parte del notebook | La tarea |
|---|---|---|---|
| 1 | [1.A Pesos aleatorios](ejercicios/1A_pesos_aleatorios/) | 1.1 | pesos al azar para cinco semillas: ¿por qué hace falta aprender? |
| 1 | [1.B Una capa a mano](ejercicios/1B_capa_a_mano/) | 1.2 | una capa para un lote con dos ciclos, comparada con `nn.Linear` |
| 1 | [1.C Contar parámetros](ejercicios/1C_contar_parametros/) | 1.2 | los parámetros de `nn.Linear(784, 10)` y de 784 → 128 → 10 |
| 2 | [2.A La tasa de aprendizaje](ejercicios/2A_tasa_aprendizaje/) | 1.3 | la η más grande con la que el descenso de gradiente todavía converge |
| 2 | [2.B Estandarización](ejercicios/2B_estandarizacion/) | 1.4 | entrenar con las características estandarizadas y comparar el costo |
| 2 | [2.C Autenticación de billetes](ejercicios/2C_billetes/) | 1.4 | regresión logística sobre otros datos, con 4 características |
| 3 | [3.A Cambiar las capas](ejercicios/3A_cambiar_capas/) | 1.5 | dos capas ocultas en lugar de una |
| 3 | [3.B Otra activación](ejercicios/3B_otra_activacion/) | 1.5 | tanh y sigmoide en lugar de ReLU |
| 3 | [3.C Datos tabulares](ejercicios/3C_datos_tabulares/) | 1.6 | entrenar, guardar y predecir con 30 características |

## Créditos

Los notebooks 1.1 a 1.5 y varios ejercicios adaptan material de S. Raschka y Lightning AI, [Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/) ([código original](https://github.com/Lightning-AI/dl-fundamentals)). Los datos de juguete, XOR y billetes vienen de ese curso.
