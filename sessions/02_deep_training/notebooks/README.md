# Notebooks de la sesión 02

**¿Cómo entrenamos una red que generalice?** La sesión tiene tres partes. En cada una hay dos notebooks resueltos (unos 12 minutos cada uno) y tres ejercicios cortos (unos 5 minutos cada uno). Al final está el ejercicio integrador, que es la parte B del evento evaluativo 1.

Todos los notebooks siguen el esqueleto de la sesión 01: *1) Librerías · 2) Cargar los datos · 3) Visualizar los datos · 4) Implementar el modelo · 5) DataLoader · 6) Ciclo de entrenamiento · 7) Evaluar · 8) Opcional*. Cada notebook cambia **una sola cosa** respecto al anterior. Corre las celdas en orden y mira cada resultado antes de seguir. Todos corren en CPU en pocos minutos.

**Datos.** Los datos no están en este repositorio. En **Kaggle**, agrega el dataset que indica la primera celda con *Add Input* ([Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist), [Covertype](https://www.kaggle.com/datasets/uciml/forest-cover-type-dataset)). En **Colab** se descargan solos la primera vez.

| Parte | Notebook | Lo nuevo |
|---|---|---|
| 1 | [2.1 Regresión softmax](sesion_02_1_regresion_softmax.ipynb) | de dos clases a diez: un puntaje por clase, softmax y entropía cruzada |
| 1 | [2.2 Dataset y DataLoader](sesion_02_2_dataset.ipynb) | los datos llegan por nuestra propia clase `Dataset`, que prepara cada ejemplo |
| 2 | [2.3 Sobreajuste y early stopping](sesion_02_3_sobreajuste.ipynb) | validar en cada época, guardar el mejor modelo y evaluar en prueba una sola vez |
| 2 | [2.4 Dropout y weight decay](sesion_02_4_regularizacion.ipynb) | regularizar la red que sobreajusta; `model.train()` y `model.eval()` |
| 3 | [2.5 Tasa de aprendizaje y optimizadores](sesion_02_5_optimizadores.ipynb) | SGD, momentum, Adam y un programa coseno para η |
| 3 | [2.6 Depurar y reproducir](sesion_02_6_depurar.ipynb) | chequeos antes de entrenar y semillas para repetir un resultado |

## Ejercicios

Cada ejercicio es una copia de un notebook resuelto con **una sola celda que cambia**, marcada con ✎. La carpeta de cada ejercicio tiene un `README.md` con la tarea y el código que se modifica. Las soluciones están en [`soluciones/`](soluciones/).

| Parte | Ejercicio | Parte del notebook | La tarea |
|---|---|---|---|
| 1 | [1.A Softmax a mano](ejercicios/1A_softmax_a_mano/) | 2.1 | escribir `softmax` y la entropía cruzada para un lote y compararlas con PyTorch |
| 1 | [1.B Fríjoles](ejercicios/1B_frijoles/) | 2.2 | el mismo `Dataset` con datos tabulares: 16 medidas, 7 variedades |
| 1 | [1.C Una capa oculta](ejercicios/1C_capa_oculta/) | 2.2 | una capa oculta de 128 en lugar de la regresión softmax |
| 2 | [2.A Probabilidad de dropout](ejercicios/2A_probabilidad_dropout/) | 2.4 | dropout con p = 0.2, 0.5 y 0.8 |
| 2 | [2.B Más datos](ejercicios/2B_mas_datos/) | 2.3 | la misma red con 8 000 imágenes en lugar de 2 000 |
| 2 | [2.C Olvidar `model.eval()`](ejercicios/2C_olvidar_eval/) | 2.4 | evaluar en modo `train()` y en modo `eval()` |
| 3 | [3.A Warmup + coseno](ejercicios/3A_warmup_coseno/) | 2.5 | calentar η antes del coseno |
| 3 | [3.B AdamW](ejercicios/3B_adamw/) | 2.5 | Adam con weight decay bien aplicado |
| 3 | [3.C BatchNorm](ejercicios/3C_batchnorm/) | 2.5 | añadir `nn.BatchNorm1d` a la red |

## Ejercicio integrador

[Covertype con MLflow](sesion_02_integrador_covertype.ipynb): a partir de 54 variables de una parcela forestal se predice cuál de 7 tipos de cobertura domina. Los datos, el ciclo y el registro en MLflow ya están escritos. Completas **tres TODO**, y cada uno dice dónde está la pieza que necesitas:

1. tu modelo, con BatchNorm y dropout;
2. tu optimizador: AdamW con un programa coseno;
3. `predecir_crudo`, que carga el modelo guardado y predice sobre filas crudas.

Comparas tres corridas (una línea base, tu receta y un cambio de tu elección) y evalúas en prueba una sola vez. Es la entrega de la parte B del [evento evaluativo 1](../../../evaluations/event_1/README.md).

## Créditos

Los notebooks 2.1, 2.2, 2.3, 2.5 y 2.6 y los ejercicios 1.C, 3.A y 3.B adaptan material de S. Raschka y Lightning AI, [Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/) ([código original](https://github.com/Lightning-AI/dl-fundamentals)), pasado de Lightning a PyTorch. Fashion-MNIST: Zalando Research (MIT). Dry Bean y Covertype: UCI Machine Learning Repository (CC BY 4.0).
