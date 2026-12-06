"""S01-R01 (v3 pilot): a real run that the slide figure on mini-batches is drawn from.

Logistic regression (one neuron, sigmoid, BCE) on the half-moon data, trained twice with
the same learning rate and the same number of epochs:
  - full batch: one update per epoch
  - mini-batch of 32: N/32 updates per epoch
The training loss on the whole set is recorded after every update and saved to
resultados_s01_minibatch.json. The deck reads that file, so the slide shows the numbers
of this run.

Pilot stand-in: in v3 the same JSON will be written by notebook 1.3 (PyTorch). This
script uses numpy only so the pilot builds without torch.

Run from the repo root:  python sessions/01_learning/figures/make_s01_r01_minibatch_run.py
"""
import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
N = 512


def media_luna(n, ruido=0.2):
    t = rng.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]
    b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.r_[a, b] + rng.normal(0, ruido, (n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return (X - X.mean(0)) / X.std(0), y


X, y = media_luna(N)


def bce(w, b, X, y):
    z = X @ w + b
    return float(np.mean(np.logaddexp(0, z) - y * z))     # BCE from logits, stable


def entrenar(tam_lote, epocas=15, eta=0.5, semilla=1):
    r = np.random.default_rng(semilla)
    w, b = np.zeros(2), 0.0
    historia = {"examples_seen": [0], "loss": [bce(w, b, X, y)]}
    vistos = 0
    for _ in range(epocas):
        orden = r.permutation(N)
        for i in range(0, N, tam_lote):
            idx = orden[i:i + tam_lote]
            p = 1 / (1 + np.exp(-(X[idx] @ w + b)))
            g = p - y[idx]                                   # dL/dz for BCE + sigmoid
            w -= eta * X[idx].T @ g / len(idx)
            b -= eta * g.mean()
            vistos += len(idx)
            historia["examples_seen"].append(vistos)
            historia["loss"].append(bce(w, b, X, y))
    return historia


resultados = {
    "dataset": "half moons, N=512, standardized",
    "model": "logistic regression (one neuron)",
    "eta": 0.5,
    "epochs": 15,
    "full_batch": entrenar(N),
    "mini_batch_32": entrenar(32),
}
salida = Path(__file__).parent / "resultados_s01_minibatch.json"
salida.write_text(json.dumps(resultados, indent=1))
print("ok", salida.name,
      "final loss full batch %.3f, mini-batch %.3f" % (resultados["full_batch"]["loss"][-1],
                                                     resultados["mini_batch_32"]["loss"][-1]))
