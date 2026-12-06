# SI7011 — Session 01

## Figure and animation inventory

The slide references below match the current order of `../slides/S01_slides.marp.md`.
V01 is the cover. Figure-only and animation slides count in the numbering.
The production IDs identify concepts, independently of historical filenames.

White backgrounds, preserved image proportions and the existing course style apply throughout.

## Available and included

| ID | Current slide(s) | Purpose | Format | Repository file | Status |
|---|---|---|---|---|---|
| **S01-F01** | V64 | Full learning loop: forward, loss, backward and parameter update | SVG | [s01_f01_learning_loop.svg](s01_f01_learning_loop.svg) | Included |
| **S01-F01A** | V02 | Data, model and prediction | PNG | [s01_f01_supervised_learning_data_to_prediction.png](s01_f01_supervised_learning_data_to_prediction.png) | Included |
| **S01-F02** | V04 | From observed data to a learning problem | PNG | [s01_f02_from_data_to_learning_problem.png](s01_f02_from_data_to_learning_problem.png) | Included |
| **S01-F04** | V21 | Training versus inference | SVG | [s01_f04_training_vs_inference.svg](s01_f04_training_vs_inference.svg) | Included |
| **S01-F05** | V13 | Parameter dependency chain | SVG | [s01_f05_parameter_dependency.svg](s01_f05_parameter_dependency.svg) | Included |
| **S01-F05A** | V14 | Binary classification: one logit, sigmoid and BCE | SVG | [s01_f05a_binary_logits_sigmoid_bce.svg](s01_f05a_binary_logits_sigmoid_bce.svg) | Included |
| **S01-F05B** | V15 | Typical binary cross-entropy loss curves for y=1 and y=0 | SVG | [s01_f05b_binary_cross_entropy_curves.svg](s01_f05b_binary_cross_entropy_curves.svg) | Included |
| **S01-F05C** | V17 | Multiclass classification: C logits, softmax and cross-entropy | SVG | [s01_f05c_multiclass_logits_softmax_cross_entropy.svg](s01_f05c_multiclass_logits_softmax_cross_entropy.svg) | Included |
| **S01-F05D** | V18 | Cross-entropy intuition: confidence and confident errors | SVG | [s01_f05d_cross_entropy_confidence.svg](s01_f05d_cross_entropy_confidence.svg) | Included |
| **S01-F05E** | V19 | PyTorch inputs for MSELoss, BCEWithLogitsLoss and CrossEntropyLoss | SVG | [s01_f05e_pytorch_loss_expectations.svg](s01_f05e_pytorch_loss_expectations.svg) | Included |
| **S01-F06** | V24 | Derivative as local slope | PNG (matplotlib, `make_s01_f06_local_slope.py`) | [s01_f06_local_slope.png](s01_f06_local_slope.png) | Included |
| **S01-F12A** | V46, V47 | Two shifted and scaled ReLU components and their sum | PNG | [s01_f12_two_relu_components.png](s01_f12_two_relu_components.png) | Included |
| **S01-F12B** | V47 | Progressive approximation by sums of ReLU components | MP4 / Manim | [E7_AproximacionReLU.mp4](E7_AproximacionReLU.mp4) | Included |
| **S01-F13** | V50 | MLP as a composition of affine maps and generic activation $\phi$ | SVG | [s01_f13_mlp_composition.svg](s01_f13_mlp_composition.svg) | Included |
| **S01-F13A** | V43 | Input, affine map, tanh and ReLU representations | MP4 / Manim | [E9_EjemploActivaciones.mp4](E9_EjemploActivaciones.mp4) | Included |
| **S01-F13A-P** | V43 | Static view of the activation example | PNG | [s01_transformation_overview.png](s01_transformation_overview.png) | Poster / static fallback |
| **S01-F14** | V54, V58 | Forward values through affine and nonlinear layers | SVG | [s01_f14_computational_graph_forward.svg](s01_f14_computational_graph_forward.svg) | Included |
| **S01-F15** | V57 | Backward signals $\delta$ and parameter gradients $\nabla L$ | SVG | [s01_f15_backward_gradients.svg](s01_f15_backward_gradients.svg) | Included |
| **S01-F15B** | V58 | Animated forward values and backward signals ($\phi$, $\delta$, $\nabla L$) | MP4 / Manim | [E10_GrafoForwardBackward.mp4](E10_GrafoForwardBackward.mp4) | Included |
| **S01-F16** | V63 | Mathematics and the PyTorch training loop | SVG | [s01_f16_math_pytorch_mapping.svg](s01_f16_math_pytorch_mapping.svg) | Included |
| **S01-F03** | V07 | Model as a parameterized function: input, θ, model, prediction | PNG | [s01_f03_data_model.png](s01_f03_data_model.png) | Included |
| **S01-F10** | V33 | Batch, SGD and mini-batch: subset, gradient estimate, noise and cost | PNG | [s01_f10_batch_strategies.png](s01_f10_batch_strategies.png) | Included |
| **S01-F11** | V35 | Linear versus nonlinear model capacity on the same non-linearly separable data | PNG | [s01_f11_linear_vs_nonlinear.png](s01_f11_linear_vs_nonlinear.png) | Included |
| **S01-F11A** | V37 | One neuron $z=w^\top x+b,\ a=\phi(z)$ and a layer of neurons stacked as the rows of $W$ | SVG | [s01_f11a_neuron_to_layer.svg](s01_f11a_neuron_to_layer.svg) | Included |
| **S01-A01** | V12 | Parameters, residuals, MSE and level curves of J(w, b) | MP4 / Manim | [E1_ParametrosPerdida.mp4](E1_ParametrosPerdida.mp4) | Included |
| **S01-A02** | V16 | Score z, sigmoid probability and BCE for confident errors | MP4 / Manim | [E2_PuntajeProbabilidad.mp4](E2_PuntajeProbabilidad.mp4) | Included |
| **S01-A03** | V26 | Derivative, exact gradient steps on L(w), and gradient of J on level curves | MP4 / Manim | [E3_DescensoGradiente.mp4](E3_DescensoGradiente.mp4) | Included |
| **S01-A04** | V28 | Three learning rates on the same parabola | MP4 / Manim | [E4_TasaAprendizaje.mp4](E4_TasaAprendizaje.mp4) | Included |
| **S01-A11** | V31 | Each parameter as a knob; gradient components and GD steps on J | MP4 / Manim | [E11_PerillasGradiente.mp4](E11_PerillasGradiente.mp4) | Included |
| **S01-A05** | V42 | Affine composition collapses; ReLU adds breakpoints; ReLU vs sigmoid | MP4 / Manim | [E5_Activacion.mp4](E5_Activacion.mp4) | Included |
| **S01-A06** | V49 | Trained 2–2–1 MLP: affine map, ReLU fold, linear boundary in a1 | MP4 / Manim | [E6_TransformacionEspacio.mp4](E6_TransformacionEspacio.mp4) | Included |
| **S01-A08** | V51 | Trained 2–2–2–2–1 tanh MLP: each layer bends the space | MP4 / Manim | [E8_CapasTransformanEspacio.mp4](E8_CapasTransformanEspacio.mp4) | Included |

Learning-rate schedules and optimizer comparisons moved to S02. The former pending figures F07 (learning rates) and F08 (loss surface) are covered by the animations A04 and A03. F12A uses `s01_f12_two_relu_components.png`.
F12B uses the rendered Manim scene `E7_AproximacionReLU.mp4`.

## Pending production

None. Every concept slide in S01 has its figure, animation or an adjacent visual.
Former optional notes (input/target, prediction, one ReLU, forward pass, chain rule,
per-parameter gradients) were removed because F01A, F02, F12A, F14, F15, E1 and E10 cover them.

## Animation sources

| Rendered animation | Source | Scene |
|---|---|---|
| `E1_ParametrosPerdida.mp4` | [escenas_s01.py](escenas_s01.py) | `E1_ParametrosPerdida` |
| `E2_PuntajeProbabilidad.mp4` | [escenas_s01.py](escenas_s01.py) | `E2_PuntajeProbabilidad` |
| `E3_DescensoGradiente.mp4` | [escenas_s01.py](escenas_s01.py) | `E3_DescensoGradiente` |
| `E4_TasaAprendizaje.mp4` | [escenas_s01.py](escenas_s01.py) | `E4_TasaAprendizaje` |
| `E5_Activacion.mp4` | [escenas_s01.py](escenas_s01.py) | `E5_Activacion` |
| `E6_TransformacionEspacio.mp4` | [escenas_s01.py](escenas_s01.py) | `E6_TransformacionEspacio` |
| `E7_AproximacionReLU.mp4` | [escena_relu.py](escena_relu.py) | `E7_AproximacionReLU` |
| `E8_CapasTransformanEspacio.mp4` | [escena_capas.py](escena_capas.py) | `E8_CapasTransformanEspacio` |
| `E9_EjemploActivaciones.mp4` | [escena_activaciones.py](escena_activaciones.py) | `E9_EjemploActivaciones` |
| `E10_GrafoForwardBackward.mp4` | [escena_grafo.py](escena_grafo.py) | `E10_GrafoForwardBackward` |
| `E11_PerillasGradiente.mp4` | [escena_perillas.py](escena_perillas.py) | `E11_PerillasGradiente` |

E1–E6 share styles, data and helpers in [comun.py](comun.py) (fixed seeds).
Render any scene from this folder with `S01_VIDEO=1 manim -qh <file>.py <Scene>`
(Manim Community 0.21, LaTeX; E10 and E11 use the Inter font). Without `S01_VIDEO=1`
and with `manim-slides` installed, each pause becomes a stop for student predictions.
Each new animation slide uses a still of its final frame (`s01_eN_poster.png`) as poster.

HTML presentations embed the videos with playback controls and a static poster.
Each animation also has a relative link for viewers and static exports.
The ReLU animation uses F12A as its introductory poster. The activation example
uses F13A-P, and the forward/backward animation uses the forward diagram F14.
The deck has 65 slides.

## v3 (branch `v3-plan`)

Plan: `course/plans/v3_S01_plan.md`. New v3 figures use IDs F20+ (scripted) and R0x (drawn from a notebook's results file).

| ID | v3 slide | Purpose | Format | File | Status |
|---|---|---|---|---|---|
| **S01-F32** | P1-02 | Build: examples → model with unknown numbers θ → predictions next to targets (replaces F01A) | SVG ×2 (`make_s01_f32_learning_from_examples.py`) | [a](s01_f32a_examples.svg) · [b](s01_f32b_learning.svg) | Done |
| **S01-F22** | P1-03 | Build: one neuron — inputs, weights, sum + bias, z, φ; last frame with numbers (z = −1.5). The course's neuron drawing | SVG ×5 (`make_s01_f22_neuron_build.py`, `tools/diagramas.py`) | [a](s01_f22a_inputs.svg) · [b](s01_f22b_weights.svg) · [c](s01_f22c_bias.svg) · [d](s01_f22d_activation.svg) · [e](s01_f22e_numbers.svg) | Done |
| **S01-F23** | P1-04 | Build: the line z = 0 in (x₁, x₂); w turns it, b shifts it (gray dashed before, teal after) | SVG ×3 (`make_s01_f23_weights_bias.py`) | [a](s01_f23a_line.svg) · [b](s01_f23b_weights_turn.svg) · [c](s01_f23c_bias_shifts.svg) | Done |
| **S01-F30** | P1-05, P1-06, P3-06 | Build: 3 inputs → 3 neurons; neuron i lights up with row i of W in z = W x + b | SVG ×5 (`make_s01_f30_layer_rows.py`) | [a](s01_f30a_layer.svg) · [b](s01_f30b_row1.svg) · [c](s01_f30c_row2.svg) · [d](s01_f30d_row3.svg) · [e](s01_f30e_all.svg) | Done |
| **S01-F20** | P2-05 | Build: point → slope → step on L(w) = (w − 3)², η = 0.1 | SVG ×3 (`make_s01_f20_slope_build.py`) | [a](s01_f20a_point.svg) · [b](s01_f20b_slope.svg) · [c](s01_f20c_step.svg) | Done (Quarto pilot) |
| **S01-R02** | P2-12 | Full batch vs mini-batch of 32, same η, training loss per epoch | drawn in the deck from `resultados_s01_minibatch.json` | [make_s01_r01_minibatch_run.py](make_s01_r01_minibatch_run.py) (numpy stand-in until notebook 1.3 writes the file) | Pilot |

### v3 inventory by production method (plan rev. 4)

Deck: `../slides/S01_v3_slides.qmd` (70 slides, generated by `tools/generadores/gen_s01_v3_slides.py`). Every figure marked *to do* appears in the deck as a dashed placeholder with its ID. **Pending: 0 scripted figures and 2 from notebook results.** Manim: all 8 scenes ready (2026-12-06).

v3 scenes: `escenas_s01_v3.py` and `escena_grafo_v3.py`, generated from the v2 files (unchanged) by `tools/generadores/gen_escenas_s01_v3.py` and `gen_escena_grafo_v3.py`. Render with `S01_VIDEO=1 manim -qh <file> <Scene>`; posters `s01_eN_v3_poster.png` are the last frame.

**By code — matplotlib scripts** (`make_s01_fYY_*.py`, `tools/paleta.py`, `tools/diagramas.py`)

| ID | Slide | Figure | Status |
|---|---|---|---|
| F20 | P2-09 | derivative as local slope (build) | done |
| F22 | P1-06, P1-07 | the artificial neuron (build + numbers) | done |
| F23 | P1-09 | weights and bias in the plane (build) | done |
| F30 | P1-13, P1-14 | neurons → rows of W (build) | done |
| F30φ | P3-07 | F30e with φ on each output | done ([hidden](s01_f30phi_hidden.svg) · [script](make_s01_f30phi_hidden.py)) |
| F32 | P1-02 | learning from examples (build) | done |
| F26 | P2-02 | identity → step → sigmoid (build) | done ([a](s01_f26a_identity.svg) · [b](s01_f26b_step.svg) · [c](s01_f26c_sigmoid.svg) · [script](make_s01_f26_sigmoid_build.py)) |
| F27 | P2-08 | cost vs one weight and vs (w, b) | done ([SVG](s01_f27_loss_landscape.svg) · [script](make_s01_f27_loss_landscape.py)) |
| F28 | P2-20 | the training loop in PyTorch | done ([training_loop](s01_f28_training_loop.svg) · [script](make_s01_f28_training_loop.py)) |
| F29 | P3-04 | ReLU, sigmoid, tanh | done ([activations](s01_f29_activations.svg) · [script](make_s01_f29_activations.py)) |
| F31 | P2-16 | W next to its gradient (build) | done ([row0](s01_f31_row0.svg) · [row1](s01_f31_row1.svg) · [row2](s01_f31_row2.svg) · [row3](s01_f31_row3.svg) · [script](make_s01_f31_gradient_rows.py)) |
| F33 | P1-03 | supervised-learning terminology | done ([SVG](s01_f33_terminology.svg) · [script](make_s01_f33_terminology.py)) |
| F34 | P1-04 | data as tensors | done ([SVG](s01_f34_tensors.svg) · [script](make_s01_f34_tensors.py)) |
| F35 | P1-05 | historical timeline | done ([SVG](s01_f35_timeline.svg) · [script](make_s01_f35_timeline.py)) |
| F36 | P1-08 | the dot product | done ([SVG](s01_f36_dot_product.svg) · [script](make_s01_f36_dot_product.py)) |
| F37 | P1-10 | the decision boundary (line, plane) | done ([SVG](s01_f37_decision_boundary.svg) · [script](make_s01_f37_decision_boundary.py)) |
| F38 | P1-15 | dimensions of a layer | done ([SVG](s01_f38_layer_dimensions.svg) · [script](make_s01_f38_layer_dimensions.py)) |
| F39 | P1-16 | processing a batch | done ([SVG](s01_f39_batch.svg) · [script](make_s01_f39_batch.py)) |
| F40 | P2-03 | logistic regression (the F22 neuron with σ) | done ([SVG](s01_f40_logistic_regression.svg) · [script](make_s01_f40_logistic_regression.py)) |
| F41 | P2-04 | accuracy vs one weight (staircase) | done ([SVG](s01_f41_accuracy_staircase.svg) · [script](make_s01_f41_accuracy_staircase.py)) |
| F42 | P2-12, P2-13 | computational graph | done ([backward](s01_f42_backward.svg) · [forward](s01_f42_forward.svg) · [script](make_s01_f42_graph.py)) |
| F43 | P2-21 | training / validation split | done ([data_split](s01_f43_data_split.svg) · [script](make_s01_f43_data_split.py)) |
| F44 | P3-02 | the XOR problem | done ([xor](s01_f44_xor.svg) · [script](make_s01_f44_xor.py)) |
| F45 | P3-08 | MLP 2 → 8 → 1 with shapes | done ([mlp_shapes](s01_f45_mlp_shapes.svg) · [script](make_s01_f45_mlp_shapes.py)) |
| F46 | P3-16 | from training to prediction (pipeline) | done ([pipeline](s01_f46_pipeline.svg) · [script](make_s01_f46_pipeline.py)) |
| R02 | P2-18 | full batch vs mini-batch (drawn in the deck from results) | pilot (numpy stand-in until 1.4) |
| R03 | P2-23 | 1.4 boundary on the moons (from results) | needs notebook 1.4 |
| R04 | P3-15 | 1.5 boundaries for 1, 2, 8 units (from results) | needs notebook 1.5 |

**By code — v2 files reused** (SVG written by hand, or matplotlib without a script in the repo)

| ID | Slide | Figure | Note |
|---|---|---|---|
| F01 | C-01 | learning loop | hand-written SVG; check notation (θ only) |
| F05B | P2-05 | BCE for y = 1 and y = 0 | hand-written SVG |
| F12A | P3-05 | two ReLU components and their sum | matplotlib PNG, script missing → add `make_s01_f12_*.py` |

**Manim** (`escenas_s01.py`, `escena_*.py`)

| Scene | Slide | Status |
|---|---|---|
| E2 PuntajeProbabilidad | P2-06 | **done** → `E2_PuntajeProbabilidad_v3.mp4`: ŷ and loss, no title |
| E3 DescensoGradiente | P2-17 | **done** → `E3_DescensoGradiente_v3.mp4`: two-weight ending only, L and "gradient" |
| E4 TasaAprendizaje | P2-15 | **done** → `E4_TasaAprendizaje_v3.mp4`: no title, L instead of L_t |
| E5 Activacion | P3-03 | **done** → `E5_Activacion_v3.mp4`: first part only, h_j |
| E6 TransformacionEspacio | P3-11 | as is |
| E7 AproximacionReLU | P3-06 | as is (poster made 2026-12-06) |
| E8 CapasTransformanEspacio | P3-12 | as is |
| E10 GrafoForwardBackward | P3-13 | **done** → `E10_GrafoForwardBackward_v3.mp4`: h, ∂L/∂(value), W.grad / b.grad; no δ, no ∇L |

**Image generator:** none in v3 S01. The v2 image-generator PNGs (F01A, F02, F03, F10, F11) are not used in v3.
