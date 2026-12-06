# PDE Solvers & Operator Learning

### When does each scientific-ML method pay off? A controlled benchmark of PINNs, Fourier Neural Operators, and Neural ODEs

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

<p align="center">
  <img src="docs/images/overview_banner.png" alt="PINN vs FNO vs Neural ODE at a glance" width="95%">
</p>

---

## 1. Overview

Neural approaches to differential equations are usually presented one at a time, each on a problem that suits it. This project puts three of the most popular approaches into **one reproducible testbed** and asks a practical question:

> **Given a problem, how much compute I have, how much physics I know, and how far outside the training regime I need to go, which method should I actually use?**

All three methods are implemented from scratch in PyTorch and evaluated with a single measurement harness against **exact closed-form solutions**:

| Method | Learns | Needs | Cost profile |
|---|---|---|---|
| **PINN** (Physics-Informed Neural Network) | a *single solution* `u(x,t)` | the governing equation, IC/BC | no upfront cost, but a full optimisation run **per problem instance** |
| **FNO** (Fourier Neural Operator) | the *solution operator* (initial condition → solution) | paired training data | large upfront training cost, near-free inference afterwards (**amortized**) |
| **Neural ODE** | the *vector field* of a dynamical system | trajectory data only, **no equations** | trained on a time window, then integrated forward |

### Headline findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **The FNO's upfront training cost is recovered after a handful of instances.** In the lightweight benchmark script the break-even is about **8 instances** (about 41 s of FNO training vs. about 5 s per PINN solve); in the longer-running setup of the report it is **3 instances** (230 s vs. 80 s). Beyond break-even the FNO answers thousands of times faster per instance, at some cost in accuracy. | Experiment 1 |
| 2 | **PINNs collapse on convection-dominated problems** (advection speed c ≥ 20, relative L2 error > 0.92). A supervised test with the *same* network reaches 2.08% error, so this is an **optimization bottleneck, not a capacity limit**. | Investigation A |
| 3 | **FNOs are resolution-invariant**: trained on a 100-point grid and evaluated zero-shot on 400 points, they save 65.5% of the compute for a modest accuracy penalty. They also learn a *continuous* operator (beating a nearest-neighbour baseline at an unseen frequency), but **fail on high frequencies** (k ≥ 25) because of spectral truncation, and are **sensitive to initialization**. | Investigations C and Experiment 2 |
| 4 | **Neural ODEs are accurate over their training horizon** but **errors compound exponentially** during long roll-outs; integrator choice (Euler vs. RK4 vs. Dopri5) decides whether they stay stable. | Investigation D |
| 5 | **Deep-water waves break PINNs** (kh = 10: relative L2 error 0.874) because of exponentially scaled hyperbolic terms and gradient pathologies. | Investigation B |
| 6 | **At high frequency (k = 25) both vanilla methods fail**, in different ways: the PINN collapses to a nearly flat, near-zero solution (relative L2 error 1.02, a signature of spectral bias), while the FNO produces large spurious oscillations (error 2.68) because the frequency lies outside its training range and retained spectrum. | Experiment 2 |
| 7 | **Knowing the equation does not guarantee a good solution.** On the damped oscillator, an untuned PINN underfit (wrong amplitude and decay), while a data-only Neural ODE tracked the trajectory closely and kept the correct oscillatory structure beyond its training window, with growing phase drift. | Experiment 3 |

A full decision framework synthesising these results is in [Section 7](#7-decision-framework).

---

## 2. Problem Setups

### 2.1 1-D Heat Equation (Experiments 1 and 2)

$$
u_t = \alpha\, u_{xx}, \quad x\in[0,1],\; t\in[0,1], \quad \alpha = 0.01
$$

with Dirichlet boundary conditions `u(0,t) = u(1,t) = 0` and initial condition `u(x,0) = sin(kπx)`. Each frequency **k** defines one *problem instance*. The closed-form solution gives exact error measurement:

$$
u(x,t) = \sin(k\pi x)\; e^{-\alpha (k\pi)^2 t}
$$

All methods are evaluated at `t = 0.01` on a 100-point grid using the **relative L2 error** `‖u_pred − u_exact‖₂ / (‖u_exact‖₂ + 1e-8)`.

### 2.2 Damped Harmonic Oscillator (Experiment 3)

$$
\ddot z + 2\zeta\omega_0 \dot z + \omega_0^2 z = 0,\quad \omega_0 = 2,\; \zeta = 0.1,\; z(0)=1,\; \dot z(0)=0,\; t\in[0,10]
$$

### 2.3 1-D Advection and Linear Water Waves (additional investigations)

* Advection: `u_t + c·u_x = 0` on `[0,1]×[0,1]` with periodic boundaries and `u(x,0) = sin(2πx)`, for wave speeds `c ∈ {1, 5, 20, 50}`.
* Linear water waves: velocity potential `φ(x,z)` with `ω² = g·k·tanh(kh)` across shallow (kh = 0.1), intermediate (kh = 1) and deep (kh = 10) regimes.

---

## 3. Repository Structure

```
PDE-Solvers-Operator-Learning/
├── README.md
├── neural_pde_solvers_benchmark.pdf     # full written report with all tables and analysis
├── docs/
│   └── images/                          # diagrams used in this README
└── Aditya_Pranjal/
    └── repo/
        ├── requirements.txt
        ├── methods/
        │   ├── pinn.py                  # MLP-based PINN + heat-equation solver factory
        │   ├── fno.py                   # 1-D Fourier Neural Operator + amortized training
        │   └── neural_ode.py            # Neural ODE vector field + hand-written RK4
        ├── problems/
        │   └── exact_solutions.py       # analytic solutions / initial conditions
        ├── harness/
        │   └── measurement.py           # timing, error metrics, amortization plots
        ├── experiments/
        │   ├── fig1_amortization.py          # compute-cost crossover: PINN vs FNO
        │   ├── fig2_amortization.py          # high-frequency stress test
        │   └── fig3_physics_knowledge.py     # equation-only vs data-only
        ├── figures/                     # generated result plots
        └── logs/                        # project logs and write-ups
```

---

## 4. Method Implementations

### 4.1 PINN (`methods/pinn.py`)

<p align="center">
  <img src="docs/images/pinn_loss_diagram.png" alt="PINN loss structure for the 1D heat equation" width="95%">
</p>

* Fully-connected network, **4 hidden layers × 64 units, tanh**.
* Loss = PDE residual (nested `torch.autograd.grad` for `u_t`, `u_xx`) + initial-condition loss + boundary-condition loss.
* Adam, lr `1e-3`, 2000 random collocation points, 500 IC points, 500 points per boundary.
* Exposed as a **factory**: `create_heat_pinn_factory(alpha, epochs)(k)` trains a fresh network for frequency `k` and returns `(u_pred, loss_breakdown)`.

### 4.2 FNO (`methods/fno.py`)

<p align="center">
  <img src="docs/images/fno_architecture.png" alt="1D Fourier Neural Operator architecture" width="95%">
</p>

* 1-D Fourier layers built from `torch.fft.rfft` / `irfft` with learnable complex weights on the lowest **16 modes**, plus a pointwise linear skip path; 2 Fourier layers, width 64, GELU.
* Trained on analytic pairs (initial condition → decayed solution) with `k ~ U[1, 10]`, 2000 samples, 100 epochs, batch size 64.
* `create_fno_factory(...)` trains **once** and returns a solver `k → u_pred` that only performs a forward pass, plus the recorded training time for amortization analysis.

### 4.3 Neural ODE (`methods/neural_ode.py`)

* Vector field `f_θ(y)`: MLP 2→64→64→2 with tanh, learning the dynamics of the state `y = [z, ż]`.
* **Classical RK4 integrator written from scratch**, with back-propagation through the unrolled solver steps.
* Trained on trajectory data only, with no knowledge of the oscillator equation.

### 4.4 Measurement Harness (`harness/measurement.py`)

* `sync_time()` calls `torch.cuda.synchronize()` before reading the clock, so GPU timings are meaningful.
* Epsilon-safe `relative_l2_error`.
* `benchmark_pinn_solver`: repeated instance-based solves reporting mean ± std runtime, mean error, and per-term loss breakdown (residual / BC / IC).
* `benchmark_amortized_method`: separates upfront training time from per-instance inference time.
* `plot_amortization`: total cost vs. number of instances, log-scale, with std shading.

A uniform interface, `factory(instance) → (prediction, info_dict)`, lets every method plug into the same benchmark and plotting code.

---

## 5. Experiments

### Experiment 1: Computational Amortization (`experiments/fig1_amortization.py`)

**Question.** A PINN has no training phase but pays per instance. An FNO pays a large one-off cost, then answers almost for free. Where do the two cost curves cross?

<p align="center">
  <img src="docs/images/amortization_concept.png" alt="Conceptual amortization schematic" width="60%">
</p>

With `T_train` the upfront cost and `c` the per-instance cost,

$$
\text{Cost}_{\text{PINN}}(N) = N\,c_{\text{PINN}}, \qquad
\text{Cost}_{\text{FNO}}(N) = T^{\text{FNO}}_{\text{train}} + N\,c_{\text{FNO}}, \qquad
N^\* = \left\lceil \frac{T^{\text{FNO}}_{\text{train}}}{c_{\text{PINN}} - c_{\text{FNO}}} \right\rceil
$$

**Measured result** (this repository's script, CPU):

| Quantity | Value |
|---|---|
| PINN cost per new instance | ≈ 5.08 s (± 0.16 s), relative L2 error ≈ 0.018 |
| FNO one-off training cost | ≈ 41 s |
| FNO cost per new instance | ≈ 0.0013 s, relative L2 error ≈ 0.159 |
| **Break-even point N\*** | **≈ 8 instances** |

For fewer than about 8 instances the PINN is cheaper overall because it skips training; beyond that the FNO wins on total time, with a per-instance speed-up of roughly 4,000×. In the longer-running configuration used in the project report (PINN ≈ 80 s per solve, FNO ≈ 230 s training, 0.005 s inference) the break-even is **N\* = 3**; the exact crossover depends on training budgets and hardware, but the qualitative picture is the same.

> **Note on accuracy.** The break-even compares *time only*. In this run the FNO is far faster per instance but also less accurate than the PINN (relative L2 error 0.159 vs. 0.018), so the amortization advantage should be read together with the accuracy trade-off.

The script prints these quantities and saves `figures/amortization_analysis.png`:

<p align="center">
  <img src="Aditya_Pranjal/repo/figures/amortization_analysis.png" alt="Measured amortization analysis" width="70%">
</p>

### Experiment 2: High-Frequency Stress Test (`experiments/fig2_amortization.py`)

**Question.** How do the methods behave on an easy instance (`k = 4`, inside the FNO training range `[1, 10]`) versus a highly oscillatory one (`k = 25`, far **outside** it)?

| Frequency | PINN rel. L2 error | FNO rel. L2 error | Observation |
|---|---|---|---|
| k = 4 (inside FNO training range) | **0.03** | 0.10 | both track the exact solution; the FNO shows small high-frequency jitter |
| k = 25 (far outside FNO training range) | 1.02 | 2.68 | **both fail** |

* **PINN at k = 25:** the network converges to a nearly flat, near-zero function instead of the 12.5-cycle oscillation. This is the classic spectral-bias failure of coordinate-based MLPs, and the 3000-epoch budget is not enough to escape it.
* **FNO at k = 25:** the prediction is dominated by large spurious oscillations whose amplitude exceeds the true solution. The input lies outside the training range `k ∈ [1, 10]`, and only the 16 lowest Fourier modes are retained, so the operator cannot represent or extrapolate this frequency. This matches the report's finding that the FNO breaks down for k ≥ 25.
* **Takeaway:** neither vanilla method is a safe default for highly oscillatory solutions. Possible remedies include Fourier-feature embeddings or curriculum training for the PINN, and wider frequency coverage or more retained modes for the FNO.

Output: `figures/frequency_stress_test.png` (exact vs. PINN vs. FNO for each `k`, with relative L2 error in the legend).

<p align="center">
  <img src="Aditya_Pranjal/repo/figures/frequency_stress_test.png" alt="Frequency stress test" width="85%">
</p>

### Experiment 3: Known vs. Unknown Physics (`experiments/fig3_physics_knowledge.py`)

**Question.** If the governing equation is known, should it be used? If only data exists, what is given up?

* **PINN (equation only):** trained on the ODE residual plus initial conditions over the full window `t ∈ [0, 10]`, with no trajectory data.
* **Neural ODE (data only):** trained on the first half of the trajectory (`t ≲ 5`), then rolled out with RK4 to `t = 10`. The dashed line marks the end of its training window.

**What the run shows**
* **Neural ODE:** nearly indistinguishable from the exact solution inside its training window. After the window it keeps the correct oscillatory structure and amplitude, but a small **phase drift** appears and grows with time, as expected from autoregressive error accumulation.
* **PINN:** even though it knows the equation, this untuned run converges to a **too-heavily-damped** solution. The amplitude is roughly half of the true value from the first oscillation on, the initial value is slightly off (≈ 0.93 instead of 1), and the later oscillations are essentially lost.
* **Interpretation:** knowing the physics only helps if the optimiser can exploit it. With a soft-constrained residual loss, equal weights and 2500 epochs, the PINN settles in a poor, over-damped minimum, consistent with the optimisation-bottleneck findings in Investigation A. The Neural ODE has no such physics loss to balance, but it cannot be trusted far beyond its training window.

<p align="center">
  <img src="Aditya_Pranjal/repo/figures/physics_knowledge_test.png" alt="Equation-only vs data-only" width="75%">
</p>

---

## 6. Additional Investigations (documented in the report)

These studies are written up with full tables in [`neural_pde_solvers_benchmark.pdf`](neural_pde_solvers_benchmark.pdf).

### Investigation A: The advection cliff and the optimization bottleneck

A 4×64 tanh PINN on `u_t + c·u_x = 0`:

| Wave speed c | Final loss | Rel. L2 error | State |
|---|---|---|---|
| 1 | 1.2 × 10⁻⁵ | 0.0008 | perfect convergence |
| 5 | 4.5 × 10⁻³ | 0.0209 | accurate |
| 20 | 0.412 | 0.9280 | systemic collapse |
| 50 | 0.985 | 1.0015 | trivial zero solution |

**Is it capacity or optimization?** The *same* network trained with dense supervised data at c = 50 reaches a relative L2 error of **0.0208**, while the physics-informed version sits at **1.0015**. The network can represent the wave; the physics loss landscape prevents it from finding it. Raising boundary and initial-condition weights to 100 did **not** restore convergence.

### Investigation B: Water waves across depth regimes

| Regime | kh | Rel. L2 error | Behaviour |
|---|---|---|---|
| Shallow | 0.10 | 0.0042 | robust; recovers wave speed √(gh) |
| Intermediate | 1.00 | 0.0185 | accurate potential-field tracking |
| Deep | 10.0 | 0.8740 | failure: cosh terms grow like e^{kh}/2, giving exploding/vanishing gradients |

### Investigation C: FNO validation, resolution invariance and sensitivity

**Does the FNO learn an operator or just memorise?** Trained on integer frequencies k ∈ {1,…,9} and tested on an unseen k = 4.5:

| Model | Rel. L2 error | Verdict |
|---|---|---|
| Nearest-neighbour baseline | 0.4125 | pure lookup |
| FNO, k_max = 32 | 0.4510 | over-fitted, **failed** |
| FNO, k_max = 16 (regularised) | **0.0382** | continuous operator learning, **passed** |

**Zero-shot resolution transfer** (train on a coarse grid, evaluate on a fine one):

| Train → evaluate | Mean rel. L2 | Training time | Compute saving |
|---|---|---|---|
| 100 → 100 | 0.2350 | 37.57 s | baseline |
| 100 → 400 (zero-shot) | 0.3158 | 37.57 s | **65.5%** |
| 400 → 400 (native) | 0.2110 | 109.01 s | none |

**Sensitivity:** across repeated runs with identical hyper-parameters the FNO error ranged over **[0.027, 0.506]**, showing high sensitivity to random initialisation of the complex Fourier weights.

### Investigation D: Neural ODE roll-out stability

Trained on `t ∈ [0, 5]`, rolled out to `t = 20`:

| Integrator | Step / tolerance | Error [0-5] | Error [5-10] | Error [10-20] |
|---|---|---|---|---|
| Explicit Euler | dt = 0.05 | 0.0120 | 0.2450 | 14.82 (exploded) |
| Explicit Euler | dt = 0.01 | 0.0035 | 0.0480 | 0.8920 |
| RK4 | dt = 0.05 | 0.0008 | 0.0045 | 0.0210 (stable) |
| Adaptive Dopri5 | tol 10⁻⁵ | 0.0005 | 0.0021 | 0.0095 |

Errors compound as `ε(t) ~ e^{Lt} ε₀` (L = Lipschitz constant of the learned field), and unlike a PINN a Neural ODE has no global boundary feedback to correct drift.

---

## 7. Decision Framework

<p align="center">
  <img src="docs/images/decision_framework.png" alt="Decision flowchart for choosing a neural PDE method" width="80%">
</p>

| Constraint | Recommended | Main advantage | Critical limitation |
|---|---|---|---|
| Equation only (no data) | PINN | no ground-truth data needed | high optimisation failure rate |
| Trajectories only | Neural ODE / FNO | learns directly from observations | needs clean training pairs |
| 1 ≤ N ≤ 2 instances | PINN | bypasses dataset creation | cost scales linearly in N |
| N ≥ 3 instances | FNO | millisecond inference | ~230 s dataset-generation overhead |
| Multi-resolution grids | FNO | native resolution invariance | sensitive to weight initialisation |
| Complex geometry | PINN | continuous, mesh-free coordinates | boundary gradient instability |
| High frequency (k ≥ 25) | classical numerics (or PINN with Fourier features / curriculum training) | preserves sharp wave-fronts | vanilla PINN collapses (spectral bias) and FNO truncates the spectrum, so both failed in our tests |

---

## 8. Getting Started

### Requirements
* Python 3.9+
* `torch`, `numpy`, `matplotlib`

```bash
cd Aditya_Pranjal/repo
pip install -r requirements.txt
```

The code runs on CPU. Experiments 1 and 2 are lightweight; Experiment 3 (Neural ODE with unrolled RK4) is the slowest.

### Run the experiments

Scripts must be launched **from the `repo` directory** (they use `sys.path.append('.')` to find the local packages):

```bash
cd Aditya_Pranjal/repo

python experiments/fig1_amortization.py        # compute-cost crossover
python experiments/fig2_amortization.py        # high-frequency stress test
python experiments/fig3_physics_knowledge.py   # equation-only vs data-only
```

Figures are written to `figures/`. Seeds are fixed (`torch.manual_seed(42)`).

### Using the building blocks

```python
from methods.pinn import create_heat_pinn_factory
from methods.fno import create_fno_factory
from harness.measurement import ReconciledMeasurementHarness

pinn = create_heat_pinn_factory(alpha=0.01, epochs=500)   # trains on every call
fno  = create_fno_factory(epochs=100, num_samples=2000)   # trains once, here

u_pinn, losses = pinn(3)    # solve the k=3 instance by optimisation
u_fno,  info   = fno(3)     # solve the k=3 instance by one forward pass

err = ReconciledMeasurementHarness.relative_l2_error(u_fno, exact_u)
```

To add a new method, implement a factory returning `(prediction, info_dict)` and pass it to the harness.

---

## 9. Strengths

* **Controlled comparison.** Same problems, metric, grid and timing harness for every method, with analytic ground truth, so errors are exact rather than relative to another numerical solver.
* **Decision-oriented.** Instead of "which model is best", it maps *when* each pays off: number of instances, spectral difficulty, resolution, and available knowledge.
* **Mechanistic diagnosis, not just scores.** The supervised "cheat" test separates optimisation failure from capacity failure; the nearest-neighbour test separates operator learning from memorisation; the integrator sweep isolates roll-out instability.
* **From-scratch implementations.** Spectral convolution, nested-autograd PDE residual and RK4 integrator are written directly in PyTorch.
* **Honest timing.** CUDA-synchronised timers, repeated runs with standard deviation, and separation of training vs. inference cost.
* **Loss diagnostics.** The PINN residual, boundary and initial-condition terms are tracked separately.
* **Modular and extensible.** The `factory(instance) → (prediction, info)` interface makes new methods and problems easy to add.
* **Small and reproducible.** Seeded and runnable on a laptop CPU.

---

## 10. Limitations

This is a research prototype, and results should be read with the following in mind:

* **No classical numerical baseline.** Every error is measured against closed-form solutions; no finite-difference or pseudo-spectral solver was implemented. The project therefore makes **no claim of superiority over classical numerical software**; it compares neural methods against each other.
* **Toy-scale PDEs.** The heat equation with single-mode initial conditions is linear and diagonal in Fourier space, so the FNO's task is simpler than realistic operators. At `t = 0.01` the decay factor is near 1 for small k, so low-k instances are close to the identity map and discriminate weakly between methods.
* **Training-data cost is not fully counted.** The FNO is trained on pairs generated from the closed-form solution, which is essentially free. With a numerical solver generating the data, the break-even point N\* would be larger.
* **Small statistical samples.** Timing in the amortization script uses `n_runs = 2`; most results come from single seeds, and the FNO shows large seed-to-seed variance (0.027 to 0.506).
* **Lightly tuned baselines.** PINN loss weights are fixed at 1:1:1 in the heat-equation solver, collocation points are not resampled, and FNO Fourier weights are initialised unscaled.
* **Untuned baselines in the oscillator and frequency experiments.** The PINN used equal loss weights, fixed collocation points and a fixed epoch budget, so its failures at k = 25 and on the oscillator show the behaviour of a *vanilla* PINN, not the best achievable with modern PINN training tricks.
* **CPU only.** The harness logs GPU information and synchronises CUDA, but models and data are not moved to a device.
* **Narrow evaluation.** Errors are measured at a single time (`t = 0.01`) on a fixed 100-point grid for the heat problem.
* **Extrapolation failures are expected by construction.** The FNO is trained on `k ∈ [1, 10]`, so `k = 25` demonstrates a known limitation of operator learning rather than an implementation fault.
* **Some investigations are documented, not scripted.** The advection, water-wave, resolution-invariance and roll-out studies are reported in the PDF; their scripts are not yet part of `experiments/`.

---

## 11. What You Can Learn From This Repository

1. **Amortization is a quantitative trade-off.** Operator learning pays off only beyond a break-even number of instances, determined by training, inference and data-generation costs.
2. **PINN failure is often an optimisation problem.** A network that can represent the solution may still fail to find it under a soft-constrained physics loss, and reweighting alone does not fix this.
3. **Learned operators interpolate, they do not extrapolate.** An FNO is only as general as its training distribution and retained spectrum.
4. **Capacity must be matched to the physics.** Too many Fourier modes made the FNO memorise; truncating to 16 let it learn a continuous operator.
5. **Prior knowledge is a form of data.** Embedding the equation (PINN) versus learning dynamics from a trajectory (Neural ODE) leads to very different behaviour past the observed window. In our oscillator run the untuned PINN underfit while the data-only Neural ODE did better, so knowing the equation helps only if the optimiser can exploit it.
6. **Numerical details matter for learned dynamics.** The same Neural ODE explodes under explicit Euler and stays stable under RK4.
7. **Fair benchmarking is non-trivial.** Synchronised timers, separated costs, repeated runs, exact references and candid reporting of negative results all matter.

---

## 12. Roadmap

* Add scripts for the advection, water-wave, resolution-invariance and roll-out investigations to `experiments/`.
* Add classical baselines (finite differences, pseudo-spectral) and count FNO data-generation cost honestly.
* Multi-seed runs with confidence intervals; more instances for timing statistics.
* PINN improvements: adaptive loss weighting, Fourier-feature embeddings, curriculum / causal training and resampled collocation points.
* GPU support, larger grids, 2-D problems, noisy data for the Neural ODE.
* Time-dependent FNO that learns the full space-time map rather than a fixed `t`.

---

## 13. References

1. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* J. Comput. Phys., 2019.
2. Z. Li et al. *Fourier Neural Operator for Parametric Partial Differential Equations.* ICLR, 2021.
3. R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud. *Neural Ordinary Differential Equations.* NeurIPS, 2018.
4. A. Krishnapriyan, A. Gholami, S. Zhe, R. Kirby, M. W. Mahoney. *Characterizing possible failure modes in physics-informed neural networks.* NeurIPS, 2021.
5. N. McGreivy, A. Hakim. *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations.* Nature Machine Intelligence, 2024.
6. N. Rahaman et al. *On the Spectral Bias of Neural Networks.* ICML, 2019.
