# Falsification.jl

[![Build Status](https://github.com/lassekotz/Falsification.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/lassekotz/Falsification.jl/actions/workflows/CI.yml?query=branch%3Amain)

## Installation

Falsification.jl depends on a fork of [SignalTemporalLogic.jl](https://github.com/sisl/SignalTemporalLogic.jl)
(v2), so add that:

```julia
using Pkg
Pkg.add(url="https://github.com/lassekotz/SignalTemporalLogic.jl")
Pkg.add(url="https://github.com/lassekotz/Falsification.jl")
```

## Usage

A falsification problem consists of a system under test (SuT), a formal STL specification `φ`, and a search space
over input signals. A falsifier searches that space for an input under which the system
violates `φ` (robustness `ρ < 0`). The example below falsifies a mass–spring–damper by direct uniform
random sampling.

### Defining a system

A system subtypes `SystemUnderTest` and implements `simulate`, which simulates it and returns a
`Trajectory` of its outputs and inputs:

```julia
using Falsification, SignalTemporalLogic

"Mass–spring–damper ẍ = F − c·ẋ − k·x (unit mass), driven by a force F(t). Outputs its position."
struct MassSpringDamper <: SystemUnderTest
    k::Float64                    # spring constant
    c::Float64                    # damping coefficient
    x0::Vector{Float64}           # default initial state [position, velocity]
    # read by the default accessors horizon, timestep, state_names and input_names:
    T_end::Float64                # simulation horizon
    δt::Float64                   # sample time
    state_names::Vector{String}   # one per output
    input_names::Vector{String}   # one per input
end
MassSpringDamper() = MassSpringDamper(1.0, 0.1, [0.0, 0.0], 15.0, 0.1, ["position"], ["force"])

# Simulates from x0 (`nothing`: the default x0) under the input signal `sig`, a function of t
# returning one value per input. RK4, with the input held constant over each step.
function Falsification.simulate(sys::MassSpringDamper, x0, sig::AbstractSignal; kwargs...)
    t = collect(0.0:sys.δt:sys.T_end)
    u = reduce(hcat, sig.(t))                     # inputs × samples
    dyn(s, F) = [s[2], F - sys.c * s[2] - sys.k * s[1]]
    x = zeros(2, length(t))
    x[:, 1] = something(x0, sys.x0)
    h = sys.δt
    for i in 1:length(t)-1
        s, F = x[:, i], u[1, i]
        k1 = dyn(s, F); k2 = dyn(s + h/2 * k1, F); k3 = dyn(s + h/2 * k2, F); k4 = dyn(s + h * k3, F)
        x[:, i+1] = s + h/6 * (k1 + 2k2 + 2k3 + k4)
    end
    return Trajectory(t, x[1:1, :], t, u)         # outputs (the position), inputs
end

# No discrete signal (mode, gear, ...) among the outputs.
Falsification.has_discrete_outputs(::MassSpringDamper) = false
```

`horizon`, `timestep`, `state_names` and `input_names` read the fields of the same names by
default; a system that stores them differently overrides these accessors instead.
`FalsificationProblem` checks that the interface is complete.

### Specification and search space

```julia
sys = MassSpringDamper()

# The position stays within ±4.1 for the whole run. x_t holds the outputs, then the inputs.
# (In Julia, type φ as \varphi + Tab, and □ as \square + Tab.)
φ = @formula □((0.0, 15.0), x_t -> abs(x_t[1]) < 4.1)

# A force of 5 constant pieces of 3 s each, amplitudes uniform in [-1, 1]: one sampler per input.
generator = [UniformRandom(PiecewiseConstant, 5, 3.0, (-1.0, 1.0))]

prob = FalsificationProblem(sys, φ, generator)
```

A constant unit force deflects the spring by 1. Getting past 4.1 takes forcing in phase with
the motion, near resonance (period 2π ≈ 6.3 s, about two pieces). About 2.3 % of uniformly
random inputs violate `φ`, so random sampling needs about 44 experiments on average.

### Direct falsification by uniform random sampling

```julia
alg = DirectFalsifier(generator)   # samples ψ from `generator`; x0 stays at the system's default
sol = falsify(prob, alg; budget=200, verbose=false)
```

At 2.3 % per sample, a budget of 200 is exhausted without a counterexample in about 1 % of runs.
The solution holds one record `(x0, ψ, ρ)` per experiment:

```julia
sol                    # one-line summary: falsified or not, at which experiment, best ρ, wall time
is_falsified(sol)      # whether the last experiment has ρ < 0
iters_to_falsify(sol)  # its index, or `missing`
robs(sol)              # ρ of every experiment

rec = sol.u[end]       # the counterexample if falsified: x0, signal parameters ψ, ρ
cex = experiment(prob, rec.x0, generate(prob.signal, rec.ψ))   # re-runs it; cex.y is its Trajectory
```

## Solver procedure

Every falsifier runs through the same loop, `falsify(prob, alg; budget, rng, verbose,
diagnostics, normalize)`. A falsifier subtypes `AbstractFalsifier` and decides only how to
propose the next experiment and how its own state is updated, by extending these hooks (all
`public`, extended as e.g. `Falsification.propose(...) = ...`):

| Hook | Required? | Default | Called by `falsify` |
|---|---|---|---|
| `propose(prob, alg, state, rng, diag)` → `(d, r)` | **yes** | error | every iteration |
| `init_state(prob, alg, rng, opts)` | no | `nothing` | once, before the loop |
| `update!(state, prob, alg, d, e, diag)` | no | `nothing` | after each experiment |
| `init_diagnostics(alg, level)` | no | `NoDiagnostics()` | every iteration, when `diagnostics` is on |
| `snapshot(alg, state)` | no | `nothing` | once, after the loop (stored in `sol.snapshot`) |
| `predict(alg, snap, prob, d; n_draws=1)` | no | `nothing` | not by `falsify`: for post-run analysis |

![Abstract solver procedure](docs/figures/solver_loop.svg)

<sub>Source: [`docs/figures/solver_loop.tex`](docs/figures/solver_loop.tex) ·
[PDF](docs/figures/solver_loop.pdf)</sub>

| State | Owner | Contents | Read by the falsifier? |
|---|---|---|---|
| **Falsifier state** `state` | `init_state(prob, alg, rng, opts)` | Whatever the falsifier keeps between iterations, e.g. the SuT data a surrogate is fit on, normalization stats, `falsify`'s shared options `opts` | Yes. Passed to every `propose` and `update!`. Internal, not returned |
| **Rationale** `r_k` | `propose` | Why `d_k` was proposed, e.g. surrogate-optimal ψ, predicted robustness. Any value | No. Logged to `sol.s` |
| **Solution** `sol` | `falsify` | `sol.u`: SuT trace `(x0, ψ, ρ)` for each experiment; `sol.s`: rationale trace; `sol.d`: diagnostics trace; `sol.stats`; `sol.snapshot` | Only for the stopping test `ρ_k < 0`. Returned by `falsify` |
| **Diagnostics** `δ_k` | `init_diagnostics(alg, level)` per iteration | E.g. fit loss, heuristic candidates, OCP path, surrogate params, per-phase timings | **No.** Write-only during solving (`record_*!`, `timed!`), so it cannot affect any decision. Off unless `diagnostics` is `true`, `:light` or `:full` |

Before the loop, `state = init_state(prob, alg, rng, opts)`. Then, one iteration `k`:

1. **Propose:** `d_k, r_k = propose(prob, alg, state, rng, δ_k)` picks decision variables `d_k = (x0, ψ)`.
2. **Experiment:** `e_k = experiment(prob, x0, generate(prob.signal, ψ))` simulates the SuT and evaluates the robustness `ρ` of the specification `φ`.
3. **State update:** `update!(state, prob, alg, d_k, e_k, δ_k)`.
4. **Record:** `log!` appends `(x0, ψ, ρ)` to `sol.u`, `r_k` to `sol.s` and `δ_k` to `sol.d`.

The loop stops when the last experiment falsifies the specification (`ρ_k < 0`) or when the
experiment budget runs out. Then `sol.snapshot = snapshot(alg, state)`.

To rebuild the figure:

```sh
cd docs/figures
pdflatex solver_loop.tex && pdftocairo -svg solver_loop.pdf solver_loop.svg
```
