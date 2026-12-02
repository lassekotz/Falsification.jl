module FalsificationLearning

# Write your package code here.
import OrdinaryDiffEq: Tsit5, ODEProblem, solve, CallbackSet, ContinuousCallback, SciMLBase
import Lux: Chain, Dense, f32, f64, setup, softmax
import Interpolations: interpolate, hessian, Cubic, Line, Gridded, Linear, BSpline, OnGrid, Constant, linear_interpolation
import StableRNGs: StableRNG

import Statistics: mean
import ComponentArrays: ComponentArray, ComponentVector, getdata, getaxes
import ChainRulesCore: rrule, NoTangent

import LinearAlgebra: I, nullspace, rank, norm, Symmetric, mul!, cholesky, tr, issuccess, isposdef, svd, pinv
import Zygote: ignore, gradient, pullback
import Distributions: MvNormal, logpdf, invcov
import Random: rand
import ForwardDiff
import Base: merge # TransitionSamples' merge methods (models.jl) extend Base's, which NamedTuple merges still need
#import BlockDiagonals: BlockDiagonal

using SciMLSensitivity

using Optimization
using OptimizationOptimisers
using OptimizationOptimJL

using Falsification
# Unexported Falsification internals used here (`get_segment` and `merge` are deliberately not imported:
# FL has its own `get_segment`, and `Falsification.merge` is separate from `Base.merge` imported above).
import Falsification: MultidimSignal, DurationEncoding, eval_PiecewiseConstant, make_hard, get_mode
# Falsifier hooks and diagnostics this package extends (public, unexported).
import Falsification: init_state, propose, update!, snapshot, init_diagnostics, timed!, robustness,
    AbstractDiagnostics, NoDiagnostics, loss_history, record_timing!, record_candidates!,
    record_ocp_step!, record_ocp_final!, record_numerics!, record_θ!, record_modes!

#export 
export Chain, Dense, setup
export StableRNG
export f64, f32
export ComponentArray
export getdata
export slim_params


include("models.jl")
export AbstractModel
export SymbolicModel
export get_params
export get_observation_idxs
export UniversalDifferentialEquation, NeuralHybridAutomaton
export CompositeModel

# include("train_helpers.jl")
# export HyperparametersObject
# export TrainingObject

include("utils.jl")
export configPredictMethod!
export get_nominal
export get_residual

#include("losses.jl")
#export Loss_MSE

include("train.jl")
export fit
export build_loss

include("falconn.jl")
export FalConN

# include("bayes.jl")
# export fit_bayes!, is_bayesian
# export AbstractPosterior, GaussianPosterior, EmpiricalPosterior, CompositePosterior, HybridFlowPosterior
# export BayesianFitMethod, LaplaceApprox, SGLD

# include("analysis.jl")
# export plot
# export plotVectorfield
# export valPlot
# export trainPlot

end