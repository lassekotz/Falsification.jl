module Falsification

# Write your package code here.
using SignalTemporalLogic
using Optimization
using OptimizationOptimisers
using OptimizationOptimJL

import LinearAlgebra: norm

import Interpolations: interpolate, extrapolate, Gridded, Linear, Constant, Previous, Flat
using Random

using ProgressMeter
using Plots


include("falsifiers.jl")
export AbstractFalsifier
export DirectFalsifier
export falsify
export FalsificationProblem
public init_state, propose, update!, snapshot, predict, init_diagnostics, timed!

include("trace.jl")
export FalsificationSolution
export DecisionVariables, experiment
export is_falsified, robs, best_rho, final_rho, iters_to_falsify
public robustness
public AbstractDiagnostics, NoDiagnostics, loss_history, record_timing!, record_candidates!
public record_ocp_step!, record_ocp_final!, record_numerics!, record_θ!, record_modes!

#include("bayesian.jl")
#export BayesianSurrogateBasedFalsifier, QuantileSearch, AdaptiveScale

#include("rho_model.jl")
#export ThompsonSearch

include("data.jl")

export AbstractTrajectory
export Trajectory, TrajectoryPoint, TrajectorySegment, SegmentedTrajectory
export DiscreteMode, ProbMode
export Visibility, Observed, Internal
export DiscreteSignal, visibility
export observed, internal, observe, hide
export cast_to_traj
export mode

include("preprocessing.jl")
export segment
export normalize
export denormalize

include("signals.jl")
export AbstractSignal
export NoSignal
export FunctionalSignal
export PiecewiseConstant
export AbstractSignalSampler
export CornersRandom, UniformRandom
export sample, generate
export sigplot

include("systems.jl")
export SystemUnderTest
export horizon, timestep, state_names, input_names, n_states, n_inputs
export has_discrete_outputs, simulate, check_interface


# include("plotting.jl")
# export cactus_plot, convergence_overlay, calibration_plot, iters_to_falsify_plot, best_trajectory_plot
# export signal_waveform_evolution_plot, signal_param_heatmap, ψ_histogram_heatmap, surrogate_param_heatmap
# export coverage_plot, search_step_plot, robustness_distribution_plot, phase_timing_plot, training_loss_plot
# export seed_ocp_breakdown_plot, ocp_behaviour_plot, candidate_strip_plot, optimism_gap_plot, seed_calibration_plot
# export surrogate_error_matrix, surrogate_error_plot, forgetting_heatmap, mode_accuracy_plot
# export ranking_quality_plot, ranking_qualities, extrapolation_plot, robustness_landscape_plot, critical_predicate_plot
# export fit_extrapolation_plot, fit_trajectory_plot
# export bayesian_proposal_plot, bayesian_calibration_plot, posterior_shrinkage_plot, normalization_drift_plot
# export rho_model_trace_plot, prequential_plot
# export rho_model_proposal_plot, rho_model_calibration_plot, rho_model_search_plot, paired_iterations, paired_arm_plot
# export restore_surrogate!
# export coverage_metrics, runtime_metrics, ocp_metrics, exploitation_metrics, surrogate_error_metrics
# export numerical_issues, numerics_metrics
# export mode_maps, mode_metrics, mode_map_plot


# include("utils.jl")

end