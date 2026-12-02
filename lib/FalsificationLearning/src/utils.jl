# """
# Formats the vectors of trajectories stored in TrainingObject to fit prediction and loss-function calls.
# """
# function configPredictMethod!(training_object::TrainingObject; method::String="Full", config_train=true)
#     _n_states = training_object.n_states
    
#     x_data::Vector{Dict{String, Any}} = Vector{Dict{String, Any}}()
#     y_data::Vector = Vector{AbstractArray}()
    
#     if config_train
#         D = training_object.train_data 
#     else
#         D = training_object.val_data
#     end
    
#     #! One-step-ahead training.
#     if method == "1-step"
#         n_tsteps = 1
#         #! Add a time key-value pair for the solver to handle
#         for tdata in D
#             for t in range(1, length(tdata["time"])-1)
#                 x0 = tdata["sol"][training_object.states_mask]
#                 inp_sig = hcat(tdata["sol"][_n_states+1:end, t], tdata["sol"][_n_states+1:end, t+1])
                
#                 tspan = (tdata["time"][t], tdata["time"][t+1])
#                 time = [tspan[1], tspan[2]]
                
#                 y = vcat(tdata["sol"][1:_n_states, t+1], 0)
#                 x = Dict("x0"=>x0, "inputs"=>inp_sig, "tspan"=>tspan, "time"=>time)
                
#                 if (inp_sig[1,1] != inp_sig[1, 2]) || (inp_sig[2,1] != inp_sig[2, 2])
#                     push!(x_data, x)
#                     push!(y_data, y)    
#                 end
#             end
#         end
#     #! Full trajectory training
#     elseif method == "Full"
#         n_tsteps = training_object.n_tsteps
        
#         for tdata in D
            
#             x0 = tdata["sol"][training_object.states_mask, :][1]
#             inp_sig = tdata["sol"][_n_states+1:end, :]
            
#             y = tdata["sol"][training_object.states_mask, :]
#             tspan = (tdata["time"][1], tdata["time"][end])
            
#             # reduce into vector so that interpolation works
#             time = reduce(vcat, tdata["time"])
            
#             x = Dict("x0"=>x0, "inputs"=>inp_sig, "tspan"=>tspan, "time"=>time)
            
#             push!(x_data, x)
#             push!(y_data, y)
#         end
#     else
#         @warn "No training method specified!"
#     end
#     return x_data, y_data, n_tsteps
# end

"""
This takes a Trajectory and partitions it into a vector of subtrajectories
"""
function setup_multipleshooting(traj::Trajectory, window_size)
    x_data::Vector{Trajectory} = Vector{Trajectory}()
    y_data::Vector = Vector{AbstractArray}()
    
    for t in range(1, length(traj.t_x)-window_size; step=window_size)#range(traj.time[1], traj.time[end]; step=window_size)
        τ = traj[:, t:t+window_size]
        
        push!(x_data, τ)
        #push!(y_data, y)
    end
    return x_data
end

"""
This takes a vector of trajectories and partitions it into a vector of subtrajectories for multiple shooting
"""
function setup_multipleshooting(data::Vector{Trajectory}, window_size)
    x_data::Vector{Dict{String, Any}} = Vector{Dict{String, Any}}()
    y_data::Vector = Vector{AbstractArray}()
    
    for tdata in data
        for t in 1:window_size:#=range(1, =#length(tdata["time"])-1#)
            x0 = tdata["sol"][:, t]
            inp_sig = tdata["inputs"][:, t:t+window_size]
            
            time = tdata["time"][t:t+window_size]
            tspan = (time[1], time[end])
            
            y = tdata["sol"][:, t:t+window_size]
            
            x = Dict("x0"=>x0, "inputs"=>inp_sig, "tspan"=>tspan, "time"=>time)
            
            push!(x_data, x)
            push!(y_data, y)
        end
    end
    return x_data, y_data
end

"""
Returns the transformation matrix from the the neural network outputs to the states assuming controllable canonical form.
"""
function get_nn_to_x(order::Int)
    nn_to_x = zeros(order, 1)
    nn_to_x[end] = 1
    return nn_to_x
end

function get_nn_to_x(orders::Vector{Int})
    nn_to_x = zeros(sum(orders), length(orders))
    o_cs = 0
    for (i, o) in enumerate(orders)
        nn_to_x[o_cs + o, i] = 1
        o_cs += o
    end
    return nn_to_x
end

function get_observation_bitvector(orders)
    k = 1
    C_new = zeros(sum(orders))
    for i in range(1, length(orders))
        C_new[k] = 1
        k += orders[i]
    end
    _C = BitVector(C_new)    
end


function get_derivative_bitvector(orders)
    blocks = [BitVector(j == o for j in 1:o) for o in orders]
    return vcat(blocks...)
end

"""
Helper function to compute the mask of state vector
"""
get_states_bitvector(orders) = BitVector(1 .- get_derivative_bitvector(orders))



get_nominal(m::UniversalDifferentialEquation) = m.nominal
get_residual(m::UniversalDifferentialEquation) = m.residual