using ThreadsX

function load_exp(filename)
    exp_data = readdlm(filename)  # [t, T, m]
    index = indexin(unique(exp_data[:, 1]), exp_data[:, 1])
    exp_data = exp_data[index, :]
    exp_data[:, 3] = exp_data[:, 3] / maximum(exp_data[:, 3])
    return exp_data
end

# Create a function to return dummy data for missing files
function dummy_data()
    @warn "Using dummy data."
    return [0.0 298.0 1.0; 500.0 298.0 1.0; 1000.0 573.0 0.5; 1500.0 773.0 0.2; 2000.0 873.0 0.1]
end

# Load composition data for a single component system
# This section is modified to ignore 'comp.txt' and always assume a single reactant.
@info "Configured for a single-component system. Ignoring comp.txt."
# Create a composition matrix where the first component is 100% for all experiments.
composition_data = ones(Float64, length(l_exp), 1)
# The `initialize_state` function in network.jl will use this to set the initial mass.

# Parallel loading of experiment data
@info "Loading experiment data in parallel..."
l_exp_data = ThreadsX.map(l_exp) do value
    filename = joinpath(dirname(@__DIR__), "exp_data", string("expdata_no", string(value), ".txt"))
    isfile(filename) ? Float64.(load_exp(filename)) : dummy_data()
end

l_exp_info = zeros(Float64, length(l_exp), 3);
l_exp_comp = composition_data;

# Initialize experiment information
for (i_exp, value) in enumerate(l_exp)
    # filename = joinpath(dirname(@__DIR__), "exp_data", string("expdata_no", string(value), ".txt"))
    # if !isfile(filename)
    #     @warn "Data file $filename not found. Using dummy data."
    #     # Create dummy data for testing
    #     exp_data = [0.0 298.0 1.0; 500.0 298.0 1.0; 1000.0 573.0 0.5; 1500.0 773.0 0.2; 2000.0 873.0 0.1]
    # else
    #     exp_data = Float64.(load_exp(filename))
    # end


    # push!(l_exp_data, exp_data) # This is now handled by ThreadsX.map
    l_exp_info[i_exp, 1] = l_exp_data[i_exp][1, 2] # initial temperature, K
end

beta_path = joinpath(dirname(@__DIR__), "exp_data", "beta.txt")
ocen_path = joinpath(dirname(@__DIR__), "exp_data", "ocen.txt")

if isfile(beta_path)
    l_exp_info[:, 2] = readdlm(beta_path)[l_exp];
else
    @warn "beta.txt not found. Using default value of 10 K/min"
    l_exp_info[:, 2] .= 10.0  # Default heating rate in K/min
end

if isfile(ocen_path)
    l_exp_info[:, 3] = log.(readdlm(ocen_path)[l_exp] .+ llb);
else
    @warn "ocen.txt not found. Using default inert conditions"
    l_exp_info[:, 3] .= log.(llb);  # Default inert conditions
end

println("Single-component data loaded successfully for $(length(l_exp)) experiments.")