using Random, Plots
using Zygote, ForwardDiff
using OrdinaryDiffEq, DiffEqSensitivity
using LinearAlgebra
using Statistics
using Sundials
using Enzyme, KernelAbstractions
using ProgressBars, Printf
using Flux
using Flux.Optimise: update!
using Flux.Losses: mae, mse
using BSON: @save, @load
using DelimitedFiles
using YAML

Random.seed!(2183137556)

ENV["GKSwstype"] = "100"

cd(dirname(@__DIR__))
conf = YAML.load_file("./config.yaml")

expr_name = conf["expr_name"]
fig_path = string("./results/", expr_name, "/figs")
ckpt_path = string("./results/", expr_name, "/checkpoint")
config_path = "./results/$expr_name/config.yaml"

is_restart = Bool(conf["is_restart"])
ns = Int64(conf["ns"])
nr = Int64(conf["nr"])
lb = Float64(conf["lb"])
n_epoch = Int64(conf["n_epoch"])
n_plot = Int64(conf["n_plot"])
n_checkpoint = haskey(conf, "n_checkpoint") ? Int64(conf["n_checkpoint"]) : n_plot
grad_max = Float64(conf["grad_max"])
maxiters = Int64(conf["maxiters"])

lr_max = Float64(conf["lr_max"])
lr_min = Float64(conf["lr_min"])
lr_decay = Float64(conf["lr_decay"])
lr_decay_step = Int64(conf["lr_decay_step"])
w_decay = Float64(conf["w_decay"])

llb = lb;
global p_cutoff = -1.0

# Define l_exp and n_exp first as they are needed by loss_history and data splitting
const l_exp = 1:9 # Original experiment numbers
const n_exp = length(l_exp) # n_exp also defined here for clarity, used in splitting logic

global loss_history = Dict(i => Float32[] for i in l_exp)


# ================== DATA SPLITTING SECTION ================== #
# n_exp is already defined above, l_exp is also defined.

# Read experiment numbers to exclude from config.yaml
# If not specified in config, default to empty array
const exclude_exp_numbers = haskey(conf, "exclude_datasets") ? conf["exclude_datasets"] : Int[]

# Calculate indices to exclude (find 1-based indices for the experiment numbers in exclude_exp_numbers)
exclude_indices = Int[]
for exp_number in exclude_exp_numbers
    if 1 <= exp_number <= 9 # Assuming l_exp range, adjust if different
        idx = findfirst(x -> x == exp_number, l_exp)
        if idx !== nothing
            push!(exclude_indices, idx)
        else
            @warn "Experiment number $exp_number to exclude not found in l_exp."
        end
    else
        @warn "Invalid experiment number to exclude: $exp_number (must be within range of l_exp)"
    end
end
if !isempty(exclude_indices)
    @info "Will exclude $(length(exclude_indices)) experiments: $(exclude_exp_numbers)"
end

# Check if manual split is specified in config
manual_split = haskey(conf, "manual_split") ? Bool(conf["manual_split"]) : false

if manual_split
    # Use manually specified test and validation datasets
    test_datasets_nums = haskey(conf, "test_datasets") ? conf["test_datasets"] : []
    val_datasets_nums = haskey(conf, "val_datasets") ? conf["val_datasets"] : []

    # Convert experiment numbers to indices in l_exp
    l_test = []
    l_val = []
    
    for exp_number in test_datasets_nums
        index = findfirst(x -> x == exp_number, l_exp)
        if index !== nothing
            push!(l_test, index)
        else
            @warn "Test experiment $exp_number not found in dataset range"
        end
    end
    
    for exp_number in val_datasets_nums
        index = findfirst(x -> x == exp_number, l_exp)
        if index !== nothing
            push!(l_val, index)
        else
            @warn "Validation experiment $exp_number not found in dataset range"
        end
    end

    # Use remaining indices for training (all available experiments minus test, val, and excluded)
    all_available_indices = setdiff(1:n_exp, exclude_indices)
    l_train = setdiff(all_available_indices, union(l_test, l_val))
    
    @info "Using manually specified datasets"
else
    # Use automatic random splitting
    # Fixed test experiments (original numbers from v_comp for consistency if manual_split is false initially)
    # This part needs to align with how v_comp selected its test set if we want identical split by default
    # For now, using v_final's random split logic:
    using Random
    #Random.seed!(123)  # Ensure reproducibility
    
    # Available indices after exclusion
    available_indices_for_split = setdiff(1:n_exp, exclude_indices)
    shuffle!(available_indices_for_split) # Shuffle before splitting

    n_available = length(available_indices_for_split)
    n_test = round(Int, n_available * 0.10)  # 10% for test set
    n_val = round(Int, (n_available - n_test) * 0.15) # 15% of remaining for validation

    l_test = sort(available_indices_for_split[1:n_test])
    l_val = sort(available_indices_for_split[n_test+1 : n_test+n_val])
    l_train = sort(available_indices_for_split[n_test+n_val+1 : end])
    
    @info "Using automatic random dataset splitting (10% test, then 15% of remaining for val)"
end

# Filter out excluded experiments from all sets (double check, though previous logic should handle it)
l_train = setdiff(l_train, exclude_indices)
l_val = setdiff(l_val, exclude_indices)
l_test = setdiff(l_test, exclude_indices)

if !isempty(exclude_indices)
    @info "Excluded $(length(exclude_indices)) experiments. Final counts: Train=$(length(l_train)), Val=$(length(l_val)), Test=$(length(l_test))"
end

# Verify no overlap
@assert isempty(intersect(l_test, l_train)) "Test data leaked to training!"
@assert isempty(intersect(l_test, l_val)) "Test data leaked to validation!"
@assert isempty(intersect(l_train, l_val)) "Train/val overlap!"

println("Data split:")
println("- Training indices: ", length(l_train), " experiments (Actual Exp Nums: ", isempty(l_train) ? "[]" : l_exp[l_train], ")")
println("- Validation indices: ", length(l_val), " experiments (Actual Exp Nums: ", isempty(l_val) ? "[]" : l_exp[l_val], ")")
println("- Test indices: ", length(l_test), " experiments (Actual Exp Nums: ", isempty(l_test) ? "[]" : l_exp[l_test], ")")


# Enhanced metadata logging - create detailed report
function create_dataset_report()
    # Ensure fig_path is defined and accessible, or pass it as an argument
    # For simplicity, assuming fig_path is globally available as in v_final
    if !ispath(fig_path)
        try
            mkdir(fig_path)
        catch e
            @warn "Could not create fig_path directory: $fig_path. Error: $e. Report will not be saved."
            return
        end
    end
    
    report_file_path = joinpath(fig_path, "dataset_report.txt")
    try
        open(report_file_path, "w") do f
            write(f, """
            EXPERIMENT SPLITS
            Training (n=$(length(l_train))): $(isempty(l_train) ? "[]" : l_exp[l_train])
            Validation (n=$(length(l_val))): $(isempty(l_val) ? "[]" : l_exp[l_val]) 
            Test (n=$(length(l_test))): $(isempty(l_test) ? "[]" : l_exp[l_test])
            
            EXPERIMENTAL CONDITIONS
            """)
            # Ensure l_exp_info is populated before calling this
            if @isdefined(l_exp_info) && !isempty(l_exp_info)
                write(f, "Temperature range: $(minimum(l_exp_info[:,1]))K - $(maximum(l_exp_info[:,1]))K
")
                write(f, "Heating rates: $(minimum(l_exp_info[:,2])) - $(maximum(l_exp_info[:,2])) K/min
")
                write(f, "Oxygen levels: $(minimum(exp.(l_exp_info[:,3] .- llb) .* 100)) - $(maximum(exp.(l_exp_info[:,3] .- llb) .* 100)) %
") # Adjusted for llb if ocen is log(O2 + llb)
            else
                write(f, "l_exp_info not available for condition summary.\n")
            end
            
            # Add information about excluded experiments if any
            if !isempty(exclude_indices)
                write(f, "\nEXCLUDED EXPERIMENTS\n")
                write(f, "Excluded from all sets (by original number): $(exclude_exp_numbers)\n")
                write(f, "Excluded from all sets (by index): $(exclude_indices)\n")
            end
        end
        @info "Dataset report created at $report_file_path"
    catch e
        @warn "Failed to write dataset report to $report_file_path. Error: $e"
    end
end

# Will be called after dataset loading is complete
if !is_restart
    @info "Will create dataset report after data loading (if create_dataset_report is defined and called)."
end


opt = Flux.Optimiser(
    ExpDecay(lr_max, lr_decay, length(l_train) * lr_decay_step, lr_min),
    ADAMW(0.005, (0.9, 0.999), w_decay),
);

if !is_restart
    if ispath(fig_path)
        rm(fig_path, recursive = true)
    end
    if ispath(ckpt_path)
        rm(ckpt_path, recursive = true)
    end
end

if ispath("./results") == false
    mkdir("./results")
end

if ispath("./results/$expr_name") == false
    mkdir("./results/$expr_name")
end

if ispath(fig_path) == false
    mkdir(fig_path)
    mkdir(string(fig_path, "/conditions"))
end

if ispath(ckpt_path) == false
    mkdir(ckpt_path)
end

cp("./config.yaml", config_path; force=true)
