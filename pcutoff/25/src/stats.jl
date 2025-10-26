using BSON: @load
using Statistics
using Printf
using YAML
using Flux # Add Flux package to resolve loading issues with optimizer

"""
This script loads the checkpoint file from training and displays
average training and validation loss statistics.
"""

# Get experiment name from config file
cd(dirname(@__DIR__))
conf = YAML.load_file("./config.yaml")
expr_name = conf["expr_name"]
ckpt_path = string("./results/", expr_name, "/checkpoint")

# Load the latest checkpoint
checkpoint_file = joinpath(ckpt_path, "mymodel.bson")

if !isfile(checkpoint_file)
    println("Error: Checkpoint file not found at: $checkpoint_file")
    println("Make sure you've run training with crnn.jl first.")
    exit(1)
end

# Load data from checkpoint
local p, opt, l_loss_train, l_loss_val, list_grad, iter, loss_history
@load checkpoint_file p opt l_loss_train l_loss_val list_grad iter loss_history

# Calculate loss statistics
if isempty(l_loss_train) || isempty(l_loss_val)
    println("Error: No loss history found in checkpoint file.")
    exit(1)
end

# Overall statistics
avg_train_loss = mean(l_loss_train)
avg_val_loss = mean(l_loss_val)
min_train_loss = minimum(l_loss_train)
min_val_loss = minimum(l_loss_val)
max_train_loss = maximum(l_loss_train)
max_val_loss = maximum(l_loss_val)
std_train_loss = std(l_loss_train)
std_val_loss = std(l_loss_val)

# Get last N epochs statistics
last_n = min(100, length(l_loss_train))
recent_train_loss = l_loss_train[end-last_n+1:end]
recent_val_loss = l_loss_val[end-last_n+1:end]
recent_avg_train = mean(recent_train_loss)
recent_avg_val = mean(recent_val_loss)
recent_min_train = minimum(recent_train_loss)
recent_min_val = minimum(recent_val_loss)

# Print results
println("=" ^ 50)
println("CRNN TRAINING LOSS STATISTICS")
println("=" ^ 50)
println("Experiment: $(expr_name)")
println("Total iterations: $(iter)")
println()

println("OVERALL STATISTICS:")
@printf("Average Training Loss: %.6e (± %.6e)\n", avg_train_loss, std_train_loss)
@printf("Average Validation Loss: %.6e (± %.6e)\n", avg_val_loss, std_val_loss)
@printf("Minimum Training Loss: %.6e\n", min_train_loss)
@printf("Minimum Validation Loss: %.6e\n", min_val_loss)
@printf("Maximum Training Loss: %.6e\n", max_train_loss)
@printf("Maximum Validation Loss: %.6e\n", max_val_loss)
println()

println("LAST $last_n ITERATIONS:")
@printf("Average Training Loss: %.6e\n", recent_avg_train)
@printf("Average Validation Loss: %.6e\n", recent_avg_val)
@printf("Minimum Training Loss: %.6e\n", recent_min_train)
@printf("Minimum Validation Loss: %.6e\n", recent_min_val)
println()

# If we have specific epoch loss data (from loss_history)
if @isdefined(loss_history) && !isempty(loss_history)
    println("PER-EXPERIMENT LOSS STATISTICS:")
    println("-" ^ 50)
    
    # Get number of experiments in each set
    n_exps = length(loss_history)
    exps_with_data = count(kv -> !isempty(kv.second), loss_history)
    
    @printf("Found loss data for %d/%d experiments\n", exps_with_data, n_exps)
    
    # Calculate average final loss across all experiments
    final_losses = Float64[]
    for (exp_idx, losses) in loss_history
        if !isempty(losses)
            push!(final_losses, losses[end])
        end
    end
    
    if !isempty(final_losses)
        @printf("Average final loss across all experiments: %.6e (± %.6e)\n", 
                mean(final_losses), std(final_losses))
        @printf("Min final loss: %.6e, Max final loss: %.6e\n", 
                minimum(final_losses), maximum(final_losses))
    end
end

println("=" ^ 50)
println("Note: Run src/pruning.jl for more detailed analysis and visualizations") 