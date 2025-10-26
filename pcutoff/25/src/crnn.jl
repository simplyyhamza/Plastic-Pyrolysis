include("header.jl")
include("dataset.jl")
include("network.jl")
include("callback.jl")

# Create detailed dataset report 
if @isdefined(create_dataset_report) && !is_restart 
    create_dataset_report()
end

# opt = ADAMW(1.e-6, (0.9, 0.999), 1.e-8);
epochs = ProgressBar(iter:n_epoch);
loss_epoch = zeros(Float64, n_exp);
grad_norm = zeros(Float64, n_exp);
    for epoch in epochs
        global p
        for i_exp in l_train[randperm(length(l_train))] #Shuffle and iterate ONLY over training data
            #= Skip validation and test sets
            if i_exp in l_val || i_exp in l_test
                continue
            end =#
            grad = ForwardDiff.gradient(x -> loss_neuralode(x, i_exp), p)
            grad_norm[i_exp] = norm(grad, 2)
            if grad_norm[i_exp] > grad_max
                grad = grad ./ grad_norm[i_exp] .* grad_max
            end
            update!(opt, p, grad)
        end

    for i_exp = 1:n_exp
        loss_epoch[i_exp] = loss_neuralode(p, i_exp)
    end
    for i_idx in 1:n_exp 
        actual_exp_num = l_exp[i_idx]
        if haskey(loss_history, actual_exp_num)
            push!(loss_history[actual_exp_num], Float32(loss_epoch[i_idx]))
        end
    end
    local loss_train = mean(loss_epoch[l_train])
    local loss_val = mean(loss_epoch[l_val])
    grad_mean = mean(grad_norm[l_train])
    set_description(
        epochs,
        string(
            @sprintf(
                "Loss train: %.2e val: %.2e grad: %.2e lr: %.1e",
                loss_train,
                loss_val,
                grad_mean,
                opt[1].eta
            )
        ),
    )
    cb(p, loss_train, loss_val, grad_mean)
end

# After training: Calculate test loss separately
test_loss = 0.0
if !isempty(l_test)
test_loss = mean([loss_neuralode(p, i) for i in l_test])
println("\nFinal Test Loss: ", test_loss)
else
    println("\nNo test data to evaluate.")
end

conf["loss_train"] = isempty(l_loss_train) ? NaN : minimum(l_loss_train)
conf["loss_val"] = isempty(l_loss_val) ? NaN : minimum(l_loss_val)
conf["loss_test"] = test_loss
conf["datasets_used"] = n_exp # n_exp is total, could refine to actual used if filtering is complex
YAML.write_file(config_path, conf)

# Print summary of dataset usage
println("\n=== Dataset Summary ===")
println("Total experiments in l_exp: $(length(l_exp))")
println("Total experiments available after exclusions: $(length(setdiff(1:n_exp, exclude_indices)))")
println("  - Training: $(length(l_train)) (Experiments: $(isempty(l_train) ? "[]" : l_exp[l_train]))")
println("  - Validation: $(length(l_val)) (Experiments: $(isempty(l_val) ? "[]" : l_exp[l_val]))") 
println("  - Test: $(length(l_test)) (Experiments: $(isempty(l_test) ? "[]" : l_exp[l_test]))")

# Plot a representative sample rather than all experiments
plot_sample_indices = []
if !isempty(l_train)
    push!(plot_sample_indices, l_train[randperm(length(l_train))[1:min(3, length(l_train))]]...)
end
if !isempty(l_val)
    push!(plot_sample_indices, l_val[randperm(length(l_val))[1:min(2, length(l_val))]]...)
end
if !isempty(l_test)
    push!(plot_sample_indices, l_test[randperm(length(l_test))[1:min(2, length(l_test))]]...)
end
plot_sample_indices = unique(plot_sample_indices)

println("\nPlotting final predictions for a sample of $(length(plot_sample_indices)) experiments (Indices: $(plot_sample_indices))")
for i_exp_idx in plot_sample_indices
    cbi(p, i_exp_idx)
end
