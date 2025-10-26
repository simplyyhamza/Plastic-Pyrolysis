include("header.jl")
include("dataset.jl")
include("network.jl")
include("callback.jl")

# Create detailed dataset report
if @isdefined(create_dataset_report) && isfile(joinpath(fig_path, "dataset_report.txt")) == false # Only create if it doesn't exist, or manage via is_restart
    create_dataset_report()
end

# Load all checkpoints and plot historical predictions
function plot_historical_predictions()
    println("Loading historical checkpoints for plotting...")
    
    # Get all checkpoint files (sorted by iteration number)
    # Ensure ckpt_path is available and correctly points to the checkpoint directory
    if !@isdefined(ckpt_path) || !isdir(ckpt_path)
        @warn "Checkpoint path not defined or not a directory. Skipping historical plots."
        return
    end
    checkpoint_files = filter(x -> occursin("mymodel_iter_", x), readdir(ckpt_path, join=true))
    if isempty(checkpoint_files)
        @warn "No checkpoint files found with pattern 'mymodel_iter_*.bson' in $ckpt_path. Skipping historical plots."
        return
    end
    
    # Sort checkpoints by iteration number
    try
        sort!(checkpoint_files, by=x -> parse(Int, match(r"mymodel_iter_(\d+)\.bson", x).captures[1]))
    catch e
        @warn "Could not sort checkpoint files by iteration number. Error: $e. Using unsorted list."
    end
    
    # Select up to 5 checkpoints evenly distributed across training history
    if length(checkpoint_files) > 5
        indices = round.(Int, range(1, stop=length(checkpoint_files), length=5))
        checkpoint_files = checkpoint_files[indices]
    end
    
    println("Using $(length(checkpoint_files)) checkpoints for historical plots")
    
    # Sample a few experiments to plot
    # Ensure l_train, l_val, l_test are defined and populated
    sample_exps_indices = []
    if @isdefined(l_train) && !isempty(l_train) ; push!(sample_exps_indices, rand(l_train, min(2, length(l_train)))...) ; end
    if @isdefined(l_val) && !isempty(l_val) ; push!(sample_exps_indices, rand(l_val, min(2, length(l_val)))...) ; end
    if @isdefined(l_test) && !isempty(l_test) ; push!(sample_exps_indices, rand(l_test, min(2, length(l_test)))...) ; end
    sample_exps = unique(sample_exps_indices)

    if isempty(sample_exps)
        @warn "No experiments available in train/val/test sets for historical plotting."
        return
    end

    for i_exp in sample_exps
        exp_data = l_exp_data[i_exp]
        T0, beta, ocen = l_exp_info[i_exp, :]
        value = l_exp[i_exp]
        
        plt = plot(
            exp_data[:, 1] / 60.0,
            exp_data[:, 3],
            seriestype = :scatter,
            label = "Exp",
            legend = :topright,
            framestyle = :box,
        )
        
        checkpoint_labels = []
        for (idx, ckpt_file) in enumerate(checkpoint_files)
            # Declare local variables with the SAME names as saved in the BSON file
            local p, opt, l_loss_train, l_loss_val, list_grad, iter, loss_history 
            try
                # Load from the BSON file into these local variables
                @load ckpt_file p opt l_loss_train l_loss_val list_grad iter loss_history 
            catch e
                @warn "Failed to load checkpoint $ckpt_file. Error: $e. Skipping this checkpoint."
                continue
            end
            
            # Now use these correctly loaded local variables
            iter_num = iter # Use 'iter', not 'iter_ckpt'
            push!(checkpoint_labels, "Iter $(iter_num)")
            
            # Pass the loaded 'p' to pred_n_ode
            local sol = pred_n_ode(p, i_exp, exp_data) # Use 'p', not 'p_ckpt'
            Tlist_hist = similar(sol.t)
            for (i, t_val) in enumerate(sol.t)
                Tlist_hist[i] = getsampletemp(t_val, T0, beta)
            end
            
            plot!(
                plt,
                sol.t / 60.0,
                sum(clamp.(sol[1:end-1, :], 0, Inf), dims = 1)',
                lw = 2,
                linestyle = idx == length(checkpoint_files) ? :solid : :dash,
                alpha = 0.5 + 0.5 * idx / length(checkpoint_files),
                label = "Iter $(iter_num)",
            )
        end
        
        xlabel!(plt, "Time [min]")
        ylabel!(plt, "Mass")
        title!(plt, "Exp $(value) - Model Evolution")
        
        plt2 = twinx()
        plot!(
            plt2,
            exp_data[:, 1] / 60,
            [getsampletemp(t_val, T0, beta) for t_val in exp_data[:, 1]],
            lw = 2,
            ls = :dot,
            legend = false,
            color = :red,
        )
        ylabel!(plt2, "Temperature [K]")
        
        exp_cond_hist = @sprintf(
            "T0 = %.1f K \n beta = %.2f K/min \n [O2] = %.2f",
            T0,
            beta,
            exp(ocen) * 100.0
        )
        annotate!(plt, 0.7 * maximum(exp_data[:, 1] / 60.0), 0.3, text(exp_cond_hist, 8))
        
        plot!(plt, size = (900, 700), right_margin=25Plots.mm, top_margin=15Plots.mm, left_margin=10Plots.mm)
        png(plt, string(fig_path, "/conditions/history_exp_$(value)"))
    end
    
    println("Historical prediction plots saved to $(fig_path)/conditions/")
end

if is_restart
    plot_historical_predictions()
end

# Plot per-experiment loss trajectories
function plot_loss_trajectories()
    if !@isdefined(loss_history) || isempty(loss_history)
        @warn "No loss history available for plotting trajectories"
        return
    end
    
    println("Plotting per-experiment loss trajectories...")
    
    sample_size = min(20, n_exp) 
    sample_exps_traj = []
    if n_exp > 0
      sample_exps_traj = randperm(n_exp)[1:sample_size]
    else
      @warn "No experiments available (n_exp=0) for loss trajectory plotting."
      return
    end
        
    plt_traj = plot(
        title = "Loss Trajectories for Selected Experiments",
        xlabel = "Training Iteration/Epoch Record",
        ylabel = "Loss (log scale)",
        yscale = :log10,
        legend = :outertopright, # Adjusted legend position
        framestyle = :box,
        size = (1200, 700),
        right_margin=25Plots.mm,
        top_margin=15Plots.mm,
        left_margin=10Plots.mm
    )
    
    colors = Plots.distinguishable_colors(sample_size, [RGB(1,1,1), RGB(0,0,0)]) # Exclude white/black for lines
    for (i, i_exp) in enumerate(sample_exps_traj)
        if !haskey(loss_history, l_exp[i_exp]) || isempty(loss_history[l_exp[i_exp]])
            continue
        end
        
        value = l_exp[i_exp]
        T0_traj, beta_traj, ocen_traj = l_exp_info[i_exp, :]
        
        exp_label_traj = @sprintf("Exp %d (T0:%.0fK, b:%.1f, O2:%.2f%%)", value, T0_traj, beta_traj, exp(ocen_traj)*100)
        
        plot!(
            plt_traj,
            1:length(loss_history[l_exp[i_exp]]),
            loss_history[l_exp[i_exp]],
            label = exp_label_traj,
            lw = 1.5,
            color = colors[i],
        )
    end
    
    png(plt_traj, string(fig_path, "/loss_trends_per_experiment")) # Changed filename slightly
    println("Loss trajectories saved to $(fig_path)/loss_trends_per_experiment.png")
    
    csv_path = joinpath(fig_path, "final_losses_conditions.csv") # Changed filename slightly
    try
        open(csv_path, "w") do io
            write(io, "ExperimentID,Final_Loss,Initial_Temp(K),Heating_Rate(K/min),O2_Concentration(%)\n")
            
            for i_exp_csv in 1:n_exp
                 actual_exp_id = l_exp[i_exp_csv]
                if !haskey(loss_history, actual_exp_id) || isempty(loss_history[actual_exp_id])
                    continue
                end
                
                T0_csv, beta_csv, ocen_csv = l_exp_info[i_exp_csv, :]
                o2_conc_csv = exp(ocen_csv) * 100.0
                
                write(io, @sprintf("%d,%.6f,%.1f,%.2f,%.4f\n", 
                      actual_exp_id, loss_history[actual_exp_id][end], T0_csv, beta_csv, o2_conc_csv))
            end
        end
        println("Final losses and conditions exported to $(csv_path)")
    catch e
        @warn "Failed to write final losses CSV to $csv_path. Error: $e"
    end
end

plot_loss_trajectories()

# pyplot()
plot_loss(l_loss_train, l_loss_val; yscale = :log10)

function loss_neuralode_res(p)
    l_loss_exp = zeros(n_exp)
    for i_exp in 1:n_exp
        exp_data = l_exp_data[i_exp]
        pred = Array(pred_n_ode(p, i_exp, exp_data))
        masslist = sum(clamp.(@view(pred[1:end-1, :]), 0, Inf), dims = 1)'
        l_loss_exp[i_exp] = mae(masslist, @view(exp_data[1:length(masslist), 3]))
    end
    return l_loss_exp
end

println("results after pruning")
maxiters = 1e5
p_cutoff = 0.02
loss_epoch = zeros(Float64, n_exp);
for i_exp = 1:n_exp
    loss_epoch[i_exp] = loss_neuralode(p, i_exp)
end
loss_train = mean(loss_epoch[l_train])
loss_val = mean(loss_epoch[l_val])
@printf(
    "Loss train: %.2f val: %.2f p_cutoff: %.2e",
    log10(loss_train),
    log10(loss_val),
    p_cutoff
)

display_p(p)
for i_exp in randperm(n_exp)
    cbi(p, i_exp)
end

l_loss_exp = loss_neuralode_res(p)

# Remove Redundant Data Loading Section
# l_exp_data = [] 
# l_exp_info = zeros(Float64, length(l_exp), 3)
# for (i_exp, value) in enumerate(l_exp)
#     filename = string("exp_data/expdata_no", string(value), ".txt")
#     exp_data = Float64.(load_exp(filename))
#     push!(l_exp_data, exp_data)
#     l_exp_info[i_exp, 1] = exp_data[1, 2] # initial temperature, K
# end
# l_exp_info[:, 2] = readdlm("exp_data/beta.txt")[l_exp]
# l_exp_info[:, 3] = log.(readdlm("exp_data/ocen.txt")[l_exp] .+ llb)

l_loss_exp = loss_neuralode_res(p) # This seems to be called twice, check if intentional or if one can be removed.

conc_end = zeros(n_exp, ns)

varnames = ["HDPE"] 
num_known_names = length(varnames)
if ns > num_known_names + 1 # For intermediate species before Vola
    for i in (num_known_names + 1):(ns - 1)
        push!(varnames, "S$(i)")
    end
end
if ns > num_known_names # Ensure Vola is added if ns > num base plastics
    push!(varnames, "Vola")
end
# Ensure correct length, fallback for unexpected ns
if length(varnames) > ns
    varnames = varnames[1:ns]
elseif length(varnames) < ns && ns > 0 # Added ns > 0 condition
    for i in (length(varnames) + 1):ns
            push!(varnames, "S$(i)_fallback")
    end
    if ns > 0 && !isempty(varnames) varnames[ns] = "Vola" end # Ensure last is Vola if possible and varnames is not empty
end

# ====== ADD POST-TRAINING TEST EVALUATION HERE ====== #
println("\n\n=== Final Evaluation on Test Set ===")
test_losses = Float64[]
test_exp_numbers = [l_exp[i] for i in l_test]  # Get original experiment numbers

for (idx, i_exp) in enumerate(l_test)
    local loss = loss_neuralode(p, i_exp)
    push!(test_losses, loss)
    @printf("Test Experiment %d (Dataset %d): Loss = %.4f\n", 
            test_exp_numbers[idx], i_exp, loss)
end

@printf("\nAverage Test Loss: %.4f ± %.4f\n\n", 
        mean(test_losses), std(test_losses))

# Plot TGA data
list_plt = [] 
for i_exp = 1:n_exp # Corrected loop to n_exp
    local T0, beta, ocen = l_exp_info[i_exp, :]
    exp_data = l_exp_data[i_exp]
    local sol = pred_n_ode(p, i_exp, exp_data)
    Tlist = similar(sol.t)
    T0, beta, ocen = l_exp_info[i_exp, :]
    for (i, t) in enumerate(sol.t)
        Tlist[i] = getsampletemp(t, T0, beta)
    end

    conc_end[i_exp, :] .= sol[:, end]

    if beta < 130.0
        local plt = plot(
            Tlist,
            exp_data[:, 3],
            seriestype = :scatter,
            label = "Exp-$i_exp",
            framestyle = :box,
        )
        plot!(
            plt,
            Tlist,
            sum(sol[1:end-1, :], dims = 1)',
            lw = 2,
            legend = false,
        )
        xlabel!(plt, "Temperature [K]")

    else
        plt = plot(
            exp_data[:, 1] / 60.0,
            exp_data[:, 3],
            seriestype = :scatter,
            label = "Exp-$i_exp",
            framestyle = :box,
        )
        plot!(
            plt,
            sol.t / 60,
            sum(sol[1:end-1, :], dims = 1)',
            lw = 2,
            legend = false,
        )
        xlabel!(plt, "Time [min]")
    end
    exp_cond = @sprintf("T0:%.0f K", T0)
    if beta < 130.0
        exp_cond *= @sprintf("\nbeta:%.0f K/min", beta)
    end
    if exp(ocen) * 100.0 > 0.001
        exp_cond *= @sprintf("\n[O2]:%.2f", exp(ocen))
    else
        exp_cond *= @sprintf("\ninert")
    end
   
     exp_cond *= @sprintf("\n%s: %.2f", varnames[1], l_exp_comp[i_exp, 1])
    
    ann_loc = [0.3, 0.3]
    if i_exp in [1, 2, 3, 4]
        ann_loc = [0.7, 0.4]
    end
    annotate!(plt, xlims(plt)[1] + (xlims(plt)[end] - xlims(plt)[1]) * ann_loc[1],
                   ylims(plt)[1] + (ylims(plt)[end] - ylims(plt)[1]) * ann_loc[2],
                   text(exp_cond, 11))

    ylabel!(plt, "Mass [-] (No. $(l_exp[i_exp]))") # Use actual experiment number
    ylims!(plt, (0.0, 1.0))
    plot!(
        plt,
        xtickfontsize = 11,
        ytickfontsize = 11,
        xguidefontsize = 12,
        yguidefontsize = 12,
        right_margin=20Plots.mm, 
        top_margin=10Plots.mm,
        left_margin=10Plots.mm
    )

    push!(list_plt, plt) 
    png(plt, string(fig_path, "/TGA_mass_summary_", l_exp[i_exp])) # Save individual plot
end
plt_all = plot(list_plt..., layout = (3, 3)) 
plot!(plt_all, size = (1600, 1500)) 
png(plt_all, string(fig_path, "/TGA_mass_summary")) 

# Plot individual component contributions (and build a summary grid)
list_predS = Plots.Plot[]  # collect subplots for grid
for i_exp in 1:n_exp
    # Conditions and solution
    local T0, beta, ocen = l_exp_info[i_exp, :]
    exp_data = l_exp_data[i_exp]
    local sol = pred_n_ode(p, i_exp, exp_data)

    # Temperature series from times
    Tlist = similar(sol.t)
    for (i, t) in enumerate(sol.t)
        Tlist[i] = getsampletemp(t, T0, beta)
    end

    # Choose x-axis: Temperature for non-isothermal, Time for isothermal
    x = beta < 130.0 ? Tlist : sol.t ./ 60.0
    xlab = beta < 130.0 ? "Temperature [K]" : "Time [min]"

    value = l_exp[i_exp]

    # Optional scaling disabled; keep raw contributions
    scale_factor = 1 ./ maximum(sol[:, :], dims=2)
    scale_factor .= 1.0

    # Build component plot for this experiment
    plt = plot(x, clamp.(sol[1, :], 0, Inf), label = varnames[1])
    for i in 2:ns
        _label = scale_factor[i] > 1.1 ? @sprintf("%s x %.2e", varnames[i], scale_factor[i]) : varnames[i]
        plot!(plt, x, clamp.(sol[i, :], 0, Inf) * scale_factor[i], label = _label)
    end

    xlabel!(plt, xlab)
    ylabel!(plt, "Mass (-)")
    title!(plt, "No. $(value)")
    plot!(
        plt,
        size = (800, 800),
        legend = :left,
        framestyle = :box,
        xtickfontsize = 11,
        ytickfontsize = 11,
        xguidefontsize = 12,
        yguidefontsize = 12,
        left_margin = 12Plots.mm,
        right_margin = 25Plots.mm,
        top_margin = 15Plots.mm,
    )

    # Save individual figure
    png(plt, string(fig_path, "/pred_S_exp_", value))

    # Add a light-weight version to the grid (avoid outer legends in the grid)
    plt_grid = deepcopy(plt)
    plot!(plt_grid, legend = false)
    push!(list_predS, plt_grid)
end

# Assemble grid summary
ncol = 3
nrow = ceil(Int, n_exp / ncol)
plt_all = plot(list_predS..., layout = (nrow, ncol), framestyle = :box)
plot!(plt_all,
    size = (1600, 500 * nrow),
    legend = :left,
    xtickfontsize = 10,
    ytickfontsize = 10,
    xguidefontsize = 11,
    yguidefontsize = 11,
    top_margin = 10Plots.mm,
    right_margin = 10Plots.mm,
    left_margin = 10Plots.mm,
)
png(plt_all, string(fig_path, "/pred_S_summary"))


# include("dataset.jl") # This was in v_comp, likely redundant if included at top
gr()
