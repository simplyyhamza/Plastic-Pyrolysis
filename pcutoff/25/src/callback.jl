function plot_sol(i_exp, sol, exp_data, Tlist, cap, sol0 = nothing)
    T0, beta, ocen = l_exp_info[i_exp, :]
    ts = sol.t / 60.0
    ind = length(ts)
    
    plt = plot(
        exp_data[:, 1] / 60.0,
        exp_data[:, 3],
        seriestype = :scatter,
        label = "Exp",
    )

    plot!(
        plt,
        ts,
        sum(clamp.(sol[1:end-1, :], 0, Inf), dims = 1)',
        lw = 3,
        legend = :left,
        label = "CRNN",
    )

    if sol0 !== nothing
        plot!(
            plt,
            sol0.t / 60,
            sum(sol0[1:end-1, :], dims = 1)',
            label = "initial model",
        )
    end
    xlabel!(plt, "Time [min]")
    ylabel!(plt, "Mass")
    title!(plt, cap)
    exp_cond = string(
        @sprintf(
            "T0 = %.1f K \n beta = %.2f K/min \n [O2] = %.2f",
            T0,
            beta,
            exp(ocen) * 100.0
        )
    )
    annotate!(plt, exp_data[end, 1] / 60.0 * 0.85, 0.4, exp_cond)

    plt2 = twinx()
    plot!(
        plt2,
        exp_data[1:ind, 1] / 60,
        Tlist,
        lw = 2,
        ls = :dash,
        legend = :topright,
        label = "T",
    )
    ylabel!(plt2, "Temp")

    # Component names for the legend
    component_names = ["HDPE"]
    if ns > length(component_names)
        for i in (length(component_names)+1):ns-1
            push!(component_names, "S$i")
        end
        push!(component_names, "Vola")
    end
    
    # Plot individual components
    p2 = plot(ts, sol[1, :], lw = 2, legend = :right, label = component_names[1])
    for i = 2:min(ns, length(component_names))
        plot!(p2, ts, sol[i, :], lw = 2, label = component_names[i])
    end
    
    # Additional species if ns > number of components
    for i = (length(component_names)+1):ns
        plot!(p2, ts, sol[i, :], lw = 2, label = "S$i")
    end
    
    xlabel!(p2, "Time [min]")
    ylabel!(p2, "Mass")
    

    plt = plot(plt, p2, framestyle = :box, layout = @layout [a; b])
    plot!(plt, size = (900, 900), left_margin=12Plots.mm, right_margin=20Plots.mm, top_margin=15Plots.mm, bottom_margin=10Plots.mm)
    return plt
end

cbi = function (p, i_exp)
    exp_data = l_exp_data[i_exp]
    sol = pred_n_ode(p, i_exp, exp_data)
    Tlist = similar(sol.t)
    T0, beta, ocen = l_exp_info[i_exp, :]
    for (i, t) in enumerate(sol.t)
        Tlist[i] = getsampletemp(t, T0, beta)
    end
    value = l_exp[i_exp]
    plt = plot_sol(i_exp, sol, exp_data, Tlist, "exp_$value")
    png(plt, string(fig_path, "/conditions/pred_exp_$value"))
    return false
end

function plot_loss(l_loss_train, l_loss_val; yscale = :log10)
    plt_loss = plot(l_loss_train, yscale = yscale, label = "train")
    plot!(plt_loss, l_loss_val, yscale = yscale, label = "val")
    plt_grad = plot(list_grad, yscale = yscale, label = "grad_norm")
    xlabel!(plt_loss, "Epoch")
    ylabel!(plt_loss, "Loss")
    xlabel!(plt_grad, "Epoch")
    ylabel!(plt_grad, "Gradient Norm")
    # ylims!(plt_loss, (-Inf, 1e0))
    # ylims!(plt_grad, (-Inf, 1e3))
    plt_all = plot([plt_loss, plt_grad]..., legend = :top, framestyle=:box)
    plot!(
        plt_all,
        size=(1100, 500),
        xtickfontsize = 11,
        ytickfontsize = 11,
        xguidefontsize = 12,
        yguidefontsize = 12,
        top_margin=15Plots.mm,
        right_margin=15Plots.mm,
        bottom_margin=10Plots.mm,
        left_margin=15Plots.mm,
    )
    png(plt_all, string(fig_path, "/loss_grad"))
end

l_loss_train = []
l_loss_val = []
list_grad = []
iter = 1
cb = function (p, loss_train, loss_val, g_norm)
    global l_loss_train, l_loss_val, list_grad, iter
    push!(l_loss_train, loss_train)
    push!(l_loss_val, loss_val)
    push!(list_grad, g_norm)

    if iter % n_checkpoint == 0
        @save string(ckpt_path, "/mymodel_iter_", iter, ".bson") p opt l_loss_train l_loss_val list_grad iter loss_history
        @save string(ckpt_path, "/mymodel.bson") p opt l_loss_train l_loss_val list_grad iter loss_history

        loss_log_file = string(ckpt_path, "/losses.txt")
        min_train_loss = isempty(l_loss_train) ? NaN : minimum(l_loss_train)
        min_val_loss = isempty(l_loss_val) ? NaN : minimum(l_loss_val)
        open(loss_log_file, "a") do io
            println(io, @sprintf("Iter: %d, Train: %.6e, Val: %.6e, MinTrain: %.6e, MinVal: %.6e", 
                     iter, loss_train, loss_val, min_train_loss, min_val_loss))
        end
    end

    if n_plot > 0 && iter % n_plot == 0
        display_p(p)
        
        # Sample multiple experiments for plotting (one from each set)
        n_samples = 3  # Number of samples to plot from each set
        train_samples = []
        if length(l_train) > 0
            train_samples = randperm(length(l_train))[1:min(n_samples, length(l_train))]
        end
        val_samples = []
        if length(l_val) > 0
            val_samples = randperm(length(l_val))[1:min(n_samples, length(l_val))]
        end
        test_samples = []
        if length(l_test) > 0
            test_samples = randperm(length(l_test))[1:min(n_samples, length(l_test))]
        end
        
        list_exp_indices = unique([
            (isempty(train_samples) ? [] : l_train[train_samples])...,
            (isempty(val_samples) ? [] : l_val[val_samples])...,
            (isempty(test_samples) ? [] : l_test[test_samples])...
        ])

        @printf(
            "Min Loss train: %.2e val: %.2e",
            minimum(l_loss_train),
            minimum(l_loss_val)
        )
        println("\n update plot for ", length(list_exp_indices), " experiments (Indices: ", list_exp_indices, ")\n")
        for i_exp_idx in list_exp_indices # Iterate through indices
            cbi(p, i_exp_idx) # cbi expects an index
        end

        plot_loss(l_loss_train, l_loss_val; yscale = :log10)
    end
    iter += 1
end

if is_restart && isfile(joinpath(ckpt_path, "mymodel.bson"))
    @load joinpath(ckpt_path, "mymodel.bson") p opt l_loss_train l_loss_val list_grad iter loss_history
    iter += 1
else
    @info "No checkpoint found. Starting fresh training." #added
    # loss_history is initialized in header.jl, re-initialize if it wasn't loaded.
    if !@isdefined(loss_history)
        global loss_history = Dict(i => Float32[] for i in l_exp)
    end
end
