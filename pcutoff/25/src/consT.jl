@inbounds function crnn!(du, u, p, t)
    logX = @. log(clamp(u, lb, 10.0))
    T = T0 + 273.15
    w_in_x = w_in' * vcat(logX, R / T, log(T), ocen)
    du .= w_out * (@. exp(w_in_x + w_b))
end

# Define plastic component names (Corrected from v_final)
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

tspan = [0.0, 100.0 * 60.0];
u0 = zeros(ns);

u0[1] = 1.0 # Start with 100% of the first component 

# Define the problem as global to avoid scope issues
global prob = ODEProblem(crnn!, u0, tspan, p, abstol = lb/100.0)
ocen = llb
w_in, w_b, w_out = p2vec(p)

T0 = 500.0

using Sundials

condition(u, t, integrator) = u[1] < lb * 10.0
affect!(integrator) = terminate!(integrator)
_cb = DiscreteCallback(condition, affect!)

sol = solve(
    prob,
    CVODE_BDF(),
    tspan = tspan,
    p = p,
    saveat = [],
    # callback = _cb,
)

xL = 1.e-2
plt = plot(sol.t .+ xL, clamp.(sol[1, :], -1, Inf), label = varnames[1])
for i in 2:ns
    scale_factor = 1 ./ maximum(sol[:, :], dims=2)
    scale_factor .= 1.0
    if scale_factor[i] > 1.1
        _label =  @sprintf("%s x %.2e", varnames[i], scale_factor[i])
    else
        _label = varnames[i]
    end
    plot!(plt, sol.t .+ xL, clamp.(sol[i, :], 0, Inf) * scale_factor[i], label = _label)
end
xlabel!(plt, "Time [min]");
ylabel!(plt, "Mass (-)");
plot!(plt, size=(500, 500), legend=:outerright, framestyle=:box, lw=3)
plot!(
    plt,
    xscale=:log10,
    xtickfontsize = 11,
    ytickfontsize = 11,
    xguidefontsize = 12,
    yguidefontsize = 12,
)

# Create a text summary of final state (Function from v_final)
function create_plot(sol, T0_val, varnames_plot) # Renamed T0 to T0_val, varnames to varnames_plot to avoid conflict if any
    plot_xl = 1.e-2 # local xL for plot
    plt_out = plot(sol.t .+ plot_xl, clamp.(sol[1, :], -1, Inf), label = varnames_plot[1])
    for i_plt in 2:ns # Assuming ns is available in this scope
        # scale_factor_plt = 1 ./ maximum(sol[:, :], dims=2) # Recalculate scale_factor if needed, or ensure it's passed/global
        # scale_factor_plt .= 1.0 # Simplified for now, v_final does not use scaling here
        _label_plt = varnames_plot[i_plt]
        # if scale_factor_plt[i_plt] > 1.1
        #     _label_plt = @sprintf("%s x %.2e", varnames_plot[i_plt], scale_factor_plt[i_plt])
        # else
        #     _label_plt = varnames_plot[i_plt]
        # end
        plot!(plt_out, sol.t .+ plot_xl, clamp.(sol[i_plt, :], 0, Inf), label = _label_plt) # Removed * scale_factor_plt[i_plt]
    end
    xlabel!(plt_out, "Time [min]")
    ylabel!(plt_out, "Mass (-)")
    plot!(plt_out, size=(600, 550), legend=:outerright, framestyle=:box, lw=3, # v_final styling
        xscale=:log10,
        xtickfontsize = 11,
        ytickfontsize = 11,
        xguidefontsize = 12,
        yguidefontsize = 12,
        right_margin=35Plots.mm,
        left_margin=10Plots.mm,
        top_margin=15Plots.mm
    )

    final_text_summary = "Final composition @$(T0_val)°C:\n"
    for i_sum in 1:ns
        if i_sum <= length(varnames_plot)
            final_text_summary *= @sprintf("%s: %.3e\n", varnames_plot[i_sum], sol[i_sum, end])
        else
            final_text_summary *= @sprintf("S%d: %.3e\n", i_sum, sol[i_sum, end])
        end
    end

    title!(plt_out, final_text_summary)
    return plt_out
end

plt = create_plot(sol, T0, varnames) # Call the new plot function
png(plt, string(fig_path, "/pred_S_exp_$(T0)C")) # Adjusted filename to remove space before C for consistency
