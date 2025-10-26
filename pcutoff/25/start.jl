using Pkg
Pkg.activate(".")
Pkg.status()
include("src/crnn.jl")
include("src/pruning.jl")
include("src/stats.jl")