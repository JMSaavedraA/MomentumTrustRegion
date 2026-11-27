using CSV, DataFrames, Plots
include("processingFunctions.jl")

test_name = isempty(ARGS) ? "momentumHessianDampedBFGS" : ARGS[1]
results_path = joinpath(@__DIR__, "test_results_$(test_name)_clean.csv")
df = CSV.read(results_path, DataFrame)
results = Matrix(df[:, 2:end])

algos_names = ["CH", "CB", "CD", "MH", "MB", "MD"]
output_dir = "Figures_$(test_name)"
plot_and_save_profile(results, algos_names, output_dir)

println("Performance profiles saved to ", output_dir)
