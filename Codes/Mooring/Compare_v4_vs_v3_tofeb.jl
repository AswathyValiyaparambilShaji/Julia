# Compare_v4_vs_v3_tofeb.jl
#
# Check of Moorings_88_combined_v4.nc (centre column, Jan 2023 - Aug 2024, both
# of Dan's extractions joined; Dan_data_org_v4.jl) against the earlier
# Moorings_88_combined_v3.nc over v3's period (2023-01-01 01:00 - 2024-02-08 20:00):
#   A) the data: every variable of v3 vs the first part of v4
#   B) the fluxes: Mooring_modal_fluxes_v3.nc vs Mooring_modal_fluxes_v4_tofeb.nc
#      (Modal_fluxes_v3.jl run on v4 with MOOR_TEND = 2024-02-08T20:00:00)
# Prints only.
using NCDatasets, Printf, Dates, Statistics

MOORDIR = "/nobackup/avaliyap/V2/Moorings/"
D3 = joinpath(MOORDIR, "Moorings_88_combined_v3.nc")
D4 = joinpath(MOORDIR, "Moorings_88_combined_v4.nc")
F3 = joinpath(MOORDIR, "Mooring_modal_fluxes_v3.nc")
F4 = joinpath(MOORDIR, "Mooring_modal_fluxes_v4_tofeb.nc")

finite_diff(x, y) = begin
    fx, fy = isfinite.(x), isfinite.(y)
    same_mask = fx == fy
    m = fx .& fy
    d = any(m) ? maximum(abs.(Float64.(x[m]) .- Float64.(y[m]))) : 0.0
    s = any(m) ? maximum(abs.(Float64.(x[m]))) : 0.0
    (same_mask, d, s, count(m .& (x .!= y)))
end

println("="^90, "\nA) data: v3 vs v4 over v3's period\n", "="^90)
a = NCDataset(D3, "r"); b = NCDataset(D4, "r")
t3 = a["time"][:]; t4 = b["time"][:]; n = length(t3)
@printf("v3: %s -> %s (%d h);  v4: %s -> %s (%d h)\n", t3[1], t3[end], n, t4[1], t4[end], length(t4))
@printf("time  v4[1:%d] == v3: %s;   iter equal: %s\n", n, t4[1:n] == t3, b["iter"][1:n] == a["iter"][:])
for v in ("lon", "lat", "AngleCS", "AngleSN", "face", "site_id", "edge_clamped", "one_sided_u",
          "one_sided_v", "bottom_depth", "RC", "DRF", "RF", "wet", "hFacC")
    @printf("  %-13s equal: %s\n", v, isequal(Array(a[v]), Array(b[v])))
end
@printf("  %-13s equal: %s\n", "have", Array(a["have"]) == b["have"][1:n, :])
@printf("  in v4 part 1: Vj1_filled all 0: %s;  source all 1: %s;  partial all 0: %s\n",
        all(==(0), b["Vj1_filled"][1:n, :, :]), all(==(1), b["source"][1:n, :]), all(==(0), b["partial"][1:n, :]))
println("\n  variable    same NaN mask   max |v4 - v3|   max |v3|     values that differ")
for v in ("U_east", "V_north", "Theta", "Salt")
    x = a[v][:, :, :]; y = b[v][1:n, :, :]
    sm, d, s, nd = finite_diff(x, y)
    @printf("  %-10s  %-14s  %.3e       %.3e    %d of %d\n", v, sm, d, s, nd, length(x))
    x = nothing; y = nothing; GC.gc()
end
close(a); close(b)

println("\n", "="^90, "\nB) modal fluxes: v3 file vs v4 up to 2024-02-08 20:00\n", "="^90)
f3 = NCDataset(F3, "r"); f4 = NCDataset(F4, "r")
k3, k4 = keys(f3), keys(f4)
only3 = setdiff(k3, k4); only4 = setdiff(k4, k3)
isempty(only3) || println("  only in v3 flux file: ", join(only3, ", "))
isempty(only4) || println("  only in v4 flux file: ", join(only4, ", "))
println("  variable          same NaN mask   max |v4 - v3|   max |v3|     values that differ")
for v in sort(collect(intersect(k3, k4)))
    x = Array(f3[v]); y = Array(f4[v])
    if size(x) != size(y)
        @printf("  %-16s  size differs: %s vs %s\n", v, size(x), size(y)); continue
    end
    if eltype(x) <: Union{Missing, Number}
        sm, d, s, nd = finite_diff(Float64.(coalesce.(x, NaN)), Float64.(coalesce.(y, NaN)))
        @printf("  %-16s  %-14s  %.3e       %.3e    %d of %d\n", v, sm, d, s, nd, length(x))
    else
        @printf("  %-16s  equal: %s\n", v, isequal(x, y))
    end
end
for k in sort(filter(startswith("window_"), collect(keys(f3.attrib))))
    @printf("  %-16s  v3: %s\n  %-16s  v4: %s\n", k, f3.attrib[k], "", get(f4.attrib, k, "(missing)"))
end

println("\n  mean |F| over the 88 points (kW/m)      v3        v4")
for w in ("", "_tswin", "_tshours"), m in 1:2
    haskey(f3, "Fu_mode$(m)$(w)") && haskey(f4, "Fu_mode$(m)$(w)") || continue
    F(d) = filter(isfinite, hypot.(Array(d["Fu_mode$(m)$(w)"]), Array(d["Fv_mode$(m)$(w)"])))
    @printf("  mode %d %-10s                       %8.4f  %8.4f\n", m, w == "" ? "full" : w[2:end], mean(F(f3)), mean(F(f4)))
end
close(f3); close(f4)
