# Heave_test_plot.jl
#
# Figure for the heaving-pressure test (output of Perturbation_hv_test.jl).
#   Row 1: depth-integrated, time-mean SM pressure flux |F| [kW/m]
#          no correction | with heaving correction (as Perturbation_hv.jl) | difference
#   Row 2: flux divergence ∇·F [W/m²], same stencil as FlxDIv_sm.jl, same three panels
# Also checks that the uncorrected divergence matches the budget FDiv files
# (perturbation_sm.jl + FlxDIv_sm.jl).
#
# HV_SIGN = "script" (default): corrected flux exactly as Perturbation_hv.jl,
#                               pη = −∫ρ0 N² ζbt dz  →  file corr/
# HV_SIGN = "fixed"           : physical sign, pη = +∫ρ0 N² ζbt dz (heave lifts denser
#                               water → positive p′), and ρ0 = 1027.5 (model reference
#                               density; the run used 999.8). pη is linear in ρ0, so
#                               ⟨u′(p′ − pη)⟩ = orig + (1027.5/999.8)·peta  exactly.


using MAT, Statistics, Printf, LinearAlgebra, TOML, Dates, CairoMakie


include(joinpath(@__DIR__, "..", "..", "..", "functions", "FluxUtils.jl"))
using .FluxUtils: read_bin


config_file = get(ENV, "JULIA_CONFIG", joinpath(@__DIR__, "..", "..", "..", "config", "run_debug.toml"))
cfg    = TOML.parsefile(config_file)
base   = cfg["base_path"]
base2  = cfg["base_path2"]
OUT    = joinpath(base2, "Heave_test")
FIGDIR = cfg["fig_base"]
mkpath(FIGDIR)
SIGN   = get(ENV, "HV_SIGN", "script")
SIGN in ("script", "fixed") || error("HV_SIGN must be \"script\" or \"fixed\"")
sign_tag = SIGN == "fixed" ? "  [pη sign fixed, ρ0 = 1027.5]" : ""
RHO_RUN = 999.8           # ρ0 used in Perturbation_hv_test.jl (as Perturbation_hv.jl)
RHO_FIX = 1027.5          # model reference density
peta_fac = RHO_FIX / RHO_RUN


NX, NY = 288, 468
minlat, maxlat = 24.0, 31.91
minlon, maxlon = 193.0, 199.0
lat = range(minlat, maxlat, length=NY)
lon = range(minlon, maxlon, length=NX)


buf    = 3
tx, ty = 47, 66
nx, ny = tx + 2*buf, ty + 2*buf
nz     = 88
nt     = div(366192, 144)
tw     = (72 + 1):(nt - 72)                  # same window as Perturbation_hv_test.jl
t0     = DateTime(2012, 3, 1)
win_str = string(Dates.format(t0 + Hour(first(tw) - 1), "d u"), " – ",
                 Dates.format(t0 + Hour(last(tw) - 1),  "d u yyyy"))


thk   = matread(joinpath(base, "hFacC", "thk90.mat"))["thk90"]
DRF   = thk[1:nz]
DRF3d = repeat(reshape(DRF, 1, 1, nz), nx, ny, 1)


HEAT_CBAR_MAX = 15        # kW/m   (as Flux_comparison.jl)
DIV_CBAR_MAX  = 0.03      # W/m²   (as FLXDiv_plot_sm.jl)
ARROW_SCALEUP = 5.0
QSTEP_X = div(tx, 3)
QSTEP_Y = div(ty, 2)




# centred divergence, same stencil as FlxDIv_sm.jl; D[i,j] is centred on cell (i,j)
function flux_div(fx, fy, dx, dy)
    D = fill(NaN, size(fx))
    for i in 2:(size(fx, 1)-2), j in 2:(size(fx, 2)-2)
        D[i, j] = (fx[i+1, j] - fx[i-1, j]) / (dx[i, j] + dx[i-1, j]) +
                  (fy[i, j+1] - fy[i, j-1]) / (dy[i, j] + dy[i, j-1])
    end
    return D
end


# depth integral of a time-mean 3D flux file → (nx, ny)  [W/m]
dint(path, DRFfull) = dropdims(sum(Float64.(read_bin(path, (nx, ny, nz))) .* DRFfull, dims=3), dims=3)




# ── Assemble tiles (NX, NY include the outer 3-cell buffer: tile cell i → global (xn-1)*tx + i)
Fxo  = fill(NaN, NX, NY);  Fyo = fill(NaN, NX, NY)
Fxc  = fill(NaN, NX, NY);  Fyc = fill(NaN, NX, NY)
Do   = fill(NaN, NX, NY);  Dc  = fill(NaN, NX, NY)
Dbud = fill(NaN, NX, NY)                     # existing budget FDiv
Hg   = fill(NaN, NX, NY)


I = (buf+1):(buf+tx)
J = (buf+1):(buf+ty)


for xn in cfg["xn_start"]:cfg["xn_end"], yn in cfg["yn_start"]:cfg["yn_end"]
    suffix  = @sprintf("%02dx%02d_%d", xn, yn, buf)
    suffix2 = @sprintf("%02dx%02d_%d", xn, yn, buf-2)


    hFacC   = read_bin(joinpath(base, "hFacC/hFacC_$suffix.bin"), (nx, ny, nz))
    DRFfull = hFacC .* DRF3d
    DRFfull[hFacC .== 0] .= 0.0
    H  = dropdims(sum(DRFfull, dims=3), dims=3)
    dx = read_bin(joinpath(base, "DXC/DXC_$suffix.bin"), (nx, ny))
    dy = read_bin(joinpath(base, "DYC/DYC_$suffix.bin"), (nx, ny))


    fxo = dint(joinpath(OUT, "orig", "xflx_$suffix.bin"), DRFfull)
    fyo = dint(joinpath(OUT, "orig", "yflx_$suffix.bin"), DRFfull)
    if SIGN == "fixed"
        fxc = fxo .+ peta_fac .* dint(joinpath(OUT, "peta", "xflx_$suffix.bin"), DRFfull)
        fyc = fyo .+ peta_fac .* dint(joinpath(OUT, "peta", "yflx_$suffix.bin"), DRFfull)
    else
        fxc = dint(joinpath(OUT, "corr", "xflx_$suffix.bin"), DRFfull)
        fyc = dint(joinpath(OUT, "corr", "yflx_$suffix.bin"), DRFfull)
    end


    dbud = Float64.(open(joinpath(base2, "FDiv", "FDiv_$suffix2.bin"), "r") do io
        reshape(reinterpret(Float32, read(io, (nx-2)*(ny-2)*sizeof(Float32))), nx-2, ny-2)
    end)


    gi = (xn-1)*tx .+ I
    gj = (yn-1)*ty .+ J
    Fxo[gi, gj]  .= fxo[I, J];   Fyo[gi, gj] .= fyo[I, J]
    Fxc[gi, gj]  .= fxc[I, J];   Fyc[gi, gj] .= fyc[I, J]
    Do[gi, gj]   .= flux_div(fxo, fyo, dx, dy)[I, J]
    Dc[gi, gj]   .= flux_div(fxc, fyc, dx, dy)[I, J]
    Dbud[gi, gj] .= dbud[I, J]
    Hg[gi, gj]   .= H[I, J]
end


land = .!(Hg .> 0)
for A in (Fxo, Fyo, Fxc, Fyc, Do, Dc, Dbud)
    A[land] .= NaN
end


magO = sqrt.(Fxo.^2 .+ Fyo.^2) ./ 1000          # kW/m
magC = sqrt.(Fxc.^2 .+ Fyc.^2) ./ 1000
magE = sqrt.((Fxo .- Fxc).^2 .+ (Fyo .- Fyc).^2) ./ 1000    # |<u′pη>| flux
dmag = magC .- magO
dD   = Dc .- Do




# ── Numbers ──────────────────────────────────────────────────────────────────
fin(A)  = filter(isfinite, vec(A))
rms(A)  = sqrt(mean(abs2, fin(A)))
amean(A) = mean(fin(A))
q99(A)  = max(quantile(abs.(fin(A)), 0.99), 1e-12)


pct_flux = 100 * amean(magE) / amean(magO)
pct_div  = 100 * rms(dD) / rms(Do)


println("pη sign: $SIGN")
println("Time-mean window: steps $(first(tw)):$(last(tw))  ($win_str)")
@printf("mean |F|  no corr   = %.4f kW/m\n", amean(magO))
@printf("mean |F|  with corr = %.4f kW/m\n", amean(magC))
@printf("mean |<u′pη> flux|  = %.4f kW/m  (%.2f %% of mean |F|)\n", amean(magE), pct_flux)
@printf("rms ∇·F  no corr    = %.5f W/m²\n", rms(Do))
@printf("rms ∇·F  with corr  = %.5f W/m²\n", rms(Dc))
@printf("rms Δ(∇·F)          = %.5f W/m²  (%.2f %% of rms ∇·F)\n", rms(dD), pct_div)
@printf("area-mean ∇·F  no corr / with corr = %.6f / %.6f W/m²\n", amean(Do), amean(Dc))
@printf("check vs budget FDiv: rms(∇·F_no corr − FDiv) = %.2e W/m²  (rms FDiv = %.5f)\n",
        rms(Do .- Dbud), rms(Dbud))




# ── Figure ───────────────────────────────────────────────────────────────────
fig = Figure(size = (1750, 1300), fontsize = 16)


Label(fig[0, 1:6],
      "SM band (9–15 h) pressure flux, with and without the heaving-pressure correction pη$sign_tag   (time mean $win_str)",
      fontsize = 20, font = :bold)


function map_axis(r, c, title)
    ax = Axis(fig[r, c], title = title, titlesize = 17,
              xlabel = "Longitude [°]", ylabel = "Latitude [°]",
              backgroundcolor = :gray80)
    limits!(ax, minlon, maxlon, minlat, maxlat)
    return ax
end


bathy!(ax) = contour!(ax, lon, lat, Hg; levels = [1000.0, 2000.0, 3000.0, 4000.0],
                      color = (:black, 0.45), linewidth = 0.7)


function flux_arrows!(ax, Fx, Fy, F)
    pos = Point2f[]; vec2 = Vec2f[]
    for i in (buf + 1 + QSTEP_X):QSTEP_X:(NX - buf), j in (buf + 1):QSTEP_Y:(NY - buf)
        u = Fx[i, j]; v = Fy[i, j]; m = F[i, j]
        if isfinite(u) && isfinite(v) && isfinite(m) && m > 0
            push!(pos,  Point2f(lon[i], lat[j]))
            push!(vec2, Vec2f(u, v))
        end
    end
    isempty(vec2) && return
    maxmag = maximum(norm, vec2)
    target = 5f0 * Float32(min(step(lon), step(lat)))
    scale  = maxmag == 0 ? 1f0 : (target / maxmag) * Float32(ARROW_SCALEUP)
    arrows2d!(ax, pos, scale .* vec2; color = :black, shaftwidth = 1.5, tipwidth = 8, tiplength = 8)
end


# Row 1 — flux
ax = map_axis(1, 1, "|F|  no correction   ⟨u′p′⟩")
hm = heatmap!(ax, lon, lat, magO; colorrange = (0, HEAT_CBAR_MAX), colormap = :Spectral_9)
bathy!(ax); flux_arrows!(ax, Fxo, Fyo, magO)
Colorbar(fig[1, 2], hm, label = "kW/m")


ax = map_axis(1, 3, "|F|  with correction   ⟨u′(p′ − pη)⟩")
hm = heatmap!(ax, lon, lat, magC; colorrange = (0, HEAT_CBAR_MAX), colormap = :Spectral_9)
bathy!(ax); flux_arrows!(ax, Fxc, Fyc, magC)
Colorbar(fig[1, 4], hm, label = "kW/m")


ax = map_axis(1, 5, @sprintf("Δ|F| (with − no)\nmean |⟨u′pη⟩| = %.1f %% of mean |F|", pct_flux))
m  = q99(dmag)
hm = heatmap!(ax, lon, lat, dmag; colorrange = (-m, m), colormap = :bwr)
bathy!(ax)
Colorbar(fig[1, 6], hm, label = "kW/m")


# Row 2 — divergence
ax = map_axis(2, 1, "∇·F  no correction")
hm = heatmap!(ax, lon, lat, Do; colorrange = (-DIV_CBAR_MAX, DIV_CBAR_MAX), colormap = :bwr)
bathy!(ax)
Colorbar(fig[2, 2], hm, label = "W/m²")


ax = map_axis(2, 3, "∇·F  with correction")
hm = heatmap!(ax, lon, lat, Dc; colorrange = (-DIV_CBAR_MAX, DIV_CBAR_MAX), colormap = :bwr)
bathy!(ax)
Colorbar(fig[2, 4], hm, label = "W/m²")


ax = map_axis(2, 5, @sprintf("Δ(∇·F) (with − no)\nrms Δ = %.1f %% of rms ∇·F", pct_div))
m  = q99(dD)
hm = heatmap!(ax, lon, lat, dD; colorrange = (-m, m), colormap = :bwr)
bathy!(ax)
Colorbar(fig[2, 6], hm, label = "W/m²")


png_file = joinpath(FIGDIR, SIGN == "fixed" ? "Heave_test_flux_divergence_signfixed.png" :
                                               "Heave_test_flux_divergence.png")
save(png_file, fig)
display(fig)
println("Saved: $png_file")
