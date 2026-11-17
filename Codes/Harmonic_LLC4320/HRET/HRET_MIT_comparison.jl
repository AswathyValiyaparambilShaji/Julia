#=
compare_M2_IT_HRET.jl
-----------------------------------------------------------------------------
Compare the llc4320 M2 internal tide (Gaussian high-pass, M2_internal_tide.jl)
with the HRET14 altimetric M2 internal tide.


Convention (both fields):  eta(t) = A cos(ωt − g) = Re{Z e^{iωt}},  Z = A e^{−ig}
  model : Z_m = amp_it · exp(−i·pha_it)
  HRET  : A = hypot(c, s), g = atan(s, c)   ->   Z_h = c − i·s


How the four checks are handled
  1. Different lon/lat limits
       - HRET lon 0..360 -> −180..180, sorted; lat made increasing.
       - Both grids checked for uniform spacing and for whether they cover 360° of lon.
       - Overlap of the lat ranges is logged. HRET cells outside the model's lat range,
         or only PARTLY covered by model rows (at the model's N/S edge), are set to NaN.
  2. Different resolution (model 1/48° -> HRET 0.05°)
       - Each model point is assigned to the HRET cell that contains it (nearest centre).
       - The COMPLEX model amplitude is averaged over all model points in that cell
         (complex averaging: no 0/360 phase-wrap problem).
       - A cell gets a value only if at least MIN_OCEAN_FRAC of its model points are ocean
         (default 1.0 = every model point must be ocean; no land-contaminated cells).
       - The number of model points per HRET cell is logged.
  3. Land / NaN in either data set
       - Common mask M = (HRET valid) & (model valid) & (|lat| ≤ LATMAX)
                         & (depth ≥ DEPTH_MIN) & (HRET quality ok).
       - Model amplitude 0 and HRET amplitude 0 are treated as land.
       - BOTH fields are set to NaN outside M before any smoothing, statistics or figure,
         so an empty cell in one data set can never enter the error.
       - A table of how many cells were dropped for which reason is logged, and a map
         of the mask categories is saved.
  4. Metrics (area-weighted with cos(lat), since 0.05° cells shrink toward the poles)
       amplitude : area-weighted RMS amplitude, ratio, bias, correlation,
                   Shriver et al. (2012) % discrepancy of area-mean amplitude
       phase     : Δφ = φ_model − φ_HRET (wrapped ±180°, positive = model lags),
                   weighted median |Δφ| (weights cos(lat)·A_HRET), mean offset from the
                   complex correlation
       total     : Shriver et al. (2012) eq. (1)–(3)
                     total² = mean ½|Z_m − Z_h|²
                            = mean ½(A_m − A_h)²          (amplitude error²)
                            + mean A_m A_h (1 − cos Δφ)   (amplitude-weighted phase error²)
                   variance explained VE = 1 − Σ|ΔZ|² / Σ|Z_h|², complex correlation |C|
     SELF-TEST at start-up checks the metrics and the regridding on synthetic fields.
-----------------------------------------------------------------------------
=#


using Base.Threads, Statistics, Printf, Dates, CairoMakie, NCDatasets


# ============================ user settings ==================================
const MODELNC = "/home/aswathy/mnt/data/aswathy/MITgcm_NAS/Moorings/M2_internal_tide_L300km.nc"
const HRETNC  = "/home/aswathy/mnt/data/aswathy/HRET/HRET14_SSH_d1.nc"
const OUTDIR  = "/home/aswathy/mnt/data/aswathy/HRET/"


const LATMAX         = 60.0    # [deg] compare only |lat| ≤ LATMAX
const DEPTH_MIN      = 1500.0  # [m]   Shriver et al. (2012) used depth > 1500 m; 0 = keep all
const QUALITY_KEEP   = nothing # e.g. [0] after checking quality_level attributes; nothing = all
const MIN_OCEAN_FRAC = 1.0     # fraction of model points in a HRET cell that must be ocean
const AMIN_PHASE     = 0.5     # [cm] phase-difference map / median only where A_HRET ≥ this


# Optional: low-pass BOTH fields with the same Gaussian (removes scales < LAMBDA_SMOOTH),
# applied on the common mask. 50e3 + the 300 km high-pass ≈ Shriver's 50–400 km band. 0 = off.
const LAMBDA_SMOOTH = 0.0
const GFILE = joinpath(@__DIR__, "..", "..", "functions", "GaussianFilter2D.jl")


const F_IMG   = 2              # global maps: 2x2 block average of the 0.05° grid
const IT_MAX  = 4.8            # [cm]
const DA_MAX  = 3.0            # [cm]
const LAND_COLOR = :gray55


const REGIONS = [               # (name, lon_min, lon_max, lat_min, lat_max)
    ("Hawaii",        -165.0, -150.0, 15.0, 30.0),
    ("Luzon_Strait",   114.0,  128.0, 15.0, 25.0),
    ("Amazon_shelf",   -55.0,  -40.0,  0.0, 12.0),
    ("Tasman_Sea",     145.0,  170.0, -50.0, -30.0),
]
# ==============================================================================


LAMBDA_SMOOTH > 0 && include(GFILE)
const R_EARTH = 6371e3
const MIN_PER_DEG = 12.4206 * 60 / 360          # 1° of M2 phase = 2.07 min
mkpath(OUTDIR)
const LOGIO = open(joinpath(OUTDIR, "compare_M2_IT_HRET.log"), "w")
function logmsg(parts...)
    line = string(Dates.format(now(), "HH:MM:SS"), "  ", parts...)
    println(LOGIO, line); flush(LOGIO); println(stdout, line)
end


wrap180(d) = mod(d + 180, 360) - 180
isnanc(z) = isnan(real(z)) || isnan(imag(z))
const CNaN = ComplexF32(NaN32, NaN32)
phase_deg(z) = isnanc(z) ? NaN32 : Float32(mod(-rad2deg(angle(z)), 360))
# Δφ = φ_m − φ_h ;  Z_h·conj(Z_m) = A_h A_m e^{i(φ_m − φ_h)}
dphase_deg(zm, zh) = (isnanc(zm) || isnanc(zh)) ? NaN32 : Float32(rad2deg(angle(zh * conj(zm))))


# ----------------------------------------------------------------------------
# grid checks and regridding
# ----------------------------------------------------------------------------
"Return (uniform?, spacing, covers 360° of lon?) for a coordinate vector."
function gridinfo(v; islon = false)
    d = diff(v); dm = mean(d)
    uniform = maximum(abs.(d .- dm)) < 1e-3 * abs(dm)
    periodic = islon && abs(length(v) * dm - 360) < 0.5 * abs(dm)
    return uniform, dm, periodic
end


"""
Average the complex model field (and depth) onto the HRET cells.
Each model point goes to the HRET cell whose centre is nearest (= the cell that contains it).
A cell gets a value only if ≥ minfrac of its model points are ocean, and only if the cell
lies completely inside the model's latitude range. Returns (Z, depth, n_model_points).
"""
function bin_to_grid(Z, D, lonm, latm, lonh, lath; minfrac = 1.0, periodic = true)
    nh1, nh2 = length(lonh), length(lath)
    dl, dp = lonh[2] - lonh[1], lath[2] - lath[1]
    ih = zeros(Int, length(lonm))
    for (i, x) in enumerate(lonm)
        k = round(Int, (x - lonh[1]) / dl)
        ih[i] = periodic ? mod(k, nh1) + 1 : (0 <= k < nh1 ? k + 1 : 0)   # 0 = outside
    end
    jh = [round(Int, (y - lath[1]) / dp) + 1 for y in latm]
    # HRET rows only partly covered by model rows (model N/S edge) are not used
    latlo = latm[1]   - (latm[2]   - latm[1])     / 2
    lathi = latm[end] + (latm[end] - latm[end-1]) / 2
    rowok = [(lath[k] - dp / 2 >= latlo - 1e-9) && (lath[k] + dp / 2 <= lathi + 1e-9) for k in 1:nh2]
    rows = [Int[] for _ in 1:nh2]
    for (j, k) in enumerate(jh); (1 <= k <= nh2 && rowok[k]) && push!(rows[k], j); end


    out  = fill(CNaN, nh1, nh2)
    Dout = fill(NaN32, nh1, nh2)
    Nout = zeros(Int32, nh1, nh2)
    @threads for k in 1:nh2
        isempty(rows[k]) && continue
        s = zeros(ComplexF64, nh1); sd = zeros(nh1); n = zeros(Int, nh1); tot = zeros(Int, nh1)
        for j in rows[k], i in eachindex(ih)
            m = ih[i]; m == 0 && continue
            tot[m] += 1
            z = Z[i, j]; isnanc(z) && continue
            s[m] += z; n[m] += 1
            D === nothing || (sd[m] += D[i, j])
        end
        for m in 1:nh1
            Nout[m, k] = tot[m]
            if n[m] > 0 && n[m] >= minfrac * tot[m] - 1e-9
                out[m, k] = ComplexF32(s[m] / n[m])
                Dout[m, k] = D === nothing ? NaN32 : Float32(sd[m] / n[m])
            end
        end
    end
    return out, Dout, Nout
end


"NaN-aware f×f block mean of a complex field (block kept if ≥ half valid). Figures only."
function blockc(Z::AbstractMatrix{T}, f) where {T}
    f == 1 && return Z
    n1, n2 = size(Z) .÷ f
    out = fill(T(NaN, NaN), n1, n2)
    @threads for J in 1:n2
        for I in 1:n1
            s = zero(T); w = 0
            for j in (J-1)*f+1:J*f, i in (I-1)*f+1:I*f
                z = Z[i, j]; isnanc(z) && continue
                s += z; w += 1
            end
            2w >= f * f && (out[I, J] = s / w)
        end
    end
    return out
end
blockv(v, f) = f == 1 ? v : [mean(v[(k-1)*f+1:k*f]) for k in 1:length(v)÷f]


# ----------------------------------------------------------------------------
# metrics (area-weighted)
# ----------------------------------------------------------------------------
wmean(x, w) = sum(w .* x) / sum(w)
function wcor(x, y, w)
    mx, my = wmean(x, w), wmean(y, w)
    return wmean((x .- mx) .* (y .- my), w) / sqrt(wmean((x .- mx) .^ 2, w) * wmean((y .- my) .^ 2, w))
end
function wmedian(x, w)
    p = sortperm(x); cw = cumsum(w[p])
    return x[p[searchsortedfirst(cw, cw[end] / 2)]]
end


"""
Comparison statistics for paired complex vectors (model zm, HRET zh) with area weights w.
`strong` selects points used for the median |Δφ|. Results in cm / deg.
"""
function compstats(zm32, zh32, w, strong)
    zm, zh, w = ComplexF64.(zm32), ComplexF64.(zh32), Float64.(w)
    all(isfinite, real.(zm)) && all(isfinite, real.(zh)) && all(isfinite, imag.(zm)) && all(isfinite, imag.(zh)) ||
        error("compstats received NaN: the common mask was not applied")
    am, ah = abs.(zm), abs.(zh)
    dφr = angle.(zh .* conj.(zm))                               # φ_m − φ_h [rad]
    C   = sum(w .* zm .* conj.(zh)) / sqrt(sum(w .* abs2.(zm)) * sum(w .* abs2.(zh)))
    dz2 = abs2.(zm .- zh)
    mse_tot = wmean(0.5 .* dz2, w)                              # Shriver eq. (1)
    mse_amp = wmean(0.5 .* (am .- ah) .^ 2, w)                  # eq. (3), 1st term
    mse_pha = wmean(am .* ah .* (1 .- cos.(dφr)), w)            # eq. (3), 2nd term
    closure = abs(mse_tot - mse_amp - mse_pha) / max(mse_tot, eps())
    closure < 1e-6 || logmsg(@sprintf("  WARNING: eq.(3) does not close (rel. error %.1e)", closure))
    wa = w[strong] .* ah[strong]
    return (N = length(zm), Nphase = count(strong),
            rms_m = 100sqrt(wmean(abs2.(zm), w)), rms_h = 100sqrt(wmean(abs2.(zh), w)),
            ratio = sqrt(wmean(abs2.(zm), w) / wmean(abs2.(zh), w)),
            mean_m = 100wmean(am, w), mean_h = 100wmean(ah, w),
            bias = 100wmean(am .- ah, w),
            pct_disc = 100abs(wmean(am, w) - wmean(ah, w)) / wmean(ah, w),   # Shriver Table 2
            amp_cor = wcor(am, ah, w),
            cc = abs(C),
            offset = rad2deg(angle(conj(C))),                    # weighted mean φ_m − φ_h
            med_dphi = isempty(wa) ? NaN : wmedian(abs.(rad2deg.(dφr[strong])), wa),
            err_tot = 100sqrt(mse_tot),
            err_amp = 100sqrt(mse_amp),
            err_pha = 100sqrt(mse_pha),
            ve = 1 - sum(w .* dz2) / sum(w .* abs2.(zh)))
end


function logstats(name, st)
    logmsg(@sprintf("%-14s N=%9d  area-mean amp model %.3f / HRET %.3f cm (discrepancy %.0f %%), RMS amp %.3f / %.3f (ratio %.2f), r=%.2f",
                    name, st.N, st.mean_m, st.mean_h, st.pct_disc, st.rms_m, st.rms_h, st.ratio, st.amp_cor))
    logmsg(@sprintf("%-14s phase: mean offset %+.1f° (%+.1f min), weighted median |Δφ| %.1f° (N=%d, A_HRET ≥ %.1f cm)",
                    "", st.offset, st.offset * MIN_PER_DEG, st.med_dphi, st.Nphase, AMIN_PHASE))
    logmsg(@sprintf("%-14s error (Shriver eq.3): total %.3f cm = sqrt(amp %.3f² + amp-weighted phase %.3f²);  |C| = %.2f, VE = %.2f",
                    "", st.err_tot, st.err_amp, st.err_pha, st.cc, st.ve))
end


# ----------------------------------------------------------------------------
# self-test on synthetic data (runs in a second)
# ----------------------------------------------------------------------------
function selftest()
    logmsg("SELF-TEST")
    ok(c, msg) = (c || error("self-test failed: $msg"); logmsg("  ok  ", msg))
    n = 1000; w = ones(n); strong = trues(n)
    A = 0.01 .* (1 .+ rand(n)); g = 2π .* rand(n); zh = ComplexF64.(A .* cis.(-g))
    s = compstats(zh, zh, w, strong)
    ok(s.err_tot < 1e-9 && abs(s.ve - 1) < 1e-9 && abs(s.cc - 1) < 1e-9, "identical fields: zero error, VE = 1, |C| = 1")
    s = compstats(zh .* cis(-deg2rad(30)), zh, w, strong)        # model phase lag +30°
    ok(abs(s.offset - 30) < 1e-6 && s.err_amp < 1e-9 && abs(s.med_dphi - 30) < 1e-6,
       "pure +30° phase lag: offset = +30°, amplitude error = 0")
    ok(abs(s.err_pha - 100sqrt(mean(A .^ 2) * (1 - cosd(30)))) < 1e-9, "phase error = sqrt(mean A²(1−cos30°))")
    s = compstats(1.2 .* zh, zh, w, strong)
    ok(s.err_pha < 1e-9 && abs(s.ratio - 1.2) < 1e-9 && abs(s.pct_disc - 20) < 1e-6,
       "pure 20 % amplitude excess: phase error = 0, ratio 1.2, discrepancy 20 %")
    # regridding: constant field, one land point in a cell, cell beyond model lat range
    lonm = collect(-180 + 1/96 : 1/48 : 180); latm = collect(-10 + 1/96 : 1/48 : 10)
    lonh = collect(-180 + 0.025 : 0.05 : 180); lath = collect(-12 + 0.025 : 0.05 : 12)
    Zm = fill(ComplexF32(0.01, -0.02), length(lonm), length(latm))
    i0 = findfirst(x -> abs(x - 0.01) < 0.011, lonm); j0 = findfirst(y -> abs(y - 0.01) < 0.011, latm)
    Zm[i0, j0] = CNaN
    Zb, _, Nb = bin_to_grid(Zm, nothing, lonm, latm, lonh, lath; minfrac = 1.0, periodic = true)
    valid = .!isnanc.(Zb)
    ok(all(Zb[valid] .≈ ComplexF32(0.01, -0.02)), "regrid preserves a constant complex field")
    ih = round(Int, (lonm[i0] - lonh[1]) / 0.05) + 1; jh = round(Int, (latm[j0] - lath[1]) / 0.05) + 1
    ok(isnanc(Zb[ih, jh]), "cell containing a land point is NaN with MIN_OCEAN_FRAC = 1")
    ok(all(isnanc.(Zb[:, abs.(lath) .> 10])), "cells outside the model lat range are NaN")
    ok(minimum(Nb[valid]) >= 4 && maximum(Nb[valid]) <= 9, "4–9 model points per 0.05° cell")
end


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
function main()
    t0 = time()
    selftest()


    # --- 1. HRET --------------------------------------------------------------
    logmsg("STEP 1  reading HRET ", HRETNC)
    dh = NCDataset(HRETNC)
    lon0 = Float64.(dh["lon"][:]); lath = Float64.(dh["lat"][:])
    c = Float32.(coalesce.(dh["M2c"][:, :], NaN))
    s = Float32.(coalesce.(dh["M2s"][:, :], NaN))
    q = haskey(dh, "quality_level") ? dh["quality_level"][:, :] : nothing
    q === nothing || logmsg("  quality_level attributes: ", dh["quality_level"].attrib,
                            "  values: ", sort(unique(skipmissing(q))))
    close(dh)
    size(c) == (length(lon0), length(lath)) || error("HRET M2c is not (lon, lat); size $(size(c))")


    idx  = sortperm(wrap180.(lon0))
    lonh = wrap180.(lon0)[idx]
    flip = lath[2] < lath[1]
    flip && (lath = reverse(lath))
    reorder(A) = (B = A[idx, :]; flip ? B[:, end:-1:1] : B)
    c, s = reorder(c), reorder(s)


    Zh = ComplexF32.(c, -s)                                  # = A e^{−ig}, g = atan(s, c)
    Zh[(hypot.(c, s) .== 0) .| .!isfinite.(c) .| .!isfinite.(s)] .= CNaN
    qok = trues(size(Zh))
    if QUALITY_KEEP !== nothing && q !== nothing
        qok = reorder([!ismissing(v) && v in QUALITY_KEEP for v in q])
    end
    c = s = q = nothing


    # --- 2. model ---------------------------------------------------------------
    logmsg("STEP 2  reading model ", MODELNC)
    dm = NCDataset(MODELNC)
    lonm = Float64.(dm["lon"][:]); latm = Float64.(dm["lat"][:])
    Am = coalesce.(dm["amp_it"][:, :], NaN32)
    Pm = coalesce.(dm["pha_it"][:, :], NaN32)
    Zfull = ComplexF32.(Am .* cis.(-deg2rad.(Pm)))
    Zfull[(Am .== 0) .| .!isfinite.(Am) .| .!isfinite.(Pm)] .= CNaN   # land / missing
    Am = Pm = nothing
    Dfull = haskey(dm, "depth") ? Float32.(coalesce.(dm["depth"][:, :], 0f0)) : nothing
    close(dm); GC.gc()


    # --- CHECK 1: coordinate ranges and spacing --------------------------------------
    logmsg("CHECK 1  coordinate limits")
    all(diff(lonm) .> 0) && all(diff(latm) .> 0) || error("model lon/lat not increasing")
    uh, dlh, perh = gridinfo(lonh; islon = true); uph, dph, _ = gridinfo(lath)
    um, dlm, perm = gridinfo(lonm; islon = true)
    logmsg(@sprintf("  HRET : lon %.4f .. %.4f (Δ %.4f°, uniform %s, full 360° %s), lat %.4f .. %.4f (Δ %.4f°, uniform %s)",
                    lonh[1], lonh[end], dlh, uh, perh, lath[1], lath[end], dph, uph))
    logmsg(@sprintf("  model: lon %.4f .. %.4f (Δ %.5f°, uniform %s, full 360° %s), lat %.4f .. %.4f (Δlat %.5f..%.5f°, not uniform: OK)",
                    lonm[1], lonm[end], dlm, um, perm, latm[1], latm[end], extrema(diff(latm))...))
    uh && uph || error("HRET grid is not uniform; nearest-cell assignment needs a uniform target grid")
    perh || logmsg("  HRET does not cover 360° of lon -> no wrap; model points outside HRET lon range dropped")
    perm || logmsg("  WARNING: model does not cover 360° of lon")
    latlo, lathi = max(lath[1], latm[1], -LATMAX), min(lath[end], latm[end], LATMAX)
    logmsg(@sprintf("  common latitude band used: %.3f .. %.3f", latlo, lathi))
    dlh / dlm < 1 && logmsg("  WARNING: HRET grid is finer than the model grid; bin averaging is not appropriate")


    # --- CHECK 2: regrid model -> HRET grid -------------------------------------------
    logmsg(@sprintf("CHECK 2  bin-averaging complex model Z_it onto HRET cells (MIN_OCEAN_FRAC = %.2f)", MIN_OCEAN_FRAC))
    Zm, Dh, Nm = bin_to_grid(Zfull, Dfull, lonm, latm, lonh, lath; minfrac = MIN_OCEAN_FRAC, periodic = perh)
    Zfull = Dfull = nothing; GC.gc()
    used = Nm .> 0
    logmsg(@sprintf("  model points per HRET cell: min %d, mean %.2f, max %d (expected ≈ (%.4f/%.5f)² = %.1f at the equator)",
                    minimum(Nm[used]), mean(Nm[used]), maximum(Nm[used]), dlh, dlm, (dlh / dlm)^2))


    # --- CHECK 3: common mask -----------------------------------------------------------
    logmsg("CHECK 3  common land / NaN mask")
    nh1, nh2 = size(Zh)
    latok  = repeat(reshape(abs.(lath) .<= LATMAX, 1, :), nh1, 1)
    vh, vm = .!isnanc.(Zh), .!isnanc.(Zm)
    deepok = (DEPTH_MIN <= 0 || all(isnan, Dh)) ? trues(size(Zh)) : (Dh .>= DEPTH_MIN)
    DEPTH_MIN > 0 && all(isnan, Dh) &&
        logmsg("  WARNING: no 'depth' in the model file -> depth mask NOT applied (shelves included)")
    M = vh .& vm .& latok .& deepok .& qok
    nb = count(latok)
    logmsg(@sprintf("  cells with |lat| ≤ %.0f: %d", LATMAX, nb))
    logmsg(@sprintf("    both valid               %9d (%.1f %%)", count(vh .& vm .& latok), 100count(vh .& vm .& latok) / nb))
    logmsg(@sprintf("    HRET only (model land/NaN) %7d -> excluded", count(vh .& .!vm .& latok)))
    logmsg(@sprintf("    model only (HRET land/NaN) %7d -> excluded", count(.!vh .& vm .& latok)))
    logmsg(@sprintf("    neither                  %9d -> excluded", count(.!vh .& .!vm .& latok)))
    logmsg(@sprintf("    both valid but depth < %.0f m %6d -> excluded", DEPTH_MIN, count(vh .& vm .& latok .& .!deepok)))
    logmsg(@sprintf("    both valid but HRET quality  %6d -> excluded", count(vh .& vm .& latok .& deepok .& .!qok)))
    logmsg(@sprintf("  USED in comparison         %9d", count(M)))
    count(M) > 0 || error("no common valid points")


    # mask-category map (subsampled; categories cannot be averaged)
    cat = fill(NaN32, nh1, nh2)
    cat[.!vh .& .!vm] .= 4; cat[vh .& .!vm] .= 2; cat[.!vh .& vm] .= 3
    cat[vh .& vm .& .!(deepok .& qok)] .= 1; cat[M] .= 0; cat[.!latok] .= NaN32
    sub = 1:F_IMG:nh1, 1:F_IMG:nh2
    fig = Figure(size = (1500, 700), fontsize = 18)
    a = Axis(fig[1, 1]; title = "Comparison mask", limits = (-180, 180, -LATMAX, LATMAX), xticks = -180:60:180)
    cols = [:seagreen, :gold, :orangered, :royalblue, :gray70]
    h = heatmap!(a, lonh[sub[1]], lath[sub[2]], cat[sub...]; colormap = cgrad(cols, 5, categorical = true),
                 colorrange = (-0.5, 4.5), nan_color = :white, rasterize = true)
    Colorbar(fig[1, 2], h; ticks = (0:4, ["used", "shallow / quality", "HRET only", "model only", "both land/NaN"]))
    display(fig)
    save(joinpath(OUTDIR, "M2_IT_comparison_mask.png"), fig; px_per_unit = 2)


    # enforce the mask on BOTH fields: nothing outside M is used anywhere below
    Zm[.!M] .= CNaN; Zh[.!M] .= CNaN


    # optional matched smoothing (on the common mask only)
    if LAMBDA_SMOOTH > 0
        σs = sigma_from_cutoff(LAMBDA_SMOOTH)
        dxh = R_EARTH .* cosd.(lath) .* deg2rad(dlh); yh = R_EARTH .* deg2rad.(lath)
        logmsg(@sprintf("  Gaussian low-pass of both fields on the common mask, cutoff %.0f km (σ = %.1f km)",
                        LAMBDA_SMOOTH / 1e3, σs / 1e3))
        Zm = gaussfilt2d(Zm, M, dxh, yh, σs; truncate = 4.0, periodic_x = perh)
        Zh = gaussfilt2d(Zh, M, dxh, yh, σs; truncate = 4.0, periodic_x = perh)
        Zm[.!M] .= CNaN; Zh[.!M] .= CNaN
    end


    # convention check: does flipping the sign of M2s correlate better?
    zmv, zhv = ComplexF64.(Zm[M]), ComplexF64.(Zh[M])
    abs(sum(zmv .* zhv)) > abs(sum(zmv .* conj.(zhv))) &&
        logmsg("  WARNING: correlation is higher with the sign of M2s flipped -> check HRET phase convention")


    # --- CHECK 4: statistics -------------------------------------------------------------
    logmsg("CHECK 4  statistics (area-weighted with cos(lat))")
    W = repeat(reshape(Float32.(cosd.(lath)), 1, :), nh1, 1)
    strongall = M .& (100 .* abs.(Zh) .>= AMIN_PHASE)
    rows = Tuple{String, NamedTuple}[]
    st = compstats(Zm[M], Zh[M], W[M], strongall[M])
    logstats("Global", st); push!(rows, ("Global", st))
    for (name, x0, x1, y0, y1) in REGIONS
        R = M .& ((x0 .<= lonh .<= x1) .& (y0 .<= lath' .<= y1))
        count(R) < 100 && (logmsg("  skip ", name, " (", count(R), " common points)"); continue)
        st = compstats(Zm[R], Zh[R], W[R], strongall[R])
        logstats(name, st); push!(rows, (name, st))
    end
    open(joinpath(OUTDIR, "compare_M2_IT_HRET_stats.csv"), "w") do io
        println(io, "region,N,Nphase,mean_amp_model_cm,mean_amp_hret_cm,pct_discrepancy,rms_model_cm,rms_hret_cm,ratio,bias_cm,amp_cor,complex_cor,phase_offset_deg,median_abs_dphi_deg,total_err_cm,amp_err_cm,phase_err_cm,var_explained")
        for (n, s) in rows
            @printf(io, "%s,%d,%d,%.4f,%.4f,%.1f,%.4f,%.4f,%.3f,%.4f,%.3f,%.3f,%.2f,%.2f,%.4f,%.4f,%.4f,%.3f\n",
                    n, s.N, s.Nphase, s.mean_m, s.mean_h, s.pct_disc, s.rms_m, s.rms_h, s.ratio, s.bias,
                    s.amp_cor, s.cc, s.offset, s.med_dphi, s.err_tot, s.err_amp, s.err_pha, s.ve)
        end
    end


    # --- figures (only masked fields are used) ------------------------------------------
    logmsg("FIGURES")
    Zmb, Zhb = blockc(Zm, F_IMG), blockc(Zh, F_IMG)
    lx, ly = blockv(lonh, F_IMG), blockv(lath, F_IMG)
    Amb, Ahb = 100 .* abs.(Zmb), 100 .* abs.(Zhb)
    strong_b = Ahb .>= AMIN_PHASE
    axkw = (limits = (-180, 180, -LATMAX, LATMAX), xticks = -180:60:180, yticks = -60:30:60, ylabel = "Latitude (°)")
    hmkw = (nan_color = LAND_COLOR, rasterize = true)
    mclip = cgrad(:magma)[end]


    fig = Figure(size = (1500, 1700), fontsize = 18)
    a = Axis(fig[1, 1]; title = "Model (llc4320, on HRET grid) M2 IT amplitude", axkw...)
    h = heatmap!(a, lx, ly, Amb; colormap = :magma, colorrange = (0, IT_MAX), highclip = mclip, hmkw...)
    Colorbar(fig[1, 2], h; label = "cm")
    a = Axis(fig[2, 1]; title = "HRET14 M2 IT amplitude", axkw...)
    h = heatmap!(a, lx, ly, Ahb; colormap = :magma, colorrange = (0, IT_MAX), highclip = mclip, hmkw...)
    Colorbar(fig[2, 2], h; label = "cm")
    a = Axis(fig[3, 1]; title = "Amplitude difference, model − HRET", xlabel = "Longitude (°)", axkw...)
    h = heatmap!(a, lx, ly, Amb .- Ahb; colormap = :balance, colorrange = (-DA_MAX, DA_MAX), hmkw...)
    Colorbar(fig[3, 2], h; label = "cm")
    display(fig)
    save(joinpath(OUTDIR, "M2_IT_amp_model_vs_HRET.png"), fig; px_per_unit = 2)


    fig = Figure(size = (1500, 1700), fontsize = 18)
    for (k, (Z, ttl)) in enumerate(((Zmb, "Model M2 IT Greenwich phase"), (Zhb, "HRET14 M2 IT Greenwich phase")))
        a = Axis(fig[k, 1]; title = @sprintf("%s (A_HRET ≥ %.1f cm)", ttl, AMIN_PHASE), axkw...)
        h = heatmap!(a, lx, ly, ifelse.(strong_b, phase_deg.(Z), NaN32); colormap = :twilight, colorrange = (0, 360), hmkw...)
        Colorbar(fig[k, 2], h; label = "°", ticks = 0:60:360)
    end
    a = Axis(fig[3, 1]; title = "Phase difference φ_model − φ_HRET (positive = model lags)", xlabel = "Longitude (°)", axkw...)
    h = heatmap!(a, lx, ly, ifelse.(strong_b, dphase_deg.(Zmb, Zhb), NaN32); colormap = :vikO, colorrange = (-180, 180), hmkw...)
    Colorbar(fig[3, 2], h; label = "°", ticks = -180:60:180)
    display(fig)
    save(joinpath(OUTDIR, "M2_IT_phase_model_vs_HRET.png"), fig; px_per_unit = 2)


    # Shriver et al. (2012) Fig. 4 style error split
    Ams, Ahs = abs.(Zmb), abs.(Zhb)
    E_tot = 100 .* sqrt.(0.5 .* abs2.(Zmb .- Zhb))
    E_amp = 100 .* sqrt.(0.5 .* (Ams .- Ahs) .^ 2)
    E_pha = 100 .* sqrt.(max.(Ams .* Ahs .* (1 .- cos.(angle.(Zhb .* conj.(Zmb)))), 0))
    fig = Figure(size = (1500, 1700), fontsize = 18)
    for (k, (E, ttl)) in enumerate(((E_tot, "Total error  sqrt(½|Z_m − Z_h|²)"),
                                    (E_amp, "Amplitude error  sqrt(½(A_m − A_h)²)"),
                                    (E_pha, "Amplitude-weighted phase error  sqrt(A_m A_h (1 − cos Δφ))")))
        a = Axis(fig[k, 1]; title = ttl, xlabel = k == 3 ? "Longitude (°)" : "", axkw...)
        h = heatmap!(a, lx, ly, E; colormap = :magma, colorrange = (0, IT_MAX / 2), highclip = mclip, hmkw...)
        Colorbar(fig[k, 2], h; label = "cm")
    end
    display(fig)
    save(joinpath(OUTDIR, "M2_IT_Shriver_error_split.png"), fig; px_per_unit = 2)


    # amplitude density scatter + phase-difference histogram (common points only)
    am, ah = 100 .* abs.(Zm[M]), 100 .* abs.(Zh[M])
    nbin = 120; edges = range(0, IT_MAX, length = nbin + 1)
    H = zeros(nbin, nbin)
    for (x, y) in zip(ah, am)
        i = searchsortedlast(edges, x); j = searchsortedlast(edges, y)
        (1 <= i <= nbin && 1 <= j <= nbin) && (H[i, j] += 1)
    end
    ks = findall(strongall)
    dφ = [dphase_deg(Zm[k], Zh[k]) for k in ks]
    fig = Figure(size = (1400, 620), fontsize = 18)
    a = Axis(fig[1, 1]; xlabel = "HRET amplitude (cm)", ylabel = "Model amplitude (cm)", title = "Amplitude (point density)", aspect = 1)
    h = heatmap!(a, edges, edges, ifelse.(H .> 0, log10.(H), NaN); colormap = :viridis)
    lines!(a, [0, IT_MAX], [0, IT_MAX]; color = :red, linestyle = :dash)
    Colorbar(fig[1, 2], h; label = "log₁₀ count")
    a = Axis(fig[1, 3]; xlabel = "φ_model − φ_HRET (°)", ylabel = "weighted fraction",
             title = @sprintf("Phase difference (A_HRET ≥ %.1f cm)", AMIN_PHASE), xticks = -180:60:180)
    hist!(a, dφ; bins = -180:5:180, weights = W[ks] .* abs.(Zh[ks]), normalization = :probability, color = :steelblue)
    vlines!(a, [0]; color = :black)
    display(fig)
    save(joinpath(OUTDIR, "M2_IT_scatter_hist_model_vs_HRET.png"), fig; px_per_unit = 2)

        # ============================================================================
    # SECTION: Shriver et al. (2012) eq. (3) error decomposition, M2 internal tide
    #
    #   MSE = ½ |A_m e^{iφ_m} − A_h e^{iφ_h}|²                              eq. (1)
    #       = ½ (A_m − A_h)²  +  A_m A_h [1 − cos(φ_m − φ_h)]               eq. (3)
    #         └ amplitude ──┘    └── amplitude-weighted phase ──┘
    #   m = model (on HRET grid), h = HRET14.
    #   Figure: (a) √MSE  (b) √MSE_amplitude  (c) √MSE_phase   [cm], one colour bar.
    #   Global values: sqrt of cos(lat)-weighted mean over the common mask (Shriver Table 1).
    # ============================================================================
    # ---- inputs: change only these names if yours differ ----
    s3_Zm   = Zm          # model complex amplitude [m], HRET grid (lon x lat)
    s3_Zh   = Zh          # HRET  complex amplitude [m], same grid
    s3_mask = M           # true = valid in BOTH fields (land/NaN in either = false)
    s3_lon  = lonh        # HRET lon vector (−180..180, increasing)
    s3_lat  = lath        # HRET lat vector (increasing)
    s3_out  = joinpath(OUTDIR, "M2_IT_Shriver_eq3_errors.png")
    s3_fimg = 2           # display: f×f block mean of MSE terms (1 = full resolution)
    s3_emax = 2.0         # [cm] colour limit
    s3_latmax = 60.0      # [deg] map latitude limit
    # ---------------------------------------------------------


    s3_zm = ComplexF64.(s3_Zm); s3_zh = ComplexF64.(s3_Zh)
    s3_zm[.!s3_mask] .= NaN; s3_zh[.!s3_mask] .= NaN          # only common cells enter


    s3_Am, s3_Ah = abs.(s3_zm), abs.(s3_zh)
    s3_tot = 0.5 .* abs2.(s3_zm .- s3_zh)                              # eq. (1)
    s3_amp = 0.5 .* (s3_Am .- s3_Ah) .^ 2                              # eq. (3), term 1
    s3_pha = s3_Am .* s3_Ah .* (1 .- cos.(angle.(s3_zh .* conj.(s3_zm))))   # eq. (3), term 2


    # check eq. (3) closes cell by cell
    s3_res = maximum(abs.(s3_tot[s3_mask] .- s3_amp[s3_mask] .- s3_pha[s3_mask])) / maximum(s3_tot[s3_mask])
    println(@sprintf("eq. (3) closure: max |tot − amp − pha| / max tot = %.1e", s3_res))


    # global errors, cos(lat)-weighted
    s3_w = repeat(reshape(cosd.(s3_lat), 1, :), length(s3_lon), 1)[s3_mask]
    s3_g(F) = 100sqrt(sum(s3_w .* F[s3_mask]) / sum(s3_w))
    s3_etot, s3_eamp, s3_epha = s3_g(s3_tot), s3_g(s3_amp), s3_g(s3_pha)
    println(@sprintf("Shriver eq.3 global: total %.3f cm, amplitude %.3f cm, phase %.3f cm (phase share of MSE %.0f %%)",
                     s3_etot, s3_eamp, s3_epha, 100s3_epha^2 / s3_etot^2))


    # NaN-aware block mean of a real field (block kept if ≥ half valid)
    function s3_block(F, f)
        f == 1 && return F
        n1, n2 = size(F) .÷ f
        out = fill(NaN, n1, n2)
        for J in 1:n2, I in 1:n1
            sm = 0.0; cn = 0
            for j in (J-1)*f+1:J*f, i in (I-1)*f+1:I*f
                v = F[i, j]; isnan(v) && continue
                sm += v; cn += 1
            end
            2cn >= f * f && (out[I, J] = sm / cn)
        end
        return out
    end
    s3_bv(v, f) = f == 1 ? v : [sum(v[(k-1)*f+1:k*f]) / f for k in 1:length(v)÷f]
    s3_lx, s3_ly = s3_bv(s3_lon, s3_fimg), s3_bv(s3_lat, s3_fimg)


    s3_fig = Figure(size = (1500, 1750), fontsize = 18)
    Label(s3_fig[0, 1:2], "M2 internal tide: llc4320 vs HRET14";
          fontsize = 22, font = :bold)
    s3_panels = ((s3_tot, @sprintf("(a) Total error     (global %.2f cm)", s3_etot)),
                 (s3_amp, @sprintf("(b) Amplitude error    (global %.2f cm)", s3_eamp)),
                 (s3_pha, @sprintf("(c) Amplitude-weighted phase error  (global %.2f cm)", s3_epha)))
    s3_hm = nothing
    for (k, (F, ttl)) in enumerate(s3_panels)
        ax = Axis(s3_fig[k, 1]; title = ttl, ylabel = "Latitude (°)", xlabel = k == 3 ? "Longitude (°)" : "",
                  limits = (-180, 180, -s3_latmax, s3_latmax), xticks = -180:60:180, yticks = -60:30:60)
        s3_hm = heatmap!(ax, s3_lx, s3_ly, 100 .* sqrt.(s3_block(F, s3_fimg)); colormap = :turbo,
                         colorrange = (0, s3_emax), highclip = cgrad(:turbo)[end],
                         nan_color = :gray55, rasterize = true)
    end
    Colorbar(s3_fig[1:3, 2], s3_hm; label = "Error (cm)")
    save(s3_out, s3_fig; px_per_unit = 2)
    display(s3_fig)
    println("saved ", s3_out)
    s3_zm = s3_zh = s3_tot = s3_amp = s3_pha = nothing
    # --- end of Shriver eq. (3) section ------------------------------------------



    # regional maps (full 0.05° resolution, common mask)
    for (name, x0, x1, y0, y1) in REGIONS
        I = findall(v -> x0 <= v <= x1, lonh); J = findall(v -> y0 <= v <= y1, lath)
        (isempty(I) || isempty(J)) && continue
        I = I[1]:I[end]; J = J[1]:J[end]
        zm, zh = Zm[I, J], Zh[I, J]
        strong = 100 .* abs.(zh) .>= AMIN_PHASE
        fig = Figure(size = (1900, 1100), fontsize = 16)
        panels = (
            (100 .* abs.(zm), "Model amplitude (cm)", :magma, (0, IT_MAX)),
            (100 .* abs.(zh), "HRET amplitude (cm)", :magma, (0, IT_MAX)),
            (100 .* (abs.(zm) .- abs.(zh)), "Model − HRET amplitude (cm)", :balance, (-DA_MAX, DA_MAX)),
            (ifelse.(strong, phase_deg.(zm), NaN32), "Model phase (°)", :twilight, (0, 360)),
            (ifelse.(strong, phase_deg.(zh), NaN32), "HRET phase (°)", :twilight, (0, 360)),
            (ifelse.(strong, dphase_deg.(zm, zh), NaN32), "φ_model − φ_HRET (°)", :vikO, (-180, 180)))
        for (k, (F, ttl, cm, cr)) in enumerate(panels)
            r, col = (k - 1) ÷ 3 + 1, 2((k - 1) % 3) + 1
            a = Axis(fig[r, col]; title = "$name: $ttl", aspect = DataAspect())
            h = heatmap!(a, lonh[I], lath[J], F; colormap = cm, colorrange = cr, hmkw...)
            Colorbar(fig[r, col + 1], h)
        end
        save(joinpath(OUTDIR, "M2_IT_$(name)_model_vs_HRET.png"), fig; px_per_unit = 2)
    end


    logmsg(@sprintf("FINISHED in %.1f min, peak memory %.1f GB", (time() - t0) / 60, Sys.maxrss() / 1e9))
end


main()
close(LOGIO)




