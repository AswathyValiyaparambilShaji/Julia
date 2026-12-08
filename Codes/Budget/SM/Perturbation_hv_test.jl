# Perturbation_hv_test.jl
#
# Test run of Perturbation_hv.jl (heaving-pressure correction of the SM-band
# pressure flux). The steps are the same as in Perturbation_hv.jl. Changes:
#   1. Output goes to a NEW folder  base2/Heave_test/{orig,peta,corr}/ .
#      (Perturbation_hv.jl writes xflux_corr/, which perturbation_phc.jl and
#       the Flux_plot*.jl scripts also use, so that folder is not touched.)
#   2. Three time-mean 3D fluxes are saved per tile, for x, y and z:
#        orig = <u′ p′>             no heaving correction
#        peta = <u′ pη>             heaving-pressure term (pη exactly as in Perturbation_hv.jl)
#        corr = <u′ (p′ − pη)>      = orig − peta  → the Perturbation_hv.jl result
#   3. Time mean over the filter-safe window 73:nt-72, the same window that
#      FlxDIv_sm.jl uses for the energy-budget flux divergence.
#   4. Runs HV_WORKERS tiles at a time (default 3) and skips tiles already done.
# Plot with Heave_test_plot.jl.


using DSP, MAT, Statistics, Printf, FilePathsBase, LinearAlgebra, TOML


include(joinpath(@__DIR__, "..", "..", "..", "functions", "FluxUtils.jl"))
using .FluxUtils: read_bin, bandpassfilter


config_file = get(ENV, "JULIA_CONFIG", joinpath(@__DIR__, "..", "..", "..", "config", "run_debug.toml"))
cfg = TOML.parsefile(config_file)
const base  = String(cfg["base_path"])
const base2 = String(cfg["base_path2"])
const OUT   = joinpath(base2, "Heave_test")
for part in ("orig", "peta", "corr")
    mkpath(joinpath(OUT, part))
end


const buf      = 3
const tx       = 47
const ty       = 66
const nx       = tx + 2*buf
const ny       = ty + 2*buf
const nz       = 88
const dto      = 144
const Tts      = 366192
const nt       = div(Tts, dto)
const hrs_3day = 72
const nt_avg   = div(nt, hrs_3day)
const tw       = (hrs_3day + 1):(nt - hrs_3day)     # filter-safe window (as FlxDIv_sm.jl)


const ρ0 = 999.8
const g  = 9.8


const DRF = vec(matread(joinpath(base, "hFacC", "thk90.mat"))["thk90"])[1:nz]


const T1     = 9.0
const T2     = 15.0
const delt   = 1.0
const N_filt = 4


read_f32(path, dims) = open(path, "r") do io
    Float64.(reshape(reinterpret(Float32, read(io, prod(dims)*sizeof(Float32))), dims))
end
read_f64(path, dims) = open(path, "r") do io
    Float64.(reshape(reinterpret(Float64, read(io, prod(dims)*sizeof(Float64))), dims))
end
write_f32(path, a) = open(path, "w") do io
    write(io, Float32.(a))
end
# time mean of a .* b over the window tw → (nx, ny, nz)
wmean(a, b) = dropdims(mean(view(a, :, :, :, tw) .* view(b, :, :, :, tw); dims=4); dims=4)
rmsw(a)     = sqrt(sum(abs2, view(a, :, :, :, tw)) / length(view(a, :, :, :, tw)))




function process_tile(xn, yn)


    suffix = @sprintf("%02dx%02d_%d", xn, yn, buf)
    if isfile(joinpath(OUT, "corr", "zflx_$suffix.bin"))     # last file written per tile
        println("Skip (already done): $suffix")
        return nothing
    end
    t0 = time()
    println("Processing tile: $suffix")


    # ── 1. Grid geometry ──────────────────────────────────────────────────
    hFacC   = read_bin(joinpath(base, "hFacC/hFacC_$suffix.bin"), (nx, ny, nz))
    DRFfull = hFacC .* reshape(DRF, 1, 1, nz)
    DRFfull[hFacC .== 0] .= 0.0


    H     = sum(DRFfull, dims=3)
    DRF4d = reshape(DRFfull, nx, ny, nz, 1)
    H_4d  = reshape(H, nx, ny, 1, 1)


    # za (nx,ny,nz): cell-centre depths, positive downward
    z_edge = cat(zeros(nx, ny, 1), cumsum(DRFfull, dims=3); dims=3)
    za     = 0.5 .* (z_edge[:, :, 1:end-1] .+ z_edge[:, :, 2:end])


    mask4D = repeat(reshape(hFacC .== 0, nx, ny, nz, 1), 1, 1, 1, nt)


    # ── 2. p′ = P − P_barotropic ──────────────────────────────────────────
    rhob = bandpassfilter(read_f64(joinpath(base, "Density", "rho_in_$suffix.bin"), (nx, ny, nz, nt)),
                          T1, T2, delt, N_filt, nt)
    GC.gc()


    pres = g .* cumsum(rhob .* DRF4d, dims=3)
    rhob = nothing
    pfz  = cat(zeros(nx, ny, 1, nt), pres; dims=3)
    pres = nothing
    pc   = @views 0.5 .* (pfz[:, :, 1:end-1, :] .+ pfz[:, :, 2:end, :])
    pfz  = nothing; GC.gc()


    pp = pc .- sum(pc .* DRF4d, dims=3) ./ H_4d
    pc = nothing
    pp[mask4D] .= 0.0
    GC.gc()


    # ── 3. Bandpass η (nx,ny,nt) ──────────────────────────────────────────
    eta = bandpassfilter(read_f32(joinpath(base, "Eta", "Eta_$suffix.bin"), (nx, ny, nt)),
                         T1, T2, delt, N_filt, nt)


    # ── 4. N²: 3-day blocks → cell centres → expand to hourly ────────────
    N2p = read_f32(joinpath(base, "3day_mean", "N2", "N2_3day_$suffix.bin"), (nx, ny, nz, nt_avg))


    N2a = zeros(Float64, nx, ny, nz+1, nt_avg)
    N2a[:, :, 1,    :] .= N2p[:, :, 1,      :]
    N2a[:, :, 2:nz, :] .= N2p[:, :, 1:nz-1, :]
    N2a[:, :, nz+1, :] .= N2p[:, :, nz-1,   :]
    N2p = nothing


    N2c = zeros(Float64, nx, ny, nz, nt_avg)
    for k in 1:nz
        N2c[:, :, k, :] .= 0.5 .* (N2a[:, :, k, :] .+ N2a[:, :, k+1, :])
    end
    N2a = nothing


    # clamp: must catch NaN explicitly — NaN < threshold = false in Julia
    N2thr = 1.0e-8
    N2c[isnan.(N2c) .| (N2c .< N2thr)] .= N2thr


    N2_4d = zeros(Float64, nx, ny, nz, nt)
    for b in 1:nt_avg
        ts = (b-1)*hrs_3day + 1
        te = min(b*hrs_3day, nt)
        N2_4d[:, :, :, ts:te] .= N2c[:, :, :, b:b]
    end
    N2c = nothing; GC.gc()


    # ── 5. ζbt = η(z+H)/H  [Eq. 5]   (+down convention: z+H = H − za) ────
    zbt = reshape(eta, nx, ny, 1, nt) .* (H_4d .- reshape(za, nx, ny, nz, 1)) ./ H_4d
    eta = nothing
    zbt[mask4D] .= 0.0


    # ── 6. pη = − ∫ρ0·N²·ζbt dz′  [Eq. 6]   (sign as in Perturbation_hv.jl) ─
    p_eta = .- cumsum(ρ0 .* N2_4d .* zbt .* DRF4d, dims=3)
    zbt = nothing; N2_4d = nothing
    p_eta[mask4D] .= 0.0
    GC.gc()


    @printf("  %s  rms p′ = %.3f Pa   rms pη = %.3f Pa   (all cells, window)\n",
            suffix, rmsw(pp), rmsw(p_eta))


    # ── 7–10. Baroclinic velocities and time-mean fluxes ─────────────────
    #   orig = <u′p′>,  peta = <u′pη>,  corr = orig − peta = <u′(p′ − pη)>
    for (c, d) in (("u", "x"), ("v", "y"), ("w", "z"))
        f  = read_f32(joinpath(base2, "UVW_F", "f$(c)_$suffix.bin"), (nx, ny, nz, nt))
        vp = f .- sum(f .* DRF4d, dims=3) ./ H_4d          # depth mean removed
        f  = nothing
        vp[mask4D] .= 0.0
        fo = wmean(vp, pp)
        fe = wmean(vp, p_eta)
        vp = nothing; GC.gc()
        write_f32(joinpath(OUT, "orig", "$(d)flx_$suffix.bin"), fo)
        write_f32(joinpath(OUT, "peta", "$(d)flx_$suffix.bin"), fe)
        write_f32(joinpath(OUT, "corr", "$(d)flx_$suffix.bin"), fo .- fe)
    end


    @printf("  Saved: %s  (%.1f min)\n", suffix, (time() - t0)/60)
    return nothing
end




tiles  = [(xn, yn) for xn in cfg["xn_start"]:cfg["xn_end"] for yn in cfg["yn_start"]:cfg["yn_end"]]
nwork  = min(parse(Int, get(ENV, "HV_WORKERS", "3")), length(tiles))
failed = Threads.Atomic{Int}(0)


println("Heave test: $(length(tiles)) tiles, $nwork at a time, Julia threads = $(Threads.nthreads())")
println("Time-mean window: steps $(first(tw)):$(last(tw)) of nt = $nt")
println("Output folder: $OUT")


@sync for w in 1:nwork
    Threads.@spawn for (xn, yn) in tiles[w:nwork:end]
        failed[] >= 3 && break                      # stop early if something is broken
        try
            process_tile(xn, yn)
        catch err
            Threads.atomic_add!(failed, 1)
            println("ERROR in tile ($xn, $yn): ", sprint(showerror, err))
        end
    end
end


failed[] > 0 && error("$(failed[]) tile(s) failed — see messages above")
println("All tiles done.")
