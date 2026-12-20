# =============================================================================
# Modal_fluxes_v3.jl
# Mode-1/2 semidiurnal energy fluxes at the 88 mooring points from
# Moorings_88_combined_v3.nc (Dan's 3x3 extraction; velocities averaged to the
# cell centre on the C-grid, then rotated -- see Dan_data_org_v3.jl).
#
# Method = Modal_fluxes_corrected.jl: 9-15 h Butterworth (N=4, filtfilt),
# density and N² with positive pressure, N² from 3-day means (negative -> 1e-10),
# Sturm-Liouville modes per column, projection of u', v', p', 48 h trimmed at
# each end before time means. Differences:
#   * dry cells: 'wet' (from the data) AND hFacC > 0 (Dan: hFacC alone is only
#     valid from ~April 2023); DRF from the input file (else delR.bin)
#   * gaps of <= MAXFILL hours are filled by linear interpolation in time before
#     filtering (v3: one missing hour, 2023-09-15 09:00); longer gaps are left
#     as they are, as the old script did
#   * time means for three windows, each with its own N² and modes:
#       full    : whole record
#       tswin   : period of Moorings_88_timeseries.nc (its labels + 1 h, from
#                 check_combined_time_alignment.jl), June 2023 included
#       tshours : only the hours Moorings_88_timeseries.nc has (June gap left
#                 out) -- closest match to the old Mooring_modal_fluxes.nc
#   * hourly mode-1/2 flux time series (full record) are saved too
# Output: Mooring_modal_fluxes_v3.nc (new name; the script stops if it exists).
# Paths can be changed with ENV (MOOR_INFILE, MOOR_OUTFILE, MOOR_TSFILE,
# MOOR_TS_OFFSET_H, MOOR_DELR) -- used to test the script on the old file.
# MOOR_TEND (optional, e.g. 2024-02-08T20:00:00): use the input only up to that
# time -- used to check Moorings_88_combined_v4.nc against v3 over v3's period.
# =============================================================================
using DSP, Statistics, Printf, LinearAlgebra, NCDatasets, Dates
FUNCDIR = let d = joinpath(@__DIR__, "..", "..", "functions")
    isfile(joinpath(d, "FluxUtils.jl")) ? d : "/home/aswathy/Documents/Julia_new/Julia/functions"
end
include(joinpath(FUNCDIR, "FluxUtils.jl")); using .FluxUtils: bandpassfilter
include(joinpath(FUNCDIR, "densjmd95.jl"))
include(joinpath(FUNCDIR, "strum_liouville_noneqDZ_norm.jl"))

MOORDIR  = "/nobackup/avaliyap/V2/Moorings/"
INFILE   = get(ENV, "MOOR_INFILE",  joinpath(MOORDIR, "Moorings_88_combined_v3.nc"))
OUTFILE  = get(ENV, "MOOR_OUTFILE", joinpath(MOORDIR, "Mooring_modal_fluxes_v3.nc"))
TSFILE   = get(ENV, "MOOR_TSFILE",  joinpath(MOORDIR, "Moorings_88_timeseries.nc"))
DELRFILE = get(ENV, "MOOR_DELR",    joinpath(MOORDIR, "delR.bin"))
TS_OFFSET_H = parse(Int, get(ENV, "MOOR_TS_OFFSET_H", "1"))   # timeseries label T = v3 label T + 1 h
TEND = isempty(get(ENV, "MOOR_TEND", "")) ? nothing : DateTime(ENV["MOOR_TEND"])

isfile(OUTFILE) && error("$OUTFILE already exists -- rename it first")

g, rho0 = 9.81, 1027.0
T1, T2, delt, NBUT = 9.0, 15.0, 1.0, 4
NEDGE_HOURS = 48
NBLOCK  = 72          # hours per block for the N² means (3 days)
NMODES  = 5
MAXFILL = 3           # fill gaps of up to this many missing hours
om = 2π / (12.42 * 3600)
Ω  = 7.2921e-5

# ----------------------------------------------------------------------------
# 1) read
# ----------------------------------------------------------------------------
println("Reading $INFILE")
ds = NCDataset(INFILE, "r")
lon = Float64.(Array(ds["lon"])); lat = Float64.(Array(ds["lat"]))
tall = ds["time"][:]
itr  = TEND === nothing ? (1:length(tall)) : (1:findlast(<=(TEND), tall))
TEND === nothing || println("  using the input only up to MOOR_TEND = $TEND: $(length(itr)) of $(length(tall)) steps")
perm(x) = permutedims(x[itr, :, :], (2, 3, 1))       # (time, station, depth) -> (station, depth, time)
U0 = perm(ds["U_east"]); V0 = perm(ds["V_north"]); S0 = perm(ds["Salt"]); T0 = perm(ds["Theta"])
hFacC = Float64.(Array(ds["hFacC"]))
N, nz = size(hFacC)
wetd  = haskey(ds, "wet") ? Array(ds["wet"]) .== 1 : hFacC .> 0
DRF   = haskey(ds, "DRF") ? Float64.(Array(ds["DRF"])) :
        Float64.(open(io -> ntoh.(reinterpret(Float32, read(io, nz * sizeof(Float32)))), DELRFILE))
face  = haskey(ds, "face") ? Int.(Array(ds["face"])) : zeros(Int, N)
time0 = tall[itr]
close(ds)

mask = wetd .& (hFacC .> 0)
@printf("cells wet in the data but hFacC = 0: %d;  hFacC > 0 but not wet: %d  (both treated as dry)\n",
        count(wetd .& .!(hFacC .> 0)), count(.!wetd .& (hFacC .> 0)))
hfac = ifelse.(mask, hFacC, 0.0)

# ----------------------------------------------------------------------------
# 2) fill short gaps in time (linear), keep long gaps as they are
# ----------------------------------------------------------------------------
tH  = Dates.value.(time0 .- time0[1]) ./ 3_600_000
nt0 = length(tH); dH = diff(tH)
src = Tuple{Int,Int,Float64}[]; newh = Float64[]
for i in 1:nt0
    push!(src, (i, i, 0.0)); push!(newh, tH[i])
    i == nt0 && continue
    if 1.5 < dH[i] <= MAXFILL + 1
        nmiss = round(Int, dH[i]) - 1
        for h in 1:nmiss
            push!(src, (i, i + 1, h / dH[i])); push!(newh, tH[i] + h)
        end
        println("  filled $nmiss missing hour(s) after $(time0[i]) by linear interpolation")
    elseif dH[i] > MAXFILL + 1
        println("  WARNING: gap of $(dH[i]) h after $(time0[i]) left as it is (series joined across it)")
    end
end
function fillt(A)
    B = Array{Float64}(undef, size(A, 1), size(A, 2), length(src))
    for (n, (i, j, w)) in enumerate(src)
        @views B[:, :, n] .= (1 - w) .* A[:, :, i] .+ w .* A[:, :, j]
    end
    return B
end
U = fillt(U0); U0 = nothing
V = fillt(V0); V0 = nothing
S = fillt(S0); S0 = nothing
T = fillt(T0); T0 = nothing
time   = [time0[1] + Millisecond(round(Int, h * 3_600_000)) for h in newh]
filled = [s[1] != s[2] for s in src]
nt = length(time)
println("  $N points, $nz levels, $nt hourly steps ($(time[1]) -> $(time[end]))")

# ----------------------------------------------------------------------------
# 3) density, band-pass, baroclinic u', v', p'
# ----------------------------------------------------------------------------
dzf  = hfac .* reshape(DRF, 1, nz)                              # cell thickness (station, depth)
zf   = cat(zeros(N, 1), cumsum(dzf, dims = 2); dims = 2)        # face depths, positive down
zc   = 0.5 .* (zf[:, 1:end-1] .+ zf[:, 2:end])                  # centre depths, positive down
Hcol = vec(sum(dzf, dims = 2))

rho = similar(U)
for t in 1:nt
    rho[:, :, t] = densjmd95(S[:, :, t], T[:, :, t], zc)
end
println("Band-pass filtering ...")
fu = bandpassfilter(U, T1, T2, delt, NBUT, nt); U = nothing
fv = bandpassfilter(V, T1, T2, delt, NBUT, nt); V = nothing
fr = bandpassfilter(rho, T1, T2, delt, NBUT, nt); rho = nothing

dz3  = reshape(dzf, N, nz, 1)
H3   = reshape(max.(Hcol, eps()), N, 1, 1)
dry3 = reshape(.!mask, N, nz, 1)
pfz = cat(zeros(N, 1, nt), g .* cumsum(fr .* dz3, dims = 2); dims = 2); fr = nothing
pc  = 0.5 .* (pfz[:, 1:end-1, :] .+ pfz[:, 2:end, :]); pfz = nothing
pp  = pc .- sum(pc .* dz3, dims = 2) ./ H3; pc = nothing
up  = fu .- sum(fu .* dz3, dims = 2) ./ H3; fu = nothing
vp  = fv .- sum(fv .* dz3, dims = 2) ./ H3; fv = nothing
pp .= ifelse.(dry3, 0.0, pp); up .= ifelse.(dry3, 0.0, up); vp .= ifelse.(dry3, 0.0, vp)

# ----------------------------------------------------------------------------
# 4) time windows
# ----------------------------------------------------------------------------
nedge = round(Int, NEDGE_HOURS / delt)
inrec = falses(nt); inrec[(1 + nedge):(nt - nedge)] .= true
WNAMES  = ["full"]
windows = Dict("full" => inrec)            # hours used for the time mean
blocks  = Dict("full" => trues(nt))        # hours allowed in the N² blocks
if isfile(TSFILE)
    tts = NCDataset(d -> d["time"][:], TSFILE) .+ Hour(TS_OFFSET_H)
    inwin = BitVector((time .>= tts[1]) .& (time .<= tts[end]))
    trimw = BitVector((time .>= tts[1] + Hour(NEDGE_HOURS)) .& (time .<= tts[end] - Hour(NEDGE_HOURS)))
    has   = BitVector(in.(time, Ref(Set(tts))))
    windows["tswin"]   = trimw .& inrec;        blocks["tswin"]   = inwin
    windows["tshours"] = trimw .& has .& inrec; blocks["tshours"] = inwin .& has
    append!(WNAMES, ["tswin", "tshours"])
    println("Timeseries file: $(tts[1]) -> $(tts[end]) (labels + $(TS_OFFSET_H) h), $(length(tts)) h, ",
            "$(count(has)) of them on this file's axis")
else
    println("No $TSFILE -- only the 'full' window is computed")
end

# ----------------------------------------------------------------------------
# 5) N², modes, modal fluxes per window
# ----------------------------------------------------------------------------
function n2_mean(blockmask)
    zi  = zf[:, 2:end-1]                         # interface depths (positive, dbar proxy)
    dzc = zc[:, 2:end] .- zc[:, 1:end-1]
    acc = zeros(N, nz); nb = 0
    for i in 1:div(nt, NBLOCK)
        r = ((i - 1) * NBLOCK + 1):(i * NBLOCK)
        all(blockmask[r]) || continue
        Sb = dropdims(mean(S[:, :, r], dims = 3), dims = 3)
        Tb = dropdims(mean(T[:, :, r], dims = 3), dims = 3)
        ru = densjmd95(Sb[:, 1:end-1], Tb[:, 1:end-1], zi)
        rl = densjmd95(Sb[:, 2:end],   Tb[:, 2:end],   zi)
        n2 = zeros(N, nz)
        n2[:, 1:end-1] = (g / rho0) .* (rl .- ru) ./ dzc
        n2[(n2 .< 0) .| isnan.(n2)] .= 1e-10
        acc .+= n2; nb += 1
    end
    return acc ./ max(nb, 1), nb
end

function modes(N2m)
    Phi = fill(NaN, N, nz, NMODES); Ce = fill(NaN, N, NMODES); Cg = fill(NaN, N, NMODES)
    for p in 1:N
        idx = findall(hfac[p, :] .> 0); isempty(idx) && continue
        k1, k2 = idx[1], idx[end]
        zfc = vcat(0.0, -cumsum(hfac[p, k1:k2] .* DRF[k1:k2]))
        N2f = vcat(1e-10, N2m[p, k1:k2])
        _, _, _, cg, ce, _, _, ue2 = sturm_liouville_noneqDZ_norm(zfc, N2f, 2Ω * sind(lat[p]), om, 0)
        n = min(NMODES, length(ce))
        Phi[p, k1:k2, 1:n] = ue2[:, 1:n]; Ce[p, 1:n] = ce[1:n]; Cg[p, 1:n] = cg[1:n]
    end
    return Phi, Ce, Cg
end

function flux_series(Phi)                       # (station, time, mode), kW/m
    FX = fill(NaN, N, nt, NMODES); FY = similar(FX)
    for p in 1:N
        idx = findall(hfac[p, :] .> 0); isempty(idx) && continue
        k = idx[1]:idx[end]
        P = Phi[p, k, :]; any(isnan, P) && continue
        dzc = hfac[p, k] .* DRF[k]; Hp = sum(dzc)
        W  = P .* dzc ./ Hp
        uh = up[p, k, :]' * W; vh = vp[p, k, :]' * W; ph = pp[p, k, :]' * W
        FX[p, :, :] = Hp .* uh .* ph ./ 1000
        FY[p, :, :] = Hp .* vh .* ph ./ 1000
    end
    return FX, FY
end

res = Dict{String,Any}()
FXfull = nothing; FYfull = nothing
for w in WNAMES
    N2m, nb = n2_mean(blocks[w])
    Phi, Ce, Cg = modes(N2m)
    FX, FY = flux_series(Phi)
    sel = windows[w]
    Fx = dropdims(mean(FX[:, sel, :], dims = 2), dims = 2)
    Fy = dropdims(mean(FY[:, sel, :], dims = 2), dims = 2)
    res[w] = (Fx = Fx, Fy = Fy, Ce = Ce, Cg = Cg, nb = nb, nh = count(sel),
              t1 = time[findfirst(sel)], t2 = time[findlast(sel)])
    if w == "full"
        global FXfull = FX[:, :, 1:2]; global FYfull = FY[:, :, 1:2]
    end
    @printf("window %-8s %s -> %s  %5d h in the mean, %3d N² blocks;  mean |F| mode 1 %.3f, mode 2 %.3f kW/m\n",
            w, res[w].t1, res[w].t2, res[w].nh, nb,
            mean(filter(isfinite, hypot.(Fx[:, 1], Fy[:, 1]))), mean(filter(isfinite, hypot.(Fx[:, 2], Fy[:, 2]))))
end

# ----------------------------------------------------------------------------
# 6) save
# ----------------------------------------------------------------------------
NCDataset(OUTFILE, "c") do d
    defDim(d, "station", N); defDim(d, "time", nt); defDim(d, "mode", NMODES)
    defVar(d, "lat", lat, ("station",), attrib = ["units" => "degrees_north"])
    defVar(d, "lon", lon, ("station",), attrib = ["units" => "degrees_east"])
    defVar(d, "face", Int32.(face), ("station",))
    defVar(d, "time", time, ("time",), attrib = ["units" => "hours since 2023-01-01 00:00:00"])
    defVar(d, "filled", Int8.(filled), ("time",), attrib = ["note" => "1 = hour filled by linear interpolation"])
    for w in WNAMES
        r = res[w]; suf = w == "full" ? "" : "_" * w
        for m in 1:2
            defVar(d, "Fu_mode$(m)$(suf)", r.Fx[:, m], ("station",),
                   attrib = ["units" => "kW m-1", "long_name" => "mode $m eastward depth-integrated baroclinic flux ($w)"])
            defVar(d, "Fv_mode$(m)$(suf)", r.Fy[:, m], ("station",),
                   attrib = ["units" => "kW m-1", "long_name" => "mode $m northward depth-integrated baroclinic flux ($w)"])
        end
        defVar(d, "Ce$(suf)", r.Ce, ("station", "mode"), attrib = ["units" => "m s-1"])
        defVar(d, "Cg$(suf)", r.Cg, ("station", "mode"), attrib = ["units" => "m s-1"])
        defVar(d, "used$(suf == "" ? "_full" : suf)", Int8.(windows[w]), ("time",),
               attrib = ["note" => "1 = hour used in the time mean of window $w"])
        d.attrib["window_$w"] = "$(r.t1) to $(r.t2): $(r.nh) h in the mean, $(r.nb) 3-day N² blocks"
    end
    defVar(d, "Fu_mode1_t", Float32.(FXfull[:, :, 1]), ("station", "time"), attrib = ["units" => "kW m-1"])
    defVar(d, "Fv_mode1_t", Float32.(FYfull[:, :, 1]), ("station", "time"), attrib = ["units" => "kW m-1"])
    defVar(d, "Fu_mode2_t", Float32.(FXfull[:, :, 2]), ("station", "time"), attrib = ["units" => "kW m-1"])
    defVar(d, "Fv_mode2_t", Float32.(FYfull[:, :, 2]), ("station", "time"), attrib = ["units" => "kW m-1"])
    d.attrib["source"] = INFILE
    d.attrib["script"] = "Codes/Mooring/Modal_fluxes_v3.jl (method of Modal_fluxes_corrected.jl)"
end
println("Saved -> $OUTFILE")
