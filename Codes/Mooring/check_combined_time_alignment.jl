# check_combined_time_alignment.jl
#
# check_combined_time_gaps.jl found that Moorings_88_combined.nc and
# Moorings_88_combined_v2.nc have no time variable, while
# Moorings_88_combined_v2n.nc has one (hourly, 2023-01-01 01:00 ->
# 2024-02-08 20:00, one missing hour at 2023-09-15 09:00).
#
# This script tests whether the other files sit on the same time axis as v2n
# by comparing their data with v2n step by step:
#   - stations are matched to the 88 v2n stations by lon/lat
#   - the surface level (depth index 1) of U_east and Theta is compared
#   - for each time step of a file, the v2n step with the same values is
#     searched within +-MAXLAG steps of the expected one, and runs of constant
#     offset ("lag") are printed. Lag 0 at every step = same time axis.
#   - for a file with its own time stamps (Moorings_88_timeseries.nc) the
#     expected v2n step comes from the time stamps, so this also checks that
#     the v2n time stamps are right
#   - repeated (identical) surface steps inside each file are listed
#
# Run:
#   julia check_combined_time_alignment.jl
#   julia check_combined_time_alignment.jl <folder> <reference file> <file> <file> ...

using NCDatasets, Dates, Printf, Statistics

const DIR    = length(ARGS) >= 1 ? ARGS[1] : "/nobackup/avaliyap/V2/Moorings"
const REF    = length(ARGS) >= 2 ? ARGS[2] : "Moorings_88_combined_v2n.nc"
const OTHERS = length(ARGS) >= 3 ? ARGS[3:end] :
               ["Moorings_88_combined_v2.nc", "Moorings_88_combined.nc", "Moorings_88_timeseries.nc"]
const VARS    = ["U_east", "Theta"]
const MAXLAG  = 3
const TOL     = 1e-5     # max |difference| for two steps to count as the same
const NOTREF  = 1000     # time stamp not on the reference axis
const NOMATCH = 1001     # no reference step within +-MAXLAG has the same values

wrap180(x) = mod(x + 180, 360) - 180

# (time, station) surface slice as Float64, time as 1st dim
function surface(ds, vname)
    v    = ds[vname]
    dn   = dimnames(v)
    idx  = Any[(d == "time" || d == "station") ? Colon() : 1 for d in dn]
    A    = Float64.(nomissing(v[idx...], NaN))
    kept = [d for d in dn if d == "time" || d == "station"]
    return kept[1] == "time" ? A : permutedims(A, (2, 1))
end

# nearest station (in degrees, lon scaled by cos lat) for each reference station
function match_stations(lon, lat, rlon, rlat)
    idx  = zeros(Int, length(rlon))
    dist = zeros(length(rlon))
    for j in eachindex(rlon)
        d = @. hypot(wrap180(lon - rlon[j]) * cosd(rlat[j]), lat - rlat[j])
        idx[j] = argmin(d); dist[j] = d[idx[j]]
    end
    return idx, dist
end

# max |A[t,:] - B[r,:]| (stations that are NaN in both are skipped)
function rowdiff(A, t, B, r)
    m = 0.0
    @inbounds for j in 1:size(A, 2)
        a = A[t, j]; b = B[r, j]
        (isnan(a) && isnan(b)) && continue
        d = abs(a - b)
        isnan(d) && return Inf
        m = max(m, d)
    end
    return m
end

# identical rows anywhere in the series -> list of (earlier step, later step)
function duplicate_rows(A)
    seen  = Dict{UInt,Int}()
    pairs = Tuple{Int,Int}[]
    for t in 1:size(A, 1)
        row = A[t, :]
        all(isnan, row) && continue
        h = hash(row)
        if haskey(seen, h) && isequal(A[seen[h], :], row)
            push!(pairs, (seen[h], t))
        else
            seen[h] = t
        end
    end
    return pairs
end

# runs of constant value -> list of (first, last, value)
function value_runs(x)
    out = Tuple{Int,Int,Int}[]
    i = 1; n = length(x)
    while i <= n
        j = i
        while j < n && x[j+1] == x[i]; j += 1; end
        push!(out, (i, j, x[i])); i = j + 1
    end
    return out
end

lagname(l) = l == NOTREF  ? "time not on reference axis" :
             l == NOMATCH ? "NO MATCH within ±$MAXLAG steps" :
             l == 0       ? "lag 0 (same step)" : @sprintf("lag %+d", l)

function report_duplicates(A, labels)
    dup = duplicate_rows(A)
    if isempty(dup)
        println("repeated (identical) U_east surface steps: none")
    else
        println("repeated (identical) U_east surface steps: $(length(dup))")
        for (a, b) in dup[1:min(end, 10)]
            println("    step $b = step $a   ($(labels[b]) = $(labels[a]))")
        end
        length(dup) > 10 && println("    ...")
    end
end

# ---------------------------------------------------------------- reference
println("="^90, "\nREFERENCE: ", REF, "\n", "="^90)
rds   = NCDataset(joinpath(DIR, REF), "r")
rlon  = wrap180.(Float64.(rds["lon"][:]))
rlat  = Float64.(rds["lat"][:])
rtime = rds["time"][:]
R     = Dict(v => surface(rds, v) for v in VARS)
close(rds)
nR    = length(rtime)
rpos  = Dict(rtime[i] => i for i in 1:nR)
println("n = $nR, $(rtime[1]) -> $(rtime[end]), stations = $(length(rlon))")
report_duplicates(R["U_east"], string.(rtime))

lagorder = sort(collect(-MAXLAG:MAXLAG), by = abs)

# ---------------------------------------------------------------- other files
for f in OTHERS
    println("\n", "="^90, "\n", f, "\n", "="^90)
    NCDataset(joinpath(DIR, f), "r") do ds
        lon = wrap180.(Float64.(ds["lon"][:]))
        lat = Float64.(ds["lat"][:])
        cols, dist = match_stations(lon, lat, rlon, rlat)
        @printf("stations in file: %d; matched to the %d reference stations, max distance %.2e deg; same order as reference: %s\n",
                length(lon), length(rlon), maximum(dist), cols == collect(1:length(rlon)))

        A  = Dict(v => surface(ds, v)[:, cols] for v in VARS)
        nt = size(A[VARS[1]], 1)

        if haskey(ds, "time")
            ft       = ds["time"][:]
            expected = [get(rpos, ft[t], 0) for t in 1:nt]
            labels   = string.(ft)
            println("file has time stamps ($(ft[1]) -> $(ft[end]), n = $nt): expected reference step taken from them")
        else
            expected = [t <= nR ? t : 0 for t in 1:nt]
            labels   = [t <= nR ? string(rtime[t]) * "*" : "beyond ref" for t in 1:nt]
            println("NO time variable (n = $nt): assume step t = reference step t  (* = reference time at that step)")
        end

        lag = fill(NOMATCH, nt)
        d0  = fill(NaN, nt)
        for t in 1:nt
            e = expected[t]
            if e == 0
                lag[t] = NOTREF; continue
            end
            d0[t] = maximum(rowdiff(A[v], t, R[v], e) for v in VARS)
            for l in lagorder
                r = e + l
                1 <= r <= nR || continue
                if all(rowdiff(A[v], t, R[v], r) < TOL for v in VARS)
                    lag[t] = l; break
                end
            end
        end

        println("alignment with reference (runs of constant lag):")
        rr = value_runs(lag)
        for (a, b, l) in rr[1:min(end, 25)]
            @printf("  samples %6d-%6d (%5d)  %s -> %s   %s\n", a, b, b - a + 1, labels[a], labels[b], lagname(l))
        end
        length(rr) > 25 && println("  ... $(length(rr) - 25) more runs")
        println("counts: ", join(["$(lagname(l)) = $(count(==(l), lag))" for l in sort(unique(lag))], ";  "))
        ok = filter(!isnan, d0)
        isempty(ok) || @printf("max |diff| at the expected step: median %.2e, max %.2e, exactly equal at %d of %d steps\n",
                               median(ok), maximum(ok), count(==(0.0), ok), length(ok))

        # overall rms difference by a constant lag (helps if values are not identical)
        if count(==(0), lag) < 0.99 * nt
            println("rms U_east difference vs reference for a constant lag:")
            U = A["U_east"]; RU = R["U_east"]
            for l in -MAXLAG:MAXLAG
                s = 0.0; n = 0
                for t in 1:nt
                    e = expected[t]; e == 0 && continue
                    r = e + l; 1 <= r <= nR || continue
                    for j in 1:size(U, 2)
                        d = U[t, j] - RU[r, j]
                        isnan(d) && continue
                        s += d^2; n += 1
                    end
                end
                @printf("  lag %+d : rms = %.3e m/s\n", l, sqrt(s / max(n, 1)))
            end
        end

        report_duplicates(A["U_east"], labels)
    end
end
