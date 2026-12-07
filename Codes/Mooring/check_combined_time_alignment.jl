# check_combined_time_alignment.jl
#
# check_combined_time_gaps.jl found that Moorings_88_combined.nc and
# Moorings_88_combined_v2.nc have no time variable, while
# Moorings_88_combined_v2n.nc has one (hourly, 2023-01-01 01:00 ->
# 2024-02-08 20:00, one missing hour at 2023-09-15 09:00).
#
# The files do not hold identical values (different builds), so this script
# finds the time offset ("lag") that makes two files agree best: the smallest
# rms difference of surface (depth index 1) U_east over the 88 mooring
# stations. Stations are matched by lon/lat.
#
# Files without a time variable are given the v2n time stamps (this is the
# assumption being tested). lag = step of file B - step of file A expected
# from the time stamps. Lag 0 everywhere = same time axis.
#
# For each pair (A vs B) it prints:
#   - number of identical U_east rows at lag 0
#   - rms difference for a constant lag over the whole record (U_east, Theta)
#   - best lag for each day (24-step blocks of A), printed as runs, so a change
#     in the offset (for example at v2n's missing hour) shows up
#   - best lag at each hour within 8 h of 2023-09-15 09:00
#
# Run:
#   julia check_combined_time_alignment.jl [folder]

using NCDatasets, Dates, Printf

const DIR    = length(ARGS) >= 1 ? ARGS[1] : "/nobackup/avaliyap/V2/Moorings"
const REF    = "Moorings_88_combined_v2n.nc"
const FILES  = filter(f -> isfile(joinpath(DIR, f)),
               ["Moorings_88_combined_v2n.nc", "Moorings_88_combined_v2.nc",
                "Moorings_88_combined.nc", "Moorings_88_timeseries.nc",
                "Moorings_88_combined_v3.nc"])
const PAIRS  = filter(p -> p[1] in FILES && p[2] in FILES,
               [("Moorings_88_combined_v3.nc", "Moorings_88_combined_v2n.nc"),
                ("Moorings_88_timeseries.nc",  "Moorings_88_combined_v3.nc"),
                ("Moorings_88_combined_v2.nc", "Moorings_88_combined_v2n.nc"),
                ("Moorings_88_combined.nc",    "Moorings_88_combined_v2n.nc"),
                ("Moorings_88_combined.nc",    "Moorings_88_combined_v2.nc"),
                ("Moorings_88_timeseries.nc",  "Moorings_88_combined_v2n.nc"),
                ("Moorings_88_timeseries.nc",  "Moorings_88_combined_v2.nc")])
const MAXLAG = 3
const LAGS   = collect(-MAXLAG:MAXLAG)
const HOLE   = DateTime(2023, 9, 15, 9)     # v2n missing hour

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

function match_stations(lon, lat, rlon, rlat)
    idx  = zeros(Int, length(rlon))
    dist = zeros(length(rlon))
    for j in eachindex(rlon)
        d = @. hypot(wrap180(lon - rlon[j]) * cosd(rlat[j]), lat - rlat[j])
        idx[j] = argmin(d); dist[j] = d[idx[j]]
    end
    return idx, dist
end

# rms of X[t,:] - Y[e[t]+l,:] over the steps ts
function blockrms(X, Y, e, ts, l)
    s = 0.0; n = 0
    for t in ts
        e[t] == 0 && continue
        r = e[t] + l
        1 <= r <= size(Y, 1) || continue
        @inbounds for j in 1:size(X, 2)
            d = X[t, j] - Y[r, j]
            isnan(d) && continue
            s += d * d; n += 1
        end
    end
    return n == 0 ? Inf : sqrt(s / n)
end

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

# ---------------------------------------------------------------- load
rds  = NCDataset(joinpath(DIR, REF), "r")
rlon = wrap180.(Float64.(rds["lon"][:])); rlat = Float64.(rds["lat"][:])
rtime = rds["time"][:]
close(rds)

data = Dict{String,Any}()
for f in FILES
    NCDataset(joinpath(DIR, f), "r") do ds
        lon = wrap180.(Float64.(ds["lon"][:])); lat = Float64.(ds["lat"][:])
        cols, dist = match_stations(lon, lat, rlon, rlat)
        U  = surface(ds, "U_east")[:, cols]
        T  = surface(ds, "Theta")[:, cols]
        nt = size(U, 1)
        own = haskey(ds, "time")
        tm  = own ? ds["time"][:] : (nt == length(rtime) ? rtime : error("$f: no time and n != v2n n"))
        @printf("%-28s stations %4d -> matched 88 (max dist %.1e deg, first 88 in order: %s); n = %d; %s\n",
                f, length(lon), maximum(dist), cols == collect(1:88), nt,
                own ? "own time stamps $(tm[1]) -> $(tm[end])" : "no time variable -> v2n stamps assumed")
        data[f] = (U = U, T = T, time = tm, own = own)
    end
end

# ---------------------------------------------------------------- compare
for (fa, fb) in PAIRS
    A = data[fa]; B = data[fb]
    nA = size(A.U, 1)
    println("\n", "="^96, "\n", fa, "  vs  ", fb, "   (lag = step of 2nd file - expected step)\n", "="^96)
    pos = Dict(B.time[i] => i for i in eachindex(B.time))
    e   = [get(pos, A.time[t], 0) for t in 1:nA]
    nE  = count(>(0), e)
    println("steps of 1st file whose time is not on the 2nd file's axis: ", nA - nE,
            nA - nE > 0 ? "  ($(join(string.(A.time[findall(==(0), e)][1:min(end, 5)]), ", ")))" : "")

    same = count(t -> e[t] > 0 && isequal(A.U[t, :], B.U[e[t], :]), 1:nA)
    println("identical U_east rows at lag 0: $same of $nE")

    println("constant lag over whole record:   lag:  rms U_east (m/s)   rms Theta (degC)")
    for l in LAGS
        @printf("                                  %+d :  %.4e        %.4e\n", l,
                blockrms(A.U, B.U, e, 1:nA, l), blockrms(A.T, B.T, e, 1:nA, l))
    end

    # best lag per day (24-step blocks)
    nb   = cld(nA, 24)
    best = zeros(Int, nb); ratio = zeros(nb)
    for b in 1:nb
        ts = (b - 1) * 24 + 1 : min(b * 24, nA)
        r  = [blockrms(A.U, B.U, e, ts, l) for l in LAGS]
        o  = sortperm(r)
        best[b]  = LAGS[o[1]]
        ratio[b] = r[o[1]] / r[o[2]]
    end
    println("best lag per day (24-step blocks), runs:   [worst best/2nd-best rms ratio in run]")
    rr = value_runs(best)
    for (a, b, l) in rr[1:min(end, 30)]
        t1 = (a - 1) * 24 + 1; t2 = min(b * 24, nA)
        @printf("  days %4d-%4d  steps %5d-%5d  %s -> %s   lag %+d   [%.2f]\n",
                a, b, t1, t2, A.time[t1], A.time[t2], l, maximum(ratio[a:b]))
    end
    length(rr) > 30 && println("  ... $(length(rr) - 30) more runs")

    # best lag each hour near the v2n missing hour
    near = findall(t -> abs(Dates.value(A.time[t] - HOLE)) <= 8 * 3_600_000, 1:nA)
    if !isempty(near)
        println("hour by hour near $HOLE:   rms U_east for lag ", join([@sprintf("%+d", l) for l in LAGS], "  "))
        for t in near
            r = [blockrms(A.U, B.U, e, t:t, l) for l in LAGS]
            @printf("  step %5d  %s  best lag %+d   %s\n", t, A.time[t],
                    LAGS[argmin(r)], join([isinf(x) ? "   -   " : @sprintf("%.4f", x) for x in r], " "))
        end
    end
end
