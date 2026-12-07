# check_combined_time_gaps.jl
#
# Checks the mooring NetCDF files whose names contain "combined" for gaps in
# time (plus Moorings_88_timeseries.nc as a reference, which has a known
# 782-h gap after sample 166).
#
# For each file it reports:
#   1. the time variable (if there is one): units, length, first/last time,
#      the usual step and every jump larger than 1.5 x that step (gaps),
#      plus repeated / backwards / uneven steps
#   2. the 'have' flag (time x station), if the file has one
#   3. a data check: for each (time, station, depth) variable, the SURFACE
#      level only (depth index 1, wet stations only) is read, and time steps
#      where all stations are empty (NaN / missing / zero) or only some
#      stations are empty are listed as runs. This finds gaps even in files
#      that have no time variable. Only the surface level is read so the
#      53 GB file can be checked quickly.
#
# Run (folder argument is optional; file names after it limit the check to those files):
#   julia check_combined_time_gaps.jl
#   julia check_combined_time_gaps.jl /nobackup/avaliyap/V2/Moorings
#   julia check_combined_time_gaps.jl <folder> Moorings_88_timeseries.nc

using NCDatasets, Dates, Printf

const DIR = length(ARGS) >= 1 ? ARGS[1] : "/nobackup/avaliyap/V2/Moorings"

files = length(ARGS) >= 2 ? ARGS[2:end] :
        sort(filter(f -> endswith(f, ".nc") &&
                         (occursin("combined", f) || f == "Moorings_88_timeseries.nc"),
                    readdir(DIR)))

# ---------------------------------------------------------------- helpers
function find_time_var(ds)
    ks = collect(keys(ds))
    for c in ("time", "Time", "TIME", "t", "T")
        c in ks && return c
    end
    for k in ks
        occursin(r"time|iter|date"i, k) && return k
    end
    return nothing
end

# hours per unit of the raw time numbers, from the CF units string
function hours_per_unit(u::AbstractString)
    s = lowercase(u)
    occursin("second", s) && return 1 / 3600
    occursin("minute", s) && return 1 / 60
    occursin("hour", s)   && return 1.0
    occursin("day", s)    && return 24.0
    return NaN
end

# runs of true values in a Bool vector -> list of (first, last)
function runs(mask::AbstractVector{Bool})
    out = Tuple{Int,Int}[]
    i = 1; n = length(mask)
    while i <= n
        if mask[i]
            j = i
            while j < n && mask[j+1]; j += 1; end
            push!(out, (i, j)); i = j + 1
        else
            i += 1
        end
    end
    return out
end

function mode_value(x)
    c = Dict{eltype(x),Int}()
    for v in x; c[v] = get(c, v, 0) + 1; end
    return first(sort(collect(c), by = p -> -p[2]))[1]
end

showt(tdec, i) = tdec === nothing ? "" : string(tdec[i])

function print_runs(label, mask, tdec; nshow = 8)
    r = runs(mask)
    if isempty(r)
        println("    $label: none")
        return 0
    end
    println("    $label: $(sum(mask)) steps in $(length(r)) runs")
    for (a, b) in r[1:min(end, nshow)]
        @printf("      samples %6d-%6d (%5d steps)  %s  %s\n", a, b, b - a + 1,
                showt(tdec, a), tdec === nothing ? "" : "-> " * showt(tdec, b))
    end
    length(r) > nshow && println("      ... $(length(r) - nshow) more runs")
    return sum(mask)
end

# read the (time, station) surface slice of a variable, time as 1st dim
function surface_slice(v, tdim)
    dn  = dimnames(v)
    idx = Any[(d == tdim || d == "station") ? Colon() : 1 for d in dn]
    A   = nomissing(v[idx...], NaN)
    kept = [d for d in dn if d == tdim || d == "station"]
    if ndims(A) == 2 && kept[1] != tdim
        A = permutedims(A, (2, 1))
    end
    return ndims(A) == 1 ? reshape(A, :, 1) : A
end

# ---------------------------------------------------------------- main loop
summary = []

for f in files
    path = joinpath(DIR, f)
    println("\n", "="^78, "\n", f, "   (", round(filesize(path) / 1e9, digits = 2), " GB)\n", "="^78)

    NCDataset(path, "r") do ds
        println("dims: ", join(["$k=$(ds.dim[k])" for k in keys(ds.dim)], ", "))

        tdim  = haskey(ds.dim, "time") ? "time" : nothing
        tname = find_time_var(ds)
        tdec  = nothing
        ngaps = "-"; nmiss = "-"; tfirst = "-"; tlast = "-"

        # ---------------- 1. time axis
        if tname === nothing
            println("NO time variable -> time stamps cannot be checked; data check only")
        else
            tv    = ds[tname]
            tdim  = dimnames(tv)[end]
            units = get(tv.attrib, "units", "")
            raw   = Float64.(tv.var[:])
            tdec  = try
                d = tv[:]
                eltype(d) <: Number ? nothing : d
            catch
                nothing
            end
            nt = length(raw)
            tfirst = showt(tdec, 1); tlast = showt(tdec, nt)
            println("time variable '$tname'  n = $nt  units = '$units'")
            println("  first: ", raw[1], "  ", tfirst)
            println("  last : ", raw[end], "  ", tlast)

            d     = diff(raw)
            step  = mode_value(d)
            hpu   = hours_per_unit(units)
            @printf("  usual step = %g raw units (%s h)\n", step,
                    isnan(hpu) ? "?" : string(round(step * hpu, digits = 4)))

            bad  = findall(x -> x <= 0, d)
            gaps = findall(x -> x > 1.5 * step, d)
            odd  = findall(x -> 0 < x <= 1.5 * step && !isapprox(x, step; rtol = 1e-6), d)
            isempty(bad) || println("  !! $(length(bad)) repeated/backwards steps, first at samples: ", bad[1:min(end, 10)])
            isempty(odd) || println("  !! $(length(odd)) uneven (not gap) steps, first at samples: ", odd[1:min(end, 10)])

            nm = 0
            if isempty(gaps)
                println("  no gaps in the time axis")
            else
                println("  GAPS in the time axis: $(length(gaps))")
                for i in gaps
                    ms = round(Int, d[i] / step) - 1
                    nm += ms
                    @printf("    after sample %6d : jump %s h, %d steps missing   %s -> %s\n",
                            i, isnan(hpu) ? "?" : string(round(d[i] * hpu, digits = 2)),
                            ms, showt(tdec, i), showt(tdec, i + 1))
                end
            end
            @printf("  expected samples if continuous = %d, actual = %d, missing = %d\n",
                    round(Int, (raw[end] - raw[1]) / step) + 1, nt, nm)
            ngaps = string(length(gaps)); nmiss = string(nm)
        end

        if tdim === nothing
            println("no time dimension found, skipping data check")
            push!(summary, (f, "-", tfirst, tlast, ngaps, nmiss, "-", "-"))
            return
        end
        nt = ds.dim[tdim]

        # wet stations at the surface
        wet = if haskey(ds, "wet")
            vec(ds["wet"][:, 1]) .== 1
        elseif haskey(ds, "hFacC")
            vec(ds["hFacC"][:, 1]) .> 0
        else
            trues(ds.dim["station"])
        end
        nwet = sum(wet)
        zname = haskey(ds, "RC") ? "RC" : (haskey(ds, "depth") ? "depth" : nothing)
        ztxt  = zname === nothing ? "" : "  ($zname[1] = $(ds[zname][1]))"
        println("surface level = depth index 1$ztxt, wet stations at surface: $nwet of $(length(wet))")

        # ---------------- 2. 'have' flag
        if haskey(ds, "have")
            H = surface_slice(ds["have"], tdim)[:, wet]
            println("'have' flag (time x station):")
            print_runs("steps with have = 0 at ALL stations ", vec(all(H .== 0, dims = 2)), tdec)
            print_runs("steps with have = 0 at SOME stations", vec(any(H .== 0, dims = 2) .& any(H .!= 0, dims = 2)), tdec)
        end

        # ---------------- 3. data check (surface level)
        println("data check (surface level, wet stations):")
        nall = "-"; npart = "-"
        for vname in keys(ds)
            v  = ds[vname]
            dn = dimnames(v)
            (tdim in dn && "station" in dn && "depth" in dn) || continue
            A  = surface_slice(v, tdim)[:, wet]
            E  = isnan.(A) .| (A .== 0)
            allE  = vec(all(E, dims = 2))
            partE = vec(any(E, dims = 2)) .& .!allE
            println("  $vname  $(size(v)):")
            a = print_runs("empty at ALL stations ", allE, tdec)
            p = print_runs("empty at SOME stations", partE, tdec)
            if vname == "U_east"
                nall = string(a); npart = string(p)
            end
        end

        push!(summary, (f, string(nt), tfirst, tlast, ngaps, nmiss, nall, npart))
    end
end

# ---------------------------------------------------------------- summary
println("\n", "="^100, "\nSUMMARY  (empty-step counts from U_east surface level)\n", "="^100)
@printf("%-30s %6s  %-20s %-20s %5s %8s %9s %10s\n",
        "file", "n", "first time", "last time", "gaps", "missing", "all-empty", "some-empty")
for s in summary
    @printf("%-30s %6s  %-20s %-20s %5s %8s %9s %10s\n", s...)
end
