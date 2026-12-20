using NCDatasets, Statistics, Printf, Dates

# Dan_data_org_v4.jl
#
# Builds Moorings_88_combined_v4.nc: the 88 mooring sites, centre column only,
# hourly from 2023-01-01 01:00 to 2024-08-01 00:00, by joining Dan's two
# extractions of the LLC4320v2 3x3 mooring blocks:
#   part 1  .../moorings/sites/site_NNNN.nc       2023-01-01 01:00 -> 2024-02-08 20:00
#   part 2  .../moorings_2024/sites/site_NNNN.nc  2024-02-08 21:00 -> 2024-08-01 00:00
#
# Method = Dan_data_org_v3.jl (Moorings_88_combined_v3.nc), applied to both parts:
#   U, V model-native on the C-grid (U[r, c] on the west face, V[r, c] on the south
#   face of cell (r, c); cellcol = model i, cellrow = model j on every face).
#   First average to the centre cell (2,2) in model directions, then rotate:
#       uC = (U[2,2] + U[2,3]) / 2        west + east face   (along model i)
#       vC = (V[2,2] + V[3,2]) / 2        south + north face (along model j)
#       U_east  = AngleCS*uC - AngleSN*vC
#       V_north = AngleSN*uC + AngleCS*vC
#   Theta, Salt at the centre cell (2,2). One-sided at clamped face seams (as v3).
#   Only the centre cell and its east U face / north V face are used, which Dan
#   provides at all levels every hour in both parts.
#
# Part 2 specifics (Dan's note, Dec 2026):
#   * V(3,2) (north face of the centre cell) is reconstructed from volume
#     conservation at faces 4-5 sites where that face is not in the hourly
#     sections output; flagged per (level, hour) in 'Vj1_filled' (copied here;
#     0 in part 1). On faces 4-5 it enters U_east, on faces 1-2 V_north.
#   * missing values are NaN in Dan's files (dry cells 0). NaN at wet levels of
#     the six centre fields used here are counted and left as NaN (not hidden).
#   * 'source' (1 full output hour, 2 every5 + sections hour) and 'partial'
#     (damaged input file, 2024-03-11 20:00-21:00) are copied; part 1 = 1 / 0.
#
# Conventions kept from v3: dry levels and missing snapshots (have = 0) -> 0;
# same variable names, units (m/s) and dimension order, so Modal_fluxes_v3.jl
# reads this file unchanged. Output is printed only (no log file).

sites_dir1   = "/nobackupp27/dbwhitt/llc_4320/OUT/regions/moorings/sites/"
sites_dir2   = "/nobackupp27/dbwhitt/llc_4320/OUT/regions/moorings_2024/sites/"
outfile      = "/nobackup/avaliyap/V2/Moorings/Moorings_88_combined_v4.nc"
wanted_sites = 1:88
JOIN_HALF    = 48          # hours on each side of the join used for the step-size check

isfile(outfile) && error("$outfile already exists -- rename or remove it first")
mkpath(dirname(outfile))

f64(x) = Float64.(coalesce.(x, NaN))
rmsw(x) = isempty(x) ? NaN : sqrt(mean(abs2, x))

function load_part(f)
    ds = NCDataset(f, "r")
    a  = ds.attrib
    p = (site_id = Int32(a["site"]), lat = Float64(a["lat"]), lon = Float64(a["lon"]),
         face = Int32(a["face"]), CS = Float64(a["AngleCS"]), SN = Float64(a["AngleSN"]),
         depth = Float64(a["Depth"]), clamped = Int32(a["edge_clamped"]),
         rows = collect(a["cell_rows_0based"]), cols = collect(a["cell_cols_0based"]),
         RC = Array(ds["RC"]), RF = Array(ds["RF"]), DRF = Array(ds["DRF"]),
         wet = Array(ds["wet"]), hFacC = Float64.(Array(ds["hFacC"])),
         time = ds["time"][:], iter = Array(ds["iter"]), have = Array(ds["have"]))
    U = ds["U"][:, :, :, :]; V = ds["V"][:, :, :, :]
    T = f64(ds["Theta"][2, 2, :, :]); S = f64(ds["Salt"][2, 2, :, :])
    nt = length(p.time); nz = length(p.RC)
    ext = haskey(ds, "Vj1_filled") ?
        (vj1  = Int8.(Array(ds["Vj1_filled"])),
         src  = Int32.(Array(ds["source"])), part = Int32.(Array(ds["partial"])),
         hS   = Float64.(Array(ds["hFacS_j1"])),
         chk  = Float32.(coalesce.(Array(ds["Vj1_check_rms"]), NaN32))) :
        (vj1  = zeros(Int8, nz, nt), src = ones(Int32, nt), part = zeros(Int32, nt),
         hS   = fill(NaN, nz), chk = fill(NaN32, nt))
    close(ds)

    one_u = p.cols[3] == p.cols[2]
    one_v = p.rows[3] == p.rows[2]
    dupU  = one_u ? maximum(abs.(f64(U[2, 3, :, :]) .- f64(U[2, 2, :, :]))) : NaN
    dupV  = one_v ? maximum(abs.(f64(V[3, 2, :, :]) .- f64(V[2, 2, :, :]))) : NaN

    U22 = f64(U[2, 2, :, :]); U23 = f64(U[2, 3, :, :])
    V22 = f64(V[2, 2, :, :]); V32 = f64(V[3, 2, :, :])

    w = p.wet .== 1; ok = p.have .== 1
    nnan = [count(isnan, X[w, ok]) for X in (T, S, U22, U23, V22, V32)]

    # 1) average to the centre cell in model directions, 2) rotate
    uC = one_u ? U22 : 0.5 .* (U22 .+ U23)
    vC = one_v ? V22 : 0.5 .* (V22 .+ V32)
    Ue = p.CS .* uC .- p.SN .* vC
    Vn = p.SN .* uC .+ p.CS .* vC

    # missing snapshots and dry levels -> 0 (use 'have' and 'wet' to exclude them)
    for A in (Ue, Vn, T, S)
        A[:, p.have .== 0] .= 0
        A[p.wet .== 0, :]  .= 0
    end
    return merge(p, ext, (U_east = Ue, V_north = Vn, Theta = T, Salt = S,
                          one_u = one_u, one_v = one_v, dupU = dupU, dupV = dupV, nnan = nnan))
end

# step size across the join relative to the steps around it (1 = smooth join)
function join_ratio(X, wet, n1)
    w = wet .== 1
    d(j) = rmsw(X[w, j + 1] .- X[w, j])
    others = [d(j) for j in (n1 - JOIN_HALF):(n1 + JOIN_HALF - 1) if j != n1]
    return d(n1) / median(others)
end

fname(i) = @sprintf("site_%04d.nc", i)
for d in (sites_dir1, sites_dir2), i in wanted_sites
    isfile(joinpath(d, fname(i))) || error("missing $(joinpath(d, fname(i)))")
end
N = length(wanted_sites)

println("Reading site 1 for the axes ...")
a1 = load_part(joinpath(sites_dir1, fname(wanted_sites[1])))
b1 = load_part(joinpath(sites_dir2, fname(wanted_sites[1])))
time = vcat(a1.time, b1.time); iter = vcat(a1.iter, b1.iter)
n1, nt, nz = length(a1.time), length(time), length(a1.RC)
dt = Dates.value.(diff(time)) ./ 3_600_000
@printf("part 1: %s -> %s (%d h);  part 2: %s -> %s (%d h);  joined %d h\n",
        a1.time[1], a1.time[end], n1, b1.time[1], b1.time[end], length(b1.time), nt)
@printf("time steps != 1 h: %d  (%s)\n", count(dt .!= 1),
        join(["$(time[j]) +$(dt[j]) h" for j in findall(dt .!= 1)], ", "))
# iter is the model step counter: its rate changes during the run (720 ... 180 per
# hour) and it resets at restarts, so it is not a clock; 'time' is the time axis.
@printf("iter at the join: %d -> %d (+%d);  iter steps per hour in the 48 h before / after: %s / %s\n",
        iter[n1], iter[n1 + 1], iter[n1 + 1] - iter[n1],
        join(unique(diff(iter[(n1 - 48):n1])), ","), join(unique(diff(iter[(n1 + 1):(n1 + 49)])), ","))

lon = zeros(N); lat = zeros(N); CS = zeros(N); SN = zeros(N); depth = zeros(N)
face = zeros(Int32, N); site_id = zeros(Int32, N); clamped = zeros(Int32, N)
one_u = zeros(Int32, N); one_v = zeros(Int32, N)
wet = zeros(Int32, N, nz); hFacC = zeros(N, nz); hFacS_j1 = fill(NaN, N, nz)
have = zeros(Int32, nt, N); source = zeros(Int32, nt, N); partial = zeros(Int32, nt, N)
chk = fill(NaN32, nt, N)
U_east = zeros(Float32, nt, N, nz); V_north = zeros(Float32, nt, N, nz)
Theta  = zeros(Float32, nt, N, nz); Salt    = zeros(Float32, nt, N, nz)
Vj1_filled = zeros(Int8, nt, N, nz)
nan_total = 0

println("\nsite face clamp 1side(u,v) | filled V(3,2) in part 2: % of wet level-hours (codes 1,2) | " *
        "NaN at wet levels part1/part2 (T S U22 U23 V22 V32) | join step ratio U_east V_north Theta")
for (p, i) in enumerate(wanted_sites)
    a = p == 1 ? a1 : load_part(joinpath(sites_dir1, fname(i)))
    b = p == 1 ? b1 : load_part(joinpath(sites_dir2, fname(i)))

    # the two parts must describe the same column
    for k in (:site_id, :face, :CS, :SN, :clamped, :depth, :rows, :cols, :RC, :RF, :DRF, :wet)
        getfield(a, k) == getfield(b, k) || error("site $i: '$k' differs between part 1 and part 2")
    end
    a.hFacC == b.hFacC || println("  site $i: hFacC differs between parts (part 1 kept, as in v3)")
    vcat(a.time, b.time) == time || error("site $i: time axis differs from site $(wanted_sites[1])")

    lon[p], lat[p], CS[p], SN[p], depth[p] = a.lon, a.lat, a.CS, a.SN, a.depth
    face[p], site_id[p], clamped[p] = a.face, a.site_id, a.clamped
    one_u[p], one_v[p] = a.one_u, a.one_v
    wet[p, :], hFacC[p, :], hFacS_j1[p, :] = a.wet, a.hFacC, b.hS
    have[:, p]    = vcat(a.have, b.have)
    source[:, p]  = vcat(a.src, b.src)
    partial[:, p] = vcat(a.part, b.part)
    chk[:, p]     = vcat(a.chk, b.chk)

    # (k,t) -> (t,k)
    U_east[:, p, :]     = Float32.(hcat(a.U_east,  b.U_east)')
    V_north[:, p, :]    = Float32.(hcat(a.V_north, b.V_north)')
    Theta[:, p, :]      = Float32.(hcat(a.Theta,   b.Theta)')
    Salt[:, p, :]       = Float32.(hcat(a.Salt,    b.Salt)')
    Vj1_filled[:, p, :] = hcat(a.vj1, b.vj1)'

    w  = a.wet .== 1
    fw = b.vj1[w, :]
    rU = join_ratio(hcat(a.U_east, b.U_east), a.wet, n1)
    rV = join_ratio(hcat(a.V_north, b.V_north), a.wet, n1)
    rT = join_ratio(hcat(a.Theta, b.Theta), a.wet, n1)
    global nan_total += sum(a.nnan) + sum(b.nnan)
    @printf("%4d  %d   %d    %d,%d    | %5.1f %% (%d, %d) | %s / %s | %5.2f %5.2f %5.2f\n",
            a.site_id, a.face, a.clamped, a.one_u, a.one_v,
            100 * count(>(0), fw) / max(length(fw), 1), count(==(1), fw), count(==(2), fw),
            join(a.nnan, " "), join(b.nnan, " "), rU, rV, rT)
    (a.one_u || a.one_v) &&
        @printf("      clamped site: max|copy - centre| U %.3g / %.3g  V %.3g / %.3g (part 1 / part 2; 0 = true copy)\n",
                a.dupU, b.dupU, a.dupV, b.dupV)
end

println("\nsummary")
@printf("  NaN at wet levels of the centre fields, all sites and hours: %d\n", nan_total)
@printf("  hours with have = 0: %d;  hours with partial = 1 (any site): %s\n", count(==(0), have),
        join(string.(time[vec(any(partial .== 1, dims = 2))]), ", "))
for fc in sort(unique(face))
    idx = findall(==(fc), face)
    fl = [count(>(0), Vj1_filled[(n1 + 1):end, p, wet[p, :] .== 1]) /
          (count(wet[p, :] .== 1) * (nt - n1)) for p in idx]
    @printf("  face %d: %2d sites, %2d with filled V(3,2); filled share of part-2 wet level-hours: median %.1f %%, max %.1f %%\n",
            fc, length(idx), count(>(0), fl), 100 * median(fl), 100 * maximum(fl))
end

isfile(outfile) && error("$outfile appeared during the run -- not overwriting")
NCDataset(outfile, "c") do ds
    defDim(ds, "time", nt); defDim(ds, "station", N)
    defDim(ds, "depth", nz); defDim(ds, "depth_p1", nz + 1)

    defVar(ds, "time", time, ("time",), attrib = ["units" => "hours since 2023-01-01 00:00:00"])
    defVar(ds, "iter", iter, ("time",),
           attrib = ["long_name" => "model iteration (step rate changes during the run and resets at restarts; use 'time')"])
    defVar(ds, "lon", lon, ("station",), attrib = ["units" => "degrees_east"])
    defVar(ds, "lat", lat, ("station",), attrib = ["units" => "degrees_north"])
    defVar(ds, "AngleCS", CS, ("station",))
    defVar(ds, "AngleSN", SN, ("station",))
    defVar(ds, "face", face, ("station",))
    defVar(ds, "site_id", site_id, ("station",))
    defVar(ds, "edge_clamped", clamped, ("station",),
           attrib = ["note" => "1 = 3x3 block clipped at a face seam (from the site file)"])
    defVar(ds, "one_sided_u", one_u, ("station",),
           attrib = ["note" => "1 = east U face lies on the next face; U uses the west face only"])
    defVar(ds, "one_sided_v", one_v, ("station",),
           attrib = ["note" => "1 = north V face lies on the next face; V uses the south face only"])
    defVar(ds, "bottom_depth", depth, ("station",), attrib = ["units" => "m"])
    defVar(ds, "RC", a1.RC, ("depth",), attrib = ["units" => "m"])
    defVar(ds, "DRF", a1.DRF, ("depth",), attrib = ["units" => "m"])
    defVar(ds, "RF", a1.RF, ("depth_p1",), attrib = ["units" => "m"])
    defVar(ds, "wet", wet, ("station", "depth"))
    defVar(ds, "hFacC", hFacC, ("station", "depth"),
           attrib = ["note" => "from the grid; valid from ~April 2023 only -- use 'wet'"])
    defVar(ds, "hFacS_j1", hFacS_j1, ("station", "depth"),
           attrib = ["note" => "open fraction of the north (j+1) V face of the centre cell (part 2 file); filled V there least accurate where < 0.3"])
    defVar(ds, "have", have, ("time", "station"))
    defVar(ds, "source", source, ("time", "station"),
           attrib = ["note" => "1 = full 3-D output hour; 2 = every5 + sections hour (part 2 only)"])
    defVar(ds, "partial", partial, ("time", "station"),
           attrib = ["note" => "1 = an input file of that hour was missing or truncated (Dan); centre column not affected"])
    defVar(ds, "Vj1_filled", Vj1_filled, ("time", "station", "depth"),
           attrib = ["note" => "V on the north (j+1) face of the centre cell: 0 model output; 1 filled by continuity + Eta + every5 residual interpolation; 2 filled by continuity + Eta only. Enters U_east on faces 4-5, V_north on faces 1-2. 0 throughout part 1."])
    defVar(ds, "Vj1_check_rms", chk, ("time", "station"),
           attrib = ["units" => "cm/s", "note" => "Dan: full hours of part 2, rms of (fill from every5 levels alone - true V(j+1)); NaN otherwise"])
    defVar(ds, "U_east", U_east, ("time", "station", "depth"), attrib = ["units" => "m/s"])
    defVar(ds, "V_north", V_north, ("time", "station", "depth"), attrib = ["units" => "m/s"])
    defVar(ds, "Theta", Theta, ("time", "station", "depth"))
    defVar(ds, "Salt", Salt, ("time", "station", "depth"))
    ds.attrib["note"] = "Model-native U,V averaged to the centre cell (2,2) on the C-grid " *
                        "(U: west+east faces along model i, V: south+north faces along model j), " *
                        "then rotated to east/north with AngleCS/AngleSN. Theta, Salt at the centre cell."
    ds.attrib["source_part1"] = sites_dir1 * " ($(a1.time[1]) to $(a1.time[end]))"
    ds.attrib["source_part2"] = sites_dir2 * " ($(b1.time[1]) to $(b1.time[end]))"
    ds.attrib["script"] = "Codes/Mooring/Dan_data_org_v4.jl"
end
println("Saved -> $outfile")
