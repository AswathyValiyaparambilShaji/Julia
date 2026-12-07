using NCDatasets, Statistics, Printf, Dates

# Dan_data_org_v3.jl
#
# Builds Moorings_88_combined_v3.nc from the 3x3 mooring extraction in
#   /nobackupp27/dbwhitt/llc_4320/OUT/regions/moorings/sites/site_NNNN.nc
# Arrays in the site files are (cellrow, cellcol, k, time); on every face
# cellcol = model i and cellrow = model j; U, V are model-native (C-grid):
#   U[r, c] is on the west face of cell (r, c), V[r, c] on its south face.
#
# Change from Dan_data_org.jl (which wrote Moorings_88_combined_v2n.nc):
#   the old script rotated U, V at every 3x3 point and THEN averaged U_east
#   along cellcol and V_north along cellrow. That averages the V part of
#   U_east and the U part of V_north in the wrong direction. On faces 1-2
#   (AngleCS = 1, AngleSN = 0) it makes no difference; on faces 4-5
#   (AngleCS = 0, AngleSN = -1, 64 of the 88 sites) U_east and V_north ended
#   up half a cell off the centre in both directions, at two different points.
#
#   Here U, V are first averaged to the centre cell (2,2) in model directions,
#   then rotated with the site's AngleCS/AngleSN:
#       uC = (U[2,2] + U[2,3]) / 2        west + east face   (along model i)
#       vC = (V[2,2] + V[3,2]) / 2        south + north face (along model j)
#       U_east  = AngleCS*uC - AngleSN*vC
#       V_north = AngleSN*uC + AngleCS*vC
#   Theta and Salt are taken at the centre cell (2,2), so all four variables
#   are at the same point.
#
#   Sites with edge_clamped = 1 (3x3 block clipped at a face seam): if the
#   east column or north row is a copy of the centre, the missing face lies on
#   the next face, so only the face inside the block is used (one-sided) and
#   the site is flagged in 'one_sided_u' / 'one_sided_v'.
#
# Also new in the output: iter, edge_clamped, one_sided_u, one_sided_v.
# The log lists, per site, the rms change from the old method and whether the
# number of wet levels at the centre changes in time (Dan's note: hFacC holds
# only from ~April 2023; earlier snapshots used different masks).

sites_dir    = "/nobackupp27/dbwhitt/llc_4320/OUT/regions/moorings/sites/"
outfile      = "/nobackup/avaliyap/V2/Moorings/Moorings_88_combined_v3.nc"
logfile      = "/nobackup/avaliyap/V2/Moorings/build_mooring_netcdf_v3_log.txt"
wanted_sites = 1:88

isfile(outfile) && error("$outfile already exists -- rename or remove it first")
mkpath(dirname(outfile))

rmsw(x) = isempty(x) ? NaN : sqrt(mean(abs2, x))

function load_site(f)
    ds = NCDataset(f, "r")
    a  = ds.attrib
    CS, SN = Float64(a["AngleCS"]), Float64(a["AngleSN"])
    rows, cols = collect(a["cell_rows_0based"]), collect(a["cell_cols_0based"])
    s = (site_id = a["site"], lat = a["lat"], lon = a["lon"], face = a["face"],
         CS = CS, SN = SN, depth = a["Depth"], clamped = Int32(a["edge_clamped"]),
         rows = rows, cols = cols,
         RC = Array(ds["RC"]), RF = Array(ds["RF"]), DRF = Array(ds["DRF"]),
         wet = Array(ds["wet"]), hFacC = Float64.(Array(ds["hFacC"])),
         time = Array(ds["time"]), iter = Array(ds["iter"]), have = Array(ds["have"]))
    U     = ds["U"][:, :, :, :]
    V     = ds["V"][:, :, :, :]
    Theta = ds["Theta"][2, 2, :, :]
    Salt  = ds["Salt"][2, 2, :, :]
    close(ds)

    # one-sided at a clamped seam: east column / north row is a copy of the centre
    one_u = cols[3] == cols[2]
    one_v = rows[3] == rows[2]
    dupU  = one_u ? maximum(abs.(U[2, 3, :, :] .- U[2, 2, :, :])) : NaN
    dupV  = one_v ? maximum(abs.(V[3, 2, :, :] .- V[2, 2, :, :])) : NaN

    U22 = Float64.(U[2, 2, :, :]); U23 = Float64.(U[2, 3, :, :]); U32 = Float64.(U[3, 2, :, :])
    V22 = Float64.(V[2, 2, :, :]); V32 = Float64.(V[3, 2, :, :]); V23 = Float64.(V[2, 3, :, :])

    # 1) average to the centre cell in model directions, 2) rotate
    uC = one_u ? U22 : 0.5 .* (U22 .+ U23)
    vC = one_v ? V22 : 0.5 .* (V22 .+ V32)
    U_east  = CS .* uC .- SN .* vC
    V_north = SN .* uC .+ CS .* vC
    T  = Float64.(Theta)
    Sa = Float64.(Salt)

    # old method (Dan_data_org.jl), only for the log
    U_old = 0.5 .* ((CS .* U22 .- SN .* V22) .+ (CS .* U23 .- SN .* V23))
    V_old = 0.5 .* ((SN .* U22 .+ CS .* V22) .+ (SN .* U32 .+ CS .* V32))

    # missing snapshots and dry levels -> 0 (use 'have' and 'wet' to exclude them)
    for A in (U_east, V_north, T, Sa, U_old, V_old)
        A[:, s.have .== 0] .= 0
        A[s.wet .== 0, :]  .= 0
    end

    # diagnostics
    w   = s.wet .== 1
    du  = rmsw(vec(U_east[w, :] .- U_old[w, :])); su = rmsw(vec(U_east[w, :]))
    dv  = rmsw(vec(V_north[w, :] .- V_old[w, :])); sv = rmsw(vec(V_north[w, :]))
    nw  = [count(!=(0), Theta[:, t]) for t in axes(Theta, 2)]
    lastchange = findlast(t -> nw[t] != nw[end], eachindex(nw))

    return merge(s, (U_east = U_east, V_north = V_north, Theta = T, Salt = Sa,
                     one_u = one_u, one_v = one_v, dupU = dupU, dupV = dupV,
                     du = du, su = su, dv = dv, sv = sv,
                     nw_min = minimum(nw), nw_max = maximum(nw), nw_end = nw[end],
                     lastchange = lastchange))
end

site_number(f) = parse(Int, match(r"site_(\d+)\.nc$", f).captures[1])
files = filter(f -> occursin(r"^site_\d+\.nc$", f), readdir(sites_dir))
files = sort(filter(f -> site_number(f) in wanted_sites, files), by = site_number)
N = length(files)
N == length(wanted_sites) || error("Expected $(length(wanted_sites)) sites, found $N")

logio = open(logfile, "w")
logp(x...) = (println(logio, x...); println(x...); flush(logio))

s1 = load_site(joinpath(sites_dir, files[1]))
nz, nt = length(s1.RC), length(s1.time)

lon = zeros(N); lat = zeros(N); CS = zeros(N); SN = zeros(N); depth = zeros(N)
face = zeros(Int32, N); site_id = zeros(Int32, N); clamped = zeros(Int32, N)
one_u = zeros(Int32, N); one_v = zeros(Int32, N)
SU = fill(NaN, N); DU = fill(NaN, N); SV = fill(NaN, N); DV = fill(NaN, N)
wet = zeros(Int32, N, nz); hFacC = zeros(N, nz); have = zeros(Int32, nt, N)
U_east = zeros(Float32, nt, N, nz); V_north = zeros(Float32, nt, N, nz)
Theta  = zeros(Float32, nt, N, nz); Salt    = zeros(Float32, nt, N, nz)

logp("site  face   lat     lon     CS     SN   clamp 1side(u,v)  rmsU  dU_old  rmsV  dV_old   wet levels (min/max/end, last change)")
for (p, f) in enumerate(files)
    s = p == 1 ? s1 : load_site(joinpath(sites_dir, f))
    s.time == s1.time || (logp("SKIP $f: time axis differs from site 1"); continue)

    lon[p], lat[p], CS[p], SN[p], depth[p] = s.lon, s.lat, s.CS, s.SN, s.depth
    face[p], site_id[p], clamped[p] = s.face, s.site_id, s.clamped
    one_u[p], one_v[p] = s.one_u, s.one_v
    wet[p, :], hFacC[p, :], have[:, p] = s.wet, s.hFacC, s.have
    SU[p], DU[p], SV[p], DV[p] = s.su, s.du, s.sv, s.dv

    # (k,t) -> (t,k)
    U_east[:, p, :]  = Float32.(s.U_east')
    V_north[:, p, :] = Float32.(s.V_north')
    Theta[:, p, :]   = Float32.(s.Theta')
    Salt[:, p, :]    = Float32.(s.Salt')

    lc = s.lastchange === nothing ? "constant" : "last differs at " * string(s1.time[s.lastchange])
    logp(@sprintf("%4d  %d  %7.2f %7.2f %+.3f %+.3f   %d     %d,%d     %.4f %.4f  %.4f %.4f   %d/%d/%d  %s",
                  s.site_id, s.face, s.lat, s.lon, s.CS, s.SN, s.clamped, s.one_u, s.one_v,
                  s.su, s.du, s.sv, s.dv, s.nw_min, s.nw_max, s.nw_end, lc))
    (s.one_u || s.one_v) && logp(@sprintf("      clamped site: max|copy - centre| U %.3g  V %.3g (0 = true copy)", s.dupU, s.dupV))
end

# summary of the change from the old method, by face
logp("\nchange from the old method (Dan_data_org.jl), median over sites, all wet levels and times:")
logp("            sites   rms U_east  rms change   rms V_north  rms change   (m/s)")
for fc in sort(unique(face[face .> 0]))
    idx = findall(==(fc), face)
    logp(@sprintf("  face %d     %3d    %.4f      %.4f       %.4f      %.4f", fc, length(idx),
                  median(SU[idx]), median(DU[idx]), median(SV[idx]), median(DV[idx])))
end

isfile(outfile) && error("$outfile appeared during the run -- not overwriting")
NCDataset(outfile, "c") do ds
    defDim(ds, "time", nt); defDim(ds, "station", N)
    defDim(ds, "depth", nz); defDim(ds, "depth_p1", nz + 1)

    defVar(ds, "time", s1.time, ("time",), attrib = ["units" => "hours since 2023-01-01 00:00:00"])
    defVar(ds, "iter", s1.iter, ("time",), attrib = ["long_name" => "model iteration (720 per hour)"])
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
    defVar(ds, "RC", s1.RC, ("depth",), attrib = ["units" => "m"])
    defVar(ds, "DRF", s1.DRF, ("depth",), attrib = ["units" => "m"])
    defVar(ds, "RF", s1.RF, ("depth_p1",), attrib = ["units" => "m"])
    defVar(ds, "wet", wet, ("station", "depth"))
    defVar(ds, "hFacC", hFacC, ("station", "depth"),
           attrib = ["note" => "from the grid; valid from ~April 2023 only -- use 'wet'"])
    defVar(ds, "have", have, ("time", "station"))
    defVar(ds, "U_east", U_east, ("time", "station", "depth"), attrib = ["units" => "m/s"])
    defVar(ds, "V_north", V_north, ("time", "station", "depth"), attrib = ["units" => "m/s"])
    defVar(ds, "Theta", Theta, ("time", "station", "depth"))
    defVar(ds, "Salt", Salt, ("time", "station", "depth"))
    ds.attrib["note"] = "Model-native U,V averaged to the centre cell (2,2) on the C-grid " *
                        "(U: west+east faces along model i, V: south+north faces along model j), " *
                        "then rotated to east/north with AngleCS/AngleSN. Theta, Salt at the centre cell."
    ds.attrib["source"] = sites_dir
    ds.attrib["script"] = "Codes/Mooring/Dan_data_org_v3.jl"
end

logp("Saved -> $outfile")
close(logio)
