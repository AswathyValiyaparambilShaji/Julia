# =============================================================================
# Model (MITgcm) vs mooring modal energy flux -- GLOBAL + IWAP figures
#
#  FIG 1 : map of all mooring locations (historical = one colour, IWAP = other)
#  FIG 2 : global flux-vector map, mode 1 (historical moorings, model vs obs)
#  FIG 3 : global flux-vector map, mode 2
#  FIG 4 : IWAP flux-vector maps, mode 1 and mode 2 as two subplots
#  FIG 5 : historical moorings, bars of |F| (top) and direction (bottom), mode 1
#  FIG 6 : same, mode 2
#  FIG 7 : IWAP moorings, bars of |F| and direction, mode 1
#  FIG 8 : same, mode 2
#  then  : SECTION 9  bridge (builds sites / all_sites / iwap_sites)
#          SECTION 10 statistics (CSV + printed summary)
#          SECTION 11 FIG 9: magnitude / direction scatter, mode 1 | mode 2
#
#  * IWAP MOORING fluxes are rotated by THETA_ROT (model is not rotated).
#  * Vectors and bars need a model value, so they use only moorings that have
#    a model station within MATCH_TOL_DEG. FIG 1 shows every mooring.
# =============================================================================




using NCDatasets, MAT, Statistics, CairoMakie, GeoMakie, Printf, Random




# ----------------------------------------------------------------------------
# 0) PATHS & SETTINGS -- EDIT THESE
# ----------------------------------------------------------------------------
model_flux_ncfile = "/home/aswathy/mnt/data/aswathy/MITgcm_NAS/Moorings/Mooring_modal_fluxes_v2n.nc"
file_hist = "/home/aswathy/mnt/data/aswathy/Mooring_Data/Flux_mooring_timeseries_ALL.mat"       # 79 historical
file_iwap = "/home/aswathy/mnt/data/aswathy/Mooring_Data/Flux_mooring_timeseries_ALL_IWAP.mat"  # IWAP


FIGDIR = "/home/aswathy/mnt/data/aswathy/Mooring_Data/Global_IWAP_figs/"
mkpath(FIGDIR)


MATCH_TOL_DEG = 0.05      # lat/lon matching tolerance (degrees)
THETA_ROT     = pi / 3    # 60 deg rotation of the IWAP mooring fluxes


MAP_EXTENT = :world       # :world -> whole globe ; :stations -> zoom to all moorings
LABEL_GLOBAL_VECTORS = false   # station labels on FIG 2/3 (79 labels get crowded)


COL_HIST  = :steelblue    # FIG 1: historical moorings
COL_IWAP  = :darkorange   # FIG 1: IWAP moorings
COL_MODEL = :crimson      # vectors / bars: model
COL_OBS   = :steelblue    # vectors / bars: mooring


GLOBAL_W   = 1400         # width (px) of global maps
IWAP_W     = 620          # width (px) of each IWAP map subplot
ARROW_FRAC_GLOBAL = 0.07  # longest arrow = this fraction of the map height (global)
ARROW_FRAC_IWAP   = 0.25  # same for the IWAP maps


BAR_W_PER_STATION = 24    # px per mooring in the bar plots
BAR_W_MIN = 700           # minimum bar-plot width (px)
BAR_H     = 340           # height (px) of each bar subplot


# used by the statistics section (10-11)
MODES    = [1, 2]                         # modes to analyse
TAG      = "v2n"                          # suffix for output file names
ROT_IWAP = round(Int, rad2deg(THETA_ROT)) # rotation in degrees (labels only)




# ----------------------------------------------------------------------------
# 1) LOAD MODEL FLUXES (kW/m, depth-integrated, time-averaged)
# ----------------------------------------------------------------------------
ds = NCDataset(model_flux_ncfile, "r")
lon_m = Float64.(Array(ds["lon"]))
lat_m = Float64.(Array(ds["lat"]))
Fu1_m = Float64.(Array(ds["Fu_mode1"])); Fv1_m = Float64.(Array(ds["Fv_mode1"]))
Fu2_m = Float64.(Array(ds["Fu_mode2"])); Fv2_m = Float64.(Array(ds["Fv_mode2"]))
close(ds)
println("Loaded $(length(lat_m)) model stations")




# ----------------------------------------------------------------------------
# 2) LOAD MOORINGS
# ----------------------------------------------------------------------------
function load_mooring_mat(path)
    f = matopen(path)
    lato = vec(read(f, "lato")); lono = vec(read(f, "lono"))
    Fuo  = read(f, "Fuo");       Fvo  = read(f, "Fvo")
    close(f)
    if ndims(Fuo) == 3            # (mooring, mode, time) -> NaN-aware time mean
        n1, n2, _ = size(Fuo)
        Fu2d = fill(NaN, n1, n2); Fv2d = fill(NaN, n1, n2)
        for i in 1:n1, j in 1:n2
            vu = filter(!isnan, @view Fuo[i, j, :]); vv = filter(!isnan, @view Fvo[i, j, :])
            Fu2d[i, j] = isempty(vu) ? NaN : mean(vu)
            Fv2d[i, j] = isempty(vv) ? NaN : mean(vv)
        end
        Fuo, Fvo = Fu2d, Fv2d
    end
    return Float64.(lato), Float64.(lono), Float64.(Fuo), Float64.(Fvo)
end


lat_h, lon_h, Fuo_h, Fvo_h = load_mooring_mat(file_hist)   # historical
lat_i, lon_i, Fuo_i, Fvo_i = load_mooring_mat(file_iwap)   # IWAP


# rotate the IWAP mooring fluxes (both modes)
Fuo_i, Fvo_i = cos(THETA_ROT) .* Fuo_i .- sin(THETA_ROT) .* Fvo_i,
               sin(THETA_ROT) .* Fuo_i .+ cos(THETA_ROT) .* Fvo_i


println("Historical: $(length(lat_h)) moorings")
println("IWAP:       $(length(lat_i)) moorings")


lon180(x) = mod(x + 180, 360) - 180




# ----------------------------------------------------------------------------
# 3) MATCH EACH MOORING TO ITS MODEL STATION
# ----------------------------------------------------------------------------
lon_m360 = mod.(lon_m, 360)


function nearest_station(lat0, lon0; tol = MATCH_TOL_DEG)
    d2 = (lat_m .- lat0) .^ 2 .+ (lon_m360 .- mod(lon0, 360)) .^ 2
    j = argmin(d2)
    return sqrt(d2[j]) <= tol ? j : nothing
end


struct Entry
    dataset::Symbol   # :HIST or :IWAP
    idx::Int          # mooring number in its .mat file
    station::Int      # matched model station
    lat::Float64
    lon::Float64      # -180..180
end


E_hist = Entry[]; E_iwap = Entry[]
for (dsname, lats, lons, store) in ((:HIST, lat_h, lon_h, E_hist), (:IWAP, lat_i, lon_i, E_iwap))
    for i in eachindex(lats)
        (isnan(lats[i]) || isnan(lons[i])) && continue
        s = nearest_station(lats[i], lons[i])
        if s === nothing
            println("  (dsname)#(i) (lat=(lats[i]),lon=(lons[i])): no model station within $(MATCH_TOL_DEG)° -> skipped")
            continue
        end
        push!(store, Entry(dsname, i, s, lats[i], lon180(lons[i])))
    end
end
println("Matched to model: historical (length(Ehist))/(length(lat_h)), IWAP (length(Eiwap))/(length(lat_i))")


label_of(e::Entry) = e.dataset == :IWAP ? "IWAP$(e.idx)" : "M$(e.idx)"


model_uv(e::Entry, mode) = mode == 1 ? (Fu1_m[e.station], Fv1_m[e.station]) :
                                       (Fu2_m[e.station], Fv2_m[e.station])
obs_uv(e::Entry, mode) = e.dataset == :IWAP ? (Fuo_i[e.idx, mode], Fvo_i[e.idx, mode]) :
                                              (Fuo_h[e.idx, mode], Fvo_h[e.idx, mode])


function flux_arrays(E, mode)
    m = [model_uv(e, mode) for e in E]; o = [obs_uv(e, mode) for e in E]
    return first.(m), last.(m), first.(o), last.(o)
end


direction360(u, v) = mod(atand(v, u), 360.0)   # 0 = east, counter-clockwise




# ----------------------------------------------------------------------------
# 4) PLOTTING HELPERS
# ----------------------------------------------------------------------------
add_land!(ax) = poly!(ax, GeoMakie.land(); color = :lightgray, strokecolor = :gray40, strokewidth = 0.5)


function fit_aspect(l, aspect)
    x0, x1, y0, y1 = l
    w = x1 - x0; h = y1 - y0
    if w / h < aspect
        e = (aspect * h - w) / 2; x0 -= e; x1 += e
    else
        e = (w / aspect - h) / 2; y0 -= e; y1 += e
    end
    return (max(x0, -180.0), min(x1, 180.0), max(y0, -90.0), min(y1, 90.0))
end


function zoom_limits(lats, lons; pad = 5.0, frac = 0.0, aspect = 2.0)
    ok = .!isnan.(lats) .& .!isnan.(lons)
    x = lons[ok]; y = lats[ok]
    px = max(frac * (maximum(x) - minimum(x)), pad)
    py = max(frac * (maximum(y) - minimum(y)), pad)
    l = (minimum(x) - px, maximum(x) + px, minimum(y) - py, maximum(y) + py)
    return fit_aspect(l, aspect)
end


global_limits() = MAP_EXTENT == :world ? (-180.0, 180.0, -80.0, 80.0) :
    zoom_limits(vcat(lat_h, lat_i), lon180.(vcat(lon_h, lon_i)); pad = 5.0)


map_height(l, w) = w * (l[4] - l[3]) / (l[2] - l[1])


# Arrows as line segments (shaft + 2 head strokes), in lon/lat units
function arrow_xy(x, y, u, v, scale; headfrac = 0.3, headang = 25.0)
    xs = Float64[]; ys = Float64[]
    for i in eachindex(x)
        (isnan(u[i]) || isnan(v[i])) && continue
        dx = u[i] * scale; dy = v[i] * scale
        L = hypot(dx, dy); L == 0 && continue
        xe = x[i] + dx; ye = y[i] + dy
        th = atan(dy, dx); hl = headfrac * L
        h1 = th + pi - deg2rad(headang); h2 = th + pi + deg2rad(headang)
        append!(xs, [x[i], xe, NaN, xe, xe + hl * cos(h1), NaN, xe, xe + hl * cos(h2), NaN])
        append!(ys, [y[i], ye, NaN, ye, ye + hl * sin(h1), NaN, ye, ye + hl * sin(h2), NaN])
    end
    return xs, ys
end


function nice_ref(x)
    x <= 0 && return 1.0
    e = floor(log10(x)); f = x / 10^e
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * 10^e
end


panel_label!(pos, s) = Label(pos[1, 1, TopLeft()], s; fontsize = 20, font = :bold,
                             padding = (0, 10, 8, 0), halign = :right)


# Model (red) vs mooring (blue) arrows on a GeoAxis
function draw_vectors!(ax, E, mode, lims; frac, labels = false)
    x = [e.lon for e in E]; y = [e.lat for e in E]
    mu, mv, ou, ov = flux_arrays(E, mode)
    allmag = filter(!isnan, vcat(hypot.(mu, mv), hypot.(ou, ov)))
    maxmag = isempty(allmag) ? 1.0 : maximum(allmag)
    scale  = frac * (lims[4] - lims[3]) / maxmag
    xo, yo = arrow_xy(x, y, ou, ov, scale)
    xm, ym = arrow_xy(x, y, mu, mv, scale)
    lines!(ax, xo, yo; color = COL_OBS,   linewidth = 1.8)
    lines!(ax, xm, ym; color = COL_MODEL, linewidth = 1.8)
    scatter!(ax, x, y; color = :black, markersize = 4)
    if labels
        ukeys = unique(collect(zip(x, y)))
        labs  = label_of.(E)
        ulabs = [join(labs[(x .== k[1]) .& (y .== k[2])], "/") for k in ukeys]
        text!(ax, first.(ukeys), last.(ukeys); text = ulabs, fontsize = 9,
              offset = (-5, -12), color = :gray20)
    end
    # reference arrow, lower-left corner
    ref = nice_ref(0.5 * maxmag)
    rx = lims[1] + 0.05 * (lims[2] - lims[1]); ry = lims[3] + 0.08 * (lims[4] - lims[3])
    rxs, rys = arrow_xy([rx], [ry], [ref], [0.0], scale)
    lines!(ax, rxs, rys; color = :black, linewidth = 2)
    text!(ax, rx, ry; text = @sprintf("%g kW/m", ref), fontsize = 11, offset = (0, 6))
    return ax
end


vec_legend_elems() = [LineElement(color = COL_MODEL, linewidth = 2.5),
                      LineElement(color = COL_OBS,   linewidth = 2.5)]


# Bar figure: |F| (top) and direction (bottom), model vs mooring
function bar_figure(E, mode, title, outfile; obs_label = "Mooring (obs)")
    n = length(E)
    labs = label_of.(E)
    mu, mv, ou, ov = flux_arrays(E, mode)
    mag_m = hypot.(mu, mv); mag_o = hypot.(ou, ov)
    dir_m = direction360.(mu, mv); dir_o = direction360.(ou, ov)


    valid = .!isnan.(mag_m) .& .!isnan.(mag_o)
    if any(valid)
        pdiff = mean(100 .* (mag_m[valid] .- mag_o[valid]) ./ mag_o[valid])
        dang  = mean(abs.(mod.(dir_m[valid] .- dir_o[valid] .+ 180, 360) .- 180))
        @printf("  %s: mean Δ|F| = %.1f%%, mean |Δθ| = %.1f° (%d/%d valid)\n",
                title, pdiff, dang, count(valid), n)
    end


    xs   = vcat(1:n, 1:n)
    grp  = vcat(fill(1, n), fill(2, n))
    cols = [k == 1 ? COL_MODEL : COL_OBS for k in grp]
    w    = max(BAR_W_MIN, BAR_W_PER_STATION * n)
    xl   = (0.4, n + 0.6)


    fig = Figure(figure_padding = 12)
    Label(fig[1, 1], title; fontsize = 20, font = :bold)
    ax1 = Axis(fig[2, 1]; ylabel = "|F| (kW/m)", xticks = (1:n, labs),
               limits = (xl, (0, nothing)))
    ax2 = Axis(fig[3, 1]; ylabel = "Direction (°)", xlabel = "Mooring",
               xticks = (1:n, labs), xticklabelrotation = pi / 2,
               yticks = 0:90:360, limits = (xl, (0, 360)))


    # grey shading on moorings that share a site (same model station)
    st = [e.station for e in E]
    shared = [k for s in unique(st) for k in [findall(==(s), st)] if length(k) > 1]
    for k in shared, j in k
        vspan!(ax1, j - 0.5, j + 0.5; color = (:gray, 0.18))
        vspan!(ax2, j - 0.5, j + 0.5; color = (:gray, 0.18))
    end


    barplot!(ax1, xs, vcat(mag_m, mag_o); dodge = grp, color = cols)
    barplot!(ax2, xs, vcat(dir_m, dir_o); dodge = grp, color = cols)
    hidexdecorations!(ax1; grid = false, ticks = false)
    linkxaxes!(ax1, ax2)
    panel_label!(fig[2, 1], "(a)")
    panel_label!(fig[3, 1], "(b)")


    el  = Any[PolyElement(color = COL_MODEL), PolyElement(color = COL_OBS)]
    lab = ["Model (MITgcm)", obs_label]
    if !isempty(shared)
        push!(el, PolyElement(color = (:gray, 0.18))); push!(lab, "same site, different deployments")
    end
    Legend(fig[4, 1], el, lab; orientation = :horizontal, tellwidth = false, framevisible = false)


    colsize!(fig.layout, 1, Fixed(w))
    rowsize!(fig.layout, 2, Fixed(BAR_H))
    rowsize!(fig.layout, 3, Fixed(BAR_H))
    rowgap!(fig.layout, 8)
    resize_to_layout!(fig)
    display(fig)
    save(outfile, fig)
    println("Saved: $outfile")
    return fig
end




# ----------------------------------------------------------------------------
# FIG 1) ALL MOORING LOCATIONS
# ----------------------------------------------------------------------------
lims_g = global_limits()


fig1 = Figure(figure_padding = 12)
Label(fig1[1, 1], "Mooring locations"; fontsize = 22, font = :bold)
ax1 = GeoAxis(fig1[2, 1]; dest = "+proj=eqc", limits = lims_g)
add_land!(ax1)
scatter!(ax1, lon180.(lon_h), lat_h; color = COL_HIST, markersize = 9,
         strokecolor = :black, strokewidth = 0.4,
         label = "Historical moorings ($(count(!isnan, lat_h)))")
scatter!(ax1, lon180.(lon_i), lat_i; color = COL_IWAP, marker = :diamond, markersize = 12,
         strokecolor = :black, strokewidth = 0.4,
         label = "IWAP moorings ($(count(!isnan, lat_i)))")
Legend(fig1[3, 1], ax1; orientation = :horizontal, tellwidth = false, framevisible = false)
colsize!(fig1.layout, 1, Fixed(GLOBAL_W))
rowsize!(fig1.layout, 2, Fixed(map_height(lims_g, GLOBAL_W)))
rowgap!(fig1.layout, 8)
resize_to_layout!(fig1)
display(fig1)
save(joinpath(FIGDIR, "Fig1_mooring_locations.png"), fig1)
println("Saved: Fig1_mooring_locations.png")




# ----------------------------------------------------------------------------
# FIG 2 & 3) GLOBAL VECTOR MAPS (historical moorings), mode 1 and mode 2
# ----------------------------------------------------------------------------
for mode in 1:2
    fig = Figure(figure_padding = 12)
    Label(fig[1, 1], "Mode-$mode energy flux: model vs historical moorings";
          fontsize = 22, font = :bold)
    ax = GeoAxis(fig[2, 1]; dest = "+proj=eqc", limits = lims_g)
    add_land!(ax)
    draw_vectors!(ax, E_hist, mode, lims_g; frac = ARROW_FRAC_GLOBAL,
                  labels = LABEL_GLOBAL_VECTORS)
    Legend(fig[3, 1], vec_legend_elems(), ["Model (MITgcm)", "Mooring (obs)"];
           orientation = :horizontal, tellwidth = false, framevisible = false)
    colsize!(fig.layout, 1, Fixed(GLOBAL_W))
    rowsize!(fig.layout, 2, Fixed(map_height(lims_g, GLOBAL_W)))
    rowgap!(fig.layout, 8)
    resize_to_layout!(fig)
    display(fig)
    fname = "Fig(mode+1)vectorsglobalmode(mode).png"
    save(joinpath(FIGDIR, fname), fig)
    println("Saved: $fname")
end




# ----------------------------------------------------------------------------
# FIG 4) IWAP VECTOR MAPS, mode 1 | mode 2
# ----------------------------------------------------------------------------
if isempty(E_iwap)
    @warn "No IWAP moorings matched to the model -- skipping FIG 4, 7, 8."
else
    lims_i = zoom_limits([e.lat for e in E_iwap], [e.lon for e in E_iwap];
                         pad = 0.5, frac = 0.25, aspect = 1.2)
    fig4 = Figure(figure_padding = 12)
    Label(fig4[1, 1:2], "IWAP energy flux: model vs mooring (mooring rotated 60°)";
          fontsize = 22, font = :bold)
    for mode in 1:2
        ax = GeoAxis(fig4[2, mode]; dest = "+proj=eqc", limits = lims_i, title = "Mode $mode")
        add_land!(ax)
        draw_vectors!(ax, E_iwap, mode, lims_i; frac = ARROW_FRAC_IWAP, labels = true)
        panel_label!(fig4[2, mode], mode == 1 ? "(a)" : "(b)")
        colsize!(fig4.layout, mode, Fixed(IWAP_W))
    end
    Legend(fig4[3, 1:2], vec_legend_elems(), ["Model (MITgcm)", "Mooring (obs), rotated 60°"];
           orientation = :horizontal, tellwidth = false, framevisible = false)
    rowsize!(fig4.layout, 2, Fixed(map_height(lims_i, IWAP_W)))
    colgap!(fig4.layout, 30); rowgap!(fig4.layout, 8)
    resize_to_layout!(fig4)
    display(fig4)
    save(joinpath(FIGDIR, "Fig4_vectors_IWAP_mode1_mode2.png"), fig4)
    println("Saved: Fig4_vectors_IWAP_mode1_mode2.png")
end




# ----------------------------------------------------------------------------
# FIG 5 & 6) BARS, historical moorings (ordered M1, M2, ...)
# ----------------------------------------------------------------------------
E_hist_sorted = sort(E_hist, by = e -> e.idx)
for mode in 1:2
    bar_figure(E_hist_sorted, mode, "Historical moorings — Mode $mode",
               joinpath(FIGDIR, "Fig(mode+4)barshistoricalmode(mode).png"))
end




# ----------------------------------------------------------------------------
# FIG 7 & 8) BARS, IWAP moorings
# ----------------------------------------------------------------------------
E_iwap_sorted = sort(E_iwap, by = e -> e.idx)
if !isempty(E_iwap_sorted)
    for mode in 1:2
        bar_figure(E_iwap_sorted, mode, "IWAP moorings — Mode $mode",
                   joinpath(FIGDIR, "Fig(mode+6)barsIWAPmode(mode).png");
                   obs_label = "Mooring (obs), rotated 60°")
    end
end




# =============================================================================
# 9) BRIDGE: build the per-mooring records used by the statistics section
#    Each record holds label, dataset group, model station, position and the
#    model / observed flux components for every mode (indexed by mode number).
# =============================================================================
function make_site(e::Entry)
    nm = maximum(MODES)
    ou = fill(NaN, nm); ov = fill(NaN, nm); mu = fill(NaN, nm); mv = fill(NaN, nm)
    for m in MODES
        ou[m], ov[m] = obs_uv(e, m)
        mu[m], mv[m] = model_uv(e, m)
    end
    return (label   = label_of(e),
            group   = e.dataset == :IWAP ? "IWAP" : "ALL",
            station = e.station,
            lon     = e.lon,
            lat     = e.lat,
            obs_u = ou, obs_v = ov, mod_u = mu, mod_v = mv)
end


all_sites  = [make_site(e) for e in E_hist_sorted]   # historical ("ALL") moorings
iwap_sites = [make_site(e) for e in E_iwap_sorted]   # IWAP moorings (obs already rotated)
sites      = vcat(all_sites, iwap_sites)
println("\nStatistics input: ", length(all_sites), " ALL moorings, ", length(iwap_sites), " IWAP moorings")




#=
=============================================================================
SECTIONS 10-11  :  MODEL vs MOORING FLUX STATISTICS   (no regional split)
-----------------------------------------------------------------------------
Statistics are given for: ALL + IWAP together, ALL moorings, IWAP moorings.
Every percentage is reported together with the mooring count (k / n).
Magnitude bias is reported as "X times" (model / observed).


What is compared: the magnitude and direction of the TIME-MEAN flux vector.


Metrics (per mode and dataset):
  N pairs / N unique model stations
  median model/obs magnitude ratio (X times) + 95 % CI (bootstrap over STATIONS)
  moorings within a factor of 2                 (count and %)
  median |dtheta|, circular-mean dtheta (+ = model CCW of obs)
  moorings within +-DIR_TOL                     (count and %)
  moorings opposing, |dtheta| > 90              (count and %)
  Ev = sqrt( sum|Fm-Fo|^2 / sum|Fo|^2 )   (1 = as bad as predicting zero flux)
  moorings meeting both criteria                (count and %)
  r of log10 magnitudes (secondary, CSV only)


Outputs (in FIGDIR):
  flux_stats_summary_<TAG>.csv, flux_stats_pairs_<TAG>.csv
  IT_flux_mag_dir_modes12_<TAG>.png   (2 x 2 figure, "FIG 9")
=============================================================================
=#


# =============================== SETTINGS ===================================
DIR_TOL  = 20.0    # direction agreement criterion: +-20 deg (40 deg total)
DIR_EXT  = 20.0    # direction axes extend this far past 0 and 360 (keep >= DIR_TOL)
MIN_FLUX = 0.0     # pairs with observed |F| <= MIN_FLUX (kW/m) are excluded
N_BOOT   = 2000    # bootstrap resamples (stations resampled as clusters)
COL_ALLD = :royalblue3    # colour of the ALL moorings in FIG 9
COL_IWAPD = :darkorange   # colour of the IWAP moorings in FIG 9
# =============================================================================




# ----------------------------------------------------------------------------
# 10) STATISTICS
# ----------------------------------------------------------------------------
wrap180(a) = mod(a + 180, 360) - 180          # angle -> -180..180


# "k/n (p%)"
kn(k, n) = n == 0 ? "0/0" : @sprintf("%d/%d (%.0f%%)", k, n, 100 * k / n)


# ratio as "X times"
times_text(r) = !isfinite(r) ? "NaN" :
                r >= 1 ? @sprintf("%.2f times the observed magnitude", r) :
                         @sprintf("%.2f times the observed magnitude (the observed flux is %.2f times the model)", r, 1 / r)


# finite model/mooring pairs of one mode
function collect_pairs(s, mode)
    ou = Float64[p.obs_u[mode] for p in s]; ov = Float64[p.obs_v[mode] for p in s]
    mu = Float64[p.mod_u[mode] for p in s]; mv = Float64[p.mod_v[mode] for p in s]
    ok = isfinite.(ou) .& isfinite.(ov) .& isfinite.(mu) .& isfinite.(mv) .&
         (hypot.(ou, ov) .> MIN_FLUX) .& (hypot.(mu, mv) .> 0)
    lab = String[p.label for p in s]
    sta = Int[p.station for p in s]
    return (lab = lab[ok], sta = sta[ok], ou = ou[ok], ov = ov[ok], mu = mu[ok], mv = mv[ok])
end


take_pairs(d, i) = (lab = d.lab[i], sta = d.sta[i], ou = d.ou[i], ov = d.ov[i], mu = d.mu[i], mv = d.mv[i])


function flux_stats(d)
    n = length(d.ou)
    if n == 0
        return (n = 0, nsta = 0, obs_med = NaN, mod_med = NaN, ratio_med = NaN,
                k_fac2 = 0, dth_absmed = NaN, dth_mean = NaN, k_dir = 0, k_opp = 0,
                Ev = NaN, k_both = 0, r_log = NaN)
    end
    O   = hypot.(d.ou, d.ov)
    M   = hypot.(d.mu, d.mv)
    rat = M ./ O
    dth = wrap180.(atand.(d.mv, d.mu) .- atand.(d.ov, d.ou))      # + = model CCW of obs
    fac2 = (rat .>= 0.5) .& (rat .<= 2)
    dir  = abs.(dth) .<= DIR_TOL
    Ev   = sqrt(sum((d.mu .- d.ou) .^ 2 .+ (d.mv .- d.ov) .^ 2) / sum(O .^ 2))
    return (n          = n,
            nsta       = length(unique(d.sta)),
            obs_med    = median(O),
            mod_med    = median(M),
            ratio_med  = median(rat),
            k_fac2     = count(fac2),
            dth_absmed = median(abs.(dth)),
            dth_mean   = rad2deg(angle(mean(cis.(deg2rad.(dth))))),   # circular mean
            k_dir      = count(dir),
            k_opp      = count(abs.(dth) .> 90),
            Ev         = Ev,
            k_both     = count(fac2 .& dir),
            r_log      = n >= 3 ? cor(log10.(O), log10.(M)) : NaN)
end


# 95 % CI, resampling model STATIONS (moorings sharing a station stay together)
function boot_ci(d, stat; nb = N_BOOT)
    st = unique(d.sta); ns = length(st)
    ns < 3 && return (NaN, NaN)
    groups = [findall(==(k), d.sta) for k in st]
    rng = MersenneTwister(12345)
    v = Float64[]
    for _ in 1:nb
        i = reduce(vcat, groups[rand(rng, 1:ns, ns)])
        x = stat(take_pairs(d, i))
        isfinite(x) && push!(v, x)
    end
    isempty(v) && return (NaN, NaN)
    return (quantile(v, 0.025), quantile(v, 0.975))
end


pct(k, n) = n == 0 ? NaN : 100 * k / n


# groups: all moorings together (ALL + IWAP) first, then each dataset on its own
stat_groups = Tuple{String, Vector}[]
if isempty(iwap_sites)
    push!(stat_groups, ("ALL moorings", all_sites))
else
    push!(stat_groups, ("All moorings (ALL + IWAP)", sites))
    push!(stat_groups, ("ALL moorings", all_sites))
    push!(stat_groups, (string("IWAP (rotated ", ROT_IWAP, " deg)"), iwap_sites))
end


summary_file = joinpath(FIGDIR, string("flux_stats_summary_", TAG, ".csv"))
pair_file    = joinpath(FIGDIR, string("flux_stats_pairs_", TAG, ".csv"))


println("\n==================== MODEL vs MOORING FLUX STATISTICS ====================")
open(summary_file, "w") do io
    println(io, "dataset,mode,n_pairs,n_stations,obs_median_kWm,model_median_kWm,",
                "ratio_median_times,ratio_lo95_times,ratio_hi95_times,",
                "n_within_factor2,pct_within_factor2,",
                "dtheta_absmedian_deg,dtheta_circmean_deg,",
                "n_within_dirtol,pct_within_dirtol,n_opposing_gt90,pct_opposing_gt90,",
                "Ev,Ev_lo95,Ev_hi95,n_mag_and_dir,pct_mag_and_dir,r_log10mag")
    for mode in MODES
        println("\nMode ", mode, "   (direction criterion +-", DIR_TOL, " deg)")
        for (gname, s) in stat_groups
            d  = collect_pairs(s, mode)
            st = flux_stats(d)
            n  = st.n
            rlo, rhi = boot_ci(d, x -> flux_stats(x).ratio_med)
            elo, ehi = boot_ci(d, x -> flux_stats(x).Ev)
            println(io, join(Any[string("\"", gname, "\""), mode, n, st.nsta, st.obs_med, st.mod_med,
                                 st.ratio_med, rlo, rhi,
                                 st.k_fac2, pct(st.k_fac2, n),
                                 st.dth_absmed, st.dth_mean,
                                 st.k_dir, pct(st.k_dir, n), st.k_opp, pct(st.k_opp, n),
                                 st.Ev, elo, ehi, st.k_both, pct(st.k_both, n), st.r_log], ","))
            println("  ", gname)
            @printf("     moorings / model stations   : %d / %d\n", n, st.nsta)
            @printf("     model / observed magnitude  : %.2f times   (95%% CI %.2f - %.2f times)\n", st.ratio_med, rlo, rhi)
            println("     within a factor of 2        : ", kn(st.k_fac2, n))
            @printf("     median |dtheta|             : %.0f deg   (circular mean %.0f deg)\n", st.dth_absmed, st.dth_mean)
            println("     within +-", round(Int, DIR_TOL), " deg              : ", kn(st.k_dir, n))
            println("     opposing (> 90 deg)         : ", kn(st.k_opp, n))
            @printf("     Ev                          : %.2f   (95%% CI %.2f - %.2f)\n", st.Ev, elo, ehi)
            println("     both criteria met           : ", kn(st.k_both, n))
        end
    end
end


open(pair_file, "w") do io
    println(io, "label,dataset,station,lon,lat,mode,obs_u,obs_v,model_u,model_v,",
                "obs_mag,model_mag,ratio_times,obs_dir_deg,model_dir_deg,dtheta_deg")
    for mode in MODES, p in sites
        ou, ov, mu, mv = p.obs_u[mode], p.obs_v[mode], p.mod_u[mode], p.mod_v[mode]
        all(isfinite, (ou, ov, mu, mv)) || continue
        O, M = hypot(ou, ov), hypot(mu, mv)
        to, tm = atand(ov, ou), atand(mv, mu)
        println(io, join(Any[p.label, p.group, p.station,
                             p.lon, p.lat, mode, ou, ov, mu, mv, O, M, M / O,
                             to, tm, wrap180(tm - to)], ","))
    end
end


println("\n---- Draft sentences ----")
for (gname, s) in stat_groups, mode in MODES
    d  = collect_pairs(s, mode)
    st = flux_stats(d)
    n  = st.n
    n == 0 && continue
    rlo, rhi = boot_ci(d, x -> flux_stats(x).ratio_med)
    println(gname, ", mode ", mode, " (", n, " moorings at ", st.nsta, " model stations): ",
            "the modelled flux is typically ", times_text(st.ratio_med),
            @sprintf(" (median ratio; 95%% CI %.2f-%.2f times). ", rlo, rhi),
            st.k_fac2, " of ", n, @sprintf(" moorings (%.0f%%) agree within a factor of 2. ", pct(st.k_fac2, n)),
            @sprintf("The median absolute direction difference is %.0f° (circular mean %.0f°); ", st.dth_absmed, st.dth_mean),
            st.k_dir, " of ", n, @sprintf(" moorings (%.0f%%) agree within ±%.0f° and ", pct(st.k_dir, n), DIR_TOL),
            st.k_opp, " of ", n, @sprintf(" (%.0f%%) differ by more than 90°. ", pct(st.k_opp, n)),
            @sprintf("The normalised vector error is Ev = %.2f, and ", st.Ev),
            st.k_both, " of ", n, @sprintf(" moorings (%.0f%%) meet both criteria.", pct(st.k_both, n)))
    println()
end
println("Saved -> ", summary_file)
println("Saved -> ", pair_file)




# ----------------------------------------------------------------------------
# 11) FIG 9: magnitude (top row) and direction (bottom row), one column per mode
#     Direction panel: 0-360 deg axes extended by DIR_EXT on each side.
#     Every point is drawn ONCE, at the +-360 deg shift (of x, y or both) that
#     lies closest to the 1:1 line while staying inside the extended axes.
#     Shifted points get a thick black outline. The statistics use the true
#     wrapped angle difference, so shifting does not change them.
# ----------------------------------------------------------------------------
dir360(u, v) = mod(atand(v, u), 360)          # 0..360, CCW from east


function shift_to_diag(x, y; lo = -DIR_EXT, hi = 360 + DIR_EXT)
    bx = copy(x); by = copy(y); moved = falses(length(x))
    for k in eachindex(x)
        bestd = abs(y[k] - x[k])
        for sx in (-360, 0, 360), sy in (-360, 0, 360)
            xg = x[k] + sx; yg = y[k] + sy
            (lo <= xg <= hi && lo <= yg <= hi) || continue
            d = abs(yg - xg)
            if d < bestd
                bestd = d; bx[k] = xg; by[k] = yg; moved[k] = (sx != 0 || sy != 0)
            end
        end
    end
    return bx, by, moved
end


lo_s, hi_s = -DIR_EXT, 360 + DIR_EXT
nmod = length(MODES)


plot_groups = [("Historical moorings", all_sites, COL_ALLD, :circle)]
isempty(iwap_sites) || push!(plot_groups, ("IWAP moorings", iwap_sites, COL_IWAPD, :diamond))


fig_stats = Figure(size = (1000, 1000), fontsize = 20, figure_padding = (14, 30, 14, 14))   # (left, right, bottom, top)
ax_font = (titlesize = 24, xlabelsize = 22, ylabelsize = 22, xticklabelsize = 20, yticklabelsize = 20)


println("\nDirection panels: points shifted by ±360° toward the 1:1 line")
ax_leg = nothing                             # panel (b), holds the legend
for (c, mode) in enumerate(MODES)
    # y label only on the left column; right column keeps its tick labels
    global ax_leg
    axm = Axis(fig_stats[1, c]; title = string("(", 'a' + c - 1, ") Mode ", mode, ": flux magnitude"),
               xscale = log10, yscale = log10,
               xlabel = "Mooring |F| (kW/m)", ylabel = c == 1 ? "Model |F| (kW/m)" : "", ax_font...)
    c == 2 && (ax_leg = axm)
    axd = Axis(fig_stats[2, c]; title = string("(", 'a' + nmod + c - 1, ") Mode ", mode, ": flux direction"),
               xlabel = "Mooring direction ", ylabel = c == 1 ? "Model direction (°)" : "",
               xticks = 0:90:360, yticks = 0:90:360, limits = (lo_s, hi_s, lo_s, hi_s), ax_font...)


    # direction background: 1:1 line, 0-360 box
    lines!(axd, [lo_s, hi_s], [lo_s, hi_s]; color = :black, linewidth = 1.2)
    lines!(axd, [0, 360, 360, 0, 0], [0, 0, 360, 360, 0]; color = :gray40, linestyle = :dash, linewidth = 1)


    allM = Float64[]; n_moved = 0; n_tot = 0
    for (lab, s, colr, mk) in plot_groups
        d = collect_pairs(s, mode)
        isempty(d.ou) && continue
        O = hypot.(d.ou, d.ov); M = hypot.(d.mu, d.mv)
        append!(allM, O, M)
        scatter!(axm, O, M; color = colr, marker = mk, markersize = 11, strokecolor = :black, strokewidth = 0.5)


        to = dir360.(d.ou, d.ov); tm = dir360.(d.mu, d.mv)
        bx, by, moved = shift_to_diag(to, tm)
        keep = .!moved
        any(keep)  && scatter!(axd, bx[keep], by[keep]; color = colr, marker = mk,
                               markersize = 11, strokecolor = :black, strokewidth = 0.5)
        any(moved) && scatter!(axd, bx[moved], by[moved]; color = colr, marker = mk,
                               markersize = 12, strokecolor = :black, strokewidth = 2.0)
        for k in findall(moved)
            println(@sprintf("  mode %d  %-8s obs=%6.1f°  model=%6.1f°  -> plotted at (%6.1f, %6.1f)",
                             mode, d.lab[k], to[k], tm[k], bx[k], by[k]))
        end
        n_moved += count(moved); n_tot += length(to)
    end
    println("  Mode ", mode, ": ", n_moved, " of ", n_tot, " points shifted")


    # magnitude: 1:1 and factor-of-2 lines
    if !isempty(allM)
        lo = 10^floor(log10(minimum(allM))); hi = 10^ceil(log10(maximum(allM)))
        lines!(axm, [lo, hi], [lo, hi]; color = :black, linewidth = 1.2)
        lines!(axm, [lo, hi], [2lo, 2hi]; color = :black, linestyle = :dash, linewidth = 1)
        lines!(axm, [lo, hi], [lo / 2, hi / 2]; color = :black, linestyle = :dash, linewidth = 1)
        limits!(axm, lo, hi, lo, hi)
    end
end


# legend (inside panel (b), bottom-right corner)
elems = Any[]; labs = String[]
for (lab, s, colr, mk) in plot_groups
    push!(elems, MarkerElement(color = colr, marker = mk, markersize = 15, strokecolor = :black, strokewidth = 0.5))
    push!(labs, lab)
end
#push!(elems, MarkerElement(color = :white, marker = :circle, markersize = 15, strokecolor = :black, strokewidth = 2.0))
#push!(labs, "shifted by ±360°")
#push!(elems, LineElement(color = :black, linewidth = 2));                       push!(labs, "1:1")
push!(elems, LineElement(color = :black, linestyle = :dash, linewidth = 2));    push!(labs, "factor of 2")
axislegend(ax_leg, elems, labs; position = :rb, labelsize = 18, patchsize = (24, 16),
           padding = (6, 6, 4, 4), rowgap = 0, patchlabelgap = 4,
           framevisible = true, backgroundcolor = (:white, 0.9))


colgap!(fig_stats.layout, 20); rowgap!(fig_stats.layout, 14)
save(joinpath(FIGDIR, string("IT_flux_mag_dir_modes12_", TAG, ".png")), fig_stats; px_per_unit = 2)
display(fig_stats)


println("\nDone.")


