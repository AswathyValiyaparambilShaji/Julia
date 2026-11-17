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
#
#  * IWAP MOORING fluxes are rotated by THETA_ROT (model is not rotated).
#  * Vectors and bars need a model value, so they use only moorings that have
#    a model station within MATCH_TOL_DEG. FIG 1 shows every mooring.
# =============================================================================


using NCDatasets, MAT, Statistics, CairoMakie, GeoMakie, Printf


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
        pct  = mean(100 .* (mag_m[valid] .- mag_o[valid]) ./ mag_o[valid])
        dang = mean(abs.(mod.(dir_m[valid] .- dir_o[valid] .+ 180, 360) .- 180))
        @printf("  %s: mean Δ|F| = %.1f%%, mean |Δθ| = %.1f° (%d/%d valid)\n",
                title, pct, dang, count(valid), n)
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
if !isempty(E_iwap)
    E_iwap_sorted = sort(E_iwap, by = e -> e.idx)
    for mode in 1:2
        bar_figure(E_iwap_sorted, mode, "IWAP moorings — Mode $mode",
                   joinpath(FIGDIR, "Fig(mode+6)barsIWAPmode(mode).png");
                   obs_label = "Mooring (obs), rotated 60°")
    end
end


println("\nDone.")




