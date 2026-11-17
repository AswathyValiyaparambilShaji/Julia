#=
using NCDatasets
ds = NCDataset("mnt/data/data/aswathy/HRET/HRET14_SSH_d1.nc")


# 1) list variable names
println(keys(ds))


# 2) show only the M2-related ones with their size and units
for k in keys(ds)
    occursin("M2", k) && println(k, "  ", size(ds[k]), "  ", get(ds[k].attrib, "units", ""))
end
=#

using NCDatasets, CairoMakie


ds = NCDataset("mnt/data/data/aswathy/HRET/HRET14_SSH_d1.nc")
lon = ds["lon"][:]
lat = ds["lat"][:]
c   = Float64.(coalesce.(ds["M2c"][:, :], NaN))
s   = Float64.(coalesce.(ds["M2s"][:, :], NaN))

# convert 0–360 → −180–180 and sort
lon180 = ifelse.(lon .> 180, lon .- 360, lon)
idx    = sortperm(lon180)

# look at the quality flag: what values exist and what they mean
println(ds["quality_level"].attrib)
q = ds["quality_level"][:, :]
println(unique(skipmissing(q)))


amp = hypot.(c, s) .* 100                    # cm
pha = mod.(rad2deg.(atan.(s, c)), 360)       # Greenwich phase lag, deg
amp[amp .== 0] .= NaN                        # hide land / unmapped
pha[isnan.(amp)] .= NaN


println("lon range: ", extrema(lon), "   lat range: ", extrema(lat))
println("max amplitude (cm): ", maximum(filter(!isnan, amp)))

lon180 = lon180[idx]
amp180 = amp[idx, :]
pha180 = pha[idx, :]
c180   = c[idx, :]      # do the same for any other field you'll use
s180   = s[idx, :]

fig = Figure(size = (1000, 900))
ax1 = Axis(fig[1, 1], title = "HRET14 M2 amplitude (cm)")
h1  = heatmap!(ax1, lon180, lat, amp180, colorrange = (0, 4.8), colormap = :magma, highclip = cgrad(:magma)[end])
Colorbar(fig[1, 2], h1)
ax2 = Axis(fig[2, 1], title = "HRET14 M2 phase (deg)")
h2  = heatmap!(ax2, lon180, lat, pha180, colorrange = (0, 360), colormap = :twilight)
Colorbar(fig[2, 2], h2)
display(fig)




