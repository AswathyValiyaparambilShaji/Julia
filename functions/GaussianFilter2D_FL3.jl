#=
GaussianFilter2D_FL3.jl
-----------------------------------------------------------------------------
Barotropic / internal-tide split with a reference barotropic model and a
spatially varying cutoff ("FL3" filter). Builds on GaussianFilter2D.jl
(which is unchanged and still used for the plain 300 km filter).

Old split (GaussianFilter2D.jl, fixed 300 km cutoff):
    BT = lowpass(total)
    IT = total - BT
  Problems: (1) the 300 km high-pass already removes part of mode 1 at
  midlatitudes (keeps 94 % at 150 km, 79 % at 200 km, 63 % at 250 km);
  (2) the barotropic tide has short scales on steep slopes and coasts that
  the low-pass misses, so they leak into IT.

New split:
    BT = Zref + lowpass_λc(total - Zref)        Zref = FES2022b M2 (or other BT model)
    IT = total - BT
  * Zref carries the short-scale barotropic structure near topography, so the
    low-pass only has to remove the (smooth) model-minus-FES barotropic error.
  * cutoff λc(x,y) = factor·λ1 (default 3λ1), clamped to [λmin, λmax]
    (default 300-900 km), where λ1 is the local mode-1 M2 wavelength.
    For fixed c1, λ1 grows with latitude (f); in the real ocean c1 drops
    poleward, so from WOA23 3λ1 is mostly 350-460 km at all latitudes.
    The variable cutoff is optional: it needs λ1 (or c1) from stratification,
    e.g. the WOA23 mode file (see cutoff_on_grid). With a scalar λc (e.g. 300e3)
    no stratification data are needed.

Variable cutoff is implemented by filtering at a few fixed cutoffs ("levels")
with gaussfilt2d and linearly interpolating between the two levels that
bracket the local λc. Only one filtered field is held in memory at a time.

Phase convention: η(t) = amp·cos(ωt - pha), complex Z = amp·exp(i·pha)
(same as the MITgcm M2_internal_tide_L300km.nc file).

Usage
    include("GaussianFilter2D_FL3.jl")
    Ztot = tide_complex(amp_tot, pha_tot)           # model total, on model grid
    Zfes = tide_complex(amp_fes, pha_fes)           # FES2022b M2 regridded to model grid
    λ1   = mode1_wavelength(c1, lat)                # c1 = mode-1 speed [m/s] (e.g. from WOA)
    λc   = cutoff_from_mode1(λ1)                    # 3λ1 clamped to 300-900 km
    # or, with λ1 [m] on a coarse lon/lat grid (e.g. WOA23 1/4°, NaN where no profile):
    λc   = cutoff_on_grid(λ1w, wlon, wlat, lon, lat)
    Zbt, Zit = split_bt_it(Ztot, Zfes, mask, dx, y, λc; periodic_x = true)
    amp_it, pha_it = tide_amp_pha(Zit)
-----------------------------------------------------------------------------
=#


include(joinpath(@__DIR__, "GaussianFilter2D.jl"))


const OMEGA_M2 = 2π / (12.4206012 * 3600)   # M2 frequency [rad/s]
const OMEGA_E  = 7.2921159e-5               # Earth rotation [rad/s]


"""
    tide_complex(amp, pha_deg)

Complex harmonic constant Z = amp·exp(i·pha) from amplitude and phase [deg].
"""
tide_complex(amp, pha_deg) = ComplexF32.(amp .* cis.(deg2rad.(pha_deg)))


"""
    tide_amp_pha(Z)

Amplitude and phase [deg, 0-360] from complex harmonic constants.
"""
tide_amp_pha(Z) = (Float32.(abs.(Z)), Float32.(mod.(rad2deg.(angle.(Z)), 360)))


"""
    mode1_wavelength(c1, lat; ω = OMEGA_M2)

Mode-1 wavelength [m] from the mode-1 eigenspeed `c1` [m/s] and latitude [deg]:
λ1 = 2π·c1 / sqrt(ω² - f²). NaN where ω ≤ |f| (poleward of ~74.5° for M2)
or where c1 is NaN. `lat` may be a matrix like `c1` or a vector along dim 2.
"""
function mode1_wavelength(c1::AbstractMatrix, lat::AbstractVecOrMat; ω::Real = OMEGA_M2)
    latm = lat isa AbstractVector ? permutedims(lat) : lat     # vector -> broadcast along dim 2
    f = 2OMEGA_E .* sind.(latm)
    k = sqrt.(max.(ω^2 .- f .^ 2, 0.0))
    return @. ifelse(k > 0, 2π * c1 / k, NaN)
end


"""
    cutoff_from_mode1(λ1; factor = 3, λmin = 300e3, λmax = 900e3)

Low-pass cutoff [m] = factor·λ1 clamped to [λmin, λmax]. Cells with NaN λ1
(land, no stratification, subinertial latitudes) get λmax.
"""
cutoff_from_mode1(λ1; factor::Real = 3, λmin::Real = 300e3, λmax::Real = 900e3) =
    @. ifelse(isfinite(λ1), clamp(factor * λ1, λmin, λmax), λmax)


"""
    interp_periodic(F, flon, flat, lon, lat) -> Matrix (length(lon), length(lat))

Bilinear interpolation of `F` (size (flon, flat), regular increasing grid) onto the
points lon × lat (vectors; any longitude convention, periodic in lon). Rows outside
the flat range use the edge row. Works for real and complex F; NaN spreads to the
up to 4 surrounding target points.
"""
function interp_periodic(F::AbstractMatrix{T}, flon, flat, lon, lat) where {T}
    dl = flon[2] - flon[1];  dp = flat[2] - flat[1];  nl, np = size(F)
    out = Matrix{T}(undef, length(lon), length(lat))
    @threads for j in eachindex(lat)
        q  = clamp((lat[j] - flat[1]) / dp, 0, np - 1)
        j0 = min(floor(Int, q) + 1, np - 1);  wy = q - (j0 - 1)
        @inbounds for i in eachindex(lon)
            p  = mod(lon[i] - flon[1], 360) / dl
            i0 = min(floor(Int, p) + 1, nl);  wx = p - (i0 - 1)
            i1 = i0 == nl ? 1 : i0 + 1
            out[i, j] = (1 - wx) * (1 - wy) * F[i0, j0] + wx * (1 - wy) * F[i1, j0] +
                        (1 - wx) * wy * F[i0, j0+1]     + wx * wy * F[i1, j0+1]
        end
    end
    return out
end


"""
    cutoff_on_grid(λ1w, wlon, wlat, lon, lat; factor = 3, λmin = 300e3, λmax = 900e3,
                   nfill = 4, fillable = trues(size(λ1w)))

Variable low-pass cutoff [m] on the model grid (lon, lat vectors) from a mode-1
wavelength field `λ1w` [m] on a regular coarse grid (wlon, wlat), e.g. WOA23 1/4°:
  1. c = clamp(factor·λ1, λmin, λmax) where λ1 is finite;
  2. NaN cells where `fillable` is true (e.g. coarse-grid depth ≥ 200 m: deep profiles
     without a mode solution) are filled with the mean of valid neighbours, up to
     `nfill` cells from valid data;
  3. cells still NaN (shelves shallower than the mode calculation, e.g. < 200 m in
     WOA23_modes_M2.jld2, land, poleward of the M2 critical latitude) get λmin, i.e.
     the plain 300 km filter; on shelves 3λ1 is below 300 km anyway;
  4. bilinear interpolation to the model grid (interp_periodic).
"""
function cutoff_on_grid(λ1w::AbstractMatrix, wlon, wlat, lon, lat;
                        factor::Real = 3, λmin::Real = 300e3, λmax::Real = 900e3, nfill::Int = 4,
                        fillable::AbstractMatrix{Bool} = trues(size(λ1w)))
    c = Float64.(@. ifelse(isfinite(λ1w), clamp(factor * λ1w, λmin, λmax), NaN))
    nl, np = size(c)
    for _ in 1:nfill
        bad = findall(isnan.(c) .& fillable)
        isempty(bad) && break
        new = similar(c, length(bad))
        for (n, I) in enumerate(bad)
            i, j = Tuple(I); s = 0.0; k = 0
            for (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1))
                ii = mod1(i + di, nl); jj = j + dj
                1 <= jj <= np || continue
                v = c[ii, jj]; isnan(v) && continue
                s += v; k += 1
            end
            new[n] = k > 0 ? s / k : NaN
        end
        c[bad] .= new
    end
    c[isnan.(c)] .= λmin
    return Float32.(interp_periodic(c, wlon, wlat, lon, lat))
end


"""
    lowpass_varcutoff(Z, mask, dx, y, λc; levels = 300e3:150e3:900e3, kwargs...)

Gaussian low-pass with a cutoff `λc` [m] that varies per cell (matrix like `Z`;
a scalar gives the plain gaussfilt2d). `Z` is filtered at each cutoff in `levels`
(σ = sigma_from_cutoff(level)) and the result is linearly interpolated between
the two levels bracketing λc. λc outside the levels range is clamped.
`kwargs` go to gaussfilt2d (periodic_x, truncate).
"""
function lowpass_varcutoff(Z::AbstractMatrix{T}, mask::AbstractMatrix{Bool},
                           dx::AbstractVector{<:Real}, y::AbstractVector{<:Real},
                           λc::AbstractMatrix{<:Real};
                           levels::AbstractVector{<:Real} = 300e3:150e3:900e3,
                           kwargs...) where {T<:Number}
    size(λc) == size(Z) || throw(DimensionMismatch("λc must have the same size as Z"))
    issorted(levels)    || throw(ArgumentError("levels must be increasing"))
    Sto = T <: Complex ? ComplexF32 : Float32
    nl  = length(levels)
    nl == 1 && return gaussfilt2d(Z, mask, dx, y, sigma_from_cutoff(levels[1]); kwargs...)

    # position of each cell's λc on the levels axis: level index kl and weight wl of level kl+1
    kl = Matrix{Int32}(undef, size(Z))
    wl = Matrix{Float32}(undef, size(Z))
    @threads for j in axes(Z, 2)
        @inbounds for i in axes(Z, 1)
            λ = clamp(λc[i, j], levels[1], levels[end])
            k = clamp(searchsortedlast(levels, λ), 1, nl - 1)
            kl[i, j] = k
            wl[i, j] = (λ - levels[k]) / (levels[k+1] - levels[k])
        end
    end

    out = zeros(Sto, size(Z))
    for (k, lev) in enumerate(levels)
        any(q -> q == k || q == k - 1, kl) || continue      # level not used anywhere
        L = gaussfilt2d(Z, mask, dx, y, sigma_from_cutoff(lev); kwargs...)
        @threads for j in axes(Z, 2)
            @inbounds for i in axes(Z, 1)
                w = kl[i, j] == k     ? 1 - wl[i, j] :
                    kl[i, j] == k - 1 ? wl[i, j]     : 0f0
                w != 0 && (out[i, j] += w * L[i, j])
            end
        end
    end
    out[.!mask] .= _nan(Sto)
    return out
end

lowpass_varcutoff(Z::AbstractMatrix, mask::AbstractMatrix{Bool}, dx, y, λc::Real; kwargs...) =
    gaussfilt2d(Z, mask, dx, y, sigma_from_cutoff(λc); kwargs...)


"""
    split_bt_it(Ztot, Zref, mask, dx, y, λc; levels, kwargs...) -> (Zbt, Zit)

FL3 barotropic / internal-tide split of complex harmonic constants:
    Zbt = Zref + lowpass_λc(Ztot - Zref),   Zit = Ztot - Zbt.
`Zref` is the reference barotropic tide (e.g. FES2022b) on the same grid.
Cells where `mask` is false, or Ztot / Zref is not finite, are NaN in the output
and excluded from the filter. `λc` is a matrix [m] (see cutoff_from_mode1) or a scalar.
Pass `Zref = zero(Ztot)` to get the old total - lowpass(total) split.
"""
function split_bt_it(Ztot::AbstractMatrix, Zref::AbstractMatrix, mask::AbstractMatrix{Bool},
                     dx::AbstractVector{<:Real}, y::AbstractVector{<:Real}, λc; kwargs...)
    size(Zref) == size(Ztot) || throw(DimensionMismatch("Zref must have the same size as Ztot"))
    m   = mask .& isfinite.(Ztot) .& isfinite.(Zref)
    D   = Ztot .- Zref
    Zbt = ComplexF32.(Zref) .+ lowpass_varcutoff(D, m, dx, y, λc; kwargs...)
    Zbt[.!m] .= _nan(ComplexF32)
    return Zbt, ComplexF32.(Ztot) .- Zbt
end
