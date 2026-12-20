# Run_v4_tofeb_check.jl
#
# One PBS job (all output in the job's log), run with
#   qsub -v JULIA_SCRIPT=<repo>/Codes/Mooring/Run_v4_tofeb_check.jl m2_run_j.pbs
#   1) Dan_data_org_v4.jl         -> Moorings_88_combined_v4.nc (Jan 2023 - Aug 2024, centre column)
#   2) Modal_fluxes_v3.jl on v4, only up to 2024-02-08 20:00 (= v3's period)
#                                 -> Mooring_modal_fluxes_v4_tofeb.nc
#   3) Compare_v4_vs_v3_tofeb.jl  (prints the data and flux comparison with v3)
# A step whose output already exists is skipped; a failing step stops the job.
MOORDIR = "/nobackup/avaliyap/V2/Moorings/"
V4FILE  = joinpath(MOORDIR, "Moorings_88_combined_v4.nc")
F4FILE  = joinpath(MOORDIR, "Mooring_modal_fluxes_v4_tofeb.nc")
jl = Base.julia_cmd()

banner(s) = (println("\n", "#"^90, "\n# ", s, "  (", Base.Libc.strftime(time()), ")\n", "#"^90); flush(stdout))

banner("1) build Moorings_88_combined_v4.nc")
isfile(V4FILE) ? println("exists, skipped: $V4FILE") :
    run(`$jl $(joinpath(@__DIR__, "Dan_data_org_v4.jl"))`)

banner("2) Modal_fluxes_v3.jl on v4 up to 2024-02-08 20:00")
isfile(F4FILE) ? println("exists, skipped: $F4FILE") :
    run(addenv(`$jl $(joinpath(@__DIR__, "Modal_fluxes_v3.jl"))`,
               "MOOR_INFILE" => V4FILE, "MOOR_OUTFILE" => F4FILE, "MOOR_TEND" => "2024-02-08T20:00:00"))

banner("3) compare with v3")
run(`$jl $(joinpath(@__DIR__, "Compare_v4_vs_v3_tofeb.jl"))`)
banner("done")
