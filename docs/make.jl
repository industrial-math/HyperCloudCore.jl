# docs/make.jl
using Documenter
using DocumenterInterLinks
using HyperCloudCore

# Cross-references into the physics wrapper, e.g. [`run_direct_simulation`](@extref HyperCloud).
# HYPERCLOUD_INVENTORY overrides the inventory, e.g. with a local HyperCloud.jl/docs/build/objects.inv
# to check references to names that are not deployed yet.
links = InterLinks(
    "HyperCloud" => (
        "https://www.industrial-mathematics.org/HyperCloud.jl/dev/",
        get(ENV, "HYPERCLOUD_INVENTORY", "https://www.industrial-mathematics.org/HyperCloud.jl/dev/objects.inv"),
    ),
)

# The changelog page shows the root CHANGELOG.md. Julia's Markdown has no link reference definitions, so the
# reference lines are dropped, and every version heading gets a plain anchor and its compare link below it.
let text = read(joinpath(@__DIR__, "..", "CHANGELOG.md"), String)
    refs = Dict(m[1] => m[2] for m in eachmatch(r"^\[([^\]]+)\]: (\S+)$"m, text))
    text = replace(text, r"^\[[^\]]+\]: \S+\n?"m => "")
    text = replace(text, r"^## \[[^\]]+\].*$"m => function (line)
        version, rest = match(r"^## \[([^\]]+)\](.*)$", line)
        link = haskey(refs, version) ? "\n\n[Changes on GitHub]($(refs[version]))" : ""
        "## [$version$rest](@id changelog-$version)$link"
    end)
    write(joinpath(@__DIR__, "src", "changelog.md"), rstrip(text) * "\n")
end

makedocs(
    sitename = "HyperCloudCore.jl",
    modules = [HyperCloudCore],
    # Explicit, so the build does not depend on the name or URL of the `origin` remote.
    repo = Remotes.GitHub("industrial-math", "HyperCloudCore.jl"),
    plugins = [links],
    checkdocs = :exports,
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://www.industrial-mathematics.org/HyperCloudCore.jl/",
        edit_link = "main",
        # The sidebar logo needs no entry here: Documenter shows docs/src/assets/logo.svg (and logo-dark.svg for the
        # dark themes) automatically. `assets` only takes CSS/JS files and favicons.
        assets = [asset("assets/favicon.png", class = :ico, islocal = true)],
        mathengine = Documenter.MathJax3(),
        sidebar_sitename = true,
    ),
    pages = [
        "Home" => "index.md",
        "Backends & GPU roadmap" => "gpu_roadmap.md",
        "Particle Grid" => [
            "Overview"            => "particle_grids/overview.md",
            "Domains"             => "particle_grids/domains.md",
            "Surface Meshes"      => "particle_grids/surface_meshes.md",
            "Geometry Preflight"  => "particle_grids/geometry_checks.md",
            "Boundary Conditions" => "particle_grids/boundary_conditions.md",
            "Wall Faces"          => "particle_grids/wall_faces.md",
            "Weight Functions"    => "particle_grids/weights.md",
            "Volumes & Adaptivity" => "particle_grids/volumes.md",
            "Moving Boundaries"   => "particle_grids/moving_boundaries.md",
        ],
        "Spatial Discretization" => [
            "MLS Interpolation" => "spatial/mls_interpolation.md",
            "Numerical Fluxes"  => "spatial/fluxes.md",
            "Central"           => "spatial/central.md",
            "Upwind"            => "spatial/upwind.md",
            "MUSCL"             => "spatial/muscl.md",
            "WENO"              => "spatial/weno.md",
        ],
        "Time Integration" => [
            "Time Stepper"     => "time_integration/time_stepper.md",
            "Butcher Tableaus" => "time_integration/tableaus.md",
            "MOOD"             => "time_integration/mood.md",
            "MOOD Criteria from the Literature" => "time_integration/mood_criteria.md",
            "MOOD at Boundaries" => "time_integration/mood_walls.md",
            "MOOD Diagnostics"   => "time_integration/mood_diagnostics.md",
            "Moving Grids"     => "time_integration/moving_grids.md",
            "Block States"     => "time_integration/block_state.md",
            "Checkpoints"      => "time_integration/checkpoints.md",
        ],
        "Extending" => [
            "API Contracts"  => "extending/api.md",
            "Abstract Types" => "extending/types.md",
            "Builders"       => "extending/builders.md",
        ],
        "Verification" => "verification.md",
        "Benchmarks"   => "benchmarks.md",
        "Changelog"    => "changelog.md",
        "AI Signoff Report" => "aisignoff.md",
    ],
)

deploydocs(
    repo = "github.com/industrial-math/HyperCloudCore.jl.git",
    devbranch = "main",
    push_preview = true,
)
