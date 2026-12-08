export GeneralRKTimeStepper, GeneralIMEXTimeStepper, mood_flags, mood_inadmissible, keeps_own_volumes

include("MOODDiagnostics.jl")

"""
    MOODWork(storage = Array; diagnostics = nothing)

Scratch owned by the time stepper: `triggered` (this pass), `changed` (orders that moved, i.e. C),
`dirty` (fluxes to recompute, C ⊕ reach), `scratch`, an `Int` order snapshot for forcing, and
`triggered_step`, a per-step diagnostic of every particle that dropped an order (see `mood_flags`).
The masks are `Growable` buffers with arrays of type `storage`. `inadmissible` counts the interior candidates
accepted while not admissible in the last step (see `mood_inadmissible`), `warned` whether that was reported.
`diagnostics` is the container of the MOOD diagnostics ([`MOODDiagnostics`](@ref)), `nothing` without them; `scale` the
scale of every particle's state for a criterion that reads it ([`MOODk`](@ref)), `nothing` otherwise.
"""
struct MOODWork{GB <: Growable{Bool}, GI <: Growable{Int}, DG <: Union{Nothing, MOODDiagnostics}, GS <: Union{Nothing, Growable}}
    triggered::GB
    changed::GB
    dirty::GB
    scratch::GB
    snapshot::GI
    triggered_step::GB
    N::Base.RefValue{Int}           # particles of the last `update_size!`: the active part of the masks
    inadmissible::Base.RefValue{Int}
    warned::Base.RefValue{Bool}
    diagnostics::DG
    scale::GS                       # per particle: the scale of its state for a criterion that asks for it (`_needs_scale`)
end
MOODWork(::Type{AT} = Array; diagnostics = nothing, scale = nothing) where {AT <: AbstractArray} =
    MOODWork(Growable{Bool}(AT), Growable{Bool}(AT), Growable{Bool}(AT), Growable{Bool}(AT), Growable{Int}(AT), Growable{Bool}(AT), Ref(0),
             Ref(0), Ref(false), diagnostics, scale)

# (`nb`: the blocks per particle of the block pipeline, for the diagnostics; the masks are per particle)
function update_size!(w::MOODWork, N::Int, nb::Int = 1)
    foreach(g -> ensure_capacity!(g, N), _mask_buffers(w))
    w.N[] = N
    update_size!(w.diagnostics, N, nb)
    return nothing
end
# The per-particle buffers of the MOOD scratch (`update_size!` and the memory budget iterate them)
_mask_buffers(w::MOODWork) = (w.triggered, w.changed, w.dirty, w.scratch, w.snapshot, w.triggered_step, (w.scale === nothing ? () : (w.scale,))...)

"""
    InteractionBuffer{D, M, T}(storage = Array)

Per-slot scratch of the schemes, indexed by global neighbour slot (so per-particle slices are
disjoint and the passes are thread-safe). The host object holds `Growable` buffers with arrays of
type `storage`; kernels receive it with the raw arrays (see `DeviceAdapt.jl`). Neighbour states are
not buffered: schemes read them from the state vector through `neighbour_states` /
`neighbour_differences`.

# Fields
- `df_flux`: numerical flux differences.
- `df_scratch`: MLS scratch.
- `mask`: directional stencil filter.
"""
struct InteractionBuffer{D, M, T, VS <: AbstractVector{State{M, T}}, VF <: AbstractVector{Flux{D, M, T}}, VB <: AbstractVector{Bool}}
    df_flux::VF
    df_scratch::VS
    mask::VB
end
InteractionBuffer{D, M, T}(df_flux::VF, df_scratch::VS, mask::VB) where {D, M, T, VS, VF, VB} =
    InteractionBuffer{D, M, T, VS, VF, VB}(df_flux, df_scratch, mask)
InteractionBuffer{D, M, T}(::Type{AT} = Array) where {D, M, T, AT <: AbstractArray} =
    InteractionBuffer{D, M, T}(Growable{Flux{D, M, T}}(AT), Growable{State{M, T}}(AT), Growable{Bool}(AT))

function update_size!(ib::InteractionBuffer, num_interactions::Int)
    ensure_capacity!(ib.df_flux, num_interactions)
    ensure_capacity!(ib.df_scratch, num_interactions)
    ensure_capacity!(ib.mask, num_interactions)
    return nothing
end

# =========================================================================
# SOURCE TUPLE UNROLLERS
# =========================================================================

@inline @generated function evaluate_sources(sts::Tuple{Vararg{AbstractSourceTerm}}, U, p_idx::Int, pg, t::Real)
    N = length(sts.parameters)
    N == 0 && return :(zero(U))
    expr = :(evaluate_source(sts[1], U, p_idx, pg, t))
    for i in 2:N
        expr = :($expr + evaluate_source(sts[$i], U, p_idx, pg, t))
    end
    return expr
end

@inline @generated function implicit_solve(sts::Tuple{Vararg{AbstractImplicitSourceTerm}}, U_in, dt_coeff::Real, p_idx::Int, pg, t::Real)
    N = length(sts.parameters)
    N == 0 && return :(U_in)
    quote
        U_out = U_in
        Base.Cartesian.@nexprs $N i -> U_out = implicit_solve(sts[i], U_out, dt_coeff, p_idx, pg, t)
        return U_out
    end
end

include("ButcherTableaus.jl")
include("MOOD.jl")
include("MOODCriteria.jl")
include("GridMovers.jl")

# =========================================================================
# THE STAGE BUFFERS: what a step works with besides the equation and its sources
# =========================================================================
"""
    StageBuffers(pde, div_interp, mood, tableau; full_search_per_stage = false,
                 volume_estimator = ShepardVolumes(), storage = Array, mood_substeps = true)

What a Runge–Kutta step works with besides the equation and its sources, shared by `GeneralRKTimeStepper` (its
`stages`, one state) and `BlockTimeStepper` (its `stages`, the blocks of a state block-major): the scheme
(`divergence_interpolator`), the MOOD object and its scratch (`work`), the static tableau, the options (see
`GeneralRKTimeStepper`) and the stage buffers (`Growable`s on `storage`). `pde` gives the types (`D`, `W`, `T`) and the
checks of the criterion and the scheme; it is not stored.

The buffers are declared once, with their sizing class: `_state_buffers` (one entry per particle and block),
`_substep_buffers` (the same when MOOD checks the Euler substeps), `_moving_buffers` (one per particle on a moving
grid), the interaction buffer (per neighbour slot and block of a launch) and the MOOD masks (per particle);
`update_size!` and the memory budget (`particle_buffers`, `slot_buffers`) iterate that declaration.
"""
struct StageBuffers{D, M, T, G <: DivergenceInterpolator, MO <: MOOD, VE <: Union{Nothing, VolumeEstimator}, S,
                    GS <: Growable{State{M, T}}, GP <: Growable{Space{D, T}}, GT <: Growable{T},
                    IB <: InteractionBuffer{D, M, T}, WORK <: MOODWork, BT <: IMEXButcherTableau{T}}
    divergence_interpolator::G
    mood::MO
    tableau::BT          # static form (`static_tableau`): a bits kernel argument of concrete type
    full_search_per_stage::Bool
    volume_estimator::VE
    substep_ratio::T     # Δt/C per Δt of the Euler substeps MOOD checks; 0: check the stage candidates

    rho_n::GS
    rho_cand::GS
    rho_sub::GS
    # Stage arrays as tuples (one entry per stage): indexable inside kernels, unlike a Vector of Vectors.
    Y_stages::NTuple{S, GS}
    K_E_stages::NTuple{S, GS}
    K_I_stages::NTuple{S, GS}

    x_n::GP
    x_cand::GP
    X_stages::NTuple{S, GP}
    K_X_stages::NTuple{S, GP}

    v_n::GT
    v_cand::GT
    V_stages::NTuple{S, GT}
    K_V_stages::NTuple{S, GT}

    int_buffer::IB
    work::WORK
    num_stages::Int
end
function StageBuffers(pde::HyperbolicPDE{D, M, T}, div_interp::G, mood::MOOD, tableau::IMEXButcherTableau{T};
                      full_search_per_stage::Bool = false,
                      volume_estimator::VE = ShepardVolumes(), storage::Type{AT} = Array, mood_substeps::Bool = true,
                      ssp::Real = ssp_coefficient(tableau)) where {D, M, T, G <: DivergenceInterpolator, VE <: Union{Nothing, VolumeEstimator}, AT <: AbstractArray}
    s  = num_stages(tableau)
    C  = ssp                         # (the SSP coefficient of the Euler substeps MOOD checks)
    bt = static_tableau(tableau, Val(s))
    states    = () -> Growable{State{M, T}}(AT)
    positions = () -> Growable{Space{D, T}}(AT)
    volumes   = () -> Growable{T}(AT)
    ib   = InteractionBuffer{D, M, T}(AT)
    # (the criterion's parameters in the float type of the state, see `_criterion_precision`; unchanged if they are)
    mood = _mood_precision(mood, T)
    _check_criterion(mood.criterion, pde, div_interp)
    _check_wall_scheme(div_interp)
    _warn_deprecated_hooks(pde, div_interp, mood.strategy)
    work = MOODWork(AT; diagnostics = _new_diagnostics(mood, T, M, AT), scale = _needs_scale(mood.criterion) ? Growable{T}(AT) : nothing)
    ratio = (mood_substeps && C > 0) ? T(1 / C) : zero(T)
    return StageBuffers{D, M, T, G, typeof(mood), VE, s, typeof(states()), typeof(positions()), typeof(volumes()), typeof(ib), typeof(work), typeof(bt)}(
        div_interp, mood, bt, full_search_per_stage, volume_estimator, ratio,
        states(), states(), states(),
        ntuple(_ -> states(), s), ntuple(_ -> states(), s), ntuple(_ -> states(), s),
        positions(), positions(),
        ntuple(_ -> positions(), s), ntuple(_ -> positions(), s),
        volumes(), volumes(),
        ntuple(_ -> volumes(), s), ntuple(_ -> volumes(), s),
        ib, work, s)
end

# =========================================================================
# THE TIME STEPPER
# =========================================================================
"""
    GeneralRKTimeStepper{D, M, T, PDE, G, MO, EST, IST} <: TimeStepper
    GeneralRKTimeStepper(pde, div_interp, mood, sources::Tuple, tableau; kwargs...)
    GeneralRKTimeStepper(pde, div_interp, mood, tableau; kwargs...)
    (ts::GeneralRKTimeStepper)(eq, pg, time, dt::T)

The one time integrator: explicit RK and IMEX share this struct, since an explicit tableau is an
`IMEXButcherTableau` with a zero implicit part (see `RKButcherTableau`). `sources` may mix explicit
and implicit terms. With an explicit tableau (`a = 0` and `b = 0`), implicit terms are applied explicitly (their `evaluate_source`
at every stage, weighted like the flux divergence; the constructor warns), since there is no implicit part
to solve them with; a tableau whose implicit part has a zero diagonal (e.g. `a = 0`, `b ≠ 0`) is kept as given and
also evaluates them explicitly, with a warning. Several implicit sources are solved one after another per stage
(`U → implicit_solve(S₁, U) → implicit_solve(S₂, ·) …`), a first-order splitting inside the stage: the stage
relation `Y = U + Δt a_ii ΣS(Y)` holds only for a single implicit source (or commuting ones). If `pg.mover` is
not `NoGridMover`, particle positions are integrated as additional stage variables of the same tableau (see
`GridMovers.jl`).

# Algorithm (per time step)
Orders start at the interpolator's maximum consistency order. For each stage `i`:
1. Form the stage state `Y_i` (explicit predictor, implicit diagonal solve, `K_I[i]`, BCs) and,
   when moving, the stage positions `X_i`.
2. For `i > 1`, run the **stage-wise MOOD fixed point** at geometry `X_{i-1}` (the reference: `Y_{i-1}` for the
   substeps of an SSP tableau, else `Uⁿ`, see below):
   flagged particles drop an order, only the affected part of `K_E[i-1]` (set `C ⊕ order_reach`)
   is recomputed, `Y_i` is re-formed, until nothing is flagged.
3. Switch the grid geometry to `X_i`, then compute `K_E[i]` (and `K_X[i] = w`) for all interior
   particles.
The final combination is checked the same way; the final positions are written back and a full
neighbour search is run.

What MOOD checks at checkpoint `i`: for an explicit SSP tableau (SSP coefficient `C > 0`, see
`ssp_coefficient`) the forward Euler substep `W_{i-1} = Y_{i-1} + (Δt/C) K_E[i-1]` of the canonical
Shu–Osher form, in which every stage and the final update are convex combinations of `Uⁿ` and these
substeps. A checked (DMP, PAD) substep of every stage therefore makes every stage and the result a
convex combination of checked states, for any SSP method; checking `Y_i` instead only does so when
every substep enters a single stage (Euler, SSP-RK2, SSP-RK3), not for SSPRK(5,4), whose final update
reuses the substeps of stages 2 and 4; the reference of a substep check is `Y_{i-1}`, the state the
substep starts from. For other tableaus (`C = 0`, IMEX) the candidate `Y_i` itself is checked (no
theoretical backing), against the state of the step start `Uⁿ`: the stage times of such a tableau need
not increase (ARS(2,3,3): `c = (0, γ, 1 − γ)`), and against `Y_{i-1}` the third stage, at `0.21 Δt`, was
checked against the bounds of the second, at `0.79 Δt`, which flagged a large part of a Lagrangian cloud
in every step (the particle adaptivity then found no particle outside the excluded bands). The
curvature test of `MOODu2` uses the scheme's cached gradients, those of `Y_{i-1}`. `mood_substeps =
false` checks the stage candidates everywhere.

# Keyword options
- `full_search_per_stage = false`: rebuild the neighbour topology at every stage position
  (default: freeze topology, refresh distances/weights only).
- `volume_estimator = ShepardVolumes()`: how `pg.core.volumes` is recomputed after each step of a
  moving grid (`nothing` leaves the volumes untouched). Not run in the content form of the Lagrangian movers
  with MUSCL, whose volumes are the scheme's own (see the fields).
- `storage = Array`: array type of the stage buffers, e.g. `ROCArray` for a stepper that advances a
  grid built with `device_grid` (the interpolator needs the same `storage`).
- `mood_substeps = true`: check the forward Euler substeps of an SSP tableau (see above) instead of
  the stage candidates.

# Fields
`pde`, `explicit_sources`, `implicit_sources` and `stages`, the `StageBuffers` (the scheme, MOOD, the tableau, the
options and the stage buffers), whose fields read as the stepper's own (`ts.rho_n`, `ts.divergence_interpolator`, …):
- `rho_n`, `rho_cand`, `Y_stages`, `K_E_stages`, `K_I_stages`: states and RHS (`K_E = -div(F − w_i ρ) + S_expl`).
- `rho_sub`, `substep_ratio`: the Euler substep MOOD checks and its step `Δt/C` per `Δt` (`0`: the
  stage candidates are checked; `rho_sub` is then never sized).
- `x_n`, `x_cand`, `X_stages`, `K_X_stages`: positions and grid velocities (sized only when moving).
- `v_n`, `v_cand`, `V_stages`, `K_V_stages`: the particle volumes the scheme's own volume rate implies (`V div w`,
  written by the Lagrangian frame; sized only when moving). In the content form (a Lagrangian mover with MUSCL) the
  stages carry the content `V U` with these volumes, and `v_cand` becomes `pg.core.volumes` at the end of the step:
  `Σ V U` is conserved to round-off up to the flux pair defect, and `Σ V` drifts from `|Ω|` by the discretisation
  error of `div w` (a stage volume below a tenth of the step's start, a collapsing pair, is floored).
- `int_buffer`, `work`: neighbour gather buffer and MOOD scratch.
All of them are `Growable` buffers, sized by `update_size!` at the start of every step.

The step advances the grid's own state `pg.rhos` in place; the boundary conditions see the state of the step start
through the stepper's copy.
"""
struct GeneralRKTimeStepper{D, M, T, PDE <: HyperbolicPDE, G <: DivergenceInterpolator, MO <: MOOD,
                            EST <: Tuple{Vararg{AbstractExplicitSourceTerm}},
                            IST <: Tuple{Vararg{AbstractImplicitSourceTerm}},
                            SB <: StageBuffers{D, M, T, G, MO}} <: TimeStepper
    pde::PDE
    explicit_sources::EST
    implicit_sources::IST
    stages::SB

    function GeneralRKTimeStepper(
        pde::HyperbolicPDE{D, M, T}, div_interp::G, mood::MOOD,
        explicit_sources::EST, implicit_sources::IST, tableau::IMEXButcherTableau{T}; kwargs...
    ) where {D, M, T, G, EST <: Tuple{Vararg{AbstractExplicitSourceTerm}}, IST <: Tuple{Vararg{AbstractImplicitSourceTerm}}}
        s = num_stages(tableau)
        C = ssp_coefficient(tableau)                    # (of the tableau as given: the converted one below has an implicit part)
        if !isempty(implicit_sources) && all(iszero, tableau.a) && all(iszero, tableau.b)   # no implicit part
            @warn "Implicit source terms given with a purely explicit tableau: they are applied explicitly, with the " *
                  "explicit weights of the tableau (no implicit solve)."
            tableau = _explicit_implicit_part(tableau)
        elseif !isempty(implicit_sources) && all(i -> iszero(tableau.a[i, i]), 1:s)
            # e.g. a hand-made `a = 0`, `b ≠ 0`: kept as given, but no stage solves anything either
            @warn "Implicit source terms given with a tableau whose implicit part has a zero diagonal: they are " *
                  "evaluated explicitly, with the implicit weights of the tableau (no implicit solve)."
        end
        sb = StageBuffers(pde, div_interp, mood, tableau; ssp = C, kwargs...)
        new{D, M, T, typeof(pde), G, typeof(sb.mood), EST, IST, typeof(sb)}(pde, explicit_sources, implicit_sources, sb)
    end
end
# The fields of the stage buffers read as the stepper's own (`ts.rho_n`, `ts.mood`, …)
@inline Base.getproperty(ts::GeneralRKTimeStepper, s::Symbol) =
    (s === :pde || s === :explicit_sources || s === :implicit_sources || s === :stages) ? getfield(ts, s) : getfield(getfield(ts, :stages), s)
Base.propertynames(::GeneralRKTimeStepper, private::Bool = false) = (fieldnames(GeneralRKTimeStepper)..., fieldnames(StageBuffers)...)
# The stage buffers of a stepper, or the buffers themselves
const _Stages{D, M, T} = Union{StageBuffers{D, M, T}, GeneralRKTimeStepper{D, M, T}}

# The state array of stage `i` (the final combination for `i == s + 1`)
@inline _stage_array(sb::_Stages, i::Int) = i > sb.num_stages ? sb.rho_cand : sb.Y_stages[i]

# The declaration of the buffers by sizing class (see `StageBuffers`)
_state_buffers(sb::_Stages) = (sb.rho_n, sb.rho_cand, sb.Y_stages..., sb.K_E_stages..., sb.K_I_stages...)
_substep_buffers(sb::_Stages) = _checks_substeps(sb) ? (sb.rho_sub,) : ()
_moving_buffers(sb::_Stages) = (sb.x_n, sb.x_cand, sb.X_stages..., sb.K_X_stages..., sb.v_n, sb.v_cand, sb.V_stages..., sb.K_V_stages...)

# The buffers for `nb` blocks of `N` particles (`nb = 1`: one state): the state buffers `nb N` (block-major), the
# positions and volumes of a moving grid and the MOOD masks per particle, the interaction buffer for the `nc` blocks of
# a launch (`M_neighbors` slots each)
function update_size!(sb::_Stages, N::Int, nb::Int, M_neighbors::Int, moving::Bool, nc::Int)
    foreach(g -> ensure_capacity!(g, nb * N), _state_buffers(sb))
    foreach(g -> ensure_capacity!(g, nb * N), _substep_buffers(sb))
    moving && foreach(g -> ensure_capacity!(g, N), _moving_buffers(sb))
    uses_slot_buffers(sb.divergence_interpolator) && update_size!(sb.int_buffer, nc * M_neighbors)
    update_size!(sb.work, N, nb)
    return nothing
end

"""
    GeneralIMEXTimeStepper

Alias of [`GeneralRKTimeStepper`](@ref) (the same type, constructed with the same arguments). Explicit Runge-Kutta
and IMEX methods share one stepper: an explicit tableau is an IMEX tableau with a zero implicit part.
"""
const GeneralIMEXTimeStepper = GeneralRKTimeStepper

# An explicit tableau (`a = 0`, `b = 0`) has no implicit part to carry implicit sources. With the explicit
# weights copied into the implicit part, the stepper evaluates `K_I[i] = S(Y_i)` without a solve
# (`a[i, i] = 0`) and weights it like `K_E[i]`: the explicit RK method applied to `F + S`.
_explicit_implicit_part(bt::IMEXButcherTableau) =
    IMEXButcherTableau(copy(bt.a_t), copy(bt.a_t), copy(bt.c_t), copy(bt.c_t), copy(bt.b_t), copy(bt.b_t))

# Mixed source tuple → sorted
function GeneralRKTimeStepper(pde::HyperbolicPDE{D, M, T}, div_interp, mood::MOOD,
                              all_sources::Tuple{Vararg{AbstractSourceTerm}}, tableau::IMEXButcherTableau{T};
                              kwargs...) where {D, M, T}
    explicit_sts = filter(st -> st isa AbstractExplicitSourceTerm, all_sources)
    implicit_sts = filter(st -> st isa AbstractImplicitSourceTerm, all_sources)
    return GeneralRKTimeStepper(pde, div_interp, mood, explicit_sts, implicit_sts, tableau; kwargs...)
end

# No sources
GeneralRKTimeStepper(pde::HyperbolicPDE{D, M, T}, div_interp, mood::MOOD, tableau::IMEXButcherTableau{T}; kwargs...) where {D, M, T} =
    GeneralRKTimeStepper(pde, div_interp, mood, (), (), tableau; kwargs...)

"""
    mood_flags(ts::GeneralRKTimeStepper) -> AbstractVector{Bool}

Per-step diagnostic: `true` for every particle that dropped an order during the last step. A view of the
stepper's mask over the particles of that step (the buffer behind it is over-allocated).
"""
mood_flags(ts::_Stages) = view(parent(ts.work.triggered_step), 1:ts.work.N[])

"""
    mood_inadmissible(ts::GeneralRKTimeStepper) -> Int

Per-step diagnostic: the number of interior candidates (summed over the checkpoints of the last step; with an SSP
tableau the checked candidates are the Euler substeps) that MOOD accepted although they are not admissible
(`is_admissible`, e.g. a negative pressure or a NaN). That happens only where the order cannot drop further
(order 1): the first-order update itself is not admissible there, because the step is above its positivity limit
or because the first-order scheme is not positive on the cloud (e.g. the geometric Rusanov dissipation on an
irregular cloud; `AlignedRusanovFlux` is local-extremum-diminishing). The run goes on with the inadmissible
(sub)step, which often ends it a few steps later. The stepper warns the first time it happens; the count is `0`
without a MOOD criterion (`NoMOOD` checks nothing).
"""
mood_inadmissible(ts::_Stages) = ts.work.inadmissible[]

"""
    mood_diagnostics(ts) -> MOODDiagnostics or nothing

The MOOD diagnostics of the stepper `ts` ([`MOODDiagnostics`](@ref)): what MOOD rejected and why since the last
[`reset_mood_diagnostics!`](@ref), `nothing` unless the stepper's `MOOD` object was built with `diagnostics = true`.
"""
mood_diagnostics(ts::_Stages) = ts.work.diagnostics
mood_diagnostics(::TimeStepper) = nothing             # (a stepper of another kind records none)
reset_mood_diagnostics!(ts::TimeStepper) = reset_mood_diagnostics!(mood_diagnostics(ts))

# The moving-grid path (position stages, a neighbour search per step) also serves a static cloud whose boundary
# pieces move: their ghost particles are placed every stage (`place_ghosts!`), the interior keeps `grid_velocity` 0.
@inline _is_moving(pg::ParticleGrid) = !(pg.mover isa NoGridMover) || has_moving_pieces(pg.geometry)

# A step starts with the ghosts of the moving pieces and the region at the step's time: a grid is generated at the
# pieces' poses at t = 0, so a run that starts later (or resumes) first places the ghosts and sweeps the cloud to
# `t` (the ghosts used to move from `t` by one step only and stay behind their piece for the rest of the run).
# Moving pieces need a static interior: the volume estimators integrate the region at t = 0, so a grid mover's
# re-estimated volumes would lose what the pieces uncovered.
function _sync_boundaries!(pg::ParticleGrid{D, M, T}, t::T, max_order::Int; states = ()) where {D, M, T}
    pg.mover isa NoGridMover ||
        throw(ArgumentError("moving pieces need a static interior cloud (NoGridMover), got $(nameof(typeof(pg.mover))): " *
                            "the volume estimators integrate the region at t = 0"))
    tol = 8 * eps(T) * max(one(T), abs(t))
    (abs(pg.meta.boundary_time - t) <= tol && abs(pg.meta.sweep_time - t) <= tol) && return nothing
    # In sub-intervals over which no piece moves more than a quarter spacing (the sweep's clearance): one sweep over
    # a long way lost the uncovered region farther than R from every particle (Σ V 1.9535 for 1.96 after 6 spacings)
    t0 = pg.meta.boundary_time
    n  = _sync_substeps(pg, t0, t)
    for k in 1:n
        tk = k == n ? t : t0 + (t - t0) * T(k) / T(n)
        place_ghosts!(pg, pg.core.positions, pg.meta.boundary_time, tk)
        pg.neighbor(pg)
        sweep_boundaries!(pg, pg.meta.sweep_time, tk, max_order; states = states)
    end
    return nothing
end

# Number of equal sub-intervals of [t0, t] over each of which every piece moves at most a quarter spacing: the
# displacement of the corners of the piece's box in its body frame (the canvas corners for an unbounded piece; with
# the canvas corners always, a ball spinning in place needed 4096 sub-steps to start at t = 5)
function _sync_substeps(pg::ParticleGrid{D, M, T}, t0::T, t::T) where {D, M, T}
    geom, cd = pg.geometry, pg.domain
    lim = minimum(pg.meta.dx) / 4
    box_corners(lo, hi) = [Space{D, T}(ntuple(d -> I[d] == 0 ? lo[d] : hi[d], Val(D))) for I in CartesianIndices(ntuple(_ -> 0:1, Val(D)))]
    body = map(geom.pieces) do piece
        lo, hi = bounding_box(piece.shape)
        all(isfinite, lo) && all(isfinite, hi) ? (box_corners(lo, hi), true) : (box_corners(cd.canvas_mins, cd.canvas_maxs), false)
    end
    function moves(ta, tb)
        dmax = zero(T)
        for (piece, (pts, in_body)) in zip(geom.pieces, body)
            ma, mb = pose(piece, ta), pose(piece, tb)
            for x in pts
                d = in_body ? HyperCloudCore.body_to_world(mb, x) - HyperCloudCore.body_to_world(ma, x) :
                              mb.c + mb.R * (ma.R' * (x - ma.c)) - x
                dmax = max(dmax, sqrt(sum(abs2, d)))
            end
        end
        return dmax
    end
    n = 1
    while n < 2^20 && any(k -> moves(t0 + (t - t0) * T(k - 1) / T(n), t0 + (t - t0) * T(k) / T(n)) > lim, 1:n)
        n *= 2
    end
    return n
end

update_size!(ts::GeneralRKTimeStepper, N::Int, M_neighbors::Int, moving::Bool) = update_size!(ts, N, 1, M_neighbors, moving, 1)
update_size!(ts::GeneralRKTimeStepper, N::Int, M_neighbors::Int) = update_size!(ts, N, M_neighbors, true)

# =========================================================================
# BUILDING BLOCKS
# =========================================================================

"""
    compute_explicit_rhs!(ts, eq, pg, K_E, K_X, K_V, V_k, Y, t, full)

Scheme pre-pass (cached gradients) and flux pass at the CURRENT grid geometry:
`K_E = -div(F − w ρ) + S_expl` (the PDE wrapped in the moving frame, `_moving_frame`), `K_X = w` when the grid
moves, and `K_V = V div w` (the volume rate the Lagrangian frame writes for the stage volumes `V_k`). The passes
read neighbour states straight from `Y`.
`full = true` covers all interior particles; otherwise gradients are recomputed on `work.changed`
and fluxes on `work.dirty`. (The block pipeline runs the same kernel bodies over its blocks, `_launch_flux!`.)
"""
# The signature up to 0.9.1 (the volume buffers of the first stage; untouched on a static grid)
compute_explicit_rhs!(ts::GeneralRKTimeStepper, eq, pg, K_E, K_X, Y, t, full::Bool) =
    compute_explicit_rhs!(ts, eq, pg, K_E, K_X, ts.K_V_stages[1], ts.V_stages[1], Y, t, full)
function compute_explicit_rhs!(ts::GeneralRKTimeStepper{D, M, T}, eq, pg, K_E, K_X, K_V, V_k, Y, t, full::Bool) where {D, M, T}
    N       = pg.meta.N
    interp  = ts.divergence_interpolator
    backend = get_backend()
    mover   = pg.mover
    moving  = _is_moving(pg)

    prepare_geometry!(interp, pg)   # refreshes geometry caches only if the grid changed

    # (on a device the passes of MUSCL run split: the particles with the cached fit, then the others, see `_CommonPath`)
    split = _split_paths(interp, backend)
    args = (Y, pg.core.is_boundary, pg.neighbor.ranges, ts.int_buffer, interp, pg, ts.work.changed, full)
    split ? _foreach_particle_paths(_rhs_gather!, backend, N, args, Val(5)) : foreach_particle(_rhs_gather!, backend, N, args)
    args = (eq, Y, K_E, K_X, K_V, V_k, pg.core.is_boundary, pg.neighbor.ranges, ts.int_buffer, interp, ts.mood.strategy, mover, pg,
            ts.explicit_sources, ts.work.dirty, full, moving, t, zero(State{M, T}), zero(Space{D, T}))   # (20 arguments)
    walls = _scheme_flux(interp)
    if walls isa WallFaces
        _wall_flux_pass!(_rhs_flux!, backend, walls, pg, args, Val(10), split)   # (the particles away from the walls with the plain flux)
    else
        split ? _foreach_particle_paths(_rhs_flux!, backend, N, args, Val(10)) : foreach_particle(_rhs_flux!, backend, N, args)
    end
    # (walls that close their pairs: the closure for the pair defects next to them, see `WallFaces`)
    _wall_closure!(_scheme_flux(interp), ts, eq, pg, K_E, Y, full)
    return nothing
end

# Kernel bodies of the right-hand side (see Backend.jl): the scheme's pre-pass (cached gradients), then the flux pass.
# Boundary particles take part in the full gather: their reconstruction gradients enter the interface states of
# every wall pair. Skipped (gradient zero), the ghost side of a wall pair was piecewise constant and the wall rows
# first order, and a condition that mirrors the numerical solution fed that error back (a channel wall, MUSCL3,
# N = 80/160, t = 1: exact ghosts 1.5e-2/7.8e-3 and MirrorBC 3.8e-2/2.9e-2; gathered: 1.6e-2/2.4e-3 and
# 2.0e-2/2.6e-3). A partial pass (MOOD re-form, same states, changed orders) does not need them: ghost orders
# never change.
@inline function _rhs_gather!(p, Y, is_boundary, nb_slices, ib, interp, pg, grad_mask, full)
    (full || grad_mask[p]) || return nothing
    fi = Y[p]; nb = nb_slices[p]
    update_content!(interp, p, fi, nb, pg, Y, ib)
    return nothing
end

@inline function _rhs_flux!(p, eq, Y, K_E, K_X, K_V, V_k, is_boundary, nb_slices, ib, interp, strategy, mover, pg, sources,
                            flux_mask, full, moving, t, zero_state, zero_space)
    if is_boundary[p]
        if full
            K_E[p] = zero_state
            moving && (K_X[p] = zero_space; K_V[p] = zero(eltype(K_V)))
        end
        return nothing
    end
    (full || flux_mask[p]) || return nothing
    fi = Y[p]; nb = nb_slices[p]
    _in_pass(interp, p, nb, pg) || return nothing   # (a split pass: the particle is the other pass's, see `_CommonPath`)
    if moving
        w      = grid_velocity(mover, eq, p, fi, pg, t)
        K_X[p] = w
        K_V[p] = zero(eltype(K_V))                  # (the Lagrangian frame overwrites it with V div w)
        div_F  = interp(_moving_frame(interp, mover, eq, w, K_V, V_k), p, fi, nb, pg, Y, ib, strategy)   # F − w ρ in the moving frame
    else
        div_F  = interp(eq, p, fi, nb, pg, Y, ib, strategy)
    end
    div_F === nothing && return nothing             # (cannot happen after `_in_pass`; keeps the type of `div_F` a state)
    K_E[p] = -div_F + evaluate_sources(sources, fi, p, pg, t)
    return nothing
end

"""
    form_candidate!(ts, eq, pg, i, dt, time) -> (target, t_i)

For `i ≤ s`: builds `Y_i` (explicit predictor, implicit diagonal solve, `K_I[i]`, BCs) and `X_i`.
For `i == s + 1`: builds the final state into `rho_cand` / `x_cand` (BCs applied).
Positions are NOT applied to the grid here; see `set_positions!`.
"""
function form_candidate!(ts::GeneralRKTimeStepper{D, M, T}, eq, pg, i::Int, dt::T, time::Real) where {D, M, T}
    N        = pg.meta.N
    s        = ts.num_stages
    bt       = ts.tableau
    moving   = _is_moving(pg)
    backend  = get_backend()

    is_final = i > s
    target   = _stage_array(ts, i)
    x_target = is_final ? ts.x_cand   : ts.X_stages[i]
    v_target = is_final ? ts.v_cand   : ts.V_stages[i]
    t_i      = is_final ? time + dt : time + bt.c_t[i] * dt
    n_prev   = is_final ? s : i - 1

    # (boundary particles keep the state of the step start, `rho_n`: the stepper's copy, not `pg.rhos`, so that the
    # stage can be formed for any state array)
    foreach_particle(_stage_predictor!, backend, N,
        (target, (x_target, v_target), ts.rho_n, (ts.x_n, ts.v_n), ts.K_E_stages, ts.K_I_stages, (ts.K_X_stages, ts.K_V_stages, ts.V_stages),
         ts.rho_n, pg.core.is_boundary, _stage_coefficients(bt, i, n_prev, is_final, Val(length(ts.K_E_stages))), dt, moving, _content_form(ts, pg), zero(T),
         zero(Space{D, T})))

    if !is_final
        a_ii = bt.a[i, i]
        if abs(a_ii) > T(1e-14)
            # solve and its right-hand side in one pass: S(U_out) = (U_out - U_in) / (dt a_ii)
            foreach_particle(_stage_implicit_step!, backend, N,
                (target, ts.K_I_stages[i], pg.core.is_boundary, ts.implicit_sources, dt * a_ii, inv(dt * a_ii), pg, t_i, zero(State{M, T})))
        else
            foreach_particle(_stage_implicit_rhs!, backend, N,
                (ts.K_I_stages[i], target, pg.core.is_boundary, ts.implicit_sources, pg, t_i, zero(State{M, T})))
        end
    end

    apply_boundary_conditions!(pg, parent(target), ts, eq, t_i, parent(ts.rho_n))
    return target, t_i
end

# Kernel bodies of the stage assembly (see Backend.jl).
# `content`: the stages carry the content V U of an interior particle (a Lagrangian frame tracking its volume rate): the
# stage state is (V_n U_n + Δt Σ a_j V_j K_j) / V_i with the stage volumes V_j of the earlier stages and V_i of this one,
# so that Σ V U is conserved exactly up to the pair defect of the fluxes (the point-value form, U with the volume term
# −U div w and V evolved beside it, left a product-rule error of the two RK sequences at steep fronts).
# The coefficients of stage `i` (the final combination for `is_final`) of the explicit and the implicit part, one per
# stage, zero beyond the `n_prev` stages that enter: built on the host, so that the kernel indexes neither the tableau
# nor the tuples of stage arrays with a run-time stage number (a run-time index into a tuple keeps it in local memory: the
# predictor had a 1.7 KB stack per work-item and ran an order of magnitude below the memory bandwidth on a GPU)
function _stage_coefficients(bt::IMEXButcherTableau{T}, i::Int, n_prev::Int, is_final::Bool, ::Val{S}) where {T, S}
    return (ntuple(j -> j <= n_prev ? (is_final ? bt.b_t[j] : bt.a_t[i, j]) : zero(T), Val(S)),
            ntuple(j -> j <= n_prev ? (is_final ? bt.b[j] : bt.a[i, j]) : zero(T), Val(S)))
end

@inline function _stage_predictor!(p, target, xv_target, U_n, xv_n, K_E, K_I, K_XVV, rhos, is_boundary, coef, dt, moving, content,
                                   zero_T, zero_space)
    x_target, v_target = xv_target          # positions and volumes move together (packed: 20 arguments at most)
    x_n, v_n = xv_n
    K_X, K_V, V_st = K_XVV
    if is_boundary[p]
        target[p] = rhos[p]
        moving && (x_target[p] = x_n[p]; v_target[p] = v_n[p])
        return nothing
    end
    X  = moving ? x_n[p] : zero_space
    V0 = moving ? v_n[p] : zero_T
    Y  = content ? V0 * U_n[p] : U_n[p]     # the content, or the point value
    Y, X, V = _stage_sum(Y, X, V0, p, coef[1], coef[2], K_E, K_I, K_X, K_V, V_st, dt, moving, content, zero_T)
    content && (V = _floor_volume(V, V0))
    target[p] = content ? Y / V : Y
    moving && (x_target[p] = X; v_target[p] = V)
    return nothing
end
# The stage terms of `_stage_predictor!`, stage by stage through the tuples (static positions: `first`/`tail`), in the
# order of the stages; a zero coefficient adds nothing
@inline _stage_sum(Y, X, V, p, ::Tuple{}, ::Tuple{}, K_E, K_I, K_X, K_V, V_st, dt, moving, content, zero_T) = (Y, X, V)
@inline function _stage_sum(Y, X, V, p, ats::Tuple, as::Tuple, K_E, K_I, K_X, K_V, V_st, dt, moving, content, zero_T)
    a_t, a = first(ats), first(as)
    Vj = content ? (@inbounds first(V_st)[p]) : one(zero_T)
    if a_t != zero_T
        Y += (dt * a_t * Vj) * (@inbounds first(K_E)[p])
        moving && (X += (dt * a_t) * (@inbounds first(K_X)[p]); V += (dt * a_t) * (@inbounds first(K_V)[p]))
    end
    a != zero_T && (Y += (dt * a * Vj) * (@inbounds first(K_I)[p]))
    return _stage_sum(Y, X, V, p, Base.tail(ats), Base.tail(as), _tail(K_E), _tail(K_I), _tail(K_X), _tail(K_V), _tail(V_st), dt,
                      moving, content, zero_T)
end
@inline _tail(t::Tuple) = Base.tail(t)
@inline _tail(::Tuple{}) = ()
# A stage volume below a tenth of the step's start is a collapsing pair (Δt div w < −0.9 is far beyond any resolved
# compression under the CFL condition): floored, so that the content stays a finite point value (the point-value form's
# U (1 − Δt div w) is bounded too); the cloud-quality warning reports such clouds
@inline _floor_volume(V, V0) = max(V, oftype(V, 0.1) * V0)

# The stepper runs in content form on a moving interior cloud whose frame tracks the volume rate (the Lagrangian movers
# with the MUSCL scheme); its volumes become the grid's at the end of the step
@inline _content_form(ts::GeneralRKTimeStepper, pg::ParticleGrid) =
    !(pg.mover isa NoGridMover) && _conservative_ale(ts.divergence_interpolator) && _lagrangian_type(pg.mover)

"""
    keeps_own_volumes(ts, pg) -> Bool

Whether the time stepper `ts` keeps the volumes of the cloud `pg` between its steps (the content form of the
Lagrangian movers with MUSCL: the volumes are integrated from the scheme's own volume rate) instead of re-estimating
them after every step. The particle management needs to know: `adapt_particles!(pg, ad, order; own_volumes =
keeps_own_volumes(ts, pg))`.
"""
keeps_own_volumes(ts::GeneralRKTimeStepper, pg::ParticleGrid) = _content_form(ts, pg)
keeps_own_volumes(ts, pg::ParticleGrid) = false

# Implicit stage with a diagonal entry: the solve U_out - dt a_ii S(U_out) = U_in and its right-hand side
# S(U_out) = (U_out - U_in) / (dt a_ii), which spares the second evaluation of the source (for the BGK
# model that is a second discrete Maxwellian per stage). With several implicit sources, which are applied
# one after another, the RHS is still evaluated at U_out, as before.
@inline function _stage_implicit_step!(p, target, K_I_i, is_boundary, sources, dt_ii, inv_dt_ii, pg, t_i, zero_state)
    if is_boundary[p]
        K_I_i[p] = zero_state
        return nothing
    end
    U_in  = target[p]
    U_out = implicit_solve(sources, U_in, dt_ii, p, pg, t_i)
    target[p] = U_out
    K_I_i[p]  = _implicit_rhs(sources, U_out, U_in, inv_dt_ii, p, pg, t_i)
    return nothing
end
@inline _implicit_rhs(::Tuple{AbstractImplicitSourceTerm}, U_out, U_in, inv_dt_ii, p, pg, t) = (U_out - U_in) * inv_dt_ii
@inline _implicit_rhs(sources::Tuple, U_out, U_in, inv_dt_ii, p, pg, t) = evaluate_sources(sources, U_out, p, pg, t)

@inline function _stage_implicit_rhs!(p, K_I_i, target, is_boundary, sources, pg, t_i, zero_state)
    K_I_i[p] = is_boundary[p] ? zero_state : evaluate_sources(sources, target[p], p, pg, t_i)
    return nothing
end

"""
    mood_checkpoint!(ts, eq, pg, i, dt, time)

Forms the candidate for checkpoint `i` (`Y_i`, or the final state for `i == s+1`) and runs the
stage-wise MOOD fixed point: with an explicit SSP tableau (and `mood_substeps`) it checks the forward Euler
substep `W_{i-1} = Y_{i-1} + (Δt/C) K_E[i-1]` against the neighbourhood of `Y_{i-1}`, otherwise the candidate
against that of the state of the step start `Uⁿ`. The grid geometry must still be that of stage
`i-1` when this is called, because `K_E[i-1]` is recomputed here. Terminates because every
iteration strictly lowers at least one order.
"""
function mood_checkpoint!(ts::GeneralRKTimeStepper{D, M, T}, eq, pg, i::Int, dt::T, time::Real) where {D, M, T}
    interp = ts.divergence_interpolator
    work   = ts.work
    N      = pg.meta.N
    Y_prev = ts.Y_stages[i - 1]
    t_prev = time + ts.tableau.c_t[i - 1] * dt
    reach  = order_reach(interp, ts.mood.strategy)
    ref    = _mood_reference(ts, Y_prev)

    full = true
    while true
        target, _ = form_candidate!(ts, eq, pg, i, dt, time)
        cand = _checks_substeps(ts) ? form_substep!(ts, pg, i, dt) : target
        if !detect_and_drop!(ts.mood, work, interp, pg, ref, cand, full; eq = eq, dt = _mood_check_step(ts, dt),
                             parts = _mood_implicit_parts(ts, i, dt, !isempty(ts.implicit_sources)))
            # Accepted. Flagged particles at order 1 were un-flagged by the decrement: count those still inadmissible.
            ts.mood.criterion isa NoMOOD || (work.inadmissible[] += _count_inadmissible(eq, pg, cand, parent(work.scratch)))
            return nothing
        end

        copyto!(parent(work.dirty), 1, parent(work.changed), 1, N)
        expand_mask!(parent(work.dirty), parent(work.scratch), pg, reach)
        compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[i - 1], ts.K_X_stages[i - 1], ts.K_V_stages[i - 1], ts.V_stages[i - 1], Y_prev, t_prev, false)
        full = false
    end
end

# Interior particles whose state is not admissible: one kernel pass into the free MOOD scratch mask and a `count`
# over it (the pattern of the other MOOD reductions; no allocation, device arrays included)
function _count_inadmissible(eq, pg, U, flags)
    N = pg.meta.N
    N == 0 && return 0
    foreach_particle(_inadmissible_body!, get_backend(), N, (flags, pg.core.is_boundary, U, eq))
    return count(view(flags, 1:N))
end
@inline function _inadmissible_body!(p, flags, is_boundary, U, eq)
    @inbounds flags[p] = !is_boundary[p] && !_admissible(eq, U[p])
    return nothing
end

# Every implicit term of the candidate of checkpoint `i`, for the diagnostics and the criteria that ask for them
# (`_needs_implicit_parts`: the tolerance of `MOODk`, the transport part of `BeforeImplicit`): `(K_j, c_j)` over the
# stages, the candidate minus `Σ_j c_j K_j` being the state without them. A stage: `Δt a_ij` for `j ≤ i`; the final combination: `Δt b_j`; an Euler substep (the implicit
# sources applied explicitly): `h` for the stage it starts from. (Point values: in the content form of a moving grid the
# terms carry the stage volumes, which this ignores.)
function _mood_implicit_parts(ts::_Stages{D, M, T}, i::Int, dt, with_implicit::Bool) where {D, M, T}
    ((_needs_implicit_parts(ts.mood.criterion) || ts.work.diagnostics !== nothing) && with_implicit) || return nothing
    s, bt = ts.num_stages, ts.tableau
    S  = Val(length(ts.K_I_stages))
    cs = _checks_substeps(ts) ? ntuple(j -> j == i - 1 ? T(ts.substep_ratio * dt) : zero(T), S) :
         i <= s               ? ntuple(j -> j <= i ? T(dt * bt.a[i, j]) : zero(T), S) :
                                ntuple(j -> j <= s ? T(dt * bt.b[j]) : zero(T), S)
    return (ts.K_I_stages, cs)
end

# The step the candidate of a MOOD check lies ahead of its reference: the Euler substep `Δt/C` of an SSP tableau, or
# else at most the step (the stage candidates against `Uⁿ`)
@inline _mood_check_step(ts::_Stages, dt) = _checks_substeps(ts) ? dt * ts.substep_ratio : dt
# MOOD checks the Euler substeps (an SSP tableau, a criterion that flags anything)
@inline _checks_substeps(ts::_Stages) = ts.substep_ratio > zero(ts.substep_ratio) && !(ts.mood.criterion isa NoMOOD)
# The reference of a MOOD check (the bounds of the DMP, the ranges of the plateau test): the state an Euler substep starts
# from, `Y_{i-1}`, or else the state of the step start `Uⁿ` (see the stepper's docstring)
@inline _mood_reference(ts::_Stages, Y_prev) = _checks_substeps(ts) ? Y_prev : ts.rho_n

"""
    form_substep!(ts, pg, i, dt) -> rho_sub

The forward Euler substep `W_{i-1} = Y_{i-1} + (Δt/C) K_E[i-1]` that MOOD checks at checkpoint `i` (interior
particles; boundary particles keep `Y_{i-1}`, they are not checked).
"""
function form_substep!(ts::GeneralRKTimeStepper{D, M, T}, pg, i::Int, dt::T) where {D, M, T}
    # Implicit sources reach an SSP (explicit) tableau only as explicitly applied sources: their K_I is part of the RHS.
    with_KI = !isempty(ts.implicit_sources)
    foreach_particle(_substep_body!, get_backend(), pg.meta.N,
        (ts.rho_sub, ts.Y_stages[i - 1], ts.K_E_stages[i - 1], ts.K_I_stages[i - 1], (ts.K_V_stages[i - 1], ts.V_stages[i - 1]),
         pg.core.is_boundary, ts.substep_ratio * dt, with_KI, _content_form(ts, pg)))
    return ts.rho_sub
end

# In content form the Euler substep is (V Y + h V K) / (V + h K_V): the compression of the substep included
@inline function _substep_body!(p, W, Y, K, KI, KVV, is_boundary, h, with_KI, content)
    @inbounds if is_boundary[p]
        W[p] = Y[p]
    else
        dU = with_KI ? K[p] + KI[p] : K[p]
        if content
            K_V, V = KVV
            W[p] = (V[p] * Y[p] + h * V[p] * dU) / _floor_volume(V[p] + h * K_V[p], V[p])
        else
            W[p] = Y[p] + h * dU
        end
    end
    return nothing
end

# Switch the grid to stage geometry X (frozen topology or full search); the ghosts of moving pieces are placed at
# the stage time first (X holds their positions of the step start)
function _apply_stage_geometry!(ts::_Stages, pg, X, t_n, t_i)
    place_ghosts!(pg, X, t_n, t_i)
    set_positions!(pg, X, ts.full_search_per_stage)
    ts.full_search_per_stage && uses_slot_buffers(ts.divergence_interpolator) && update_size!(ts.int_buffer, length(pg.neighbor.indices))
    return nothing
end

# =========================================================================
# TIME STEP
# =========================================================================

function (ts::GeneralRKTimeStepper{D, M, T})(eq::HyperbolicPDE, pg::ParticleGrid, time::Real, dt::T) where {D, M, T}
    moving = _is_moving(pg)
    U      = pg.rhos
    has_moving_pieces(pg.geometry) && _sync_boundaries!(pg, T(time), scheme_order(ts.divergence_interpolator))
    # free bodies: the velocities of this step from the load of the fluid at its start (their poses over the step
    # are then a function of time, like those of the pieces with a prescribed motion)
    has_free_bodies(pg.geometry) &&
        advance_bodies!(eq, pg, time, dt, out -> foreach_particle(_stress_moments_body!, get_backend(), pg.meta.N, (out, U, eq)))
    N      = pg.meta.N
    s      = ts.num_stages
    interp = ts.divergence_interpolator

    update_size!(ts, N, length(pg.neighbor.indices), moving)
    update_size!(interp, N)                       # once per step; gradients persist across checkpoints
    _begin_step!(ts.stages, pg, U, N, moving)
    max_order = scheme_order(interp)

    for i in 1:s
        if i == 1
            form_candidate!(ts, eq, pg, 1, dt, time)      # X_1 == x_n, grid already there
        else
            mood_checkpoint!(ts, eq, pg, i, dt, time)      # uses geometry of stage i-1
            moving && _apply_stage_geometry!(ts, pg, ts.X_stages[i], time, time + ts.tableau.c_t[i] * dt)
        end
        compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[i], ts.K_X_stages[i], ts.K_V_stages[i], ts.V_stages[i], ts.Y_stages[i],
                              time + ts.tableau.c_t[i] * dt, true)
    end

    mood_checkpoint!(ts, eq, pg, s + 1, dt, time)          # uses geometry of stage s
    _step_diagnostics!(ts.work.diagnostics, ts.mood, ts.work, pg, max_order)
    copyto!(U, 1, parent(ts.rho_cand), 1, N)
    _warn_inadmissible!(ts.work, time, dt)

    if moving
        _end_moving_step!(ts.stages, pg, time, dt, _content_form(ts, pg))
        has_moving_pieces(pg.geometry) && sweep_boundaries!(pg, time, time + dt, max_order)
    end
    return nothing
end

# The start of a step on the stage buffers (the standard stepper, or the blocks of a block stepper): the copy of the `n`
# entries of the state `U` into `rho_n`, the positions and volumes of a moving grid, the orders at the scheme's maximum
# and the per-step MOOD diagnostics cleared
function _begin_step!(sb::StageBuffers, pg::ParticleGrid, U, n::Int, moving::Bool)
    N = pg.meta.N
    copyto!(parent(sb.rho_n), 1, U, 1, n)
    moving && copyto!(parent(sb.x_n), 1, pg.core.positions, 1, N)
    moving && copyto!(parent(sb.v_n), 1, pg.core.volumes, 1, N)
    fill!(view(pg.core.particle_orders, 1:N), scheme_order(sb.divergence_interpolator))
    fill!(view(sb.work.triggered_step, 1:N), false)
    sb.work.inadmissible[] = 0
    return nothing
end

# The warning, once per stepper, that MOOD accepted inadmissible candidates in the step (see `mood_inadmissible`)
function _warn_inadmissible!(work::MOODWork, time, dt)
    (work.inadmissible[] > 0 && !work.warned[]) || return nothing
    work.warned[] = true
    @warn "MOOD accepted $(work.inadmissible[]) inadmissible candidate(s) at first order in the step at t = $time " *
          "(dt = $dt): the first-order update itself is not admissible there (a step above its positivity limit, or a " *
          "first-order scheme that is not positive on the cloud, e.g. RusanovFlux on an irregular cloud; " *
          "AlignedRusanovFlux is). Reported once per stepper; `mood_inadmissible(ts)` gives the count of each step."
    return nothing
end

# The end of a step on a moving grid: the final positions (the ghosts of moving pieces placed at the step's end), a full
# neighbour search, and for a moving interior the cloud check and the volumes. Volumes are re-estimated when the interior
# moves (a static cloud with moving pieces keeps the volumes the remaps of `sweep_boundaries!` maintain). `own_volumes`:
# the content form, whose volumes are the scheme's own (`v_cand`, integrated from its volume rate V div w beside the
# content): the mass equation's right-hand side sums to exactly −Σ U K_V against those (its only pair term, the
# dissipation, is antisymmetric), so Σ V U is conserved to round-off, and U = (V U) / V evolves like the point value of
# the point-value form. The estimator is not run then: putting the content onto its volumes every step (as 0.9.6 to
# 0.9.8 did) fed the estimate's per-particle noise (3-5 % median against the trapezoid cell on a jittered 1-D cloud,
# worse where the cloud is compressed below the lattice spacing) into the density, which cost 80 % of accuracy on the
# Lagrangian BGK Sod (VK, N = 800) and collapsed the cloud at the shock with small stencils. Σ V then drifts from |Ω| by
# the discretisation error of div w (a measure of the cloud's quality; the adaptivity's events re-estimate the volumes
# they touch).
function _end_moving_step!(sb::StageBuffers, pg::ParticleGrid, time, dt, own_volumes::Bool)
    N = pg.meta.N
    place_ghosts!(pg, parent(sb.x_cand), time, time + dt)
    copyto!(pg.core.positions, 1, parent(sb.x_cand), 1, N)
    pg.neighbor(pg)                                        # full search + periodic wrap for the next step
    if !(pg.mover isa NoGridMover)
        _check_cloud_quality(pg, time + dt)
        if own_volumes
            copyto!(pg.core.volumes, 1, parent(sb.v_cand), 1, N)
        elseif sb.volume_estimator !== nothing
            update_volumes!(pg, sb.volume_estimator)
        end
    end
    return nothing
end

# A moving interior cloud that the fixed stencil radius can no longer describe: interior particles closer to each other
# than a tenth of the spacing (the MLS derivative weight of a nearly coincident neighbour vanishes with the distance, so the
# pair feels no dissipation, crosses, and its states diverge), or interior particles without any neighbour (a rarefaction
# stretched the cloud beyond R). Both happened on the Woodward-Colella blast with LagrangianMover within 300 steps (pairs
# 0.004 dx apart, gaps of 70 dx): the volumes lost their meaning and the run reported +78 % of mass without failing.
# Checked after the neighbour search of every step; reported once per session.
const _WARNED_CLOUD = Ref(false)
function _check_cloud_quality(pg::ParticleGrid{D, M, T}, t) where {D, M, T}
    _WARNED_CLOUD[] && return nothing
    N = pg.meta.N
    N == 0 && return nothing
    buf = pg.shared.float_buffer
    foreach_particle(_closest_neighbour!, get_backend(), N,
                     (buf, pg.core.is_boundary, pg.neighbor.ranges, pg.neighbor.distances, T(Inf), T(-1)))
    lonely = count(==(T(-1)), view(buf, 1:N))
    # (the closest pair among the particles that have neighbours: the marker −1 of the others was reported as the distance)
    dmin   = mapreduce(d -> d < zero(d) ? oftype(d, Inf) : d, min, view(buf, 1:N); init = T(Inf))
    h = minimum(pg.meta.dx)
    (dmin < T(0.1) * h || lonely > 0) || return nothing
    _WARNED_CLOUD[] = true
    closest = isfinite(dmin) ? "closest interior pair $(round(dmin / h; sigdigits = 2)) spacings apart" : "no interior pair within the radius"
    @warn "moving grid at t = $t: the cloud is collapsing or stretching beyond what the stencil radius resolves ($closest, " *
          "$lonely interior particle(s) without a neighbour). " *
          "Nearly coincident particles feel no mutual dissipation (their MLS weights vanish with the distance), cross, and " *
          "their states diverge; particles without neighbours are not updated; the volumes and the discrete mass lose their " *
          "meaning. Use particle management (ParticleAdaptivity: merging and insertion between steps) and/or a " *
          "ScaledLagrangianMover. Reported once."
    return nothing
end

# Kernel body (see Backend.jl): the distance to the closest neighbour of an interior particle, `none` if it has none,
# `skip` for boundary particles
@inline function _closest_neighbour!(i, out, isb, ranges, distances, skip, none)
    @inbounds begin
        if isb[i]
            out[i] = skip
            return nothing
        end
        d = skip
        for k in ranges[i]
            d = min(d, sqrt(sum(abs2, distances[k])))
        end
        out[i] = isempty(ranges[i]) ? none : d
    end
    return nothing
end
