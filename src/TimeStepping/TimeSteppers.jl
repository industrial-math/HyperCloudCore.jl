export GeneralRKTimeStepper, mood_flags, mood_inadmissible, keeps_own_volumes

include("MOODDiagnostics.jl")

"""
    MOODWork(storage = Array; diagnostics = nothing)

Scratch owned by the time stepper: `triggered` (this pass), `changed` (orders that moved, i.e. C),
`dirty` (fluxes to recompute, C ⊕ reach), `scratch`, an `Int` order snapshot for forcing, and
`triggered_step`, a per-step diagnostic of every particle that dropped an order (see `mood_flags`).
The masks are `Growable` buffers with arrays of type `storage`. `inadmissible` counts the interior candidates
accepted while not admissible in the last step (see `mood_inadmissible`), `warned` whether that was reported.
`diagnostics` is the container of the MOOD diagnostics ([`MOODDiagnostics`](@ref)), `nothing` without them; `scale` the
scale of every particle's state for a criterion that reads it ([`MOODk`](@ref)), `nothing` otherwise; `levels` the
neighbourhood minimum of the orders of every particle for the interface orders of `EPD2` with MUSCL (`nothing` for the
other strategies and schemes), refreshed before every flux pass.
"""
struct MOODWork{GB <: Growable{Bool}, GI <: Growable{Int}, DG <: Union{Nothing, MOODDiagnostics}, GS <: Union{Nothing, Growable},
                GL <: Union{Nothing, Growable{Int}}}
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
    levels::GL                      # per particle: the neighbourhood minimum of the orders (EPD2, `_flux_strategy`)
end
MOODWork(::Type{AT} = Array; diagnostics = nothing, scale = nothing, levels = nothing) where {AT <: AbstractArray} =
    MOODWork(Growable{Bool}(AT), Growable{Bool}(AT), Growable{Bool}(AT), Growable{Bool}(AT), Growable{Int}(AT), Growable{Bool}(AT), Ref(0),
             Ref(0), Ref(false), diagnostics, scale, levels)

# (`nb`: the blocks per particle of the block pipeline, for the diagnostics; the masks are per particle)
function update_size!(w::MOODWork, N::Int, nb::Int = 1)
    foreach(g -> ensure_capacity!(g, N), _mask_buffers(w))
    w.N[] = N
    update_size!(w.diagnostics, N, nb)
    return nothing
end
# The per-particle buffers of the MOOD scratch (`update_size!` and the memory budget iterate them)
_mask_buffers(w::MOODWork) = (w.triggered, w.changed, w.dirty, w.scratch, w.snapshot, w.triggered_step, (w.scale === nothing ? () : (w.scale,))...,
                               (w.levels === nothing ? () : (w.levels,))...)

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
    rho_n_state::Bool    # `rho_n` holds no array of its own: the part's state at the step (the low-storage plan, see `_storage_plan`)
    stiff_final::Bool    # the final combination from `acc` (the last stage before its solve) and `K_I[s]`, see `_storage_plan`
    acc::GS              # the last stage's predictor before its implicit solve (`stiff_final`; never sized otherwise)
end
function StageBuffers(pde::HyperbolicPDE{D, M, T}, div_interp::G, mood::MOOD, tableau::IMEXButcherTableau{T};
                      full_search_per_stage::Bool = false,
                      volume_estimator::VE = ShepardVolumes(), storage::Type{AT} = Array, mood_substeps::Bool = true,
                      ssp::Real = ssp_coefficient(tableau), low_storage::Bool = false) where {D, M, T, G <: DivergenceInterpolator, VE <: Union{Nothing, VolumeEstimator}, AT <: AbstractArray}
    s  = num_stages(tableau)
    C  = ssp                         # (the SSP coefficient of the Euler substeps MOOD checks)
    bt = static_tableau(tableau, Val(s))
    states    = () -> Growable{State{M, T}}(AT)
    positions = () -> Growable{Space{D, T}}(AT)
    volumes   = () -> Growable{T}(AT)
    ib   = InteractionBuffer{D, M, T}(AT)
    # (the criterion's parameters in the float type of the state, see `_criterion_precision`; unchanged if they are)
    mood = _mood_precision(mood, T)
    _check_handback_mood(_scheme_flux(div_interp), mood)
    _check_criterion(mood.criterion, pde, div_interp)
    _check_wall_scheme(div_interp)
    _check_max_eigenvalue(pde)
    work = MOODWork(AT; diagnostics = _new_diagnostics(mood, T, M, AT), scale = _needs_scale(mood.criterion) ? Growable{T}(AT) : nothing,
                    levels = mood.strategy isa EPD2 && div_interp isa MUSCL ? Growable{Int}(AT) : nothing)
    ratio = (mood_substeps && C > 0) ? T(1 / C) : zero(T)
    # the stage arrays: one buffer each, or (`low_storage`) the buffers of the storage plan, shared by arrays whose lifetimes
    # in a step do not overlap
    mood_on   = !(mood.criterion isa NoMOOD)
    plan      = low_storage ? _storage_plan(tableau, s, mood_on, mood_on && ratio > zero(T), !can_skip_stage_rhs(div_interp)) : nothing
    slots     = plan === nothing ? nothing : [states() for _ in 1:plan.slots]
    stage_buf = (k, i) -> (plan === nothing || plan[k][i] == 0) ? states() : slots[plan[k][i]]
    Ys, KEs, KIs = ntuple(i -> stage_buf(:Y, i), s), ntuple(i -> stage_buf(:E, i), s), ntuple(i -> stage_buf(:I, i), s)
    cand = plan === nothing ? states() : slots[plan.cand]
    stiff = plan !== nothing && plan.stiff
    acc  = stiff ? slots[plan.acc] : states()
    return StageBuffers{D, M, T, G, typeof(mood), VE, s, typeof(states()), typeof(positions()), typeof(volumes()), typeof(ib), typeof(work), typeof(bt)}(
        div_interp, mood, bt, full_search_per_stage, volume_estimator, ratio,
        states(), cand, states(),
        Ys, KEs, KIs,
        positions(), positions(),
        ntuple(_ -> positions(), s), ntuple(_ -> positions(), s),
        volumes(), volumes(),
        ntuple(_ -> volumes(), s), ntuple(_ -> volumes(), s),
        ib, work, s, low_storage, stiff, acc)
end

# The storage plan of the stage arrays (`low_storage`): which of `Y_i`, `K_E[i]`, `K_I[i]` and the final combination share a
# buffer, from the tableau's coefficients and the features of the step. Every array is live from the event that writes it to
# the last event that reads it, in the event order of a step (`_step_parts!`): the form of stage `i` (`F_i`: the predictor,
# the implicit solve, the conditions; and with MOOD the whole checkpoint `i`, its re-forms and the recomputation of
# `K_E[i-1]` included), the right-hand side of stage `i` (`R_i`), the final combination (`F_{s+1}`) and the copy into the
# state at the end. Two arrays share a buffer when their intervals are disjoint (closed intervals: an array read at an
# event and one written at it never share, also where a kernel would read and write the same entry only): every kernel
# computes the same numbers as with a buffer per array, bit for bit. The implicit sources are assumed present (the
# stepper of the stage buffers is not known here: without them the `K_I` buffers are never written nor sized).
# - `K_E[i]` is read by the predictors of the later stages and the final combination with a non-zero coefficient (`a_t`,
#   `b_t`); `K_I[i]` likewise (`a`, `b`), and written at `F_i`; an array a step never writes (`_explicit_rhs_written`,
#   `_implicit_rhs_written`) gets no interval. A scheme that requires full flux evaluations writes every
#   `K_E[i]` at `R_i`. With `_STAGE_SKIP[] = false`, `_state_buffers` also sizes the private buffers
#   of the RHS arrays without intervals.
# - `Y_i` is read by the right-hand side of its stage, also where that is skipped (a skipped evaluation keeps the
#   pre-pass, the frame velocities and the explicit sources' reductions, which read it, `_parts_gather!`), and with MOOD
#   through checkpoint `i + 1` (the reference of a
#   substep, the recomputation of `K_E[i]`, the regathered gradients); with MOOD `K_E[i]` lives through checkpoint `i + 1`
#   too, the `K_I` through the final checkpoint (the implicit parts of the checks, the substeps). `Y_1` is written before
#   the stage's form already with free bodies (the conditions on a copy of the state for their load,
#   `_advance_free_bodies!`: event 0, before every other array is written).
# - A stiffly accurate tableau (`_stiff_final`) without MOOD keeps the last stage's predictor in `acc` (the stage solves
#   a copy of it), and its final combination reads `acc` and `K_I[s]` only.
# ARS222 without MOOD: `Y_1`, `Y_2`, `acc`; `K_E[1]`, `Y_3` and the final combination; `K_I[2]`, `K_I[3]`; `K_E[2]`: 4
# buffers for 9 live arrays. Returns `(; Y, E, I, cand, acc, stiff, slots)`, the buffer of every array (0: none).
function _storage_plan(bt::IMEXButcherTableau, s::Int, mood::Bool, substeps::Bool, full_flux::Bool = false)
    stiff = !mood && _stiff_final(bt, s)
    # (three events per stage: the predictor, the rest of the form (a stiff final's last stage: its solve on a copy of the
    # predictor), the right-hand side; event 0 the load of free bodies)
    P(i) = 3i - 2
    F(i) = (stiff && i == s) ? 3i - 1 : 3i - 2
    R(i) = 3i
    fin, stop = 3s + 1, 3s + 2
    # the last event that reads column `j` of a part of the tableau (the predictors of the later stages, the final)
    function last_read(A, b, j)
        e = (iszero(b[j]) || (stiff && j < s)) ? 0 : fin       # (a stiff final reads the stages before the last through `acc`)
        for k in (j + 1):s
            iszero(A[k, j]) || (e = max(e, P(k)))
        end
        return e
    end
    iv = Tuple{Int, Int, Symbol, Int}[]            # (first event, last event, array kind, stage)
    for i in 1:s
        next = i < s ? F(i + 1) : fin
        push!(iv, (i == 1 ? 0 : F(i), max(R(i), mood ? next : 0), :Y, i))
        (full_flux || _explicit_rhs_used(bt, i, substeps)) &&
            push!(iv, (R(i), max(R(i), last_read(bt.a_t, bt.b_t, i), mood ? next : 0), :E, i))
        _implicit_rhs_used(bt, i, substeps) &&
            push!(iv, (F(i), max(F(i), last_read(bt.a, bt.b, i), mood ? fin : 0), :I, i))
    end
    stiff && push!(iv, (P(s), fin, :acc, 0))
    push!(iv, (fin, stop, :cand, 0))
    sort!(iv; by = x -> (x[1], x[2]))
    ends = Int[]
    slot = Dict{Tuple{Symbol, Int}, Int}()
    for (a, z, k, i) in iv
        j = findfirst(<(a), ends)
        j === nothing ? (push!(ends, z); j = length(ends)) : (ends[j] = z)
        slot[(k, i)] = j
    end
    get0(k, i) = get(slot, (k, i), 0)
    return (; Y = ntuple(i -> get0(:Y, i), s), E = ntuple(i -> get0(:E, i), s), I = ntuple(i -> get0(:I, i), s),
            cand = slot[(:cand, 0)], acc = get0(:acc, 0), stiff, slots = length(ends))
end
# A stiffly accurate tableau whose final combination is its last stage after the solve: `b_t` the last row of `a_t` (whose
# diagonal is zero), `b` the last row of `a`. The final combination is then `Y_s* + Δt b_s K_I[s]` with the last stage's
# predictor `Y_s*` (the same terms in the same order as the full sum, `_stage_sum`: bit for bit), and the right-hand sides of
# the earlier stages die with the last stage's predictor (ARS222, IMEX Euler).
_stiff_final(bt::IMEXButcherTableau, s::Int) =
    s >= 2 && all(j -> bt.b_t[j] == bt.a_t[s, j], 1:s) && all(j -> bt.b[j] == bt.a[s, j], 1:s)

# =========================================================================
# THE TIME STEPPER
# =========================================================================
"""
    GeneralRKTimeStepper{D, M, T, PDE, G, MO, EST, IST, SB} <: TimeStepper
    GeneralRKTimeStepper(pde, div_interp, mood, sources::Tuple, tableau; kwargs...)
    GeneralRKTimeStepper(pde, div_interp, mood, tableau; kwargs...)
    (ts::GeneralRKTimeStepper)(eq, pg, time, dt::T)

The one time integrator: explicit RK and IMEX share this struct, since an explicit tableau is an
`IMEXButcherTableau` with a zero implicit part (see `RKButcherTableau`). `sources` may mix explicit
and implicit terms. With an explicit tableau (`a = 0` and `b = 0`), implicit terms are applied explicitly (their `evaluate_source`
at every stage, weighted like the flux divergence; the constructor warns), since there is no implicit part
to solve them with; a tableau whose implicit part has a zero diagonal (e.g. `a = 0`, `b ≠ 0`) is kept as given and
also evaluates them explicitly, with a warning. A stage solves only when `abs(a[i, i]) > sqrt(eps(T))`, with
`T` the tableau's scalar type (up to 0.11: `T(1e-14)`). Smaller nonzero coefficients retain their weights, are
evaluated explicitly like a zero diagonal. If a custom tableau has nonzero diagonals but none above the solve
threshold in magnitude, the constructor warns and keeps the tableau's weights.
Several implicit sources are solved one after another per stage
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
3. Switch the grid geometry to `X_i`, then run the scheme's pre-pass and evaluate `K_E[i]` (and
   `K_X[i] = w`) for all interior particles. When the RHS is unread and the scheme opts in through
   [`can_skip_stage_rhs`](@ref), the pre-pass alone updates the caches and order caps.
The final combination is checked the same way; the final positions are written back and a full
neighbour search is run. The step is the one-part case of the step driver it shares with `BlockTimeStepper` (and a block
state split over devices): one stage loop and MOOD fixed point over parts, the standard stepper's part launching its
kernels over the particles (see the docs, "One step driver for both pipelines", for the features of the two pipelines).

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
false` checks the stage candidates everywhere. The time in the rate tolerance of `MOODu3` is
`Δt/C` for an Euler substep, `c_t[i] * Δt` for a stage (the explicit abscissa also for IMEX),
and `Δt` for the final combination when checked against `Uⁿ`.

# Several implicit sources
With several implicit sources the solve of a stage is not one joint solve: the consequences are measured in the docs
("Several implicit sources" on the time stepper page). In the stiff limit the stepper does not reach the
equilibrium (0.27 off equilibrium for two relaxations with `τ = 1e-6, 2e-6` at `Δt = 0.02` against 9e-7 for one
combined source `τ₁τ₂/(τ₁+τ₂)`; the stepper is not asymptotic preserving). Combine interacting implicit sources into
one source term. Building a stepper with more than one implicit source warns once.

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
        w = _scheme_flux(div_interp)
        if w isa WallFaces && w.handback !== nothing
            w.host.blocks && _handback_error("build the wall wrapper with blocks = false for the standard stepper")
            pde === w.host.handback_setup.eq || _handback_error("the equation differs from the one used to build wall_faces")
        end
        C = ssp_coefficient(tableau)                    # (of the tableau as given: the converted one below has an implicit part)
        tableau = _implicit_sources_tableau(tableau, !isempty(implicit_sources), :standard)
        _warn_several_implicit(length(implicit_sources), :standard)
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
# The right-hand sides are those a step writes (`_explicit_rhs_written`, `_implicit_rhs_written`): ARS222 never writes `K_E[3]` nor
# `K_I[1]`, an explicit tableau without implicit sources no `K_I`; those buffers are not sized when skipping (they are passed to the
# predictor, which reads no stage with a zero coefficient). `implicit`: the stepper has implicit sources (a bare
# `StageBuffers` does not know: all of them)
# (with the storage plan the arrays that share a buffer give it once, and `rho_n` is the part's state: no buffer)
_state_buffers(sb::_Stages, implicit::Bool = _has_implicit_terms(sb)) =
    _distinct((), ((sb.rho_n_state ? () : (sb.rho_n,))..., sb.rho_cand, sb.Y_stages..., _written(i -> _explicit_rhs_written(sb, i), sb.K_E_stages)...,
               _written(i -> _implicit_rhs_written(sb, i, implicit), sb.K_I_stages)..., (sb.stiff_final ? (sb.acc,) : ())...))
_distinct(acc::Tuple, ::Tuple{}) = acc
_distinct(acc::Tuple, t::Tuple) = _distinct(any(x -> x === first(t), acc) ? acc : (acc..., first(t)), Base.tail(t))
_written(f::F, bufs::Tuple) where {F} = Tuple(bufs[i] for i in eachindex(bufs) if f(i))
_implicit_rhs_written(sb::_Stages, i::Int, implicit::Bool) =
    !_STAGE_SKIP[] || (implicit && _implicit_rhs_used(sb.tableau, i, _checks_substeps(sb)))
_has_implicit_terms(::StageBuffers) = true
_has_implicit_terms(ts::GeneralRKTimeStepper) = _has_implicit(ts)
# The right-hand sides of the stages for the kernels that combine them (the predictor, the implicit terms of the MOOD
# checks), a buffer the step never writes replaced by `rho_n` (never read: its coefficient is zero): a block launch makes
# the view of every block of every array argument, which a buffer of length zero fails under bounds checks
_written_rhs(sb::_Stages, ::Val{:E}) =
    ntuple(i -> _explicit_rhs_written(sb, i) ? sb.K_E_stages[i] : sb.rho_n, Val(length(sb.K_E_stages)))
_written_rhs(sb::_Stages, ::Val{:I}, implicit::Bool) =
    ntuple(i -> _implicit_rhs_written(sb, i, implicit) ? sb.K_I_stages[i] : sb.rho_n, Val(length(sb.K_I_stages)))
_substep_buffers(sb::_Stages) = _checks_substeps(sb) ? (sb.rho_sub,) : ()
_moving_buffers(sb::_Stages) = (sb.x_n, sb.x_cand, sb.X_stages..., sb.K_X_stages..., sb.v_n, sb.v_cand, sb.V_stages..., sb.K_V_stages...)

# The buffers for `nb` blocks of `N` particles (`nb = 1`: one state): the state buffers `nb N` (block-major), the
# positions and volumes of a moving grid and the MOOD masks per particle, the interaction buffer for the `nc` blocks of
# a launch (`M_neighbors` slots each)
_state_buffer_blocks(sb, g, nb, e2_width) = e2_width < nb && g === sb.K_E_stages[2] ? e2_width : nb

function update_size!(sb::_Stages, N::Int, nb::Int, M_neighbors::Int, moving::Bool, nc::Int;
                      implicit::Bool = _has_implicit_terms(sb), e2_width::Int = nb)
    foreach(g -> ensure_capacity!(g, _state_buffer_blocks(sb, g, nb, e2_width) * N), _state_buffers(sb, implicit))
    foreach(g -> ensure_capacity!(g, nb * N), _substep_buffers(sb))
    moving && foreach(g -> ensure_capacity!(g, N), _moving_buffers(sb))
    uses_slot_buffers(sb.divergence_interpolator) && update_size!(sb.int_buffer, nc * M_neighbors)
    update_size!(sb.work, N, nb)
    return nothing
end

# Use the same solve test for construction, RHS storage and the stage itself. Implicit block sources need at
# least one solve stage because explicit stepping cannot handle stiff collisions on the transport time scale.
function _implicit_sources_tableau(tableau::IMEXButcherTableau, has_implicit::Bool, pipeline::Symbol)
    has_implicit || return tableau
    any(i -> _solves_implicit(tableau, i), 1:num_stages(tableau)) && return tableau
    pipeline === :block &&
        throw(ArgumentError("BlockTimeStepper: implicit block sources need an IMEX tableau with a stage satisfying " *
                            "abs(a[i, i]) > sqrt(eps(T)) (e.g. IMEX_ARS222_Tableau with default coefficients). " *
                            "Explicit sources work with any tableau."))
    if all(iszero, tableau.a) && all(iszero, tableau.b)     # no implicit part
        @warn "Implicit source terms given with a purely explicit tableau: they are applied explicitly, with the " *
              "explicit weights of the tableau (no implicit solve)."
        return _explicit_implicit_part(tableau)
    end
    reason = all(i -> iszero(tableau.a[i, i]), 1:num_stages(tableau)) ?
             "a zero diagonal" : "no diagonal entry with abs(a[i, i]) > sqrt(eps(T))"
    @warn "Implicit source terms given with a tableau whose implicit part has $reason: they are " *
          "evaluated explicitly, with the implicit weights of the tableau (no implicit solve)."
    return tableau
end

# Several implicit sources are not one joint implicit solve (measured in the docs, "Several implicit sources"):
# warn once per pipeline at construction. Separate call sites so that `maxlog = 1` counts per pipeline.
function _warn_several_implicit(n::Int, pipeline::Symbol)
    n > 1 || return nothing
    if pipeline === :block
        @warn "BlockTimeStepper with $n implicit block sources: the sources are solved one after another and their " *
              "increments added, which is first order in the splitting (also away from the stiff limit). Combine strongly " *
              "interacting sources into one `BlockSourceTerm`." maxlog = 1 _id = :several_implicit_block_sources
    else
        @warn "GeneralRKTimeStepper with $n implicit sources: the solve is not asymptotic preserving (the stage " *
              "state is not the joint implicit solution, so the stiff limit is not reached). Combine the sources " *
              "into one source term." maxlog = 1 _id = :several_implicit_standard_sources
    end
    return nothing
end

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
    t0 = pg.meta.boundary_time
    n = _boundary_sync_steps(pg, t)
    for k in 1:n
        _sync_boundary_interval!(pg, _boundary_sync_time(t0, t, k, n), max_order, states)
    end
    return nothing
end

function _boundary_sync_steps(pg::ParticleGrid{D, M, T}, t::T) where {D, M, T}
    tol = 8 * eps(T) * max(one(T), abs(t))
    (abs(pg.meta.boundary_time - t) <= tol && abs(pg.meta.sweep_time - t) <= tol) && return 0
    return _sync_substeps(pg, pg.meta.boundary_time, t)
end
_boundary_sync_time(t0::T, t::T, k, n) where {T} = k == n ? t : t0 + (t - t0) * T(k) / T(n)

function _sync_boundary_interval!(pg::ParticleGrid, t, max_order, states)
    place_ghosts!(pg, pg.core.positions, pg.meta.boundary_time, t)
    pg.neighbor(pg)
    sweep_boundaries!(pg, t, max_order; states)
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
# THE STEP OVER PARTS: one driver for the standard stepper, the block stepper and a block state split over devices
#
# A part is what the driver advances with one set of stage buffers: the standard stepper's grid and state
# (`_StandardPart`, whose launches are `foreach_particle` over the particles), the block stepper's whole state
# (`_OnePart`) or a device's share of a split one (`BlockPart`), whose launches run over the (particle, block) pairs
# (`foreach_block`). An exchange object couples the parts of a split state where a phase reduces over all blocks of a
# particle (`BlockDevices.jl`); one part has `_NoExchange`. The driver (`_step_parts!`, `_parts_form_candidate!`,
# `_parts_checkpoint!`, `_parts_detect_and_drop!`) is the algorithm (see `GeneralRKTimeStepper`): the stage loop, the
# MOOD fixed point with the dirty-mask expansion, the candidate (the stage or the Euler substep), the inadmissible count.
# What differs between the pipelines is a hook per part type:
#
# | hook                        | standard (`_StandardPart`)                      | blocks (`_BlockStepPart`, BlockStepper.jl)             |
# |:----------------------------|:------------------------------------------------|:-------------------------------------------------------|
# | `_part_begin!`              | sizes, `_begin_step!`                           | checks, sizes, launch scratch, `_begin_step!`          |
# | `_part_launch`, `_per`      | `foreach_particle`, per-particle arrays         | `foreach_block` over the blocks, `PerBlock` arrays     |
# | `_parts_implicit!`          | point sources: one pass solving all of them     | block sources: per source the reduction, then the solve|
# | `_parts_apply_bcs!`         | `apply_boundary_conditions!`                    | the block conditions, the kinetic walls' passes        |
# | `_parts_rhs!`               | `compute_explicit_rhs!` (explicit point sources inside the flux pass) | frame velocities, the flux pass in chunks of blocks, the explicit block sources after it |
# | `_part_flag_pass!`          | `_mood_flag_pass!`                              | `_launch_flag_pass!` (per block, gradients re-gathered)|
# | `_cross_flags!`             | none                                            | the cross-block admissibility                          |
# | `_parts_count_inadmissible` | PAD of the state                                | PAD of every block and across the blocks               |
#
# The feature rules of both pipelines are decided once: the content form (`_content_form`, from the mover the flux pass
# sees), implicit sources with a tableau without an implicit diagonal (`_implicit_sources_tableau`), the implicit terms
# of a stage only with implicit sources (`_parts_form_candidate!`, `_part_predictor!`), the substep, the stage geometry
# and the step's end (`_part_substep!`, `_part_stage_geometry!`, `_part_end!`).
# =========================================================================
"A part of the step driver (see the comment above): what one set of stage buffers advances."
abstract type _StepPart end
"The exchange of a step over one part (the standard stepper, or a block stepper of a whole state): nothing to exchange."
struct _NoExchange end
"The standard stepper as the one part of the step driver: its grid (with the state `pg.rhos`) and its stepper."
struct _StandardPart{PG <: ParticleGrid, TS <: GeneralRKTimeStepper} <: _StepPart
    pg::PG
    ts::TS
end
@inline _activate(::_StandardPart) = nothing
# One part: no task, no device to make current
@inline _foreach_part(f::F, parts::Tuple{_StepPart}) where {F} = (f(only(parts)); nothing)
@inline _part_stages(pt::_StepPart) = pt.ts.stages
@inline _part_work(pt::_StepPart) = _part_stages(pt).work
# The stage array of checkpoint / stage `i` of a part (the final combination for `i == s + 1`)
@inline _part_stage(pt::_StepPart, i::Int) = _stage_array(_part_stages(pt), i)
# The state a part advances (copied into `rho_n` at the start of the step, out of `rho_cand` at its end)
@inline _part_state(pt::_StandardPart) = pt.pg.rhos
# The blocks of the stepper's state (the standard stepper: one, its state) and of a launch with per-particle scratch
@inline _num_local(::GeneralRKTimeStepper) = 1
@inline _launch_width(::GeneralRKTimeStepper, nb::Int) = 1
@inline _has_implicit(ts::TimeStepper) = !isempty(ts.implicit_sources)
@inline _zero_space(::_Stages{D, M, T}) where {D, M, T} = zero(Space{D, T})

# The launch of a kernel body over the entries of a part: the standard stepper's particles (`foreach_particle`), a block
# part's (particle, block) pairs (`foreach_block`, BlockStepper.jl). `_per(pt, x)` marks an array with one entry per
# entry of the launch (`PerBlock` on a block part); a plain argument is per particle.
@inline _per(::_StandardPart, x) = x
@inline _geometry_writer(::_StandardPart) = true
_part_launch(body::F, pt::_StandardPart, args::Tuple) where {F} = foreach_particle(body, get_backend(), pt.pg.meta.N, args)

# The step of the parts from `time` to `time + dt` (see `GeneralRKTimeStepper` for the algorithm): the stages with the
# MOOD checkpoints, in lockstep over the parts
function _step_parts!(ex, parts, eq, time::Real, dt::T, body_moments! = nothing) where {T}
    try
        _advance_parts!(ex, parts, eq, time, dt, body_moments!)
    catch
        _foreach_part(_detach_reference!, parts)
        rethrow()
    end
    return nothing
end

function _advance_parts!(ex, parts, eq, time::Real, dt::T, body_moments!) where {T}
    _foreach_part(pt -> _part_begin!(pt, eq, time, dt), parts)
    # free bodies: the velocities of this step from the load of the fluid at its start (their poses over the step are
    # then a function of time, like those of the pieces with a prescribed motion)
    body_moments! === nothing || _advance_free_bodies!(ex, parts, eq, time, dt, body_moments!)
    p1        = first(parts)
    sb1       = _part_stages(p1)
    s         = sb1.num_stages
    bt        = sb1.tableau
    moving    = _is_moving(p1.pg)
    max_order = scheme_order(sb1.divergence_interpolator)
    # A step of length zero advances nothing: the state and the grid stay, and the step is recorded as one without MOOD
    # activity (the orders at the maximum, the diagnostics' step count). Its stages evaluated the right-hand sides and the
    # implicit solves at Δt = 0, where a stiff source (a finite solve, an infinite rate) made the state 0 · Inf = NaN.
    if iszero(dt)
        _foreach_part(parts) do pt
            _step_diagnostics!(_part_work(pt).diagnostics, _part_stages(pt).mood, _part_work(pt), pt.pg, max_order)
            _detach_reference!(pt)
        end
        return nothing
    end
    for i in 1:s
        if i == 1
            _parts_form_candidate!(ex, parts, eq, 1, dt, time)      # X_1 == x_n, the grid is already there
        else
            _parts_checkpoint!(ex, parts, eq, i, dt, time)          # uses the geometry of stage i-1
            moving && _foreach_part(pt -> _part_stage_geometry!(pt, i, time, time + bt.c_t[i] * dt), parts)
        end
        _parts_explicit!(ex, parts, sb1, eq, i, time + bt.c_t[i] * dt, true, dt)
    end
    _parts_checkpoint!(ex, parts, eq, s + 1, dt, time)              # uses the geometry of stage s
    _foreach_part(pt -> _step_diagnostics!(_part_work(pt).diagnostics, _part_stages(pt).mood, _part_work(pt), pt.pg, max_order), parts)
    _foreach_part(pt -> _part_end!(pt, eq, time, dt), parts)
    return nothing
end

# The storage plan and the step share these tests for consumers of a stage RHS: later tableau rows, the final
# weight, and the Euler substeps MOOD checks. An implicit diagonal may also need the RHS for the solve.
# A coefficient below the solve threshold can still be a nonzero weight.
_solves_implicit(bt::IMEXButcherTableau{T}, i::Int) where {T} = abs(bt.a[i, i]) > _implicit_solve_threshold(T)

# The solve threshold of a diagonal. The RHS of a stage with a single implicit source is recovered from the solve,
# K_I = (U_out - U_in) / (Δt a_ii): the rounding of U_out (a relative eps(T)) costs the stage eps(T) / |a_ii| of the
# state, which stays below half the digits for |a_ii| > sqrt(eps(T)). A smaller diagonal is evaluated explicitly, as
# a zero one (the two differ by O(a_ii Δt λ)). Up to 0.11 the threshold was T(1e-14): a Float32 sole diagonal 1e-12
# with b = 1 returned the initial state (the recovered RHS was 0), a Float64 first diagonal nextfloat(1e-14) before a
# row (0.5, 0.5) converged at order -2.3 instead of 2. Every built-in diagonal is at least 0.2.
_implicit_solve_threshold(::Type{T}) where {T <: AbstractFloat} = sqrt(eps(T))
_explicit_rhs_used(bt, i::Int, substeps::Bool) = substeps || _column_used(bt.a_t, bt.b_t, i, i + 1)
_implicit_rhs_used(bt::IMEXButcherTableau, i::Int, substeps::Bool) =
    _solves_implicit(bt, i) || substeps || _column_used(bt.a, bt.b, i, i)

# Whether the explicit evaluation of stage `i` runs in full (`_parts_rhs!`, writing `K_E[i]`) or without the launches whose
# only output is that right-hand side (`_parts_gather!`). The outputs of the full evaluation, who reads them, and what a
# skipped evaluation does with them:
# - `K_E[i]` with the explicit sources' terms (and `K_X[i]`, `K_V[i]` of a moving grid): the predictor, if
#   `_explicit_rhs_used`. Omitted (the flux pass, the boundary rows, the sources' launches).
# - the orders a starved neighbourhood caps (the scheme's pre-pass): the flux passes, MOOD, adaptivity, the next step, the
#   caller. Kept: the pre-pass runs as in the full pass, the first stage included.
# - the scheme's gradient cache (`cached_gradients`), the block pipeline's slot scratch with the limiter extrema: MOOD's
#   flag pass, the caller. Kept, as the full pass leaves them.
# - the frame velocities of a moving grid (block pipeline, `grid_w`): the flux pass, the caller. Kept.
# - the parameters of the explicit block sources (their reduction): the sources' launch, the caller. Kept.
# - effects of the scheme or flux itself, e.g. wall face residuals, closure factors, counters and emission:
#   the full evaluation runs unless the scheme opts in via `can_skip_stage_rhs`.
_explicit_rhs_written(sb::_Stages, i::Int) =
    !_STAGE_SKIP[] || _explicit_rhs_used(sb.tableau, i, _checks_substeps(sb)) || !can_skip_stage_rhs(sb.divergence_interpolator)
# (internal switch: `false` evaluates every stage in full, the reference of the tests of the skip)
const _STAGE_SKIP = Ref(true)
function _column_used(A, b, i::Int, from::Int)
    iszero(b[i]) || return true
    for j in from:length(b)
        iszero(A[j, i]) || return true
    end
    return false
end

_parts_explicit!(ex, parts, sb::_Stages, eq, i::Int, t_i, full::Bool, dt) =
    _parts_explicit!(ex, parts, sb, eq, i, t_i, full)

function _parts_explicit!(ex, parts, sb::_Stages, eq, i::Int, t_i, full::Bool)
    if _explicit_rhs_written(sb, i)
        _parts_rhs!(ex, parts, eq, i, t_i, full)
    else
        _parts_gather!(ex, parts, eq, i, t_i, full)
    end
    return nothing
end

# Stage `i` of the parts (the final combination for `i == s + 1`): the predictor, the implicit sources (a stage with an
# implicit diagonal solves them, the others evaluate them explicitly; nothing without implicit sources), the boundary
# conditions. On a moving grid an intermediate stage then applies its positions with `_part_stage_geometry!`; the final
# combination ends the step with `_end_moving_step!`.
# `masked`: a re-form of the MOOD fixed point, after the right-hand side of the previous stage was recomputed on the dirty
# particles only (`work.dirty`): the candidate of every other interior particle is the one already formed (the same
# inputs), so the predictor and the implicit sources (reduction and solve) run on the dirty interior particles only and
# leave the others as they are; the ghosts are formed and the conditions applied as before. The same numbers as a full
# re-form. (One part of a whole state; a state split over devices re-forms in full.)
function _parts_form_candidate!(ex, parts, eq, i::Int, dt::T, time::Real; masked::Bool = false) where {T}
    p1       = first(parts)
    sb1      = _part_stages(p1)
    is_final = i > sb1.num_stages
    t_i      = is_final ? time + dt : time + sb1.tableau.c_t[i] * dt
    mask     = masked && ex isa _NoExchange ? parent(sb1.work.dirty) : nothing
    _foreach_part(pt -> _part_predictor!(pt, i, dt, mask), parts)
    if !is_final && _has_implicit(p1.ts)
        a_ii = sb1.tableau.a[i, i]
        implicit = _solves_implicit(sb1.tableau, i)
        # A zero-diagonal stage can omit the unused RHS. Keep the final block source parameters.
        if _implicit_rhs_written(sb1, i, true)
            _parts_implicit!(ex, parts, eq, i, t_i, dt, a_ii, implicit, mask)          # (Δt > 0 here, see `_step_parts!`)
        elseif i == sb1.num_stages
            _parts_reduce_implicit!(ex, parts, eq, i, t_i, zero(T), mask)
        end
    end
    _parts_apply_bcs!(ex, parts, eq, i, t_i)
    return nothing
end

# The MOOD checkpoint `i` of the parts: forms the candidate of checkpoint `i` (`Y_i`, or the final state for
# `i == s + 1`) and runs the stage-wise MOOD fixed point: with an explicit SSP tableau (and `mood_substeps`) it checks
# the forward Euler substep `W_{i-1} = Y_{i-1} + (Δt/C) K_E[i-1]` against the neighbourhood of `Y_{i-1}`, otherwise the
# candidate against that of the state of the step start `Uⁿ`. The grid geometry must still be that of stage `i-1`,
# because `K_E[i-1]` is recomputed on the affected particles (of every block). Terminates because every iteration
# strictly lowers at least one order; the orders are the same on every part.
function _parts_checkpoint!(ex, parts, eq, i::Int, dt::T, time::Real) where {T}
    p1       = first(parts)
    sb1      = _part_stages(p1)
    N        = p1.pg.meta.N
    t_prev   = time + sb1.tableau.c_t[i - 1] * dt
    reach    = order_reach(sb1.divergence_interpolator, sb1.mood.strategy)
    cand_sub = _checks_substeps(sb1)
    full = true
    while true
        _parts_form_candidate!(ex, parts, eq, i, dt, time; masked = !full)
        cand_sub && _foreach_part(pt -> _part_substep!(pt, i, dt), parts)
        if !_parts_detect_and_drop!(ex, parts, eq, i, full, dt)
            # Accepted. Flagged particles at order 1 were un-flagged by the decrement: count those still inadmissible
            # (on the first part's counter).
            sb1.mood.criterion isa NoMOOD || (sb1.work.inadmissible[] += _parts_count_inadmissible(ex, parts, eq, i))
            return nothing
        end
        _foreach_part(parts) do pt
            work = _part_work(pt)
            copyto!(parent(work.dirty), 1, parent(work.changed), 1, N)
            expand_mask!(parent(work.dirty), parent(work.scratch), pt.pg, reach)
        end
        _parts_explicit!(ex, parts, sb1, eq, i - 1, t_prev, false)
        full = false
    end
end

# `detect_and_drop!` of the parts at checkpoint `i`: the scale of MOODk (over all blocks), the flag pass of every part
# (the criterion and the admissibility), the cross-block admissibility, the flags of all parts (a particle is flagged if
# any of its blocks is), one drop pass per part (the particle's order is shared by its blocks). Returns whether an order
# changed.
function _parts_detect_and_drop!(ex, parts, eq, i::Int, full::Bool, dt)
    sb1 = _part_stages(first(parts))
    sb1.mood.criterion isa NoMOOD && return false
    N = first(parts).pg.meta.N
    if _needs_scale(sb1.mood.criterion)
        # the largest component over the blocks of every particle, before the flag passes
        _foreach_part(pt -> _state_scales!(_part_work(pt), parent(_mood_reference(_part_stages(pt), i)), N, _num_local(pt.ts)), parts)
        _exchange_max!(ex, pt -> parent(_part_work(pt).scale), N)
    end
    _foreach_part(parts) do pt
        _mood_reset!(_part_work(pt), N)
        _part_flag_pass!(pt, eq, i, full, dt)
    end
    _cross_flags!(ex, parts, eq, i, full, N)
    _exchange_or!(ex, pt -> parent(_part_work(pt).triggered), N)
    changed = false
    for pt in parts
        _activate(pt)
        changed = _mood_drop_pass!(_part_stages(pt).mood, _part_work(pt), pt.pg)     # (the same on every part)
    end
    return changed
end
_exchange_max!(::_NoExchange, get::F, N::Int) where {F} = nothing
_exchange_or!(::_NoExchange, get::F, N::Int) where {F} = nothing

# -------------------------------------------------------------------------
# The phases shared by the part types
# -------------------------------------------------------------------------
# The predictor of stage `i` (the final combination for `i == s + 1`) of a part. One work item per particle writes its
# geometry, including when a block part launches over several blocks. Without implicit sources nothing
# writes the stage buffers `K_I` (`_parts_form_candidate!`): their terms are left out. (Read as they were, an IMEX
# tableau added whatever the buffers held, anything in pooled device memory, to every stage of the block pipeline; the
# standard stepper used to write zeros into them in a pass of its own.)
function _part_predictor!(pt::_StepPart, i::Int, dt, mask = nothing)
    sb, pg   = _part_stages(pt), pt.pg
    s        = sb.num_stages
    is_final = i > s
    if sb.stiff_final && i >= s
        i > s && return _part_stiff_final!(pt, dt)
        _part_launch_predictor!(pt, sb.acc, i, dt, mask)                        # (the last stage's predictor, kept)
        copyto!(parent(_stage_array(sb, s)), 1, parent(sb.acc), 1, _num_local(pt.ts) * pg.meta.N)   # (the stage solves a copy)
        return nothing
    end
    return _part_launch_predictor!(pt, _stage_array(sb, i), i, dt, mask)
end
function _part_launch_predictor!(pt::_StepPart, target, i::Int, dt, mask)
    _part_launch(_stage_predictor!, pt, _predictor_args(pt, target, i, dt, mask))
    return nothing
end
function _predictor_args(pt::_StepPart, target, i::Int, dt, mask,
                         K_E = map(@inline(x -> _per(pt, x)), _written_rhs(_part_stages(pt), Val(:E))))
    sb, pg   = _part_stages(pt), pt.pg
    s        = sb.num_stages
    is_final = i > s
    moving   = _is_moving(pg)
    x_target = is_final ? sb.x_cand : sb.X_stages[i]
    v_target = is_final ? sb.v_cand : sb.V_stages[i]
    coef     = _stage_coefficients(sb.tableau, i, is_final ? s : i - 1, is_final, Val(length(sb.K_E_stages)))
    _has_implicit(pt.ts) || (coef = (coef[1], map(zero, coef[2])))
    per = x -> _per(pt, x)
    # (boundary particles keep the state of the step start, `rho_n`: the stepper's copy, not the grid's state, so that the
    # stage can be formed for any state array)
    return (per(target), (x_target, v_target), per(sb.rho_n), (sb.x_n, sb.v_n), K_E,
            map(per, _written_rhs(sb, Val(:I), _has_implicit(pt.ts))),
            (sb.K_X_stages, sb.K_V_stages, sb.V_stages), per(sb.rho_n), pg.core.is_boundary, coef, dt, moving, _content_form(pt.ts, pg),
            zero(dt), _zero_space(sb), mask, _geometry_writer(pt))
end

# The final combination of a stiffly accurate tableau (`stiff_final`): `Y_s* + Δt b_s K_I[s]` from the last stage's predictor
# (`acc`), the term the full predictor adds last (`_stage_sum`, a zero coefficient adds nothing); the positions and volumes
# of a moving grid as the full predictor sums them (they have buffers of their own). Not in the content form (never on
# blocks, see `_content_form`; the low-storage plan is the block stepper's).
function _part_stiff_final!(pt::_StepPart, dt, acc = _part_stages(pt).acc)
    sb, pg = _part_stages(pt), pt.pg
    s      = sb.num_stages
    _content_form(pt.ts, pg) && throw(ArgumentError("the stiff final combination does not take the content form"))
    c = _has_implicit(pt.ts) ? sb.tableau.b[s] : zero(sb.tableau.b[s])
    coef = first(_stage_coefficients(sb.tableau, s + 1, s, true, Val(length(sb.K_E_stages))))
    per = x -> _per(pt, x)
    _part_launch(_stiff_final_body!, pt,
        (per(_part_stage(pt, s + 1)), per(acc), per(_written_rhs(sb, Val(:I), _has_implicit(pt.ts))[s]), per(sb.rho_n), pg.core.is_boundary,
         (sb.x_cand, sb.v_cand, sb.x_n, sb.v_n), (sb.K_X_stages, sb.K_V_stages), coef, _is_moving(pg), dt, dt * c, c, _geometry_writer(pt)))
    return nothing
end
@inline function _stiff_final_body!(p, target, acc, K_I, rhos, is_boundary, xv, KXV, coef, moving, dt, dtc, c, geometry_writer)
    @inbounds begin
        x_cand, v_cand, x_n, v_n = xv
        write_geometry = moving && geometry_writer
        if is_boundary[p]
            target[p] = rhos[p]
            write_geometry && (x_cand[p] = x_n[p]; v_cand[p] = v_n[p])
            return nothing
        end
        Y = acc[p]
        c != zero(c) && (Y += dtc * K_I[p])
        target[p] = Y
        if write_geometry
            X, V = _position_sum(x_n[p], v_n[p], p, coef, KXV[1], KXV[2], dt)
            x_cand[p] = X
            v_cand[p] = V
        end
    end
    return nothing
end
# The positions and volumes of `_stage_sum` (a moving grid, not in the content form)
@inline _position_sum(X, V, p, ::Tuple{}, K_X, K_V, dt) = (X, V)
@inline function _position_sum(X, V, p, ats::Tuple, K_X, K_V, dt)
    a_t = first(ats)
    if a_t != zero(a_t)
        X += (dt * a_t) * (@inbounds first(K_X)[p])
        V += (dt * a_t) * (@inbounds first(K_V)[p])
    end
    return _position_sum(X, V, p, Base.tail(ats), _tail(K_X), _tail(K_V), dt)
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
                                    zero_T, zero_space, mask, geometry_writer)
    x_target, v_target = xv_target          # positions and volumes move together (packed: 20 arguments at most)
    x_n, v_n = xv_n
    K_X, K_V, V_st = K_XVV
    write_geometry = moving && geometry_writer
    if is_boundary[p]
        target[p] = rhos[p]
        write_geometry && (x_target[p] = x_n[p]; v_target[p] = v_n[p])
        return nothing
    end
    _masked_out(mask, p) && return nothing          # (a MOOD re-form: the particle's candidate is unchanged)
    evolve_geometry = write_geometry || content
    X  = evolve_geometry ? x_n[p] : zero_space
    V0 = evolve_geometry ? v_n[p] : zero_T
    Y  = content ? V0 * U_n[p] : U_n[p]     # the content, or the point value
    Y, X, V = _stage_sum(Y, X, V0, p, coef[1], coef[2], K_E, K_I, K_X, K_V, V_st, dt, evolve_geometry, content, zero_T)
    content && (V = _floor_volume(V, V0))
    target[p] = content ? Y / V : Y
    write_geometry && (x_target[p] = X; v_target[p] = V)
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
# Whether a MOOD re-form leaves particle `p` as it is (`mask`: the dirty particles of the re-form, `nothing`: a full form)
@inline _masked_out(::Nothing, p) = false
@inline _masked_out(mask, p) = !(@inbounds mask[p])
@inline _tail(::Tuple{}) = ()
# A stage volume below a tenth of the step's start is a collapsing pair (Δt div w < −0.9 is far beyond any resolved
# compression under the CFL condition): floored, so that the content stays a finite point value (the point-value form's
# U (1 − Δt div w) is bounded too); the cloud-quality warning reports such clouds
@inline _floor_volume(V, V0) = max(V, oftype(V, 0.1) * V0)

# The stages carry the content `V U` (the content form) when the flux pass runs the conservative Lagrangian frame: a
# Lagrangian mover with a scheme that adds the volume term (MUSCL, `_conservative_ale`); the volumes become the grid's at
# the end of the step. One rule for both pipelines, through the mover the flux pass sees (`_flux_mover`): the grid's for
# the standard stepper; the block stepper's flux pass sees the frame velocities reduced before it (`_BlockMover`, the
# frozen-velocity ALE frame: a block cannot give the frame velocity of every interface state), so blocks never run in
# content form.
@inline _content_form(sb::StageBuffers, mover) =
    !(mover isa NoGridMover) && _conservative_ale(sb.divergence_interpolator) && _lagrangian_type(mover)
@inline _content_form(ts::TimeStepper, pg::ParticleGrid) = _content_form(ts.stages, _flux_mover(ts, pg))
@inline _flux_mover(::GeneralRKTimeStepper, pg::ParticleGrid) = pg.mover

"""
    keeps_own_volumes(ts, pg) -> Bool

Whether the time stepper `ts` keeps the volumes of the cloud `pg` between its steps (the content form of the
Lagrangian movers with MUSCL: the volumes are integrated from the scheme's own volume rate) instead of re-estimating
them after every step. The particle management needs to know: `adapt_particles!(pg, ad, order; own_volumes =
keeps_own_volumes(ts, pg))`.
"""
keeps_own_volumes(ts::GeneralRKTimeStepper, pg::ParticleGrid) = _content_form(ts, pg)
keeps_own_volumes(ts, pg::ParticleGrid) = false

# The forward Euler substep `W_{i-1} = Y_{i-1} + (Δt/C) K_E[i-1]` that MOOD checks at checkpoint `i` (into `rho_sub`;
# interior particles, boundary particles keep `Y_{i-1}`, they are not checked). Implicit sources reach an SSP (explicit)
# tableau only as explicitly applied sources: their `K_I` is part of the right-hand side.
function _part_substep!(pt::_StepPart, i::Int, dt)
    sb  = _part_stages(pt)
    per = x -> _per(pt, x)
    _part_launch(_substep_body!, pt,
        (per(sb.rho_sub), per(sb.Y_stages[i - 1]), per(sb.K_E_stages[i - 1]), per(_written_rhs(sb, Val(:I), _has_implicit(pt.ts))[i - 1]),
         (sb.K_V_stages[i - 1], sb.V_stages[i - 1]),
         pt.pg.core.is_boundary, sb.substep_ratio * dt, _has_implicit(pt.ts), _content_form(pt.ts, pt.pg)))
    return nothing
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

# Switch the grid to the geometry of stage `i` (frozen topology or full search); the ghosts of moving pieces are placed at
# the stage time first (`X_i` holds their positions of the step start). A neighbour search per stage resizes the
# interaction buffer for the slots of the blocks of a launch (sized only at the step's start, a cloud whose
# neighbourhoods grew within the step made the last slots of a launch run past the buffer).
function _part_stage_geometry!(pt::_StepPart, i::Int, t_n, t_i)
    sb, pg = _part_stages(pt), pt.pg
    X = sb.X_stages[i]
    place_ghosts!(pg, X, t_n, t_i)
    set_positions!(pg, X, sb.full_search_per_stage)
    sb.full_search_per_stage && uses_slot_buffers(sb.divergence_interpolator) &&
        update_size!(sb.int_buffer, _launch_width(pt.ts, _num_local(pt.ts)) * length(pg.neighbor.indices))
    return nothing
end

# The end of the step of a part: the state copied out, the warning about inadmissible candidates, the positions (and the
# volumes) of a moving grid
function _part_end!(pt::_StepPart, eq, time, dt)
    sb, pg = _part_stages(pt), pt.pg
    copyto!(_part_state(pt), 1, parent(_part_stage(pt, sb.num_stages + 1)), 1, _num_local(pt.ts) * pg.meta.N)
    _detach_reference!(pt)
    _warn_inadmissible!(sb.work, time, dt)
    _is_moving(pg) && _end_moving_step!(sb, pg, time, dt, _content_form(pt.ts, pg))
    return nothing
end

# Release the reference before a remap can replace the state's array.
function _detach_reference!(pt::_StepPart)
    sb = _part_stages(pt)
    if sb.rho_n_state && parent(sb.rho_n) === _part_state(pt)
        sb.rho_n.data = similar(parent(sb.rho_n), 0)
    end
    return nothing
end

# Every implicit term of the candidate of checkpoint `i`, for the diagnostics and the criteria that ask for them
# (`_needs_implicit_parts`: the tolerance of `MOODk`, the transport part of `BeforeImplicit`): `(K_j, c_j)` over the
# stages, the candidate minus `Σ_j c_j K_j` being the state without them. A stage uses `Δt a_ij` for earlier stages
# and includes its own diagonal only if it solved. The final combination uses `Δt b_j`. An Euler substep applies the
# source explicitly with weight `h` at its starting stage. (Point values: in the content form of a moving grid the
# terms carry the stage volumes, which this ignores.)
function _mood_implicit_parts(ts::_Stages{D, M, T}, i::Int, dt, with_implicit::Bool) where {D, M, T}
    ((_needs_implicit_parts(ts.mood.criterion) || ts.work.diagnostics !== nothing) && with_implicit) || return nothing
    s, bt = ts.num_stages, ts.tableau
    S  = Val(length(ts.K_I_stages))
    cs = if _checks_substeps(ts)
        ntuple(j -> j == i - 1 ? T(ts.substep_ratio * dt) : zero(T), S)
    elseif i <= s
        last = _solves_implicit(bt, i) ? i : i - 1
        ntuple(j -> j <= last ? T(dt * bt.a[i, j]) : zero(T), S)
    else
        ntuple(j -> j <= s ? T(dt * bt.b[j]) : zero(T), S)
    end
    return (_written_rhs(ts, Val(:I), true), cs)
end

# The time from the reference to the candidate: an Euler substep of Y_{i-1}, a stage at the explicit
# abscissa from Uⁿ, or the final combination from Uⁿ.
@inline function _mood_check_step(ts::_Stages, i::Int, dt)
    _checks_substeps(ts) && return dt * ts.substep_ratio
    return i <= ts.num_stages ? ts.tableau.c_t[i] * dt : dt
end
# MOOD checks the Euler substeps (an SSP tableau, a criterion that flags anything)
@inline _checks_substeps(ts::_Stages) = ts.substep_ratio > zero(ts.substep_ratio) && !(ts.mood.criterion isa NoMOOD)
# The reference of a MOOD check at checkpoint `i` (the bounds of the DMP, the ranges of the plateau test): the state an
# Euler substep starts from, `Y_{i-1}`, or else the state of the step start `Uⁿ` (see the stepper's docstring); and the
# candidate it checks, the substep or the stage state (the final combination for `i == s + 1`)
@inline _mood_reference(sb::_Stages, i::Int) = _checks_substeps(sb) ? sb.Y_stages[i - 1] : sb.rho_n
@inline _mood_candidate(sb::_Stages, i::Int) = _checks_substeps(sb) ? sb.rho_sub : _stage_array(sb, i)

# -------------------------------------------------------------------------
# The hooks of the standard stepper (`_StandardPart`)
# -------------------------------------------------------------------------
function _part_begin!(pt::_StandardPart, eq, time, dt)
    ts, pg = pt.ts, pt.pg
    N      = pg.meta.N
    moving = _is_moving(pg)
    update_size!(ts, N, length(pg.neighbor.indices), moving)
    update_size!(ts.divergence_interpolator, N)    # once per step; gradients persist across checkpoints
    _begin_step!(ts.stages, pg, pg.rhos, N, moving)
    return nothing
end

# The right-hand side of stage `i`: the scheme's pre-pass and the flux pass with the explicit point sources (all interior
# particles, or the dirty ones of a MOOD re-form)
function _parts_rhs!(::_NoExchange, parts::Tuple{_StandardPart}, eq, i::Int, t_i, full::Bool)
    pt = only(parts)
    ts = pt.ts
    args = (ts, eq, pt.pg, ts.K_E_stages[i], ts.K_X_stages[i], ts.K_V_stages[i], ts.V_stages[i], ts.Y_stages[i], t_i, full)
    walls = _scheme_flux(ts.divergence_interpolator)
    if walls isa WallFaces && walls.handback !== nothing
        compute_explicit_rhs!(args..., i)
    else
        compute_explicit_rhs!(args...)
    end
    return nothing
end
# A stage whose right-hand side nothing reads (`_explicit_rhs_written`): the pass without its flux launch, i.e. the pre-pass,
# whose order caps and gradient cache outlive the pass (the flux pass, with the explicit point sources inside it, writes
# only `K_E[i]`, `K_X[i]`, `K_V[i]`). Wall faces always use the full pass.
function _parts_gather!(::_NoExchange, parts::Tuple{_StandardPart}, eq, i::Int, t_i, full::Bool)
    pt = only(parts)
    _explicit_gather!(pt.ts, pt.pg, pt.ts.Y_stages[i], full)
    return nothing
end

"""
    compute_explicit_rhs!(ts, eq, pg, K_E, K_X, K_V, V_k, Y, t, full)

The right-hand side of the standard stepper `ts` (the hook `_parts_rhs!` of its part, on the arrays of a stage): the
scheme's pre-pass (cached gradients) and the flux pass at the CURRENT grid geometry:
`K_E = -div(F − w ρ) + S_expl` (the PDE wrapped in the moving frame, `_moving_frame`; the explicit point sources added
in the flux pass), `K_X = w` when the grid moves, and `K_V = V div w` (the volume rate the Lagrangian frame writes for
the stage volumes `V_k`). The passes read neighbour states straight from `Y`.
With `full = true`, the pre-pass gathers gradients on interior and boundary particles and the flux
pass evaluates the interior RHS. A partial pass recomputes gradients on `work.changed` and fluxes on
`work.dirty`. The block pipeline uses the same kernel bodies over its blocks (`_launch_flux!`).
"""
function compute_explicit_rhs!(ts::GeneralRKTimeStepper{D, M, T}, eq, pg, K_E, K_X, K_V, V_k, Y, t, full::Bool,
                               stage::Union{Nothing, Int} = nothing) where {D, M, T}
    N       = pg.meta.N
    interp  = ts.divergence_interpolator
    backend = get_backend()
    mover   = pg.mover
    moving  = _is_moving(pg)

    walls = _scheme_flux(interp)
    if walls isa WallFaces
        _check_handback_rhs(walls, full)
        _check_handback_grid!(walls.handback, walls, eq, pg)
    else
        _check_unwrapped_handback(pg)
    end
    _explicit_gather!(ts, pg, Y, full)
    split = _split_paths(interp, backend)
    args = (eq, Y, K_E, K_X, K_V, V_k, pg.core.is_boundary, pg.neighbor.ranges, ts.int_buffer, interp, _flux_strategy(ts.mood.strategy, ts.work, pg), mover, pg,
            ts.explicit_sources, ts.work.dirty, full, moving, t, zero(State{M, T}), zero(Space{D, T}))   # (20 arguments)
    if walls isa WallFaces
        # (the particles away from the walls with the plain flux, those next to them without the wall pairs, then the pairs)
        _wall_flux_pass!(_rhs_flux!, backend, walls, pg, args, Val(10), split, (eq, Y, K_E, ts.work.dirty, full, zero(State{M, T})))
    else
        split ? _foreach_particle_paths(_rhs_flux!, backend, N, args, Val(10)) : foreach_particle(_rhs_flux!, backend, N, args)
    end
    # (walls that close their pairs: the closure for the pair defects next to them, see `WallFaces`)
    _wall_closure!(walls, ts, eq, pg, K_E, Y, full, stage)
    return nothing
end

# The scheme's pre-pass of `compute_explicit_rhs!` alone (no flux pass): the cached gradients of `Y` and the orders a
# starved neighbourhood caps (MUSCL), on all particles or on `work.changed` (`full = false`). Also what is left
# of the right-hand side of a stage the tableau never reads (`_parts_gather!`).
function _explicit_gather!(ts::GeneralRKTimeStepper, pg, Y, full::Bool)
    N       = pg.meta.N
    interp  = ts.divergence_interpolator
    backend = get_backend()
    prepare_geometry!(interp, pg)   # refreshes geometry caches only if the grid changed
    # (on a device the passes of MUSCL run split: the particles with the cached fit, then the others, see `_CommonPath`)
    args = (Y, pg.core.is_boundary, pg.neighbor.ranges, ts.int_buffer, interp, pg, ts.work.changed, full)
    _split_paths(interp, backend) ? _foreach_particle_paths(_rhs_gather!, backend, N, args, Val(5)) :
                                    foreach_particle(_rhs_gather!, backend, N, args)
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
        w      = grid_velocity(mover, eq, fi, p, pg, t)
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

# Only block sources expose a separate reduction.
_parts_reduce_implicit!(::_NoExchange, ::Tuple{_StandardPart}, eq, i, t_i, dt_coeff, mask) = nothing

# The implicit point sources of stage `i` in one pass over the particles: with an implicit diagonal (`implicit`) the
# solve and its right-hand side, else their explicit evaluation into `K_I[i]`
function _parts_implicit!(::_NoExchange, parts::Tuple{_StandardPart}, eq, i::Int, t_i, dt, a_ii, implicit::Bool, mask = nothing)
    pt     = only(parts)
    ts, pg = pt.ts, pt.pg
    target = _part_stage(pt, i)
    zs     = zero(eltype(parent(target)))
    if implicit
        # solve and its right-hand side in one pass: S(U_out) = (U_out - U_in) / (dt a_ii)
        foreach_particle(_stage_implicit_step!, get_backend(), pg.meta.N,
            (target, ts.K_I_stages[i], pg.core.is_boundary, ts.implicit_sources, dt * a_ii, inv(dt * a_ii), pg, t_i, zs, mask))
    else
        foreach_particle(_stage_implicit_rhs!, get_backend(), pg.meta.N,
            (ts.K_I_stages[i], target, pg.core.is_boundary, ts.implicit_sources, pg, t_i, zs, mask))
    end
    return nothing
end

# Implicit stage with a diagonal entry: the solve U_out - dt a_ii S(U_out) = U_in and its right-hand side
# S(U_out) = (U_out - U_in) / (dt a_ii), which spares the second evaluation of the source (for the BGK
# model that is a second discrete Maxwellian per stage). With several implicit sources, which are applied
# one after another, the RHS is still evaluated at U_out, as before.
@inline function _stage_implicit_step!(p, target, K_I_i, is_boundary, sources, dt_ii, inv_dt_ii, pg, t_i, zero_state, mask)
    if is_boundary[p]
        K_I_i[p] = zero_state
        return nothing
    end
    _masked_out(mask, p) && return nothing
    U_in  = target[p]
    U_out = implicit_solve(sources, U_in, dt_ii, p, pg, t_i)
    target[p] = U_out
    K_I_i[p]  = _implicit_rhs(sources, U_out, U_in, inv_dt_ii, p, pg, t_i)
    return nothing
end
@inline _implicit_rhs(::Tuple{AbstractImplicitSourceTerm}, U_out, U_in, inv_dt_ii, p, pg, t) = (U_out - U_in) * inv_dt_ii
@inline _implicit_rhs(sources::Tuple, U_out, U_in, inv_dt_ii, p, pg, t) = evaluate_sources(sources, U_out, p, pg, t)

@inline function _stage_implicit_rhs!(p, K_I_i, target, is_boundary, sources, pg, t_i, zero_state, mask)
    (!is_boundary[p] && _masked_out(mask, p)) && return nothing
    K_I_i[p] = is_boundary[p] ? zero_state : evaluate_sources(sources, target[p], p, pg, t_i)
    return nothing
end

# The boundary conditions of the stage array `i`, with the state of the step start as the reference
function _parts_apply_bcs!(::_NoExchange, parts::Tuple{_StandardPart}, eq, i::Int, t)
    pt = only(parts)
    apply_boundary_conditions!(pt.pg, parent(_part_stage(pt, i)), pt.ts, eq, t, parent(pt.ts.rho_n))
    return nothing
end

# The flag pass of the criterion at checkpoint `i` (into `work.triggered`)
function _part_flag_pass!(pt::_StandardPart, eq, i::Int, full::Bool, dt)
    ts = pt.ts
    _mood_flag_pass!(ts.mood, ts.work, ts.divergence_interpolator, pt.pg, _mood_reference(ts, i), _mood_candidate(ts, i), full, eq,
                     _mood_check_step(ts.stages, i, dt); parts = _mood_implicit_parts(ts, i, dt, _has_implicit(ts)))
    return nothing
end
# (the PAD of the flag pass checks the whole state: nothing across blocks)
_cross_flags!(::_NoExchange, ::Tuple{_StandardPart}, eq, i::Int, full::Bool, N::Int) = nothing
function _parts_count_inadmissible(::_NoExchange, parts::Tuple{_StandardPart}, eq, i::Int)
    pt = only(parts)
    return _count_inadmissible(eq, pt.pg, _mood_candidate(pt.ts, i), parent(pt.ts.work.scratch))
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

# =========================================================================
# TIME STEP
# =========================================================================

function (ts::GeneralRKTimeStepper{D, M, T})(eq::HyperbolicPDE, pg::ParticleGrid, time::Real, dt::T) where {D, M, T}
    _check_wall_field_step!(_scheme_flux(ts.divergence_interpolator), eq, pg)
    max_order = scheme_order(ts.divergence_interpolator)
    has_moving_pieces(pg.geometry) && _sync_boundaries!(pg, T(time), max_order)
    # the step of the one part, the stepper's grid and state (with free bodies: their step from the load at its start)
    parts = (_StandardPart(pg, ts),)
    if has_free_bodies(pg.geometry)
        _step_parts!(_NoExchange(), parts, eq, time, dt,
                     (out, ids, n, Y) -> foreach_particle(_load_stress!, get_backend(), n, (out, ids, Y, eq)))
    else
        _step_parts!(_NoExchange(), parts, eq, time, dt)
    end
    has_moving_pieces(pg.geometry) && sweep_boundaries!(pg, time + dt, max_order)
    return nothing
end

# The step of the free bodies from `time` to `time + dt` (`advance_bodies!`), from the load of the fluid at the step's
# start: the traction of their ghosts' states (`body_load`), which must be what the wall's conditions make of the state
# at `time`. The state's own ghosts are not that: they hold the conditions of the previous step's end with that step's
# orders, and after the sweep of a moving piece the interpolated states of the particles it moved. The conditions run on
# a copy of the state in the first stage's buffer (after `_part_begin!`: the orders at the maximum and `rho_n` the
# state, as in the step's first stage, whose predictor then overwrites the whole buffer), and the moments are taken
# from there. Nothing else is written: the state, the orders and the MOOD state stay as they are.
# `moments!(out, ids, n, Y)` fills the stress moments of the n surface donors of the state array Y.
# A state split over devices uses its own `_advance_bodies_from_load!` (BlockDevices.jl).
function _advance_free_bodies!(ex, parts, eq, time, dt, moments!::F) where {F}
    _foreach_part(pt -> copyto!(parent(_part_stage(pt, 1)), 1, _part_state(pt), 1, _num_local(pt.ts) * pt.pg.meta.N), parts)
    _parts_apply_bcs!(ex, parts, eq, 1, time)
    _advance_bodies_from_load!(ex, parts, eq, time, dt, moments!)
    return nothing
end
function _advance_bodies_from_load!(::_NoExchange, parts, eq, time, dt, moments!::F) where {F}
    pt = only(parts)
    stress_moments_type(eq) === nothing && return _advance_bodies!(pt.pg, time, dt, nothing)
    launch!(out, ids, n) = moments!(out, ids, n, parent(_part_stage(pt, 1)))
    _advance_bodies!(pt.pg, time, dt, pc -> begin
        result = _compact_body_load(launch!, eq, pt.pg, pc, time)
        result.force, result.torque
    end)
    return nothing
end

# The start of a step on the stage buffers (the standard stepper, or the blocks of a block stepper): the copy of the `n`
# entries of the state `U` into `rho_n`, the positions and volumes of a moving grid, the orders at the scheme's maximum
# and the per-step MOOD diagnostics cleared
function _begin_step!(sb::StageBuffers, pg::ParticleGrid, U, n::Int, moving::Bool)
    N = pg.meta.N
    # (`rho_n_state`: the state itself, which nothing writes before the end of the step, `_part_end!`)
    sb.rho_n_state ? (sb.rho_n.data = U) : copyto!(parent(sb.rho_n), 1, U, 1, n)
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
