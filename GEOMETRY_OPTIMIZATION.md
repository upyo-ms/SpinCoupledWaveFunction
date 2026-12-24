# Geometry optimization

Energy-only BOBYQA and an internal-coordinate quasi-Newton method with central-difference nuclear gradients are available.
Both are local optimizers that run the existing SCGVB wavefunction optimization at each trial geometry.
They minimize `total_energy_hartree`, including nuclear repulsion and inactive-space energy.
Electronic optimization methods, backends, and core-relaxation settings are shared with single-point calculations.
First-order saddle searches are available separately with `method = "transition-state"`;
see [transition-state searches](#transition-state-searches).

## Transition-state searches

Run the small H + H2 exchange example locally with:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python calc_molecule.py examples/inputs/h3_exchange_transition_state.toml
```

This example uses three active electrons, a doublet, and STO-3G. Two mirror
planes keep the atoms on the x axis while leaving both H–H distances independent.
Do not impose equal bond lengths or inversion symmetry during the exchange
search: doing so would remove its unstable stretching mode.

```toml
[geometry]
method = "transition-state"
coordinates = "symmetry" # or "cartesian"; "auto" selects Cartesian for this method
symmetry_operations = ["x,-y,z", "x,y,-z"] # omit for Cartesian
difference_step = 0.005        # Bohr in the orthonormal displacement chart
gradient_tolerance = 0.00001   # Eh/Bohr; RMS and max <= 1.5 times this value
curvature_tolerance = 0.00001  # Eh/Bohr^2; unresolved curvatures prevent convergence
energy_tolerance = 0.00000001  # Eh; absolute last accepted energy change
step_tolerance = 0.0001       # Angstrom; last accepted atom-RMS displacement
trust_radius = 0.03           # Angstrom; atom-RMS displacement
max_radius = 0.1
final_radius = 0.00001        # exhaustion is failure, not convergence
max_iterations = 50
max_evaluations = 500
```

The initial nuclear gradient and Hessian are computed by central differences of
converged total energies. A d-dimensional Hessian requires `1 + 2*d*d` energy
evaluations (nine for this two-dimensional example). All displaced calculations
use the same central electronic state as their initial state. Subsequent
gradients require `2*d + 1` energies before cache reuse. The method uses
restricted-step partitioned rational-function optimization (RS-P-RFO), follows
the lowest initial curvature by mode overlap, and updates the Hessian with the
indefinite Bofill formula. An inaccurate local model triggers a radius reduction
and, for an updated Hessian, a fresh numerical Hessian.

Convergence requires small nuclear gradient, displacement, and energy change,
plus a **fresh numerical Hessian with exactly one negative eigenvalue** and all
remaining eigenvalues positive beyond `curvature_tolerance`. A minimum, a flat
mode, a small trust radius, or an electronic convergence failure does not pass
this test. The derivatives are nuclear derivatives with electronic optimization
at each geometry, distinct from the electronic orbital/spin Hessian.

The fixed affine chart removes overall translations and rotations. This first
implementation supports Cartesian and point-symmetry coordinates, but not
DLC/TRIC or additional `freeze`/`set` constraints. A symmetry search certifies
curvature **only within that symmetry subspace**. Check the unrestricted
Cartesian Hessian separately before treating the result as a full molecular
transition state; symmetry-breaking instabilities may otherwise be missed.
The saved curvature matrix is in the unweighted Cartesian chart. An IRC can
reuse it to initialize a mass-weighted path in the same coordinate subspace.

JSON `geometry_optimization` contains `chart_gradient_hartree_per_bohr`,
`allowed_cartesian_gradient_hartree_per_bohr`,
`chart_hessian_hartree_per_bohr2`, `hessian_eigenvalues_hartree_per_bohr2`,
`hessian_exact`, curvature counts and scope, and `saddle_step_history`.
The checkpoint stores the chart basis, accepted position, followed mode,
derivatives and radius. The JSON result and `_geometry.xyz` trajectory retain
accepted saddle iterates, including uphill steps; finite-difference probes
cannot replace them with lower-energy structures.

Resume with the same input and `--geometry-restart-json result.json`. Keep the
cache directory referenced by the checkpoint to reuse completed energies even
when interrupted partway through a Hessian. Electronic settings, source-code
signature, coordinates, difference step and curvature threshold must match;
evaluation/time budgets can be increased. `max_iterations`, `max_evaluations`
and `max_seconds` apply to each invocation; reported histories include previous
runs. Tight electronic convergence and a check with a second difference step
are advisable because numerical curvature amplifies energy noise.

## Intrinsic reaction coordinate

Use `method = "irc"` to follow one downhill branch from a converged TS result.
Use that JSON for both `molecule.xyz` and `calculation.initial_json`, and keep
the TS electronic model and coordinate subspace. The saved numerical Hessian
supplies the unique unstable mode after mass weighting. No new TS Hessian
is needed.

For the H + H₂ exchange example, first obtain the TS and then follow either sign
of its unstable mode:

```bash
python calc_molecule.py examples/inputs/h3_exchange_transition_state.toml --output h3-ts.json
python calc_molecule.py examples/inputs/h3_exchange_transition_state.toml \
  --xyz h3-ts.json --initial-json h3-ts.json --geometry-method irc \
  --geometry-irc-direction forward --geometry-irc-step 0.18 \
  --geometry-max-iterations 20 --geometry-workers 2 --output h3-forward.json
python calc_molecule.py examples/inputs/h3_exchange_transition_state.toml \
  --xyz h3-ts.json --initial-json h3-ts.json --geometry-method irc \
  --geometry-irc-direction reverse --geometry-irc-step 0.18 \
  --geometry-max-iterations 20 --geometry-workers 2 --output h3-reverse.json
```

`irc_step` sets the maximum step length in Bohr sqrt(amu). The two
`irc_direction` values select opposite signs of the mode. Their physical
meaning depends on the geometry and atom order. In the example, a finite
path approaches separated H and H₂, so the path may reach its step budget
before the fragment separation has a small gradient.

The integrator places a González–Schlegel pivot half a step along the
mass-weighted downhill direction. It uses the TS Hessian and subsequent Bofill
updates to predict a point whose gradient is radial to the pivot. Central
energy differences verify the gradient and guide further corrections. The
mass metric excludes rigid motion at the current geometry. The calculation
uses the configured CPU or GPU workers for the difference points.
A step is shortened if the corrector fails to find a downhill point with a
radial gradient. Failure of the center electronic solve also halves the
integration step from the last accepted point.

### Numerical differences along the IRC

```toml
[geometry]
method = "irc"
irc_direction = "forward"
irc_step = 0.18
irc_difference_mode = "adaptive"
difference_step = 0.005
irc_min_difference_step = 0.001
```

In the default `adaptive` mode each launch, prediction and correction uses
the actual Cartesian distance `d = ||R_trial - R_last_accepted||₂` in Bohr.
Both the displacement of a single probe in the orthonormal chart and this
distance are unweighted. The mass-weighted pivot step has different units.
The first trial starts with `cap = difference_step`. Each candidate uses
`h = max(irc_min_difference_step, min(cap, d/3))`.
The floor defaults to the smaller of 0.001 Bohr and `difference_step/5`.
For example, a 0.00645 Bohr move gives a spacing of 0.00215 Bohr with the
settings above. If `d` is below the floor, IRC stops with `not_converged`
and retains the last accepted point. The independent integration step
limit of `irc_step/128` still applies. Smaller spacings amplify energy
errors in gradients as 1/h and in curvatures as 1/h².

Adaptive IRC starts both signs from the same center. A failed projected
core solve at a probe does not fall back to a fresh target core on that side.
Electronic nonconvergence at a probe or a curvature spike interrupts the
stencil after the current worker batch. The integrator tries one complete
new stencil at the same center with `max(irc_min_difference_step, h/2)`
if that reduces the spacing. If no retry is possible or the retry fails,
the integrator shortens the IRC step. Incomplete and rejected derivatives
cannot update the Hessian or certify an endpoint.

After all pairs pass the curvature check, their spacing caps the next
correction, even when the current candidate fails the radial alignment test.
For example, if 0.004292 Bohr fails and 0.002146 Bohr succeeds, the next
correction starts at most at 0.002146 Bohr. The chord limit can reduce it
further. Failed or incomplete stencils never supply a successful spacing.

The accepted spacing also caps the next path point. After two consecutive
stable accepted points at the same reduced spacing, the next cap grows by
25% up to `difference_step`. A stable point requires a trusted energy and
gradient prediction, one pivot and no electronic or stencil retries.
Multiple corrections at that pivot count as one point. A retry, a rejected
pivot or an unreliable prediction resets the count. Each increase requires
two more stable points before the next increase. The IRC integration step
and the finite difference spacing recover independently.

For the former fixed spacing and target-core retry behavior, set
`irc_difference_mode = "fixed"` and omit `irc_min_difference_step`.
The CLI equivalents are `--geometry-irc-difference-mode` and
`--geometry-irc-min-difference-step`. TS and minimum searches are unchanged.

### Corrector and endpoint checks

The normal allowance at each pivot is four gradients including the initial
prediction. For a point on the sphere, the alignment error is the distance
between the unit radial and downhill force vectors divided by 0.1. An error
of one corresponds to the acceptance cosine of 0.995. Three errors above
three, with the third at least 90% of the larger of the first two, trigger
an early retry if another halving is possible. After four trials, a strictly
decreasing sequence of three errors can earn up to two further trials.
The latest error must be at most 2.5, and extrapolating the recent geometric
rate must predict an error of at most one within the remaining trials.
The forecast uses the last two corrections for a two-trial horizon and the
last correction for a one-trial horizon. Only a measured gradient can pass
the alignment or endpoint test. Each halving resets the error history.

An accepted initial prediction grows the next requested step by 50%.
Two consecutive steps of equal requested and accepted size, each with one
correction and a trusted model, allow 25% growth. Both rules respect the
configured maximum and the subsequent Newton check.

IRC evaluates the center first. A non-decreasing energy skips all displaced
solves for that candidate. For a downhill center, the paired differences
also give the diagonal curvature in the fixed Cartesian chart. A change
larger than eight times the larger of the TS and previous diagonal scales
(with a roundoff floor for both spacings) rejects the stencil. Adaptive
mode checks each completed pair, using the saved TS curvature at launch.
This numerical test cannot establish wavefunction continuity on its own.

The energy and gradient changes of each accepted step are compared with
the prediction made before the corrector updated the Hessian. The model
is trusted when the actual/predicted energy decrease is between 0.5 and 1.5
and the gradient error is at most 0.25 times the sum of the initial, final
and change norms in the local mass metric. After two or more corrections,
a trusted whole-step secant supplements the next initial prediction.
For a resolved positive-definite model with a Newton displacement aligned
with the downhill tangent (cosine at least 0.8), the next step can be capped
at 80% of the Newton distance. The usual minimum step is respected. The
following step can try the stationary point directly. All accepted points
still require a full numerical gradient and the usual descent and alignment
or endpoint tests.

`max_iterations` limits the number of additional accepted
points per invocation. A stationary endpoint satisfies the projected gradient
threshold after leaving the TS.

The result's `geometry_optimization.irc_path` stores path lengths, energies,
coordinates and nuclear gradients. Each accepted point also records
`energy_evaluations` (cumulative), the actual arc increment and `step_control`.
The latter gives trial counts, requested and accepted integration steps,
and, after launch, the mass-weighted model eigenvalues at the start of the
step, Newton distance when available, and prediction quality. The
`corrector_attempts` list records each pivot's step, alignment errors
(`null` when the angular test is undefined) and reason for stopping.
`next_step` records the request before the next Newton check.
`step_control.cartesian_displacement_bohr` and `step_control.difference_step_bohr`
give the accepted Cartesian chord and actual spacing. `step_control.stencils`
lists attempted spacings, including retry reasons and the zero-based direction
of a detected spike. In adaptive mode, `next_difference_step_bohr` in
`step_control` gives the next cap and `difference_stable_steps` gives the
number of stable points carried towards the next increase (zero or one).
The checkpoint retains these values, the accepted spacing and any pending
reduced-width retries. Keep the same difference settings and source
version when restarting. The
`_geometry.xyz` file contains the TS
and the accepted path points. Resume with the original TS input, the same
direction and `--geometry-restart-json h3-forward.json`. Keep the reported
cache directories to reuse completed finite-difference calculations.

## Installation and execution

Add the following dependencies to an existing CPU/GPU environment.

```bash
python -m pip install -r requirements-geometry.txt
# To install as a package
python -m pip install -e '.[geometry]'

python calc_molecule.py examples/inputs/h2_geometry_bobyqa.toml
python calc_molecule.py examples/inputs/h2_geometry_quasi_newton.toml
# Check calculation size and generated coordinates without SCGVB optimization (HF still runs for active-space selection)
python calc_molecule.py examples/inputs/h2_geometry_bobyqa.toml --check
```

Add `[geometry]` to an existing input. Omitting it retains single-point calculations.

```toml
[geometry]
method = "bobyqa"            # "quasi-newton" or "none"
coordinates = "auto"         # "dlc", "tric", or "cartesian" also supported
max_iterations = 100
max_evaluations = 2000
difference_step = 0.001      # Bohr; quasi-Newton only
gradient_tolerance = 0.0003  # Eh/Bohr; RMS nuclear gradient; quasi-Newton only
energy_tolerance = 0.000001  # Eh; quasi-Newton only
step_tolerance = 0.0012      # Angstrom; RMS displacement; quasi-Newton only
trust_radius = 0.1           # Angstrom
max_radius = 0.3             # Angstrom
final_radius = 0.0001        # Angstrom; BOBYQA only
# bonds = ["1-2", "2-3"]     # Complete bond list overriding automatic detection; one-based atom indices
```

CLI options prefix each key with `--geometry-`, for example `--geometry-method bobyqa` and `--geometry-coordinates auto`.
Use `--geometry-method none` to return to a single-point calculation.
`max_evaluations` limits actual electronic-optimization calls, including failed trials; cached results do not count.
For quasi-Newton, `max_iterations` counts geometry updates. For BOBYQA, it counts searches in fixed local coordinate charts, including chart restarts.

## Automatic internal coordinates

geomeTRIC estimates bonds from covalent radii and distances, then generates bond lengths, angles, dihedrals, out-of-plane displacements, and linear-bending coordinates.
`auto` selects DLC for a single fragment and TRIC, including translations and rotations, for multiple fragments. TRIC also handles isolated-atom positions.
Specify `bonds` when automatic detection is unsuitable, for example for metal complexes.
Geometries are updated without changing atom order.

For BOBYQA, the primitive-coordinate B matrix is restricted to the Cartesian subspace with overall translation and rotation removed. SVD then produces independent combinations: normally 3N−6 variables, or 3N−5 for a linear geometry.
The reference Jacobian is scaled so that the search-variable norm locally matches the Cartesian RMS displacement in Bohr. Specified radii are converted from Angstrom to Bohr.
Redundant primitive coordinates in rings are not optimized directly as independent variables.

Coordinate back-transformation is iterative and its residual is checked. Within each BOBYQA run, the reference geometry, coordinate basis, scaling, and initial wavefunction remain fixed so that the same variables always represent the same geometry.
When the search reaches the boundary of the local chart, coordinates are rebuilt at the best geometry and the search restarts.
Back-transformation failure also triggers a restart with a smaller radius rather than returning an artificial penalty energy.
A fixed Cartesian gauge removes overall translation and rotation; geomeTRIC handles periodic dihedral differences.
An error is raised if internal coordinates do not span the required degrees of freedom. Explicit `cartesian` coordinates are also supported.

The quasi-Newton method uses geomeTRIC DLC/TRIC coordinates, a trust region, and BFGS Hessian updates.
Gradients use central differences of every Cartesian component, so each gradient normally requires 6N electronic optimizations.
Positive and negative displacements start from the same central-geometry solution.
## Parallel CPU evaluations

`geometry.workers` controls how many independent displacement structures are
evaluated at once. The default is `1` (serial). Set a larger value for the
quasi-Newton gradient (including TRIC) or for the gradient and Hessian stencils
of a transition-state search. BOBYQA still evaluates trial structures serially.

```toml
[calculation]
backend = "numpy" # or backend = "jax" together with device = "cpu"

[geometry]
method = "quasi-newton"
coordinates = "tric"
workers = 4
```

To compare one and four workers on the same local TS input, use separate outputs:

```bash
python calc_molecule.py examples/inputs/h3_exchange_transition_state.toml --geometry-workers 1 --output runs/h3-ts-cpu1.json
python calc_molecule.py examples/inputs/h3_exchange_transition_state.toml --geometry-workers 4 --output runs/h3-ts-cpu4.json
```

Use `optimize_geometry(..., workers=4)` from a Python script guarded by
`if __name__ == "__main__":`. With multiple workers, custom calculators must be
usable by Python's spawn multiprocessing context (for example, a function
defined in an importable module).

The parent process calculates the center state and shares it with the CPU
workers. Workers perform electronic solves; the parent assembles derivatives
in the original stencil order and updates the cache and checkpoint. The
optimizer and coordinate system are unchanged. Evaluation and time limits
still apply, and submitted points may finish after the time limit. A
checkpoint made with this implementation can be resumed with a different
worker count.

Start with two to four workers. Each worker holds its own electronic arrays,
so memory use grows with the worker count. Workers request one thread from
OpenMP and BLAS; JAX may also use its own CPU threads. The worker count does
not pin processes to CPU cores. Small systems may be slower with multiple
workers because of process startup and communication. Compare convergence,
`energy_evaluations` and `elapsed_seconds` in the result JSON. Parallelism
reduces elapsed time when individual solves are expensive enough; it does not
reduce the number of stencil points.

## Parallel GPU evaluations

For quasi-Newton or transition-state numerical derivatives, select
`backend = "jax"`, `device = "gpu"`, and `workers = 2` (or more).
Each worker is a separate process with one GPU. The parent assembles
derivatives and writes the checkpoint; center evaluations and electronic
retries also use the GPU workers.

For the default `worker_backend = "local"`, allocate the GPUs on **one node**
and expose them to one Slurm task.
The program takes the first `workers` entries from that task's
`CUDA_VISIBLE_DEVICES` (integer indices or full GPU UUIDs). It rejects an
undersized or duplicate allocation. Leave `JAX_CUDA_VISIBLE_DEVICES` unset
or `all`. With one worker the usual serial JAX GPU path still applies.
Each GPU worker requests one CPU thread by default. To match a serial run
that uses more CPU threads per electronic calculation, set
`AYATORI_GPU_WORKER_THREADS` to that count and allocate at least
`workers × AYATORI_GPU_WORKER_THREADS` CPUs to the task.

```bash
# Run inside an allocation whose task can see at least two GPUs.
python calc_molecule.py examples/inputs/h3_exchange_transition_state.toml \
  --backend jax --device gpu --geometry-workers 2 --output runs/h3-ts-gpu2.json
```

The [dedicated Slurm validation script](hpc/slurm_geometry_gpu.example.sh)
compares a serial and two-GPU TS search and checks a two-GPU TRIC
optimization. Submit it from an isolated copy of the source and point
`AYATORI_PYTHON` at an existing CUDA-enabled environment. In the JSON,
`worker_gpus` gives the assigned mask entries, and completed electronic
evaluations record `worker_gpu` and `worker_pid`. Small molecules are
correctness checks rather than representative speed benchmarks.

## Slurm workers across nodes

Use `worker_backend = "slurm"` for quasi-Newton, TS, or IRC numerical
derivatives. Request **one Slurm task per GPU** and set `workers` to
`SLURM_NTASKS`. Run exactly one coordinator in the batch shell, outside
an `srun` task; it starts its own worker step. The input, source release,
and output directory must be on a filesystem shared by all allocated nodes.
No MPI Python package or NCCL setup is required for independent evaluations.

```bash
# Inside the batch script after requesting one GPU per task:
python hpc/run_geometry.py input.toml --backend jax --device gpu \
  --geometry-workers "$SLURM_NTASKS" --geometry-worker-backend slurm \
  --output runs/ts-multinode.json
```

Workers read one request at a time from a private temporary directory next
to the output and return the electronic result there. Only the coordinator
updates the persistent cache and checkpoint. `worker_devices` lists the
assigned hosts, local GPU identifiers and PIDs; successful evaluations record
`worker_host`, `worker_gpu`, and `worker_pid`. GPU identifiers may repeat on
different nodes. The method distributes structures, without splitting an
individual electronic solve. The same source release and input are required
when resuming; the worker count and worker backend may change on restart.

The [multi-node validation script](hpc/slurm_geometry_multinode.example.sh)
requests 8 GPUs across 2 nodes, the minimum multi-node allocation under
a whole-node GPU allocation policy. It compares a serial TS result against the
distributed calculation. Use a separate output directory for production runs.

## Wavefunction transfer

Initial orbitals are projected by solving `S_new C_new = S_new,old C_old`, using the AO overlap at the new geometry and the cross-overlap between new and old AOs.
Atom types and order, charge, multiplicity, active-electron count, and spin basis must match.
Nonorthogonal orbitals are not orthogonalized against one another; repeated use of the same spatial orbital is allowed.
The actual many-electron wavefunction norm is checked and SCGVB is reoptimized.

With core relaxation disabled, each changed geometry defines its own selected active space and frozen core, and the saved SCGVB orbitals are projected into that active space.
With `optimize_core = true`, geometry optimization, including transition-state searches, also projects the relaxable inactive orbitals and the saved active basis to initialize the electronic solve.
The fixed `F` orbitals still come from the target geometry. The projected inactive orbitals are made orthonormal against them, and the active basis is made orthonormal against the entire inactive space in the new AO overlap metric.
If projection loses rank, the electronic solve uses the target geometry's initial spaces. If optimization from a projected core fails to converge, geometry optimization retries that point once using the target geometry's initial spaces. Each attempt counts against the electronic evaluation budget.
The result records whether the relaxable core was projected in `calculation.initialization.relaxable_core_projected`.
Numerical differences fully recompute the calculation, including the coordinate dependence of frozen cores and HF-based selection.
Discontinuous active-space selection does not guarantee a smooth energy surface.
`benzene-pi` is restricted to the xy plane. For general geometry optimization including out-of-plane displacements, use a selection suitable for the geometry, such as local `pi` selection.

Restart a single-point calculation at a changed geometry by supplying the new
coordinates and the old electronic result separately:

```toml
[molecule]
xyz = "slightly_changed.xyz" # A result JSON is also accepted

[calculation]
initial_json = "previous.json"
```

Changed-geometry projection defaults to enabled in TOML, the CLI, and
`calculate(..., initial_json=path_or_result_dict)` in Python. Set
`allow_geometry_change = false` or `--no-allow-geometry-change` to require matching
coordinates for a single-point restart. Geometry optimization always enables
projection for its internal evaluations.

`xyz = "result.json"` reads the top-level `molecule.atoms`, with its stored
coordinate unit. It imports coordinates only; use `initial_json` as well to load
the wavefunction. Histories and checkpoints are not selected by `xyz`.
Explicit `geometry.restart_json` continues the geometry optimizer from its saved
best checkpoint structure, overriding the supplied input coordinates. To start
at a deliberately modified structure, use `initial_json` without
`geometry.restart_json`. See [JSON geometry input](INPUT_FILE.md#coordinates-from-result-json).

## Fixed positions, distances, angles, and dihedrals

Both existing solvers support hard geometry constraints. Add `freeze` to hold
values from the input geometry, or `set` to impose explicit target values:

```toml
[geometry]
method = "bobyqa" # or "quasi-newton"
coordinates = "auto"
freeze = ["xyz 1", "distance 2 3"]
set = ["angle 2 1 3 105.0"]
constraint_tolerance = 0.0000001
```

The types and syntax are:

| Type | Freeze at input value | Set an explicit value |
|---|---|---|
| Cartesian components | `"x 1"`, `"yz 2"`, `"xyz 3"` | `"x 1 -0.2"`, `"xyz 3 0 0 1.5"` |
| Distance | `"distance 1 2"` | `"distance 1 2 1.5"` |
| Angle (vertex is the middle atom) | `"angle 1 2 3"` | `"angle 1 2 3 110"` |
| Signed dihedral | `"dihedral 1 2 3 4"` | `"dihedral 1 2 3 4 -170"` |

Atom indices are one-based. Write one constraint per string; atom ranges are
not supported. Cartesian selectors are `x`, `y`, `z`, `xy`, `xz`, `yz`, or
`xyz`. Positions and distances in `set` are always in **Angstrom**, and angles
and dihedrals in **degrees**, including when the molecular input uses Bohr.
`freeze` uses the physical input values after conversion. Dihedral differences
wrap at ±180 degrees. Angles must be strictly between 0 and 180 degrees;
undefined linear-angle/dihedral constraints are rejected.

`constraint_tolerance` is the maximum absolute error in the native units of
each constraint (Angstrom or degrees); its default is 1e-7. Explicit targets
are satisfied before the first electronic evaluation, while frozen quantities
remain at their original input values. Conflicting targets or unsatisfiable
combinations fail before electronic optimization. Duplicate identical
constraints are deduplicated. All fixed degrees of freedom cause a single
electronic evaluation and a `no_free_variables` result.

CLI examples:

```bash
python calc_molecule.py examples/inputs/h3_plus_geometry_fixed.toml
python calc_molecule.py examples/inputs/h3_plus_geometry_fixed.toml --geometry-method quasi-newton
python calc_molecule.py examples/inputs/h3_plus_geometry_fixed.toml --check
# Repeat these options to specify multiple constraints:
python calc_molecule.py --atom 'O 0 0 0; H 0 0 1; H .9 0 -.2' \
  --energy-evaluation determinant --geometry-method bobyqa \
  --geometry-freeze 'xyz 1' --geometry-set 'distance 1 2 1.1'
```

Python uses `optimize_geometry(..., freeze=["xyz 1"],
set_values=["distance 1 2 1.1"], constraint_tolerance=1e-7)`.

BOBYQA retains its existing trust-region algorithm. Its local chart keeps only
independent free variables, and back-transformation solves both the requested
free displacement and the fixed physical quantities. Fixing an arbitrary DLC
component is not used as a substitute for fixing a physical bond or angle.
The fixed Cartesian gauge removes only rigid motions compatible with Cartesian
anchors, so frozen atoms do not accidentally remove additional internal
relaxation directions. Constraint targets persist across chart changes.
The existing symmetry mode can be combined with compatible constraints;
incompatible symmetry and fixed targets are rejected.

Quasi-Newton retains geomeTRIC's trust region and BFGS updates, using its
constrained DLC/HDLC coordinates. Each trial step is corrected to the requested
constraint tolerance. Cartesian finite-difference probes may temporarily leave
the constraint surface to compute the complete gradient, but these infeasible
probes are **never** used as best-geometry or restart states. This method still
normally needs 6N electronic solves per numerical gradient.

Constraint forces need not vanish. Quasi-Newton convergence uses the Cartesian
gradient projected onto the allowed tangent space, together with energy,
displacement, and constraint-error checks. Results retain the full nuclear
gradient and additionally report `projected_nuclear_gradient_hartree_per_bohr`,
`projected_nuclear_gradient_rms`, and `projected_nuclear_gradient_max_abs`.
Both methods report normalized `constraints`, a per-constraint
`constraint_report`, and `constraint_error_max`. BOBYQA still uses the final
search radius for convergence rather than a nuclear-force certification.

Geometry checkpoints preserve the original frozen targets. Resume with the
same `freeze`, `set`, and `constraint_tolerance` settings; changing them is
rejected. As with other implementation changes, checkpoints from an older
source version cannot be replayed. To start a new constrained search from such
a result, use it as `initial_json` instead of `geometry.restart_json`.

## Point-symmetry constraints

BOBYQA supports `coordinates = "symmetry"`. Supply generators of the desired
finite point group, in the Cartesian frame of the input geometry:

```toml
[geometry]
method = "bobyqa"
coordinates = "symmetry"
symmetry_operations = ["-x,y,z", "x,-y,z", "x,y,-z"]
trust_radius = 0.03
max_radius = 0.15
final_radius = 0.0001
max_evaluations = 300
max_seconds = 342000 # 95 hours, checked between electronic calculations
```

These three mirror generators preserve D2h for the supplied diborane geometry
and automatically produce four independent variables. The implementation has
no molecule-specific atom numbers or bond definitions. It infers same-element
atom permutations, intersects the invariant displacement space with the space
excluding rigid motion, and uses an orthonormal Cartesian basis for BOBYQA.
Every finite trial displacement preserves all supplied operations. Input
geometries that violate the operations are rejected. The symmetry origin is
the arithmetic centroid of the input atoms, and the frame is kept fixed.

Each operation is either three signed axes (`"y,x,-z"`) or nine row-major
entries of an orthogonal matrix (`"1 0 0; 0 -1 0; 0 0 1"`). Numeric matrices
also support rotated frames and other finite point groups. Generators suffice;
listing the complete group is unnecessary. This mode currently requires
BOBYQA. In the CLI repeat `--geometry-symmetry-operations=-x,y,z`, using the
equals sign when an operation starts with a minus sign.

The variables are orthonormal combinations of allowed displacements, with the
same RMS Cartesian radius convention as other BOBYQA coordinates. For D2h
diborane they span changes in B-B, bridge B-H, terminal B-H and terminal H-B-H
angle. A symmetry-constrained search certifies convergence within that space.

## Geometry restart and time limits

Each completed electronic evaluation is written atomically to an on-disk
cache beside the output; the main output also checkpoints the best geometry,
its converged wavefunction, accumulated history, and the active BOBYQA chart.
Use the same input and source release to resume:

```bash
python calc_molecule.py input.toml \
  --geometry-restart-json result.json --output result.json
```

Or set `geometry.restart_json = "result.json"`, relative to the TOML file.
The saved best geometry replaces the input geometry. Atom order, electronic
settings, source implementation, method, symmetry generators, coordinate type,
and initial/maximum chart radii must remain compatible. Evaluation and wall-time
budgets apply to each invocation; cumulative counts are also retained.

The active coordinate chart, starting radius, and reference wavefunction are
restored. BOBYQA rebuilds its interpolation model by replaying completed
evaluations from the disk cache. Native library optimizer objects are not
serialized. Replayed points require no new electronic solve; an unfinished
electronic calculation is recomputed. Retain all `*_geometry_cache` directories
referenced by the checkpoint. A missing cache makes those points require
recalculation, while the saved best wavefunction remains available.
Reusing the same library versions improves replay reproducibility.

`max_seconds` stops before starting another uncached electronic solve once its
budget is exhausted. A calculation already in progress may run beyond that
budget. Use a margin below the scheduler limit. The main output survives a hard
kill, with the last complete electronic state. `hpc/run_geometry.py` additionally
handles Slurm's USR1 and TERM signals as interruptions; submit with
`#SBATCH --signal=USR1@300` to request a checkpoint before the wall-time limit.
Use a separate log for each submission and a shared checkpoint/cache location.

## Results, convergence, and interruption

The result JSON adds `geometry_optimization` to the usual single-point result.
It records the method, coordinate definitions, settings, convergence status, evaluation count, compact evaluation history, and best-geometry history.
Quasi-Newton results also contain the final unprojected Cartesian nuclear gradient in Eh/Bohr.
Convergence requires the energy-change, RMS/maximum nuclear-gradient, and RMS/maximum displacement criteria to be satisfied. With fixed degrees of freedom, the gradient criterion applies to allowed directions and the fixed quantities must also satisfy `constraint_tolerance`.
BOBYQA convergence is based on the final search radius; it does not prove that nuclear gradients are below tolerance.
Providing quasi-Newton-only settings such as `gradient_tolerance` to BOBYQA does not add a force check.

The search stops if the electronic calculation fails normalization or stationarity checks.
Smaller finite-difference steps amplify electronic errors. Tighten electronic-optimization conditions as needed and check nuclear-gradient stability at different difference steps.
Discontinuities from local electronic solutions or active-space changes cannot be resolved by the geometry optimizer alone.

When `output` is specified, the best geometry is saved atomically to JSON after each successful electronic evaluation.
`<output_stem>_geometry.xyz` stores updates to the best geometry, which are distinct from the accepted-step sequence.
On evaluation limits, nonconvergence, or electronic failure, the best valid electronic state is saved and the CLI returns exit code 1.
Interruption also preserves the best state. If the first electronic evaluation fails before any valid state exists, an exception is raised.
The saved result can be supplied as `initial_json` for wavefunction transfer.
Use `geometry.restart_json` for geometry continuation with cached evaluations
and chart replay. Quasi-Newton continuation starts a new BFGS history.

Python API:

```python
from scgvb.optimization.geometry import optimize_geometry

result = optimize_geometry(
    "H 0 0 0; H 0 0 1.0",
    method="bobyqa", coordinates="auto", max_evaluations=200,
    calculation_options={"basis": "sto-3g", "energy_evaluation": "determinant", "initial_guess": "hf"},
    output="h2_optimized.json",
)
assert result["geometry_optimization"]["converged"]
```

References: [geomeTRIC coordinate generation and optimization](https://geometric.readthedocs.io/en/latest/how-it-works.html),
[Py-BOBYQA](https://numericalalgorithmsgroup.github.io/pybobyqa/build/html/userguide.html).
