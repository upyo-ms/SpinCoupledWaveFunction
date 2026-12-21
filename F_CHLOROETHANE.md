# Fluoride and chloroethane

The inputs cover gas-phase backside substitution and anti elimination of
F⁻ + CH₃CH₂Cl. Both have charge −1, singlet spin and an aug-cc-pVDZ AO basis.
The spectator occupied orbitals are kept doubly occupied at each geometry.

| Path | Active electrons | Nonorthogonal SCGVB orbitals | Active basis dimension at the seed | Reactive pairs |
| --- | ---: | ---: | ---: | --- |
| [SN2](examples/inputs/f_chloroethane_sn2.toml) | 4 | 4 | 3 | F lone pair and Cα–Cl σ bond |
| [anti-E2](examples/inputs/f_chloroethane_anti_e2.toml) | 6 | 6 | 5 | F lone pair, Cα–Cl and Cβ–H σ bonds |

The shared atom order is F, Cα, Cβ, Cl, H5, H6, H7, H8, H9. H7 is the
transferred hydrogen for anti-E2. The AO targets use the Cartesian axes of
each supplied XYZ. The SN2 targets are along the approximate F–Cα–Cl axis
and the anti-E2 carbon targets lie in the reaction plane, transverse to Cα–Cβ.

The XYZ files are approximate starting structures for the saddle search.
The anti-E2 seed uses F–H7 = 1.162 Å, Cβ–H7 = 1.390 Å and Cα–Cl = 2.032 Å
from the benchmark transition-state bond lengths and elongations. The SN2
seed uses a near-collinear backside approach with Cα–F = 1.922 Å and
Cα–Cl = 2.231 Å.

## Check the electronic model and start the TS search

Run from the repository root. Set `pathway` to `sn2` or `anti_e2`.
The example drivers use the regular command-line options and model-specific
electronic recovery during geometry calculations.

```bash
pathway=sn2
input="examples/inputs/f_chloroethane_${pathway}.toml"
driver="scgvb.benchmarks.f_chloroethane_${pathway}"
results="runs/f_chloroethane/${pathway}"
mkdir -p "$results"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
electronic=()
if [[ "$pathway" == anti_e2 ]]; then
  electronic=(--optimization-method alternating --orbital-update wavefunction
              --spin-solver projected --joint-correction
              --orbital-micro-iterations 2 --max-inner-iterations 12)
fi
workers=(--geometry-workers 4)
# On a node with four allocated GPUs, set
# workers=(--geometry-workers 4 --backend jax --device gpu)

python -m "$driver" "$input" --check
python -m "$driver" "$input" --geometry-method none \
  --no-second-order --second-order-backend analytic \
  --output "$results/seed.json"
python -m "$driver" "$input" "${workers[@]}" "${electronic[@]}" \
  --geometry-max-evaluations 10000 --initial-json "$results/seed.json" --output "$results/ts.json"
```

The single point builds the seed with the simultaneous optimizer and an
analytic second-order fallback. The anti-E2 TS input uses JAX second-order
corrections for the geometry evaluations. Reduce the worker count to suit
the node. The two example drivers use the local worker backend.

The TS search uses the vibrational Cartesian space. Its first numerical
Hessian requires 883 electronic evaluations for the 21 nuclear coordinates,
including the center. Subsequent gradients and the final curvature check add
evaluations. A valid TS has one resolved negative curvature. Check that its
mode changes Cα–F and Cα–Cl in opposite directions for SN2, or couples
H transfer, Cα–Cl cleavage and C=C formation for anti-E2.

## Follow both IRC branches

Use the converged TS result as both the nuclear geometry and electronic seed.
Keep the basis, coordinate space and active-space selection from the search.

```bash
ts="$results/ts.json"
irc_input="$input"
limits=(--geometry-max-iterations 400 --geometry-max-evaluations 30000)
if [[ "$pathway" == anti_e2 ]]; then
  irc_input="examples/inputs/f_chloroethane_anti_e2_irc.toml"
  limits=()
fi
for direction in forward reverse; do
  python -m "$driver" "$irc_input" "${workers[@]}" "${limits[@]}" \
    --xyz "$ts" --initial-json "$ts" \
    --geometry-method irc --geometry-irc-direction "$direction" \
    --geometry-irc-step 0.10 --output "$results/${direction}.json"
done
```

If an electronic solve still fails, the IRC driver reduces the current step
and retries from the last accepted point. Use `--geometry-restart-json` for
a checkpoint from the same source version and driver, with the same TS,
direction and model settings. Give the resumed calculation a fresh output
name so the source checkpoint remains available.

For SN2, a single AO threshold can lose a virtual mode along the path even
when the projection spectrum still resolves it. The driver keeps the highest
two occupied and highest one virtual modes when the projection gaps resolve
those ranks. It records the sector thresholds and gaps when this selection is
needed. The active space stays at four electrons in three basis functions.

The [anti-E2 IRC input](examples/inputs/f_chloroethane_anti_e2_irc.toml)
starts each electronic evaluation with first-order alternating optimization.
On convergence failure, the anti-E2 driver enables both JAX second-order
optimization and joint orbital and spin correction. Further retries with
the same seed stay in the second-order stage. To start with both corrections
as in the TS search, add `--second-order --joint-correction` to the IRC command.
SN2 retains its simultaneous optimizer and analytic second-order fallback.

For anti-E2, the driver can retry an alternating solve with the simultaneous
optimizer, then enable the shared second-order metric retry. Local workers
can also try the last accepted geometry's coefficients, and CUDA workers
can retry on CPU. In a parallel gradient stencil, a failed solve can use its
converged opposite displacement as the seed within the same stencil.
All routes retain the six-electron electronic model and the convergence
checks.

Identify the two sides from their geometries because the sign of the unstable
mode is arbitrary. Track Cα–F and Cα–Cl for SN2, and F–H7, Cβ–H7, Cα–Cl and
Cα–Cβ for anti-E2. A comparison of barrier heights would require validating a
common active space for both paths and their shared entrance complex.

For reference geometries and relative energies, see
[Tajti and Czakó (2017)](https://doi.org/10.1021/acs.jpca.7b01572),
where TS3 is backside SN2 and TS1 is anti-E2.
