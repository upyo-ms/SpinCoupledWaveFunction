#!/usr/bin/env bash
# Submit from an isolated source directory. Set AYATORI_PYTHON to an existing
# CUDA-enabled Python interpreter; this script does not install dependencies.
#SBATCH --job-name=ayatori-geometry-gpu-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --gpus-per-task=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=geometry-gpu-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
python_bin="${AYATORI_PYTHON:-python}"
test_dir="$PWD/test-${SLURM_JOB_ID:?}"
mkdir "$test_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1

srun "$python_bin" hpc/check_environment.py --device gpu > "$test_dir/environment.json"
srun nvidia-smi --query-gpu=index,uuid,name --format=csv > "$test_dir/gpus.csv"
for workers in 1 2; do
    srun "$python_bin" calc_molecule.py examples/inputs/h3_exchange_transition_state.toml \
        --backend jax --device gpu --geometry-workers "$workers" --verbose 0 \
        --output "$test_dir/ts-${workers}.json" > "$test_dir/ts-${workers}.log" 2>&1
done
srun "$python_bin" calc_molecule.py examples/inputs/h2_geometry_quasi_newton.toml \
    --backend jax --device gpu --geometry-coordinates tric --geometry-workers 2 --verbose 0 \
    --output "$test_dir/tric-2.json" > "$test_dir/tric-2.log" 2>&1

"$python_bin" - "$test_dir" <<'PY' | tee "$test_dir/comparison.json"
import json
import pathlib
import sys
import numpy as np

directory = pathlib.Path(sys.argv[1])
serial, parallel, tric = [json.loads((directory / name).read_text())
                          for name in ('ts-1.json', 'ts-2.json', 'tric-2.json')]
for result in (serial, parallel, tric):
    info = result['geometry_optimization']
    assert info['converged'], info['message']
    assert result['calculation']['backend'] == 'jax'

a, b, c = [result['geometry_optimization'] for result in (serial, parallel, tric)]
for info in (b, c):
    assignments = {}
    for entry in info['evaluation_history']:
        if entry['success']:
            assignments.setdefault(entry['worker_gpu'], set()).add(entry['worker_pid'])
    assert set(assignments) == set(info['worker_gpus']) and len(assignments) == 2, assignments
    assert all(len(pids) == 1 for pids in assignments.values()), assignments
    assert len(set.union(*assignments.values())) == 2, assignments
    assert all(any(e.get('worker_gpu') == gpu and e['role'] in
                   ('nuclear_difference', 'difference_plus', 'difference_minus')
                   and e['success'] for e in info['evaluation_history']) for gpu in assignments)

energy_error = abs(serial['total_energy_hartree'] - parallel['total_energy_hartree'])
grad_error = float(np.max(np.abs(np.asarray(a['chart_gradient_hartree_per_bohr'])
                                 - b['chart_gradient_hartree_per_bohr'])))
hess_error = float(np.max(np.abs(np.asarray(a['chart_hessian_hartree_per_bohr2'])
                                 - b['chart_hessian_hartree_per_bohr2'])))
assert energy_error < 1e-8, energy_error
assert grad_error < 1e-7, grad_error
assert hess_error < 1e-5, hess_error
assert a['negative_curvature_count'] == b['negative_curvature_count'] == 1
assert c['coordinate_chart']['coordinates'] == 'tric'
print(json.dumps(dict(ts_energy_error_hartree=energy_error,
                      ts_gradient_error_hartree_per_bohr=grad_error,
                      ts_hessian_error_hartree_per_bohr2=hess_error,
                      ts_evaluations=[a['energy_evaluations'], b['energy_evaluations']],
                      ts_seconds=[a['elapsed_seconds'], b['elapsed_seconds']],
                      ts_worker_gpus=b['worker_gpus'], tric_worker_gpus=c['worker_gpus'],
                      tric_evaluations=c['energy_evaluations']), indent=2))
PY
