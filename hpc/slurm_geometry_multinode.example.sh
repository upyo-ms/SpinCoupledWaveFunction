#!/usr/bin/env bash
# Run from a shared, isolated source directory. Submit with the site account
# and partition; AYATORI_PYTHON must point to an existing CUDA environment.
#SBATCH --job-name=ayatori-geometry-multinode-test
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --gpus=8
#SBATCH --gpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=geometry-multinode-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
python_bin="${AYATORI_PYTHON:-python}"
result_dir="$PWD/test-${SLURM_JOB_ID:?}"
mkdir "$result_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export AYATORI_GPU_WORKER_THREADS=1 JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
input=examples/inputs/h3_exchange_transition_state.toml
# A standalone JAX process in the batch shell uses just the first GPU.
# Avoid creating a one-GPU Slurm step inside a whole-node allocation.
mask="${CUDA_VISIBLE_DEVICES:?Slurm must expose the allocated GPUs}"
CUDA_VISIBLE_DEVICES="${mask%%,*}" "$python_bin" calc_molecule.py "$input" \
    --backend jax --device gpu --verbose 0 --output "$result_dir/serial.json" > "$result_dir/serial.log" 2>&1
# One coordinator in the batch shell. It launches the GPU workers with srun.
"$python_bin" hpc/run_geometry.py "$input" --backend jax --device gpu --verbose 0 \
    --geometry-workers "${SLURM_NTASKS:?}" --geometry-worker-backend slurm \
    --output "$result_dir/distributed.json" > "$result_dir/distributed.log" 2>&1
"$python_bin" - "$result_dir" <<'PY' | tee "$result_dir/comparison.json"
import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
serial, parallel = (json.loads((folder / name).read_text())
                    for name in ('serial.json', 'distributed.json'))
a, b = (r['geometry_optimization'] for r in (serial, parallel))
assert a['converged'] and b['converged'], (a['message'], b['message'])
assert a['negative_curvature_count'] == b['negative_curvature_count'] == 1
hosts = sorted({e['worker_host'] for e in b['evaluation_history']
                if e['success'] and e['role'] == 'nuclear_difference'})
assert len(hosts) == 2, hosts
devices = {(e['worker_host'], e['worker_pid']) for e in b['evaluation_history']
           if e['success'] and e['role'] == 'nuclear_difference'}
assert len(devices) == b['workers'], devices
de = abs(serial['total_energy_hartree'] - parallel['total_energy_hartree'])
dg = float(np.max(np.abs(np.asarray(a['chart_gradient_hartree_per_bohr'])
                          - b['chart_gradient_hartree_per_bohr'])))
dh = float(np.max(np.abs(np.asarray(a['chart_hessian_hartree_per_bohr2'])
                          - b['chart_hessian_hartree_per_bohr2'])))
assert de < 1e-8 and dg < 1e-7 and dh < 1e-5, (de, dg, dh)
print(json.dumps(dict(worker_hosts=hosts, energy_error_hartree=de,
                      gradient_error_hartree_per_bohr=dg, hessian_error_hartree_per_bohr2=dh,
                      evaluations=[a['energy_evaluations'], b['energy_evaluations']],
                      seconds=[a['elapsed_seconds'], b['elapsed_seconds']]), indent=2))
PY
