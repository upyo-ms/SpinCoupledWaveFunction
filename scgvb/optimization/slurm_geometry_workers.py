"""Independent GPU evaluations in a Slurm step on a shared filesystem."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from .convergence import ElectronicConvergenceError
from .geometry_checkpoint import atomic_json
from .geometry_workers import visible_gpus, _worker_threads

_POLL = .25


def serve_worker(directory, rank, calculate, gpu):
    """Serve one request at a time; only the coordinator writes checkpoints."""
    directory = Path(directory)
    request = directory / f'request-{rank}.json'
    host = socket.gethostname()
    atomic_json(directory / f'ready-{rank}.json', dict(host=host, gpu=gpu, pid=os.getpid()))
    while not (directory / 'stop').exists():
        if not request.is_file():
            time.sleep(_POLL)
            continue
        job = json.loads(request.read_text())
        request.unlink()
        started = time.monotonic()
        try:
            result = calculate(job['atoms'], initial_json=job['reference'], **job['options'])
            reply = dict(result=result)
        except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
            reply = dict(error=str(exc), retry_with_target_core=getattr(exc, 'retry_with_target_core', False),
                         electronic_nonconvergence=isinstance(exc, ElectronicConvergenceError),
                         second_order_fallback_info=getattr(exc, 'second_order_fallback_info', None))
        atomic_json(directory / f"result-{job['id']}.json",
                    dict(reply, seconds=time.monotonic() - started, pid=os.getpid(), gpu=gpu, host=host))


def main():
    # srun gives each rank its own CUDA mask and launches a fresh interpreter.
    rank = int(os.environ['SLURM_PROCID'])
    mask = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    gpu, = visible_gpus(1)
    if ',' in mask:
        raise RuntimeError('Slurm geometry requires exactly one GPU per task')
    import jax
    from pyscf import lib
    from scgvb.cli.molecule import calculate

    if len(jax.devices('gpu')) != 1:
        raise RuntimeError(f'Expected one JAX GPU on {socket.gethostname()} (rank {rank})')
    threads = _worker_threads(gpu)
    if lib.num_threads() != threads:
        lib.num_threads(threads)
    serve_worker(sys.argv[1], rank, calculate, gpu)


class _SlurmResult:
    def __init__(self, workers, path):
        self.workers, self.path = workers, path

    def result(self):
        self.workers.wait_for(self.path)
        reply = json.loads(self.path.read_text())
        self.path.unlink()
        if 'error' in reply:
            error_type = ElectronicConvergenceError if reply.get('electronic_nonconvergence') else RuntimeError
            exc = error_type(f"{reply['host']} GPU {reply['gpu']}: {reply['error']}")
            exc.retry_with_target_core = reply['retry_with_target_core']
            exc.second_order_fallback_info = reply['second_order_fallback_info']
            raise exc
        return reply['result'], reply['seconds'], reply['pid'], reply['gpu'], reply['host']


class SlurmGPUWorkers:
    def __init__(self, count, symbols, shared_parent):
        if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_NTASKS', '0')) != count:
            raise ValueError('Slurm geometry needs a batch allocation with one Slurm task per GPU '
                             'and SLURM_NTASKS equal to geometry.workers')
        self.symbols, self.count, self.next = symbols, count, 0
        self.mailbox = tempfile.TemporaryDirectory(prefix='.ayatori-slurm-', dir=shared_parent)
        self.directory = Path(self.mailbox.name).resolve()
        self.process = None
        try:
            threads = str(_worker_threads('0'))
            env = dict(os.environ, OMP_NUM_THREADS=threads, OMP_THREAD_LIMIT=threads,
                       OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads, BLIS_NUM_THREADS=threads,
                       JAX_PLATFORMS='cuda,cpu', JAX_CUDA_VISIBLE_DEVICES='all')
            # Source-tree launches must import the exact coordinator release.
            root = str(Path(__file__).resolve().parents[2])
            env['PYTHONPATH'] = os.pathsep.join(filter(None, (root, env.get('PYTHONPATH'))))
            self.process = subprocess.Popen(
                ['srun', '--kill-on-bad-exit=1', '--ntasks', str(count), '--gpus-per-task=1',
                 sys.executable, '-m', 'scgvb.optimization.slurm_geometry_workers', str(self.directory)],
                env=env)
            deadline = time.monotonic() + 300
            self.devices = []
            for rank in range(count):
                ready = self.directory / f'ready-{rank}.json'
                self.wait_for(ready, deadline=deadline)
                self.devices.append(json.loads(ready.read_text()))
        except BaseException:
            self.close()
            raise

    def wait_for(self, path, *, deadline=None):
        while not path.is_file():
            code = self.process.poll()
            if code is not None:
                raise RuntimeError(f'Slurm geometry worker step exited ({code}) waiting for {path.name}')
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError('Slurm geometry workers did not start within 300 seconds; '
                                   'check the worker logs and shared filesystem')
            time.sleep(_POLL)

    def submit(self, atoms, reference, options):
        request_id = self.next
        self.next += 1
        request = self.directory / f'request-{request_id % self.count}.json'
        if request.exists():
            raise RuntimeError(f'Slurm geometry worker still has a pending request: {request.name}')
        options = dict(options)
        options.setdefault('project_relaxable_core', bool(options.get('optimize_core')))
        if isinstance(reference, Path):
            reference = str(reference.resolve())
        atomic_json(request, dict(id=request_id, atoms=list(zip(self.symbols, atoms)),
                                  reference=reference, options=options))
        return _SlurmResult(self, self.directory / f'result-{request_id}.json')

    def close(self):
        try:
            if self.process is not None and self.process.poll() is None:
                (self.directory / 'stop').touch()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
        finally:
            self.mailbox.cleanup()


if __name__ == '__main__':
    main()
