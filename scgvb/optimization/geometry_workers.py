"""Spawned CPU or CUDA workers for independent electronic solves."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing
import os
import re
import time


def _worker_threads(gpu):
    if gpu is None:
        return 1
    value = os.environ.get('AYATORI_GPU_WORKER_THREADS', '1')
    if not re.fullmatch(r'[0-9]+', value) or int(value) < 1:
        raise ValueError('AYATORI_GPU_WORKER_THREADS must be a positive integer')
    return int(value)


@contextmanager
def _worker_environment(gpu=None):
    # Set these before the child imports NumPy/PySCF, including on macOS.
    names = ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
             'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
    settings = dict.fromkeys(names, str(_worker_threads(gpu)))
    settings['JAX_PLATFORMS'] = 'cpu' if gpu is None else 'cuda,cpu'
    if gpu is not None:
        settings.update(CUDA_VISIBLE_DEVICES=gpu, JAX_CUDA_VISIBLE_DEVICES='all')
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _initialize(calculator, symbols, gpu=None):
    global _calculator, _symbols, _gpu
    from pyscf import lib

    threads = _worker_threads(gpu)
    if lib.num_threads() != threads:
        lib.num_threads(threads)
    if gpu is not None:
        import jax
        if len(jax.devices('gpu')) != 1:
            raise RuntimeError(f'Expected exactly one visible GPU for worker {gpu}')
    _calculator, _symbols, _gpu = calculator, symbols, gpu


def _evaluate(atoms, seed, options):
    started = time.monotonic()
    result = _calculator(list(zip(_symbols, atoms)), initial_json=seed, **options)
    return result, time.monotonic() - started, os.getpid(), _gpu


def visible_gpus(count):
    """Respect the job's CUDA mask without selecting unallocated GPUs."""
    mask = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    gpus = [token.strip() for token in mask.split(',')]
    if all(re.fullmatch(r'[0-9]+', gpu) for gpu in gpus):
        gpus = [str(int(gpu)) for gpu in gpus]
    elif not all(re.fullmatch(
            r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', gpu) for gpu in gpus):
        raise ValueError('Parallel GPU geometry requires CUDA_VISIBLE_DEVICES with GPU indices '
                         'or full GPU UUIDs (Slurm normally sets it)')
    if len({gpu.lower() for gpu in gpus}) != len(gpus):
        raise ValueError('CUDA_VISIBLE_DEVICES lists a GPU more than once')
    if len(gpus) < count:
        raise ValueError(f'Geometry requested {count} GPU workers, but CUDA_VISIBLE_DEVICES lists {len(gpus)} GPUs')
    if os.environ.get('JAX_CUDA_VISIBLE_DEVICES', 'all') != 'all':
        raise ValueError('Set the GPU allocation with CUDA_VISIBLE_DEVICES for parallel geometry '
                         'and leave JAX_CUDA_VISIBLE_DEVICES unset or all')
    return gpus[:count]


class CPUWorkers:
    def __init__(self, count, calculator, symbols):
        self.executor = ProcessPoolExecutor(
            max_workers=count, mp_context=multiprocessing.get_context('spawn'),
            initializer=_initialize, initargs=(calculator, symbols))

    def submit(self, atoms, seed, options):
        # Spawned workers inherit the environment during submit; restore the
        # caller's own thread settings immediately afterwards.
        with _worker_environment():
            return self.executor.submit(_evaluate, atoms, seed, options)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


class GPUWorkers:
    """One persistent single-process executor per allocated GPU."""
    def __init__(self, gpus, calculator, symbols):
        self.gpus = gpus
        self.next = 0
        self.executors = [
            ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                                initializer=_initialize, initargs=(calculator, symbols, gpu))
            for gpu in gpus
        ]

    def submit(self, atoms, seed, options):
        index = self.next
        self.next = (index + 1) % len(self.gpus)
        with _worker_environment(self.gpus[index]):
            return self.executors[index].submit(_evaluate, atoms, seed, options)

    def close(self):
        for executor in self.executors:
            executor.shutdown(wait=True, cancel_futures=True)
