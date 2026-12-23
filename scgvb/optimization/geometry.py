"""SCGVB geometry optimization using energy-only BOBYQA or numerical forces.

Nuclear coordinates/difference steps are in Bohr; physical energies are in Eh.
Every energy is a converged electronic solve at the trial geometry, including
nuclear repulsion and inactive-space energy. Failed solves are never penalties.
"""
from collections import OrderedDict
from functools import partial
from itertools import islice
from pathlib import Path
import json
import tempfile
import time

import numpy as np

from .coordinates import BOHR, CoordinateError, GeometryCoordinates
from .geometry_checkpoint import ElectronicCache, atomic_json, model_signature


class EvaluationLimit(RuntimeError):
    """The budget counts actual electronic solves, including unsuccessful ones."""


class GeometryTimeLimit(RuntimeError):
    """Stop between electronic solves; the preceding checkpoint remains valid."""


def validate_geometry_options(*, method, coordinates, max_iterations, max_evaluations,
                              difference_step, gradient_tolerance, energy_tolerance,
                              step_tolerance, trust_radius, max_radius, final_radius,
                              symmetry_operations=None, max_seconds=None,
                              freeze=None, set_values=None, constraint_tolerance=1e-7,
                              curvature_tolerance=1e-5, workers=1, backend='numpy', device=None,
                              irc_direction='forward', irc_step=.1, worker_backend='local',
                              irc_difference_mode='adaptive', irc_min_difference_step=None):
    for name, entries in [('freeze', freeze), ('set', set_values)]:
        if entries is not None and (not isinstance(entries, (list, tuple))
                                    or not all(isinstance(v, str) and v.strip() for v in entries)):
            raise ValueError(f'geometry {name} must be a list of constraint strings')
    if not np.isfinite(constraint_tolerance) or constraint_tolerance <= 0:
        raise ValueError('constraint_tolerance must be finite and positive')
    if method not in ('bobyqa', 'quasi-newton', 'transition-state', 'irc'):
        raise ValueError('geometry method must be bobyqa, quasi-newton, transition-state or irc')
    if type(workers) is not int or workers < 1:
        raise ValueError('geometry workers must be a positive integer')
    if worker_backend not in ('local', 'slurm'):
        raise ValueError('geometry worker_backend must be local or slurm')
    if worker_backend == 'slurm' and (workers < 2 or backend != 'jax' or device != 'gpu'):
        raise ValueError('Slurm geometry workers require workers >= 2, backend="jax", and device="gpu"')
    if workers > 1:
        if method == 'bobyqa':
            raise ValueError('geometry workers > 1 requires quasi-newton, transition-state or irc')
        if backend == 'jax' and device not in ('cpu', 'gpu'):
            raise ValueError('Parallel geometry with JAX requires explicit device="cpu" or "gpu"')
        if device == 'gpu' and backend != 'jax':
            raise ValueError('GPU geometry workers require the JAX backend')
    if coordinates not in ('auto', 'dlc', 'tric', 'cartesian', 'symmetry'):
        raise ValueError('Invalid geometry coordinate system')
    if coordinates == 'symmetry':
        if method not in ('bobyqa', 'transition-state', 'irc') or not symmetry_operations:
            raise ValueError('Symmetry coordinates require BOBYQA, transition-state or IRC and symmetry_operations')
    elif symmetry_operations:
        raise ValueError('symmetry_operations require coordinates="symmetry"')
    if method in ('transition-state', 'irc'):
        if coordinates not in ('auto', 'cartesian', 'symmetry'):
            raise ValueError('TS and IRC calculations require cartesian or symmetry coordinates (auto selects cartesian)')
        if freeze or set_values:
            raise ValueError('TS and IRC calculations require unconstrained cartesian or symmetry coordinates')
    if method == 'irc':
        if irc_direction not in ('forward', 'reverse'):
            raise ValueError('IRC direction must be forward or reverse')
        if not np.isfinite(irc_step) or irc_step <= 0:
            raise ValueError('irc_step must be finite and positive')
        if irc_difference_mode not in ('adaptive', 'fixed'):
            raise ValueError('irc_difference_mode must be adaptive or fixed')
        if irc_min_difference_step is not None:
            if irc_difference_mode == 'fixed':
                raise ValueError('irc_min_difference_step requires adaptive differences')
            if not np.isfinite(irc_min_difference_step) or not 0 < irc_min_difference_step <= difference_step:
                raise ValueError('IRC requires 0 < irc_min_difference_step <= difference_step')
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('geometry max_seconds must be finite and positive')
    for name, value in [('max_iterations', max_iterations), ('max_evaluations', max_evaluations)]:
        if type(value) is not int or value < 1:
            raise ValueError(f'geometry {name} must be a positive integer')
    for name, value in [('difference_step', difference_step), ('gradient_tolerance', gradient_tolerance),
                        ('energy_tolerance', energy_tolerance), ('step_tolerance', step_tolerance),
                        ('trust_radius', trust_radius), ('max_radius', max_radius), ('final_radius', final_radius),
                        ('curvature_tolerance', curvature_tolerance)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'geometry {name} must be finite and positive')
    if not final_radius < trust_radius <= max_radius:
        raise ValueError('Geometry radii must satisfy 0 < final_radius < trust_radius <= max_radius')


class GeometryEvaluator:
    """Converged electronic evaluations with bounded cache and live checkpoints."""
    def __init__(self, mol, calculation_options, max_evaluations, *, calculator=None,
                 output=None, provenance=None, signature=None, restart=None, max_seconds=None, constraints=None,
                 retain_trials=True, workers=1, worker_backend='local'):
        if worker_backend == 'slurm' and (calculator is not None or output is None):
            raise ValueError('Slurm geometry requires the built-in calculator and an output on the shared filesystem')
        if calculator is None:
            from scgvb.cli.molecule import calculate
            calculator = partial(calculate, project_relaxable_core=bool(calculation_options.get('optimize_core')))
        self.calculator = calculator
        self.symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
        self.options = dict(calculation_options)
        self.options['unit'] = 'Bohr'
        self.options['allow_geometry_change'] = True
        self.initial_state = self.options.pop('initial_json', None)
        # Per-trial diagnostics otherwise overwrite one another.
        self.options.pop('diagnostics_dir', None)
        if self.options.get('verbose', 0) == 2:
            self.options['verbose'] = 1
        self.max_evaluations = max_evaluations
        self.evaluations = 0
        self.cache = OrderedDict()
        self.best = None
        self.best_coords = None
        self.history = []
        self.structures = []
        self.info = {}
        self.output = None if output is None else Path(output)
        self.provenance = provenance
        self.started = time.monotonic()
        self.max_seconds = max_seconds
        self.constraints = constraints if constraints is not None and constraints.active else None
        self.prior_evaluations = 0
        self.prior_elapsed = 0.
        self.cache_hits = 0
        self.pending = None
        self.bobyqa_state = None
        self.transition_state = None
        self.irc_state = None
        self.retain_trials = retain_trials
        self.workers = workers
        self.worker_backend = worker_backend
        self.pool = None
        self.worker_gpus = []
        if worker_backend == 'local' and workers > 1 and self.options.get('device') == 'gpu':
            from .geometry_workers import visible_gpus
            self.worker_gpus = visible_gpus(workers)
        self.parallel_pending = {}
        self.signature = signature or model_signature(mol, self.options)
        saved = {} if restart is None else restart['geometry_optimization']
        previous = saved.get('checkpoint', {}).get('cache_directories', [])
        self.disk_cache = ElectronicCache(output, self.signature, previous)
        if restart is not None:
            self.best = saved['checkpoint'].get('best_state') or {
                k: v for k, v in restart.items() if k != 'geometry_optimization'}
            self.best_coords = np.asarray(saved['checkpoint']['best_coordinates_bohr'], dtype=float)
            atoms = self.best['molecule']['atoms']
            if (self.best_coords.shape != (3 * len(self.symbols),)
                    or not np.isfinite(self.best_coords).all()
                    or not np.allclose(self.best_coords.reshape(-1, 3),
                                       np.asarray([a[1] for a in atoms]) / BOHR, atol=1e-9, rtol=0)):
                raise ValueError('Geometry restart coordinates do not match the saved best state')
            self.prior_evaluations = saved['energy_evaluations']
            self.prior_elapsed = saved['elapsed_seconds']
            self.history = list(saved['evaluation_history'])
            self.structures = list(saved['best_structure_history'])
            self.bobyqa_state = saved['checkpoint'].get('bobyqa_state')
            self.transition_state = saved['checkpoint'].get('transition_state')
            self.irc_state = saved['checkpoint'].get('irc_state')
            self.cache[self.best_coords.tobytes()] = self.best
            self.validate_result(self.best)
            if self.constraints is not None and not self.constraints.satisfied(self.best_coords):
                raise ValueError('Geometry restart best state violates the saved constraints')

    def feasible(self, coords):
        return self.constraints is None or self.constraints.satisfied(coords)

    def validate_result(self, result):
        energy = float(result['total_energy_hartree'])
        norm_error = abs(float(result['normalization_error']))
        gradient = float(result['physical_gradient_max_abs'])
        if (not np.isfinite([energy, norm_error, gradient]).all()
                or norm_error > max(self.options.get('epsilon', 1e-8), 1e-8)
                or gradient > 1.01e-6):
            raise RuntimeError('Electronic solve did not satisfy normalization/stationarity tolerances')
        if self.options.get('optimize_core'):
            core = result.get('core_optimization')
            if (not core or not core['converged']
                    or not np.isfinite(core['orbital_gradient_norm'])
                    or core['orbital_gradient_norm'] > self.options.get('core_gradient_tolerance', 1e-6)):
                raise RuntimeError('Core orbital solve did not satisfy convergence tolerances')

    def ensure_budget(self, count=1):
        if self.evaluations + count > self.max_evaluations:
            raise EvaluationLimit(f'Electronic evaluation budget ({self.max_evaluations}) exhausted')

    def recover_best(self, coords, result):
        # A process can be killed after writing a point but before updating
        # the main checkpoint. Replaying that point must retain its improvement.
        if self.retain_trials and self.feasible(coords) and (self.best is None or result['total_energy_hartree'] < self.best['total_energy_hartree']):
            self.best, self.best_coords = result, coords.copy()
            self.structures.append(dict(atoms=result['molecule']['atoms'],
                                        energy_hartree=result['total_energy_hartree']))
            self.save('running', 'Recovered cached best structure')

    def _lookup(self, coords, role):
        x = np.asarray(coords, dtype=float).ravel()
        if x.shape != (3 * len(self.symbols),) or not np.isfinite(x).all():
            raise ValueError('Invalid nuclear coordinates')
        feasible = self.feasible(x)
        if not feasible and role not in ('difference_plus', 'difference_minus'):
            raise CoordinateError('Trial geometry violates fixed geometry constraints')
        key = x.tobytes()
        if key in self.cache:
            self.cache.move_to_end(key)
            self.cache_hits += 1
            return x, feasible, self.cache[key]
        cached = self.disk_cache.load(x)
        if cached is not None:
            self.validate_result(cached)
            self.cache[key] = cached
            while len(self.cache) > 16:
                self.cache.popitem(last=False)
            self.cache_hits += 1
            self.recover_best(x, cached)
        return x, feasible, cached

    def _begin(self, x, feasible, role, *, parallel=False):
        self.ensure_budget()
        if self.max_seconds is not None and time.monotonic() - self.started >= self.max_seconds:
            raise GeometryTimeLimit(f'Geometry wall-time budget ({self.max_seconds:g} seconds) exhausted')
        coordinates = x.tolist()
        # Keep this decision across checkpoint restarts. A failed projected
        # solve counts against the budget just like any other electronic solve.
        target_core_retry = self._allow_core_retry(role) and self.options.get('optimize_core') and any(
            entry.get('retry_with_target_core') and entry['coordinates_bohr'] == coordinates
            for entry in self.history)
        options = dict(self.options, project_relaxable_core=False) if target_core_retry else self.options
        self.evaluations += 1
        start = time.monotonic()
        record = dict(evaluation=self.prior_evaluations + self.evaluations, role=role, success=False, feasible=feasible,
                      coordinates_bohr=coordinates)
        if target_core_retry:
            record['initialization_retry'] = 'target_core'
        if parallel:
            self.parallel_pending[record['evaluation']] = dict(record)
        else:
            self.pending = dict(record)
        self.save('running', 'Electronic evaluation in progress')
        if self.options.get('verbose'):
            print(f"Geometry electronic evaluation {record['evaluation']} started ({role})", flush=True)
        return options, record, start

    def _allow_core_retry(self, role):
        # A fresh target core on just one side can switch electronic branches.
        # Adaptive IRC retries the symmetric stencil from its center instead.
        return not (self.info.get('irc_difference_mode') == 'adaptive' and role == 'nuclear_difference')

    def _finish(self, x, record, start, receive, *, parallel=False):
        try:
            result = receive()
            if parallel:
                result, elapsed, pid, gpu, *hosts = result
                record.update(seconds=elapsed, worker_pid=pid)
                if gpu is not None:
                    record['worker_gpu'] = gpu
                if hosts:
                    record['worker_host'] = hosts[0]
            self.validate_result(result)
            energy = float(result['total_energy_hartree'])
            electronic_gradient = float(result['physical_gradient_max_abs'])
        except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
            record.update(message=str(exc), seconds=time.monotonic() - start)
            if getattr(exc, 'second_order_fallback_info', None) is not None:
                record['second_order_fallback'] = exc.second_order_fallback_info
            retry = (self._allow_core_retry(record['role']) and 'initialization_retry' not in record
                     and getattr(exc, 'retry_with_target_core', False))
            if retry:
                record['retry_with_target_core'] = True
            self.history.append(record)
            self._clear_pending(record, parallel)
            if retry:
                self.save('running', 'Projected-core solve failed; retrying from the target core')
                if self.options.get('verbose'):
                    print('Retrying electronic evaluation with the target geometry\'s initial core', flush=True)
                return None
            self.save('failed', str(exc))
            raise
        record.setdefault('seconds', time.monotonic() - start)
        record.update(success=True, energy_hartree=energy,
                      electronic_gradient_max_abs=electronic_gradient)
        if result.get('second_order_fallback', {}).get('enabled'):
            record['second_order_fallback'] = result['second_order_fallback']
        self.history.append(record)
        self._clear_pending(record, parallel)
        self.disk_cache.store(x, result)
        key = x.tobytes()
        self.cache[key] = result
        while len(self.cache) > 16:
            self.cache.popitem(last=False)
        if record['feasible'] and (self.best is None or (self.retain_trials and energy < self.best['total_energy_hartree'])):
            self.best, self.best_coords = result, x.copy()
            self.structures.append(dict(atoms=result['molecule']['atoms'], energy_hartree=energy))
        self.save('running', 'Optimization in progress')
        return result

    def _clear_pending(self, record, parallel):
        if parallel:
            self.parallel_pending.pop(record['evaluation'], None)
        else:
            self.pending = None

    def evaluate(self, coords, *, reference=None, role='trial'):
        x, feasible, cached = self._lookup(coords, role)
        if cached is not None:
            return cached
        seed = reference if reference is not None else self.best
        if seed is None:
            seed = self.initial_state
        parallel = bool(self.worker_gpus) or self.worker_backend == 'slurm'
        options, record, start = self._begin(x, feasible, role, parallel=parallel)
        atoms = x.reshape(-1, 3).tolist()
        if parallel:
            # The coordinator never initializes a competing CUDA allocator.
            receive = self._submit(atoms, seed, options).result
        else:
            receive = lambda: self.calculator(list(zip(self.symbols, atoms)), initial_json=seed, **options)
        result = self._finish(x, record, start, receive, parallel=parallel)
        return self.evaluate(x, reference=seed, role=role) if result is None else result

    def _submit(self, atoms, reference, options):
        if self.pool is None:
            if self.worker_backend == 'slurm':
                from .slurm_geometry_workers import SlurmGPUWorkers
                self.pool = SlurmGPUWorkers(self.workers, self.symbols, self.output.resolve().parent)
                self.info['worker_devices'] = self.pool.devices
            else:
                from .geometry_workers import CPUWorkers, GPUWorkers
                if self.worker_gpus:
                    self.pool = GPUWorkers(self.worker_gpus, self.calculator, self.symbols)
                else:
                    self.pool = CPUWorkers(self.workers, self.calculator, self.symbols)
        return self.pool.submit(atoms, reference, options)

    def displacement_energies(self, points, *, reference):
        """Yield ordered stencil energies; every point starts from the same center."""
        if self.workers == 1:
            for coords, role in points:
                yield self.evaluate(coords, reference=reference, role=role)['total_energy_hartree']
            return
        points = iter(points)
        while batch := list(islice(points, self.workers)):
            yield from self._displacement_batch(batch, reference)

    def _displacement_batch(self, batch, reference):
        energies = [None] * len(batch)
        jobs, scheduled, aliases = [], {}, {}
        failure = None
        for i, (coords, role) in enumerate(batch):
            try:
                x, feasible, cached = self._lookup(coords, role)
                if cached is not None:
                    energies[i] = cached['total_energy_hartree']
                    continue
                key = x.tobytes()
                if key in scheduled:
                    aliases[i] = scheduled[key]
                    continue
                options, record, start = self._begin(x, feasible, role, parallel=True)
                future = self._submit(x.reshape(-1, 3).tolist(), reference, options)
                jobs.append((i, x, record, start, future))
                scheduled[key] = i
            except Exception as exc:
                failure = exc
                break
        # Keep submission order for history and best-state selection. Even if
        # one point fails or no more budget remains, checkpoint successful peers.
        retries = []
        for i, x, record, start, future in jobs:
            try:
                result = self._finish(x, record, start, future.result, parallel=True)
                if result is None:
                    retries.append((i, x, record['role']))
                else:
                    energies[i] = result['total_energy_hartree']
            except Exception as exc:
                if failure is None:
                    failure = exc
        if failure is not None:
            raise failure
        for i, x, role in retries:
            energies[i] = self.evaluate(x, reference=reference, role=role)['total_energy_hartree']
        for i, original in aliases.items():
            energies[i] = energies[original]
        return energies

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool = None

    def accept(self, coords, result):
        """Retain a saddle-search iterate, including an uphill accepted step."""
        x = np.asarray(coords, dtype=float).ravel()
        if not self.feasible(x):
            raise CoordinateError('Accepted geometry violates constraints')
        self.validate_result(result)
        if self.best_coords is None or not np.array_equal(x, self.best_coords):
            self.structures.append(dict(atoms=result['molecule']['atoms'], energy_hartree=result['total_energy_hartree']))
        self.best, self.best_coords = result, x.copy()

    def snapshot(self, status, message, *, result=None):
        if result is None:
            result = self.best
        if result is None:
            return None
        result = dict(result)
        result['geometry_optimization'] = dict(
            self.info, status=status, converged=status == 'converged', message=message,
            energy_evaluations=self.prior_evaluations + self.evaluations,
            run_energy_evaluations=self.evaluations, previous_energy_evaluations=self.prior_evaluations,
            max_energy_evaluations=self.max_evaluations, cache_hits=self.cache_hits,
            elapsed_seconds=self.prior_elapsed + time.monotonic() - self.started,
            run_elapsed_seconds=time.monotonic() - self.started, evaluation_history=list(self.history),
            best_structure_history=list(self.structures), checkpoint=dict(
                version=1, model_signature=self.signature,
                best_coordinates_bohr=self.best_coords.tolist(),
                best_state=self.best,
                cache_directories=[str(p) for p in self.disk_cache.directories],
                pending_evaluation=self.pending,
                pending_parallel_evaluations=list(self.parallel_pending.values()),
                bobyqa_state=self.bobyqa_state,
                transition_state=self.transition_state))
        if self.irc_state is not None:
            result['geometry_optimization']['checkpoint']['irc_state'] = self.irc_state
        if self.provenance is not None:
            result['input_file'] = self.provenance
        if self.constraints is not None:
            coords = np.asarray([a[1] for a in result['molecule']['atoms']]).ravel() / BOHR
            result['geometry_optimization'].update(
                constraint_report=self.constraints.report(coords), constraint_error_max=self.constraints.error(coords))
        return result

    def save(self, status, message, *, result=None):
        snapshot = self.snapshot(status, message, result=result)
        if snapshot is not None and self.output is not None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(self.output, snapshot)
            xyz = self.output.with_name(self.output.stem + '_geometry.xyz')
            frames = []
            for structure in self.structures:
                atoms = structure['atoms']
                label = ('IRC energy' if self.info.get('method') == 'irc' else
                         'Best energy' if self.retain_trials else 'Accepted saddle energy')
                frames.extend([str(len(atoms)), f"{label} {structure['energy_hartree']:.12f} Eh"])
                frames.extend(f'{symbol} {x:.12f} {y:.12f} {z:.12f}' for symbol, (x, y, z) in atoms)
            xyz.write_text('\n'.join(frames) + '\n')
        return snapshot


def central_gradient(evaluator, coords, step, *, reference=None):
    """Central differences; every +h/-h pair uses the same center state.

    The cache can avoid repeated solves, but the preflight budget conservatively
    reserves 6N evaluations so an incomplete gradient is never returned.
    """
    x = np.asarray(coords, dtype=float).ravel()
    if not np.isfinite(step) or step <= 0:
        raise ValueError('difference step must be finite and positive')
    center = evaluator.evaluate(x, reference=reference, role='gradient_center')
    evaluator.ensure_budget(2 * x.size)
    def points():
        for i in range(x.size):
            plus, minus = x.copy(), x.copy()
            plus[i] += step
            minus[i] -= step
            yield plus, 'difference_plus'
            yield minus, 'difference_minus'

    energies = np.fromiter(evaluator.displacement_energies(points(), reference=center),
                           dtype=float, count=2 * x.size)
    gradient = (energies[::2] - energies[1::2]) / (2 * step)
    return center, gradient


def _quasi_newton(evaluator, chart, *, max_iterations, difference_step,
                  gradient_tolerance, energy_tolerance, step_tolerance,
                  trust_radius, max_radius, verbose):
    from geometric.engine import Engine
    from geometric.optimize import Optimizer
    from geometric.params import OptParams

    class NumericalEngine(Engine):
        def __init__(self):
            super().__init__(chart.molecule)
            self.last_coords, self.last_result, self.last_gradient = None, None, None

        def calc_new(self, coords, dirname):
            result, gradient = central_gradient(evaluator, coords, difference_step)
            self.last_coords = np.asarray(coords).copy()
            self.last_result, self.last_gradient = result, gradient.copy()
            if verbose:
                print(f"Geometry E={result['total_energy_hartree']:.12f} Eh "
                      f"RMS gradient={np.sqrt(np.mean(gradient**2)):.3e} Eh/Bohr "
                      f"evaluations={evaluator.evaluations}")
            return dict(energy=result['total_energy_hartree'], gradient=gradient.copy())

    engine = NumericalEngine()
    params = OptParams(
        maxiter=max_iterations, trust=trust_radius, tmax=max_radius, hessian='never',
        convergence_grms=gradient_tolerance, convergence_gmax=1.5 * gradient_tolerance,
        convergence_energy=energy_tolerance, convergence_drms=step_tolerance,
        convergence_dmax=1.5 * step_tolerance, subfrctor=0 if chart.constraints is not None else 2,
        enforce=1. if chart.constraints is not None else 0., verbose=0)
    with tempfile.TemporaryDirectory(prefix='scgvb-geometry-') as directory:
        optimizer = Optimizer(chart.reference.copy(), chart.molecule,
                              chart.optimizer_coordinates(), engine, directory, params, print_info=False)
        try:
            optimizer.optimizeGeometry()
        finally:
            evaluator.info['iterations'] = optimizer.Iteration
        # Optimizer subtracts net force/torque; retain the original numeric gradient
        # for an independent final convergence check and unit-explicit output.
        if engine.last_coords is not None and np.array_equal(engine.last_coords, optimizer.X):
            result, gradient = engine.last_result, engine.last_gradient
        else:
            result, gradient = central_gradient(evaluator, optimizer.X, difference_step)
        rms, largest = float(np.sqrt(np.mean(gradient**2))), float(np.max(np.abs(gradient)))
        evaluator.info.update(nuclear_gradient_hartree_per_bohr=gradient.reshape(-1, 3).tolist(),
                              nuclear_gradient_rms=rms, nuclear_gradient_max_abs=largest)
        if chart.constraints is not None:
            gradient = chart.constraints.projected_gradient(optimizer.X, gradient)
            rms, largest = float(np.sqrt(np.mean(gradient**2))), float(np.max(np.abs(gradient)))
            evaluator.info.update(projected_nuclear_gradient_hartree_per_bohr=gradient.reshape(-1, 3).tolist(),
                                  projected_nuclear_gradient_rms=rms, projected_nuclear_gradient_max_abs=largest)
            if not chart.constraints.satisfied(optimizer.X):
                return result, False, 'Fixed geometry constraints exceed tolerance'
        if rms > gradient_tolerance or largest > 1.5 * gradient_tolerance:
            return result, False, 'Free numerical nuclear gradient exceeds tolerance'
        return result, True, 'Energy, numerical gradient and displacement criteria satisfied'


def _bobyqa(evaluator, chart, *, max_iterations, trust_radius, max_radius, final_radius, bonds, verbose):
    import pybobyqa
    from scgvb.cli.molecule import build_molecule

    radius = max_radius / BOHR
    beginning, ending = trust_radius / BOHR, final_radius / BOHR
    scale = np.sqrt(len(evaluator.symbols))
    replay = evaluator.bobyqa_state
    if replay is not None:
        state = replay['chart']
        mol = build_molecule(list(zip(evaluator.symbols, np.asarray(state['reference_bohr']).reshape(-1, 3))),
                             basis=evaluator.options.get('basis', 'sto-3g'),
                             charge=evaluator.options.get('charge', 0),
                             multiplicity=evaluator.options.get('multiplicity', 1), unit='Bohr')
        chart = GeometryCoordinates(mol, state['coordinates'], bonds=bonds,
                                    symmetry_operations=state.get('symmetry_operations'), constraints=chart.constraints)
        chart.restore_state(state)
        radius, beginning = replay['radius_bohr'], replay['beginning_bohr']
        center = replay['reference_state']
        evaluator.validate_result(center)
        evaluator.cache[chart.reference.tobytes()] = center
    else:
        center = evaluator.evaluate(chart.reference, role='initial')
    for stage in range(max_iterations):
        evaluator.info.update(iterations=stage + 1, coordinate_chart=chart.metadata,
                              chart_cartesian_scale=float(scale))
        reference = center
        evaluator.bobyqa_state = dict(chart=chart.state(), reference_state=reference,
                                     radius_bohr=float(radius), beginning_bohr=float(beginning))
        evaluator.save('running', 'BOBYQA chart checkpointed')

        def objective(y):
            coords = chart.to_cartesian(np.asarray(y) * scale)
            result = evaluator.evaluate(coords, reference=reference, role='bobyqa')
            if verbose:
                print(f"Geometry E={result['total_energy_hartree']:.12f} Eh evaluations={evaluator.evaluations}")
            return result['total_energy_hartree']

        def project_ball(y):
            return y * min(1., radius / max(np.linalg.norm(y), 1e-30))

        try:
            solution = pybobyqa.solve(
                objective, np.zeros(chart.dimension), projections=[project_ball],
                npt=2 * chart.dimension + 1, rhobeg=min(beginning, radius * .5), rhoend=ending,
                # Replayed cached points are free electronic evaluations, but
                # still count against the library's function-call counter.
                maxfun=max(2 * chart.dimension + 2, evaluator.max_evaluations
                           + evaluator.disk_cache.count() + evaluator.prior_evaluations + 1),
                objfun_has_noise=False, user_params={'restarts.use_restarts': False,
                                                     'init.random_initial_directions': False},
                do_logging=False, print_progress=False)
        except CoordinateError as exc:
            radius *= .5
            evaluator.info['coordinate_restarts'] = evaluator.info.get('coordinate_restarts', 0) + 1
            if radius <= 2 * ending:
                return evaluator.best, False, f'Internal-coordinate conversion failed: {exc}'
        else:
            evaluator.info['optimizer_exit_flag'] = int(solution.flag)
            if solution.x is None:
                return evaluator.best, False, str(solution.msg)
            x = chart.to_cartesian(solution.x * scale)
            center = evaluator.evaluate(x, reference=reference, role='bobyqa_solution')
            on_boundary = np.linalg.norm(solution.x) >= .8 * radius
            if solution.flag == 0 and not on_boundary:
                return evaluator.best, True, str(solution.msg)
            if not on_boundary or center['total_energy_hartree'] >= reference['total_energy_hartree']:
                return evaluator.best, False, str(solution.msg)
        # Recenter outside the solve, so existing interpolation points are never
        # silently interpreted in a different coordinate basis. Also handles
        # nonlinear inverse failures without substituting a fictitious energy.
        center = evaluator.best
        mol = build_molecule(center['molecule']['atoms'], basis=evaluator.options.get('basis', 'sto-3g'),
                             charge=evaluator.options.get('charge', 0),
                             multiplicity=evaluator.options.get('multiplicity', 1), unit='Angstrom')
        chart = GeometryCoordinates(mol, chart.kind, bonds=bonds,
                                    symmetry_operations=chart.symmetry_operations, constraints=chart.constraints)
        evaluator.info['chart_restarts'] = evaluator.info.get('chart_restarts', 0) + 1
    return evaluator.best, False, 'Maximum number of BOBYQA coordinate charts reached'


def optimize_geometry(atom, *, calculation_options=None, method='quasi-newton', coordinates='auto',
                      bonds=None, max_iterations=100, max_evaluations=2000, difference_step=1e-3,
                      gradient_tolerance=3e-4, energy_tolerance=1e-6, step_tolerance=1.2e-3,
                      trust_radius=.1, max_radius=.3, final_radius=1e-4,
                      output=None, provenance=None, calculator=None,
                      symmetry_operations=None, restart_json=None, max_seconds=None,
                      freeze=None, set_values=None, constraint_tolerance=1e-7,
                      curvature_tolerance=1e-5, workers=1, irc_direction='forward', irc_step=.1,
                      worker_backend='local', calculator_id=None, irc_difference_mode='adaptive', irc_min_difference_step=None):
    """Return a calculation result plus ``geometry_optimization`` status/history.

    ``output`` is checkpointed after each successful electronic solve. Budget,
    convergence or electronic failures return the best valid state (the last
    accepted iterate for saddle searches) marked as nonconverged; if no valid
    state exists, the exception is propagated.
    BOBYQA convergence is a trust-radius criterion, not a force certification.
    ``max_iterations`` limits gradient-based steps or BOBYQA chart stages.
    ``workers`` sets the number of independent displacement processes.
    ``calculator_id`` can distinguish a custom calculator in restart/cache signatures.
    """
    options = {} if calculation_options is None else dict(calculation_options)
    validate_geometry_options(
        method=method, coordinates=coordinates, max_iterations=max_iterations,
        max_evaluations=max_evaluations, difference_step=difference_step,
        gradient_tolerance=gradient_tolerance, energy_tolerance=energy_tolerance,
        step_tolerance=step_tolerance, trust_radius=trust_radius,
        max_radius=max_radius, final_radius=final_radius,
        symmetry_operations=symmetry_operations, max_seconds=max_seconds,
        freeze=freeze, set_values=set_values, constraint_tolerance=constraint_tolerance,
        curvature_tolerance=curvature_tolerance, workers=workers,
        backend=options.get('backend', 'numpy'), device=options.get('device'),
        irc_direction=irc_direction, irc_step=irc_step, worker_backend=worker_backend,
        irc_difference_mode=irc_difference_mode, irc_min_difference_step=irc_min_difference_step)
    if method == 'bobyqa':
        try:
            import pybobyqa  # noqa: F401; fail before expensive electronic solves
        except ImportError as exc:
            raise ImportError('BOBYQA requires Py-BOBYQA; install scgvb[geometry]') from exc
    try:
        from geometric.errors import Error as GeometricError, GeomOptNotConvergedError
    except ImportError as exc:
        raise ImportError('Geometry optimization requires geometric; install scgvb[geometry]') from exc
    from scgvb.cli.molecule import build_molecule
    if output is not None and isinstance(options.get('initial_json'), (str, Path)):
        if Path(output).resolve() == Path(options['initial_json']).resolve():
            raise ValueError('Restart source and geometry output must be different files')
    mol = build_molecule(atom, basis=options.get('basis', 'sto-3g'), charge=options.get('charge', 0),
                         multiplicity=options.get('multiplicity', 1), unit=options.get('unit', 'Angstrom'))
    signature_options = options if calculator_id is None else dict(options, calculator_id=calculator_id)
    signature = model_signature(mol, signature_options)
    restart = None
    if restart_json is not None:
        restart = json.loads(Path(restart_json).read_text())
        saved = restart.get('geometry_optimization', {})
        checkpoint = saved.get('checkpoint', {})
        if checkpoint.get('version') != 1 or checkpoint.get('model_signature') != signature:
            raise ValueError('Geometry restart has incompatible electronic settings or checkpoint version')
        if (saved['method'] != method or saved['coordinates_requested'] != coordinates
                or saved.get('symmetry_operations') != symmetry_operations
                or saved.get('requested_bonds') != bonds
                or saved.get('freeze_requested', []) != list(freeze or [])
                or saved.get('set_requested', []) != list(set_values or [])
                or saved.get('constraint_tolerance', 1e-7) != constraint_tolerance
                or saved['trust_radius_angstrom'] != trust_radius
                or saved['max_radius_angstrom'] != max_radius):
            raise ValueError('Geometry restart has incompatible coordinate or BOBYQA chart settings')
        if method == 'transition-state' and (
                saved['difference_step_bohr'] != difference_step
                or saved['curvature_tolerance_hartree_per_bohr2'] != curvature_tolerance):
            raise ValueError('Transition-state restart has incompatible numerical derivative settings')
        if method != 'irc':
            best = checkpoint['best_state']
            mol = build_molecule(best['molecule']['atoms'], basis=options.get('basis', 'sto-3g'),
                                 charge=options.get('charge', 0), multiplicity=options.get('multiplicity', 1),
                                 unit='Angstrom')
        if method == 'transition-state' and checkpoint.get('transition_state'):
            original = checkpoint['transition_state']['chart']['reference_bohr']
            symbols = [a[0] for a in best['molecule']['atoms']]
            mol = build_molecule(list(zip(symbols, np.asarray(original).reshape(-1, 3).tolist())),
                                 basis=options.get('basis', 'sto-3g'), charge=options.get('charge', 0),
                                 multiplicity=options.get('multiplicity', 1), unit='Bohr')
    from .constraints import prepare_constraints
    mol, limits = prepare_constraints(
        mol, freeze=freeze, set_values=set_values, tolerance=constraint_tolerance,
        coordinates=coordinates, symmetry_operations=symmetry_operations,
        state=None if restart is None else saved.get('constraints', []))
    chart_coordinates = 'cartesian' if method in ('transition-state', 'irc') and coordinates == 'auto' else coordinates
    chart = GeometryCoordinates(mol, chart_coordinates, bonds=bonds, symmetry_operations=symmetry_operations,
                                constraints=limits)
    evaluator = GeometryEvaluator(mol, options, max_evaluations, calculator=calculator,
                                  output=output, provenance=provenance, signature=signature,
                                  restart=restart, max_seconds=max_seconds, constraints=limits,
                                  retain_trials=method not in ('transition-state', 'irc'), workers=workers,
                                  worker_backend=worker_backend)
    evaluator.info = dict(
        method=method, coordinate_chart=chart.metadata, max_iterations=max_iterations, workers=workers,
        worker_gpus=evaluator.worker_gpus, worker_backend=worker_backend,
        coordinates_requested=coordinates, symmetry_operations=symmetry_operations, requested_bonds=bonds,
        freeze_requested=list(freeze or []), set_requested=list(set_values or []),
        constraints=limits.entries, constraint_tolerance=constraint_tolerance,
        difference_step_bohr=difference_step, gradient_tolerance_hartree_per_bohr=gradient_tolerance,
        energy_tolerance_hartree=energy_tolerance, step_tolerance_angstrom=step_tolerance,
        trust_radius_angstrom=trust_radius, max_radius_angstrom=max_radius,
        final_radius_angstrom=final_radius,
        max_seconds=max_seconds, restarted_from=None if restart_json is None else str(Path(restart_json).resolve()),
        restart_strategy='replay cached chart evaluations and rebuild interpolation',
        convergence_criterion=('internal_trust_radius' if method == 'bobyqa' else
                               'energy_projected_gradient_displacement' if limits.active else 'energy_gradient_displacement'))
    try:
        if method == 'transition-state':
            from .transition_state import optimize_saddle
            evaluator.info.update(curvature_tolerance_hartree_per_bohr2=curvature_tolerance,
                                  convergence_criterion='nuclear_gradient_step_energy_and_exact_index_one',
                                  restart_strategy='restore accepted saddle iterate and reuse cached derivatives',
                                  trajectory_selection='accepted_saddle_iterates')
            result, converged, message = optimize_saddle(
                evaluator, chart, max_iterations=max_iterations, difference_step=difference_step,
                gradient_tolerance=gradient_tolerance, energy_tolerance=energy_tolerance,
                step_tolerance=step_tolerance, trust_radius=trust_radius, max_radius=max_radius,
                final_radius=final_radius, curvature_tolerance=curvature_tolerance)
        elif method == 'irc':
            from .irc import follow_irc
            result, converged, message = follow_irc(
                evaluator, chart, mol, direction=irc_direction, step=irc_step,
                difference_mode=irc_difference_mode, min_difference_step=irc_min_difference_step,
                difference_step=difference_step, gradient_tolerance=gradient_tolerance,
                curvature_tolerance=curvature_tolerance, max_iterations=max_iterations)
        elif chart.dimension == 0:
            result = evaluator.evaluate(chart.reference, role='all_fixed')
            converged, message = True, 'All independent geometry degrees of freedom are fixed'
            evaluator.info['iterations'] = 0
            evaluator.info['convergence_criterion'] = 'no_free_variables'
        elif method == 'bobyqa':
            result, converged, message = _bobyqa(
                evaluator, chart, max_iterations=max_iterations, trust_radius=trust_radius,
                max_radius=max_radius, final_radius=final_radius, bonds=bonds, verbose=options.get('verbose', 0))
        else:
            result, converged, message = _quasi_newton(
                evaluator, chart, max_iterations=max_iterations, difference_step=difference_step,
                gradient_tolerance=gradient_tolerance, energy_tolerance=energy_tolerance,
                step_tolerance=step_tolerance, trust_radius=trust_radius, max_radius=max_radius,
                verbose=options.get('verbose', 0))
        status = 'converged' if converged else 'not_converged'
    except EvaluationLimit as exc:
        result, status, message = evaluator.best, 'evaluation_limit', str(exc)
    except GeometryTimeLimit as exc:
        result, status, message = evaluator.best, 'time_limit', str(exc)
    except GeomOptNotConvergedError as exc:
        result, status, message = evaluator.best, 'not_converged', str(exc)
    except (ValueError, RuntimeError, FloatingPointError, GeometricError) as exc:
        if evaluator.best is None:
            raise
        result, status, message = evaluator.best, 'failed', str(exc)
    except KeyboardInterrupt:
        evaluator.save('interrupted', 'Interrupted; best converged electronic state retained')
        raise
    finally:
        evaluator.close()
    return evaluator.save(status, message, result=result)
