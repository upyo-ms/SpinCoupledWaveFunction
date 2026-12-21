"""Retry stalled anti-E2 SCGVB solves on the original electronic model."""

from functools import partial
import signal
from unittest.mock import patch

import numpy as np

from scgvb.cli.molecule import calculate, main
from scgvb.optimization import convergence, geometry


ORBITALS = ['1 2py A', '2 2py A', '3 2py A', '4 3py A', '7 1s A']
optimize_electronic = convergence.optimize_electronic


def optimize_with_retry(system, C, Cs, **options):
    try:
        return optimize_electronic(system, C, Cs, joint_correction_on_retry=True, **options)
    except convergence.ElectronicConvergenceError as error:
        first = getattr(error, 'second_order_fallback_info', {}) or {}
        method = options['optimizer_options']['optimization_method']
        if method != 'alternating' or not str(error).startswith('Alternating optimization'):
            raise
        C, Cs, source = convergence.restart_candidate(system, C, Cs, error)
        optimizer = dict(options['optimizer_options'], optimization_method='simultaneous',
                         orbital_update='bfgs', spin_solver='canonical',
                         joint_correction=False, orbital_micro_iterations=0, max_inner_iterations=160)
        print(f'Anti-E2 electronic retry: simultaneous solver from {source}', flush=True)
        try:
            result, second_order, info = optimize_electronic(
                system, C, Cs, **dict(options, second_order=True, optimizer_options=optimizer))
        except convergence.ElectronicConvergenceError as retry_error:
            retry_error.second_order_fallback_info = dict(
                enabled=True, triggered=True, status='failed', retry_optimizer='simultaneous',
                alternating_error=str(error), restart_source=source, retry_error=str(retry_error),
                first_order_error=first.get('first_order_error'))
            raise
        info.update(triggered=True, status='converged',
                    retry_optimizer='simultaneous', alternating_error=str(error), restart_source=source,
                    first_order_error=first.get('first_order_error'))
        return result, second_order, info


def optimize_with_adaptive_metric(system, C, Cs, **options):
    """Retry the alternate solver before expanding the metric subspace."""
    optimizer = dict(options['optimizer_options'], second_order_metric_retry=False)
    baseline = dict(options, optimizer_options=optimizer)
    try:
        return optimize_with_retry(system, C, Cs, **baseline)
    except convergence.ElectronicConvergenceError as error:
        C, Cs, source = convergence.restart_candidate(system, C, Cs, error)
        print(f'Anti-E2 metric retry from {source}', flush=True)
        # Keep the second-order stage when expanding the metric for this seed.
        first = getattr(error, 'second_order_fallback_info', {}) or {}
        optimizer['second_order_metric_retry'] = True
        if not baseline['second_order']:
            optimizer['joint_correction'] = True
            baseline['second_order'] = True
        result, second_order, info = optimize_electronic(system, C, Cs, **baseline)
        info.update(triggered=True, status='converged',
                    before_metric_retry_error=str(error), restart_source=source,
                    first_order_error=first.get('first_order_error'))
        return result, second_order, info


def solve(atom, options):
    with patch.object(convergence, 'optimize_electronic', optimize_with_adaptive_metric):
        result = calculate(atom, **options)
    info = result['second_order_fallback']
    calc = result['calculation']
    info['final_second_order'] = calc['second_order']
    if info.get('retry_optimizer') == 'simultaneous':
        calc['joint_correction'] = False
    elif not calc['second_order_requested']:
        calc['joint_correction'] = calc['second_order']
    return result


def calculate_with_retry(atom, *, accepted_seed=None, retry_device=True, **options):
    if (options.get('active_space') != 'ao' or options.get('orbitals') != ORBITALS
            or options.get('ao_electrons') != 6 or options.get('ao_threshold') != 0.50
            or options.get('multiplicity') != 1 or options.get('optimize_core')
            or not options.get('second_order_fallback')):
        raise ValueError('Electronic retry is restricted to the anti-E2 six-electron model')
    if not options.get('second_order') and (
            options.get('joint_correction') or options.get('optimization_method') != 'alternating'
            or options.get('spin_solver') != 'projected'):
        raise ValueError('First-order anti-E2 startup requires alternating optimization, '
                         'projected spin and no initial joint correction')
    try:
        return solve(atom, options)
    except convergence.ElectronicConvergenceError as original:
        first_error = str(original)
        if accepted_seed is None and (options.get('device') != 'gpu' or not retry_device):
            raise

    attempts = []
    if accepted_seed is not None:
        attempts.append(('last_accepted_irc_point', 'last_accepted_irc_point',
                         dict(options, initial_json=accepted_seed)))
    if options.get('device') == 'gpu' and retry_device:
        attempts.append(('cpu_original', 'original_reference', dict(options, device='cpu')))
        if accepted_seed is not None:
            attempts.append(('cpu_accepted', 'last_accepted_irc_point',
                             dict(options, device='cpu', initial_json=accepted_seed)))

    messages = []
    for method, seed_source, trial in attempts:
        print(f'Anti-E2 electronic retry: {method}', flush=True)
        try:
            result = solve(atom, trial)
        except convergence.ElectronicConvergenceError as error:
            messages.append(f'{method}: {error}')
        else:
            info = result['second_order_fallback']
            info.update(triggered=True, status='converged', seed_device_retry=method,
                        previous_electronic_error=first_error, seed_source=seed_source,
                        earlier_retry_errors=messages)
            return result
    raise convergence.ElectronicConvergenceError(f'{first_error}; {"; ".join(messages)}')


class GeometryEvaluator(geometry.GeometryEvaluator):
    def _submit(self, atoms, reference, options):
        if self.best is not None and reference is not self.best:
            keys = ('molecule', 'orbital_coefficients', 'spin_coefficients', 'spin_branch_diagrams',
                    'inactive_orbital_coefficients', 'optimization_basis_coefficients', 'active_space')
            options = dict(options, accepted_seed={key: self.best[key] for key in keys})
        return super()._submit(atoms, reference, options)

    def _displacement_batch(self, batch, reference):
        try:
            return super()._displacement_batch(batch, reference)
        except convergence.ElectronicConvergenceError:
            if len(batch) % 2 or any(role != 'nuclear_difference' for _, role in batch):
                raise
            center = np.asarray([coords for _, coords in reference['molecule']['atoms']]).ravel() / geometry.BOHR
            targets = np.asarray([coords for coords, _ in batch])
            if not np.allclose(.5*(targets[::2] + targets[1::2]), center, atol=1e-9, rtol=0):
                raise
            # The original batch has already checkpointed any successful peers.
            states = [self._lookup(coords, role)[2] for coords, role in batch]
            for index, (coords, role) in enumerate(batch):
                if states[index] is not None:
                    continue
                seed = states[index ^ 1]
                if seed is None:
                    raise
                print('Anti-E2 nuclear difference retry: opposite displacement', flush=True)
                states[index] = self.evaluate(coords, reference=seed, role=role)
            return [state['total_energy_hartree'] for state in states]


def interrupt(signum, frame):
    print(f'Received signal {signum}; retaining completed geometry evaluations.', flush=True)
    raise KeyboardInterrupt


if __name__ == '__main__':
    # Import by name so the spawned workers can unpickle this callable.
    from scgvb.benchmarks.f_chloroethane_anti_e2 import calculate_with_retry

    geometry.GeometryEvaluator = GeometryEvaluator
    geometry.optimize_geometry = partial(
        geometry.optimize_geometry, calculator=calculate_with_retry, calculator_id='f_chloroethane_anti_e2')
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, 'SIGUSR1'):
        signal.signal(signal.SIGUSR1, interrupt)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
