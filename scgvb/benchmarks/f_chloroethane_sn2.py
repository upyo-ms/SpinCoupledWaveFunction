"""Keep the studied SN2 IRC space at two occupied and one virtual AO-projected modes."""

import functools
import signal
import sys
from unittest.mock import patch

import numpy as np

from scgvb.cli.molecule import calculate, main
from scgvb.orbitals import ao_space


TARGETS = ['1 2pz A', '2 2pz A', '4 3pz A']
select_ao_space = ao_space.select_ao_space


def select_four_electrons(mf, target_data, expected_electrons, threshold):
    if expected_electrons != 4 or threshold != 0.40 or set(target_data[0]) != {'A'}:
        raise ValueError('Fixed-rank SN2 selection requires the validated four-electron AO model')

    # Inspect the same occupied and virtual projection eigenspaces as the
    # regular selector. Preserve its result wherever it already has the target rank.
    selected = select_ao_space(mf, target_data, None, threshold)
    metadata = selected[-1]
    if (selected[2], selected[0].shape[1]) == (4, 3):
        metadata['ao_expected_electrons'] = expected_electrons
        return selected

    weights = metadata['ao_projection_eigenvalues']
    occupied = weights['A_occupied']
    virtual = weights['A_virtual']
    if len(occupied) < 3 or len(virtual) < 2:
        raise ValueError('Insufficient occupied or virtual modes for fixed-rank SN2 selection')
    occupied_gap = occupied[-2] - occupied[-3]
    virtual_gap = virtual[-1] - virtual[-2]
    if min(occupied_gap, virtual_gap) <= 1e-8:
        raise ValueError(f'SN2 four-electron AO subspace is unresolved: '
                         f'occupied gap={occupied_gap:.12g}, virtual gap={virtual_gap:.12g}')

    # Select each sector at a point inside its own gap. A single threshold
    # can cease to separate both sectors even when each rank is unambiguous.
    occupied_cut = (occupied[-2] + occupied[-3]) / 2
    virtual_cut = (virtual[-1] + virtual[-2]) / 2
    occupied_selection = select_ao_space(mf, target_data, expected_electrons, occupied_cut)
    virtual_selection = select_ao_space(mf, target_data, None, virtual_cut)
    occupied_basis = occupied_selection[0][:, occupied_selection[3] == 2]
    virtual_basis = virtual_selection[0][:, virtual_selection[3] == 0]
    if (occupied_basis.shape[1], virtual_basis.shape[1]) != (2, 1):
        raise ValueError('SN2 fixed-rank AO selection did not produce two occupied and one virtual modes')
    metadata['ao_expected_electrons'] = expected_electrons
    metadata['ao_fixed_rank_selection'] = dict(occupied_threshold=occupied_cut, virtual_threshold=virtual_cut,
                                              occupied_gap=occupied_gap, virtual_gap=virtual_gap)
    print(f'SN2 fixed-rank AO selection: occupied gap={occupied_gap:.8f}, '
          f'virtual gap={virtual_gap:.8f}, electrons=4, basis_dimension=3', file=sys.stderr, flush=True)
    return np.column_stack((occupied_basis, virtual_basis)), occupied_selection[1], 4, np.array([2., 2., 0.]), metadata


def calculate_fixed_rank(atom, **options):
    if (options.get('active_space') != 'ao' or options.get('orbitals') != TARGETS
            or options.get('ao_electrons') != 4 or options.get('ao_threshold') != 0.40
            or options.get('optimize_core') or options.get('multiplicity') != 1):
        raise ValueError('Fixed-rank SN2 driver is restricted to the verified singlet AO model')
    with patch.object(ao_space, 'select_ao_space', select_four_electrons):
        return calculate(atom, **options)


def interrupt(signum, frame):
    print(f'Received signal {signum}; retaining completed geometry evaluations.', flush=True)
    raise KeyboardInterrupt


if __name__ == '__main__':
    # Import by name so the spawned workers can unpickle this callable.
    from scgvb.benchmarks.f_chloroethane_sn2 import calculate_fixed_rank
    from scgvb.optimization import geometry

    geometry.optimize_geometry = functools.partial(
        geometry.optimize_geometry, calculator=calculate_fixed_rank, calculator_id='f_chloroethane_sn2')
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, 'SIGUSR1'):
        signal.signal(signal.SIGUSR1, interrupt)
    try:
        with patch.object(ao_space, 'select_ao_space', select_four_electrons):
            raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
