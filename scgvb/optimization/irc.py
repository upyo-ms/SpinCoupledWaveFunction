"""Mass-weighted steepest-descent paths from a saved SCGVB saddle."""
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from .convergence import ElectronicConvergenceError
from .coordinates import BOHR
from .transition_state import bofill_update, central_stencil


def read_irc_start(mol, chart, source, options, curvature_tolerance):
    """Validate the saved saddle and express its Hessian in the IRC chart."""
    if source is None:
        raise ValueError('IRC requires a converged transition-state result via initial_json')
    result = source if isinstance(source, Mapping) else json.loads(Path(source).read_text())
    geom = result.get('geometry_optimization', {})
    if geom.get('method') != 'transition-state' or not geom.get('converged') or not geom.get('hessian_exact'):
        raise ValueError('IRC requires a converged transition state with a final numerical Hessian')
    spec = result.get('molecule', {})
    atoms = spec.get('atoms', [])
    coordinates = np.asarray([position for _, position in atoms], dtype=float)
    if spec.get('coordinate_unit') == 'Angstrom':
        coordinates /= BOHR
    elif spec.get('coordinate_unit') != 'Bohr':
        raise ValueError('IRC source has an unknown coordinate unit')
    if ([symbol for symbol, _ in atoms] != [mol.atom_symbol(i) for i in range(mol.natm)]
            or coordinates.shape != (mol.natm, 3)
            or not np.allclose(coordinates.ravel(), chart.reference, atol=1e-9, rtol=0)
            or str(spec.get('basis')).lower() != str(mol.basis).lower()
            or spec.get('charge') != mol.charge or spec.get('multiplicity') != mol.spin + 1):
        raise ValueError('IRC geometry, atoms, basis, charge and multiplicity must match the saved TS')
    core = result.get('core_optimization')
    if bool(core) != bool(options.get('optimize_core')) or (core and not core.get('converged')):
        raise ValueError('IRC core relaxation setting must match the saved TS')
    _validate_electronic_model(mol, result, options)
    saved_chart = (geom.get('checkpoint', {}).get('transition_state') or {}).get('chart') or {}
    basis = np.asarray(saved_chart.get('cartesian_basis'), dtype=float)
    hessian = np.asarray(geom.get('chart_hessian_hartree_per_bohr2'), dtype=float)
    dimension = chart.dimension
    if (dimension == 0 or basis.shape != (3 * mol.natm, dimension) or hessian.shape != (dimension, dimension)
            or not np.isfinite(basis).all() or not np.isfinite(hessian).all()
            or not np.allclose(hessian, hessian.T, atol=1e-10, rtol=0)):
        raise ValueError('IRC Hessian and coordinate subspace must match the saved TS')
    values = np.linalg.eigvalsh(hessian)
    if values[0] >= -curvature_tolerance or np.any(values[1:] <= curvature_tolerance):
        raise ValueError('IRC requires exactly one resolved negative curvature at the TS')
    overlap = chart.cartesian_basis.T @ basis
    # The TS chart was built before optimization. Re-express the Hessian in
    # the vibrational complement at the saddle by removing rigid motions.
    if (saved_chart.get('symmetry_operations') != chart.symmetry_operations
            or np.linalg.svd(overlap, compute_uv=False)[-1] < .5):
        raise ValueError('IRC coordinate subspace must match the saved TS')
    inverse = np.linalg.inv(overlap)
    return result, inverse.T @ hessian @ inverse


def _validate_electronic_model(mol, result, options):
    saved = result.get('calculation', {})
    if saved.get('energy_evaluation', options.get('energy_evaluation')) != options.get('energy_evaluation'):
        raise ValueError('IRC energy evaluator must match the saved TS')
    space = result.get('active_space', {})
    selection = options.get('active_space', 'full')
    inactive = options.get('inactive_mos')
    active = options.get('active_mos')
    frozen_count = options.get('frozen_core', 0)
    if selection == 'full' and (frozen_count or inactive is not None or active is not None):
        selection = 'manual'
    matches = space.get('selection', selection) == selection
    if matches and selection == 'manual':
        inactive = list(range(frozen_count)) if inactive is None else list(inactive)
        active = [i for i in range(mol.nao_nr()) if i not in inactive] if active is None else list(active)
        matches = (inactive == space.get('inactive_mos_zero_based') and active == space.get('active_mos_zero_based'))
    elif matches and selection == 'ao':
        from scgvb.orbitals.ao_space import ao_targets
        _, assignments = ao_targets(mol, options.get('orbitals'))
        key = lambda assignment: (assignment['atom'], assignment['orbital'], assignment['role'])
        matches = (sorted(assignments, key=key) == sorted(space['ao_assignments'], key=key)
                   and options.get('ao_threshold', .2) == space.get('ao_projection_threshold')
                   and options.get('ao_electrons') in (None, space.get('active_electrons')))
    elif matches and selection == 'pi':
        matches = (options.get('pi_normal_mode', 'global') == space.get('pi_normal_mode')
                   and options.get('pi_electrons') in (None, space.get('active_electrons')))
    if not matches:
        raise ValueError('IRC active-space selection must match the saved TS')


def _mass_metric(xyz, basis, masses):
    """Pull back the mass metric after removing rigid motion at xyz."""
    root = np.sqrt(masses)
    center = np.average(xyz, weights=masses[::3], axis=0)
    axes = np.eye(3)
    rigid = np.column_stack([np.tile(axis, len(xyz)) for axis in axes]
                            + [np.cross(axis, xyz-center).ravel() for axis in axes])
    left, singular, _ = np.linalg.svd(root[:, None] * rigid, full_matrices=False)
    rigid = left[:, singular > singular[0]*1e-10]
    weighted = root[:, None] * basis
    weighted -= rigid @ (rigid.T @ weighted)
    return weighted.T @ weighted


def _quadratic_ball_step(hessian, gradient, radius, forward):
    """Minimize a local quadratic in the ball around the IRC pivot."""
    values, vectors = eigh(hessian)
    projected = vectors.T @ gradient
    if values[0] > 0:
        unconstrained = -projected / values
        if np.linalg.norm(unconstrained) < radius:
            return vectors @ unconstrained
    lower = max(0., -values[0])
    denominators = values + lower
    regular = denominators > 1e-14 * max(1., abs(values[-1]))
    at_pole = np.divide(-projected, denominators, out=np.zeros_like(projected), where=regular)
    if (np.linalg.norm(projected[~regular]) <= 1e-14 * max(1., np.linalg.norm(projected))
            and np.linalg.norm(at_pole) <= radius):
        if lower > 0:
            subspace = vectors[:, ~regular]
            direction = subspace.T @ forward
            if not np.any(direction):
                direction[0] = 1.
            remainder = np.sqrt(max(0., radius**2 - at_pole @ at_pole))
            at_pole[~regular] = remainder * direction / np.linalg.norm(direction)
        return vectors @ at_pole

    def residual(shift):
        # The open lower bound can coincide with a pole in floating point.
        with np.errstate(divide='ignore', invalid='ignore'):
            terms = np.divide(projected, values + shift, out=np.zeros_like(projected), where=projected != 0)
        return np.linalg.norm(terms) - radius

    upper = lower + np.linalg.norm(projected)/radius + 1.
    shift = brentq(residual, lower, upper, xtol=1e-15)
    return vectors @ np.divide(-projected, values + shift, out=np.zeros_like(projected), where=projected != 0)


def _model_agreement(hessian, gradient, displacement, gradient_change, energy_change, transform):
    """Compare the accepted step with the model *before* any corrector updates."""
    predicted_change = hessian @ displacement
    predicted_energy = float(displacement @ (gradient + .5 * predicted_change))
    residual = np.linalg.norm(transform.T @ (gradient_change - predicted_change))
    scale = (np.linalg.norm(transform.T @ gradient) +
             np.linalg.norm(transform.T @ (gradient + gradient_change)) +
             np.linalg.norm(transform.T @ gradient_change))
    error = float(residual / max(scale, 1e-15))
    ratio = float(energy_change / predicted_energy) if predicted_energy < -1e-14 else None
    return dict(predicted_delta_hartree=predicted_energy, energy_ratio=ratio,
                gradient_prediction_error=error,
                reliable=ratio is not None and .5 <= ratio <= 1.5 and error <= .25)


def _step_limit(hessian, gradient, requested, minimum, trusted):
    """Cap an IRC step near a minimum in the local mass-orthonormal frame."""
    values, vectors = eigh(hessian)
    info = dict(hessian_eigenvalues=values.tolist(),
                newton_distance=None, newton_limited=False)
    # A soft or negative mode makes inversion unsafe even if the preceding
    # energy change agreed with the model. Keep the regular pivot in that case.
    if values[0] <= max(1e-10, 1e-8 * values[-1]):
        return requested, info
    newton = -vectors @ ((vectors.T @ gradient) / values)
    distance = float(np.linalg.norm(newton))
    info['newton_distance'] = distance
    if trusted and -gradient @ newton >= .8 * np.linalg.norm(gradient) * distance:
        limited = min(requested, max(minimum, .8 * distance))
        info['newton_limited'] = limited < requested
        return limited, info
    return requested, info


class _InconsistentStencil(Exception):
    """One or more curvature components changed discontinuously."""


class _ResolutionLimit(Exception):
    """A trial is closer than the smallest permitted difference displacement."""


def _difference_spacing(distance, maximum, minimum):
    """Both the Cartesian chord and the orthonormal chart spacing are in Bohr."""
    if minimum is None:
        return maximum
    if distance < minimum:
        raise _ResolutionLimit(f'IRC Cartesian displacement {distance:.8g} Bohr is below the '
                               f'difference floor {minimum:.8g} Bohr. Endpoint not verified.')
    return max(minimum, min(maximum, distance / 3))


def _next_difference_step(maximum, current, previous):
    """Grow the spacing only after two clean accepted steps at the same width."""
    h = current['difference_step_bohr']
    stable = (current.get('agreement', {}).get('reliable', False)
              and len(current.get('corrector_attempts', ())) == 1
              and not current.get('electronic_retry')
              and not any('reason' in probe for probe in current['stencils']))
    if not stable or h >= maximum:
        return h, 0
    if previous.get('difference_stable_steps') == 1 and previous.get('difference_step_bohr') == h:
        return min(maximum, 1.25 * h), 0
    return h, 1


def _checked_stencil(evaluator, chart, x, center, h, previous, scale, record, adaptive):
    """Reject spikes as pairs arrive, before the gradient can update the model."""
    change = None

    def check_pair(index, curvature):
        nonlocal change
        if previous is None:
            return
        relative = float(abs(curvature - previous[index]) / scale)
        change = max(change or 0., relative)
        if adaptive and relative > 8.:
            record.update(direction_index=index, relative_change=relative)
            raise _InconsistentStencil

    result = central_stencil(evaluator, chart, x, h, center, check_pair=check_pair)
    record['relative_change'] = change
    if change is not None and change > 8.:
        raise _InconsistentStencil
    return result


def _record_stencil(control, record):
    control['stencils'].append(record)
    if record.get('reason') == 'inconsistent_stencil':
        control['inconsistent_stencils'] += 1
    control['max_stencil_change'] = max(control['max_stencil_change'], record.get('relative_change') or 0.)


_RADIAL_COSINE = .995
_MAX_TRIALS = 6


def _continue_corrector(errors, can_shrink):
    """Decide whether to spend another gradient at this pivot after a failed trial.

    Errors are chord lengths between unit force and radius, divided by the
    chord at the acceptance angle. An interior point has no angular test.
    """
    n = len(errors)
    if n >= _MAX_TRIALS:
        return False
    if n < 3 or any(e is None for e in errors[-3:]):
        return n < 4
    a, b, c = errors[-3:]
    if n == 3:
        # A single poor update can recover. Require three large errors and
        # less than 10% net improvement before dropping the fourth trial.
        return not (can_shrink and min(a, b, c) > 3 and c >= .9 * max(a, b))
    # Extrapolate the geometric rate over the last two corrections. With
    # one trial left, use only the latest rate. Never extend a stalled fit.
    if not (a > b > c and c <= 2.5):
        return False
    return c*c <= (a if n == 4 else b)


def _next_irc_step(size, maximum, current, previous):
    """Recover gradually when a reduced step repeatedly needs one correction."""
    if current['corrections'] == 0:
        return min(maximum, 1.5*size)

    def stable(record):
        return (record.get('accepted_step') == size == record.get('requested_step')
                and record.get('corrections') == 1
                and record.get('agreement', {}).get('reliable', False))

    if size < maximum and stable(current) and stable(previous):
        return min(maximum, 1.25*size)
    return size


def follow_irc(evaluator, chart, mol, *, direction, step, difference_step,
               gradient_tolerance, curvature_tolerance, max_iterations,
               difference_mode='adaptive', min_difference_step=None):
    """Follow one branch using a Gonzalez–Schlegel half-step pivot.

    The local affine chart removes rigid motions using the mass metric at
    each geometry. A quadratic model predicts a point whose gradient is
    radial about the pivot. Real gradients verify and correct the prediction.
    """
    source, hessian = read_irc_start(mol, chart, evaluator.initial_state,
                                   evaluator.options, curvature_tolerance)
    initial_scale = float(np.max(np.abs(np.diag(hessian))))
    adaptive = difference_mode == 'adaptive'
    if adaptive and min_difference_step is None:
        # Leave room for reduction even with the CLI's 0.001 Bohr maximum.
        min_difference_step = min(.001, difference_step / 5)
    source_digest = hashlib.sha256(json.dumps(source, sort_keys=True, allow_nan=False).encode()).hexdigest()
    settings = dict(source_sha256=source_digest, direction=direction, max_step_bohr_sqrt_amu=step,
                    difference_step_bohr=difference_step, gradient_tolerance=gradient_tolerance,
                    curvature_tolerance=curvature_tolerance)
    if adaptive:
        settings.update(irc_difference_mode=difference_mode, irc_min_difference_step_bohr=min_difference_step)
    state = evaluator.irc_state
    if evaluator.best is not None:
        if state is None or state.get('settings') != settings:
            raise ValueError('IRC checkpoint has incompatible source, direction or integration settings')
        chart.restore_state(state['chart'])
    masses = np.repeat(mol.atom_mass_list(isotope_avg=True), 3)
    if state is None:
        metric = _mass_metric(mol.atom_coords(), chart.cartesian_basis, masses)
        values, vectors = np.linalg.eigh(metric)
        if np.any(values <= 0):
            raise ValueError('IRC mass metric is singular')
        metric_inverse_root = (vectors * values**-.5) @ vectors.T
        center = dict(source)
        center.pop('geometry_optimization')
        evaluator.accept(chart.reference, center)
        mass_hessian = metric_inverse_root @ hessian @ metric_inverse_root
        _, modes = eigh(mass_hessian)
        launch = modes[:, 0]
        cartesian_launch = chart.cartesian_basis @ metric_inverse_root @ launch
        # Choose a deterministic sign in Cartesian coordinates. Degenerate
        # magnitudes are common at a symmetry-equivalent exchange saddle.
        first = np.flatnonzero(abs(cartesian_launch) > .1 * np.max(abs(cartesian_launch)))[0]
        launch *= np.sign(cartesian_launch[first]) * (1 if direction == 'forward' else -1)
        state = dict(settings=settings, chart=chart.state(), metric_inverse_root=metric_inverse_root.tolist(),
                     launch=launch.tolist(), position=np.zeros(chart.dimension).tolist(), gradient=None,
                     next_step=step, left_saddle=False, points=[dict(iteration=0, distance_bohr_sqrt_amu=0.,
                         energy_hartree=center['total_energy_hartree'], coordinates_bohr=chart.reference.tolist())])
        evaluator.irc_state = state
    else:
        metric_inverse_root = np.asarray(state['metric_inverse_root'])
    path_hessian = np.asarray(state.get('path_hessian', metric_inverse_root @ hessian @ metric_inverse_root))
    integration_basis = chart.cartesian_basis @ metric_inverse_root
    position = np.asarray(state['position'], dtype=float)
    if not np.allclose(chart.to_cartesian(metric_inverse_root @ position), evaluator.best_coords,
                       atol=1e-9, rtol=0):
        raise ValueError('IRC checkpoint does not match the last accepted geometry')
    evaluator.info.update(irc_direction=direction, irc_step_bohr_sqrt_amu=step,
                          irc_difference_mode=difference_mode, irc_min_difference_step_bohr=min_difference_step,
                          convergence_criterion='downhill_endpoint_projected_gradient',
                          trajectory_selection='accepted_irc_points', irc_path=state['points'],
                          iterations=state['points'][-1]['iteration'])
    evaluator.save('running', 'IRC path point saved')

    def derivatives(q, ceiling, control):
        state.pop('current_stencil', None)
        x = metric_inverse_root @ q
        coords = chart.to_cartesian(x)
        distance = float(np.linalg.norm(coords - evaluator.best_coords))
        # A complete gradient can be useful even when the radial test
        # requires another correction. Never grow h during that search.
        cap = control.get('difference_step_cap_bohr', difference_step)
        h = _difference_spacing(distance, cap, min_difference_step)
        center = evaluator.evaluate(coords, role='derivative_center')
        if center['total_energy_hartree'] >= ceiling:
            return center, None, None

        previous = state.get('stencil_diagonal')
        if previous is None and adaptive:
            previous = np.diag(hessian)
        reference_scale = max(initial_scale, np.max(np.abs(previous)) if previous is not None else 0.)
        previous_h = state.get('stencil_step_bohr', difference_step)
        if state['gradient'] is None:
            previous_h = source['geometry_optimization'].get('difference_step_bohr', difference_step)
        # Replaying the path after interruption must skip failed widths even
        # when a failed electronic solve has no entry in the energy cache.
        key = hashlib.sha256(coords.tobytes()).hexdigest()
        retries = state.setdefault('stencil_retries', {})
        if key in retries:
            _record_stencil(control, retries[key])
            h = min(h, retries[key]['retry_step_bohr'])
        while True:
            record = dict(displacement_bohr=distance, difference_step_bohr=h)
            state['current_stencil'] = record
            if evaluator.options.get('verbose'):
                print(f'IRC {direction} trial {len(state["points"])} Cartesian displacement={distance:.8g} '
                      f'Bohr, h={h:.8g} Bohr', flush=True)
            # Curvatures are in Eh/Bohr². Use the noisier of the two spacings.
            noise = 64 * np.finfo(float).eps * max(1., abs(ceiling)) / min(h, previous_h)**2
            scale = max(reference_scale, noise)
            try:
                result = _checked_stencil(evaluator, chart, x, center, h, previous, scale, record, adaptive)
            except (_InconsistentStencil, ElectronicConvergenceError) as error:
                inconsistent = isinstance(error, _InconsistentStencil)
                record['reason'] = 'inconsistent_stencil' if inconsistent else 'electronic_failure'
                _record_stencil(control, record)
                if inconsistent and evaluator.options.get('verbose'):
                    print(f"IRC rejected stencil with relative curvature change "
                          f"{record['relative_change']:.5g}", flush=True)
                # Bound the extra cost to one complete retry per candidate.
                if not adaptive or key in retries or h <= min_difference_step:
                    raise
                h = max(min_difference_step, .5 * h)
                record['retry_step_bohr'] = h
                retries[key] = record
                message = f"IRC {record['reason']}. Retrying symmetric differences at h={h:.8g} Bohr"
                evaluator.save('running', message)
                if evaluator.options.get('verbose'):
                    print(message, flush=True)
                continue
            _record_stencil(control, record)
            if adaptive:
                control['difference_step_cap_bohr'] = h
            control.update(difference_step_bohr=h, cartesian_displacement_bohr=distance,
                           stencil_relative_change=record['relative_change'])
            return result

    def retry_smaller_step(size, error, control):
        reduced = .5 * size
        if reduced < step/128:
            raise error
        state['next_step'] = reduced
        if adaptive:
            # A restart now begins at the smaller pivot, skipping earlier
            # corrections. Carry their last successful width across that jump.
            control['electronic_retry'] = True
            if 'difference_step_bohr' not in control:
                control['difference_step_cap_bohr'] = min(
                    control['difference_step_cap_bohr'], state.get('stencil_step_bohr', difference_step))
            state['retry_difference_step_bohr'] = control['difference_step_cap_bohr']
        message = f'IRC {direction} electronic solve failed; retrying with step {reduced:.8g}: {error}'
        evaluator.save('running', message)
        if evaluator.options.get('verbose'):
            print(message, flush=True)
        return reduced

    def small_gradient(gradient):
        cartesian = chart.cartesian_basis @ gradient
        return (np.sqrt(np.mean(cartesian**2)) <= gradient_tolerance
                and np.max(abs(cartesian)) <= 1.5*gradient_tolerance)

    def metric_at(q):
        xyz = chart.to_cartesian(metric_inverse_root @ q).reshape(-1, 3)
        return _mass_metric(xyz, integration_basis, masses)

    def downhill(gradient, metric):
        force = -metric_inverse_root @ gradient
        tangent = np.linalg.solve(metric, force)
        return tangent / np.sqrt(force @ tangent)

    def accept(q, result, gradient, diagonal, next_step, updated_hessian, diagnostics):
        nonlocal position, path_hessian
        coords = chart.to_cartesian(metric_inverse_root @ q)
        previous = state['points'][-1]
        if adaptive:
            next_h, stable_steps = _next_difference_step(
                difference_step, diagnostics, previous.get('step_control', {}))
            diagnostics.update(next_difference_step_bohr=next_h, difference_stable_steps=stable_steps)
            diagnostics.pop('difference_step_cap_bohr')
            state.pop('retry_difference_step_bohr', None)
        delta = q-position
        segment = np.sqrt(delta @ metric_at(.5*(q+position)) @ delta)
        length = previous['distance_bohr_sqrt_amu'] + float(segment)
        evaluator.accept(coords, result)
        position = q
        path_hessian = updated_hessian
        state.update(position=q.tolist(), gradient=gradient.tolist(), next_step=next_step,
                     stencil_step_bohr=diagnostics['difference_step_bohr'],
                     stencil_diagonal=diagonal.tolist(),
                     path_hessian=path_hessian.tolist())
        state.pop('current_stencil', None)
        state.pop('stencil_retries', None)
        if not small_gradient(gradient):
            state['left_saddle'] = True
        cartesian_gradient = chart.cartesian_basis @ gradient
        point = dict(iteration=len(state['points']), distance_bohr_sqrt_amu=length,
                     segment_bohr_sqrt_amu=float(segment),
                     energy_hartree=result['total_energy_hartree'], coordinates_bohr=coords.tolist(),
                     energy_evaluations=evaluator.prior_evaluations + evaluator.evaluations,
                     nuclear_gradient_rms=float(np.sqrt(np.mean(cartesian_gradient**2))),
                     nuclear_gradient_max_abs=float(np.max(np.abs(cartesian_gradient))),
                     step_control=diagnostics)
        state['points'].append(point)
        evaluator.info.update(iterations=point['iteration'], nuclear_gradient_rms=point['nuclear_gradient_rms'])
        evaluator.save('running', 'IRC path point saved')
        if evaluator.options.get('verbose'):
            print(f"IRC {direction} {point['iteration']}: distance={length:.6f} "
                  f"E={point['energy_hartree']:.12f} gradient={point['nuclear_gradient_rms']:.3e}", flush=True)
            if adaptive:
                print(f"IRC differences h={diagnostics['difference_step_bohr']:.8g} Bohr, "
                      f"next cap={next_h:.8g} Bohr", flush=True)

    for _ in range(max_iterations):
        reference_energy = evaluator.best['total_energy_hartree']
        gradient = state['gradient']
        size = state['next_step']
        control = dict(requested_step=size, uphill_centers=0, inconsistent_stencils=0,
                       full_gradients=0, secant_predictor=False, max_stencil_change=0., stencils=[])
        previous_control = state['points'][-1].get('step_control', {})
        if adaptive:
            # Keep the initial cap separate from the successful trial width.
            # On a mid-corrector restart, replay cached gradients in order.
            cap = previous_control.get('next_difference_step_bohr', state.get('stencil_step_bohr', difference_step))
            control['difference_step_cap_bohr'] = state.get('retry_difference_step_bohr', cap)
            control['electronic_retry'] = 'retry_difference_step_bohr' in state
        if gradient is None:
            while size >= step/128:
                q = size * np.asarray(state['launch'])
                try:
                    point, trial_gradient, diagonal = derivatives(q, reference_energy, control)
                except _ResolutionLimit as error:
                    return evaluator.best, False, str(error)
                except _InconsistentStencil:
                    size *= .5
                    continue
                except ElectronicConvergenceError as error:
                    size = retry_smaller_step(size, error, control)
                    continue
                if trial_gradient is None:
                    control['uphill_centers'] += 1
                else:
                    control['full_gradients'] += 1
                if trial_gradient is not None and (metric_inverse_root @ trial_gradient) @ q < 0:
                    break
                size *= .5
            else:
                if control['inconsistent_stencils']:
                    return evaluator.best, False, 'IRC launch failed after inconsistent energy-difference stencils'
                return evaluator.best, False, 'IRC launch did not descend along the transition mode'
            control.update(accepted_step=size)
            accept(q, point, trial_gradient, diagonal, size, path_hessian, control)
            continue
        gradient = np.asarray(gradient)
        if state['left_saddle'] and small_gradient(gradient):
            return evaluator.best, True, 'IRC endpoint satisfies the projected nuclear gradient tolerance'
        metric = metric_at(position)
        tangent = downhill(gradient, metric)
        transform = np.linalg.solve(np.linalg.cholesky(metric).T, np.eye(chart.dimension))
        mass_gradient = metric_inverse_root @ gradient
        reliable = previous_control.get('agreement', {}).get('reliable', False)
        # After one shortened step, let the ball solver try the stationary
        # point directly. Repeated fractional caps would approach it slowly.
        allow_limit = state['left_saddle'] and reliable and not previous_control.get('newton_limited')
        size, curvature = _step_limit(transform.T @ path_hessian @ transform,
                                      transform.T @ mass_gradient, size, step/128, allow_limit)
        control.update(curvature)
        # The last Bofill update after a correction fits two nearby trials.
        # Also fit the whole accepted displacement for the first prediction.
        # Keep this extra update out of the accumulated path Hessian.
        predictor = path_hessian
        secant = state.get('accepted_secant')
        if reliable and secant is not None:
            predictor = bofill_update(path_hessian, np.asarray(secant['displacement']),
                                      np.asarray(secant['gradient_change']))
            control['secant_predictor'] = True
        control['corrector_attempts'] = []
        while size >= step/128:
            radius = .5 * size
            pivot = position + radius * tangent
            forward = transform.T @ metric @ tangent
            model = path_hessian
            model_point, model_gradient = position, mass_gradient
            accepted = False
            electronic_error = None
            errors = []
            attempt = dict(step=size, alignment_errors=errors)
            control['corrector_attempts'].append(attempt)
            for correction in range(_MAX_TRIALS):
                proposal = predictor if correction == 0 else model
                gradient_at_pivot = model_gradient + proposal @ (pivot-model_point)
                radial = _quadratic_ball_step(transform.T @ proposal @ transform,
                                              transform.T @ gradient_at_pivot, radius, forward)
                q = pivot + transform @ radial
                if np.linalg.norm(q-position) < 1e-12:
                    attempt['reason'] = 'zero_displacement'
                    break
                try:
                    point, trial_gradient, diagonal = derivatives(q, reference_energy, control)
                except _ResolutionLimit as error:
                    return evaluator.best, False, str(error)
                except _InconsistentStencil:
                    attempt['reason'] = 'inconsistent_stencil'
                    break
                except ElectronicConvergenceError as error:
                    electronic_error = error
                    attempt['reason'] = 'electronic_failure'
                    break
                if trial_gradient is None:
                    control['uphill_centers'] += 1
                    attempt['reason'] = 'uphill'
                    break
                control['full_gradients'] += 1
                trial_mass_gradient = metric_inverse_root @ trial_gradient
                model = bofill_update(model, q-model_point, trial_mass_gradient-model_gradient)
                model_point, model_gradient = q, trial_mass_gradient
                force = -transform.T @ trial_mass_gradient
                norm_product = np.linalg.norm(force) * np.linalg.norm(radial)
                projection = radial @ force
                aligned = norm_product > 0 and projection >= _RADIAL_COSINE * norm_product
                endpoint = state['left_saddle'] and small_gradient(trial_gradient)
                on_sphere = np.linalg.norm(radial) >= radius * (1-1e-8)
                alignment_error = None
                if on_sphere and norm_product > 0:
                    alignment_error = float(np.sqrt(max(0., 1. - projection/norm_product) / (1. - _RADIAL_COSINE)))
                errors.append(alignment_error)
                if endpoint or (on_sphere and aligned):
                    attempt['reason'] = 'endpoint' if endpoint else 'aligned'
                    delta = q - position
                    delta_gradient = trial_mass_gradient - mass_gradient
                    agreement = _model_agreement(path_hessian, mass_gradient, delta, delta_gradient,
                                                 point['total_energy_hartree'] - reference_energy, transform)
                    control.update(agreement=agreement, accepted_step=size, corrections=correction)
                    next_step = _next_irc_step(size, step, control, previous_control)
                    control['next_step'] = next_step
                    # Use the extra fit only after repeated corrections.
                    state['accepted_secant'] = None
                    if correction >= 2:
                        state['accepted_secant'] = dict(displacement=delta.tolist(),
                                                        gradient_change=delta_gradient.tolist())
                    accept(q, point, trial_gradient, diagonal, next_step, model, control)
                    accepted = True
                    break
                if not _continue_corrector(errors, can_shrink=size*.5 >= step/128):
                    attempt['reason'] = 'stalled' if len(errors) == 3 else 'correction_limit'
                    break
            if accepted:
                break
            predictor = path_hessian
            size = retry_smaller_step(size, electronic_error, control) if electronic_error is not None else size * .5
        else:
            if control['inconsistent_stencils']:
                return evaluator.best, False, 'IRC step became too small after inconsistent energy-difference stencils'
            return evaluator.best, False, 'IRC step became too small before reaching a stationary endpoint'
    if state['left_saddle'] and small_gradient(np.asarray(state['gradient'])):
        return evaluator.best, True, 'IRC endpoint satisfies the projected nuclear gradient tolerance'
    return evaluator.best, False, 'Maximum number of IRC path points reached'
