"""Energy-difference nuclear curvature and restricted-step partitioned RFO.

Coordinates are orthonormal Cartesian displacements in Bohr. Each stencil
uses a single central electronic state. Bofill updates retain indefinite
curvature; a fresh energy Hessian certifies the final index in the chosen space.
References: https://geometric.readthedocs.io/en/latest/transition.html
"""
import numpy as np

from .coordinates import BOHR


def central_derivatives(evaluator, chart, position, step, *, hessian=True,
                        energy_ceiling=None, return_diagonal=False):
    """Return central state, gradient and optionally Hessian in a fixed chart.

    A complete Hessian uses 1 + 2*d*d energies, with diagonal probes shared
    with the gradient. Completed probes remain in the evaluator's disk cache
    when a budget or interruption stops the stencil partway through.
    IRC callers can skip the stencil at or above an energy ceiling (both
    derivatives then return None), or request just the diagonal alongside
    the gradient without computing any mixed derivatives.
    """
    position = np.asarray(position, dtype=float)
    if position.shape != (chart.dimension,) or not np.isfinite(position).all():
        raise ValueError('Invalid numerical derivative center')
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Numerical derivative step must be finite and positive')
    center = evaluator.evaluate(chart.to_cartesian(position), role='derivative_center')
    energy = center['total_energy_hartree']
    if energy_ceiling is not None and energy >= energy_ceiling:
        return center, None, None
    return central_stencil(evaluator, chart, position, step, center, hessian=hessian,
                           return_diagonal=return_diagonal)


def central_stencil(evaluator, chart, position, step, center, *, hessian=False,
                    return_diagonal=True, check_pair=None):
    """Use one converged center and one spacing for all symmetric pairs.

    A pair check can interrupt the iterator before scheduling the next batch.
    """
    energy = center['total_energy_hartree']
    dimension = chart.dimension
    displacements = np.eye(dimension) * step

    def points():
        for displacement in displacements:
            yield chart.to_cartesian(position + displacement), 'nuclear_difference'
            yield chart.to_cartesian(position - displacement), 'nuclear_difference'
        if hessian:
            for i in range(dimension):
                for j in range(i):
                    first, second = displacements[i], displacements[j]
                    for offset in (first + second, first - second, -first + second, -first - second):
                        yield chart.to_cartesian(position + offset), 'nuclear_difference'

    energies = evaluator.displacement_energies(points(), reference=center)

    def displaced():
        return next(energies) - energy

    gradient = np.empty(dimension)
    curvature = np.zeros((dimension, dimension)) if hessian else None
    if return_diagonal and not hessian:
        curvature = np.empty(dimension)
    for index in range(dimension):
        plus, minus = displaced(), displaced()
        gradient[index] = (plus - minus) / (2 * step)
        if hessian:
            curvature[index, index] = (plus + minus) / step**2
        elif return_diagonal:
            curvature[index] = (plus + minus) / step**2
            if check_pair is not None:
                check_pair(index, curvature[index])
    if hessian:
        for i in range(dimension):
            for j in range(i):
                mixed = (displaced() - displaced() - displaced() + displaced()) / (4 * step**2)
                curvature[i, j] = curvature[j, i] = mixed
    if not np.isfinite(gradient).all() or (curvature is not None and not np.isfinite(curvature).all()):
        raise FloatingPointError('Nonfinite numerical nuclear derivatives')
    return center, gradient, curvature


def bofill_update(hessian, displacement, gradient_change):
    """Symmetric secant update without imposing positive definiteness."""
    residual = gradient_change - hessian @ displacement
    step_squared = float(displacement @ displacement)
    residual_squared = float(residual @ residual)
    if step_squared < 1e-24 or residual_squared < 1e-24:
        return hessian.copy()
    product = float(residual @ displacement)
    weight = np.clip(product**2 / (step_squared * residual_squared), 0., 1.)
    psb = ((np.outer(residual, displacement) + np.outer(displacement, residual)) / step_squared
           - product * np.outer(displacement, displacement) / step_squared**2)
    # Combined form avoids division by residual.dot(displacement) near zero.
    update = product * np.outer(residual, residual) / (step_squared * residual_squared)
    updated = hessian + update + (1 - weight) * psb
    return .5 * (updated + updated.T)


def restricted_rfo_step(gradient, hessian, radius, previous_mode=None):
    """Solve the two RFO partitions and choose alpha to bound the step norm."""
    if (not np.isfinite(gradient).all() or not np.isfinite(hessian).all()
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError('Invalid RFO derivatives or radius')
    values, vectors = np.linalg.eigh(hessian)
    target = 0 if previous_mode is None else int(np.argmax(np.abs(vectors.T @ previous_mode)))
    mode = vectors[:, target].copy()
    if previous_mode is not None and mode @ previous_mode < 0:
        mode *= -1
    projected = vectors.T @ gradient
    others = np.arange(len(values)) != target

    def step_at(alpha):
        coefficients = np.zeros_like(gradient)
        force, curvature = projected[target], values[target]
        if force != 0:
            root = np.hypot(curvature, 2 * np.sqrt(alpha) * force)
            coefficients[target] = ((curvature + root) / (2 * alpha * force) if curvature > 0
                                    else -2 * force / (curvature - root))
        block = np.zeros((len(values), len(values)))
        block[0, 1:] = block[1:, 0] = projected[others] / np.sqrt(alpha)
        block[1:, 1:] = np.diag(values[others] / alpha)
        shift = np.linalg.eigvalsh(block)[0] * alpha
        denominators = values[others] - shift
        coefficients[others] = np.divide(-projected[others], denominators,
                                         out=np.zeros_like(denominators), where=np.abs(denominators) > 1e-14)
        return vectors @ coefficients

    lower, upper = 1., 1.
    step = step_at(upper)
    while np.linalg.norm(step) > radius:
        lower, upper = upper, upper * 2
        if upper > 1e20:
            raise FloatingPointError('Could not bound the partitioned RFO step')
        step = step_at(upper)
    if upper > 1:
        for _ in range(60):
            middle = .5 * (lower + upper)
            candidate = step_at(middle)
            if np.linalg.norm(candidate) > radius:
                lower = middle
            else:
                upper, step = middle, candidate
    return step, mode


def optimize_saddle(evaluator, chart, *, max_iterations, difference_step, gradient_tolerance,
                    energy_tolerance, step_tolerance, trust_radius, max_radius, final_radius,
                    curvature_tolerance):
    """Search in a fixed affine chart and checkpoint only accepted iterates."""
    if chart.dimension == 0:
        raise ValueError('Transition-state search requires a free nuclear coordinate')
    state = evaluator.transition_state
    if state is None:
        center = evaluator.evaluate(chart.reference, role='initial')
        evaluator.accept(chart.reference, center)
        state = dict(chart=chart.state(), position=np.zeros(chart.dimension).tolist(),
                     gradient=None, hessian=None, hessian_exact=False, mode=None,
                     radius_angstrom=trust_radius, iterations=0, history=[],
                     last_step_angstrom=0., last_energy_change_hartree=0.)
        evaluator.transition_state = state
    else:
        chart.restore_state(state['chart'])
    position = np.asarray(state['position'], dtype=float)
    if (position.shape != (chart.dimension,) or not np.isfinite(position).all()
            or not np.allclose(chart.to_cartesian(position), evaluator.best_coords, atol=1e-10, rtol=0)):
        raise ValueError('Transition-state checkpoint does not match its accepted geometry')
    scale = np.sqrt(len(evaluator.symbols))

    def checkpoint():
        derivative_keys = ('chart_gradient_hartree_per_bohr', 'allowed_cartesian_gradient_hartree_per_bohr',
                           'nuclear_gradient_rms', 'nuclear_gradient_max_abs',
                           'chart_hessian_hartree_per_bohr2', 'hessian_eigenvalues_hartree_per_bohr2',
                           'hessian_exact', 'negative_curvature_count', 'positive_curvature_count')
        for key in derivative_keys:
            evaluator.info.pop(key, None)
        if state['hessian'] is not None:
            saved_gradient = np.asarray(state['gradient'])
            saved_hessian = np.asarray(state['hessian'])
            cartesian = chart.cartesian_basis @ saved_gradient
            eigenvalues = np.linalg.eigvalsh(saved_hessian)
            evaluator.info.update(
                chart_gradient_hartree_per_bohr=saved_gradient.tolist(),
                allowed_cartesian_gradient_hartree_per_bohr=cartesian.reshape(-1, 3).tolist(),
                nuclear_gradient_rms=float(np.sqrt(np.mean(cartesian**2))),
                nuclear_gradient_max_abs=float(np.max(np.abs(cartesian))),
                chart_hessian_hartree_per_bohr2=saved_hessian.tolist(),
                hessian_eigenvalues_hartree_per_bohr2=eigenvalues.tolist(),
                hessian_exact=state['hessian_exact'],
                negative_curvature_count=int(np.count_nonzero(eigenvalues < -curvature_tolerance)),
                positive_curvature_count=int(np.count_nonzero(eigenvalues > curvature_tolerance)))
        evaluator.info.update(iterations=state['iterations'], saddle_step_history=state['history'],
                              curvature_scope='symmetry subspace' if chart.kind == 'symmetry' else 'Cartesian space excluding rigid motion')
        evaluator.save('running', 'Accepted saddle iterate checkpointed')

    for _ in range(max_iterations):
        if state['hessian'] is None:
            center, gradient, hessian = central_derivatives(evaluator, chart, position, difference_step)
            state.update(gradient=gradient.tolist(), hessian=hessian.tolist(), hessian_exact=True)
        else:
            center = evaluator.best
            gradient = np.asarray(state['gradient'], dtype=float)
            hessian = np.asarray(state['hessian'], dtype=float)
        if (gradient.shape != (chart.dimension,) or hessian.shape != (chart.dimension, chart.dimension)
                or not np.isfinite(gradient).all() or not np.isfinite(hessian).all()):
            raise ValueError('Invalid transition-state checkpoint derivatives')
        cartesian_gradient = chart.cartesian_basis @ gradient
        rms = float(np.sqrt(np.mean(cartesian_gradient**2)))
        largest = float(np.max(np.abs(cartesian_gradient)))
        small_gradient = rms <= gradient_tolerance and largest <= 1.5 * gradient_tolerance
        if small_gradient and not state['hessian_exact']:
            center, gradient, hessian = central_derivatives(evaluator, chart, position, difference_step)
            state.update(gradient=gradient.tolist(), hessian=hessian.tolist(), hessian_exact=True)
            cartesian_gradient = chart.cartesian_basis @ gradient
            rms = float(np.sqrt(np.mean(cartesian_gradient**2)))
            largest = float(np.max(np.abs(cartesian_gradient)))
            small_gradient = rms <= gradient_tolerance and largest <= 1.5 * gradient_tolerance
        values = np.linalg.eigvalsh(hessian)
        negative = int(np.count_nonzero(values < -curvature_tolerance))
        positive = int(np.count_nonzero(values > curvature_tolerance))
        checkpoint()
        if small_gradient:
            if negative != 1 or positive != chart.dimension - 1:
                return center, False, f'Stationary geometry has {negative} negative and {positive} positive curvatures; expected index one'
            if (state['last_step_angstrom'] <= step_tolerance
                    and abs(state['last_energy_change_hartree']) <= energy_tolerance):
                return center, True, 'Nuclear gradient, displacement, energy and fresh index-one Hessian criteria satisfied'
        mode = None if state['mode'] is None else np.asarray(state['mode'], dtype=float)
        radius = state['radius_angstrom'] * scale / BOHR
        displacement, mode = restricted_rfo_step(gradient, hessian, radius, mode)
        if np.linalg.norm(displacement) < 1e-14:
            return center, False, 'Partitioned RFO produced no usable step above the convergence thresholds'
        trial_position = position + displacement
        trial, trial_gradient, _ = central_derivatives(evaluator, chart, trial_position, difference_step, hessian=False)
        energy_change = trial['total_energy_hartree'] - center['total_energy_hartree']
        predicted = float(gradient @ displacement + .5 * displacement @ hessian @ displacement)
        values, vectors = np.linalg.eigh(hessian)
        modal_step = vectors.T @ displacement
        model_scale = float(np.sum(np.abs((vectors.T @ gradient) * modal_step))
                            + .5 * np.sum(np.abs(values * modal_step**2)))
        error = abs(energy_change - predicted) / max(model_scale, energy_tolerance * .1)
        accepted = error <= .5 or np.linalg.norm(trial_gradient) < .8 * np.linalg.norm(gradient)
        step_rms = float(np.linalg.norm(displacement) * BOHR / scale)
        state['history'].append(dict(iteration=state['iterations'] + 1, accepted=bool(accepted),
                                     energy_hartree=trial['total_energy_hartree'], model_error=error,
                                     predicted_energy_change_hartree=predicted,
                                     actual_energy_change_hartree=energy_change, step_rms_angstrom=step_rms))
        state['iterations'] += 1
        if accepted:
            updated = bofill_update(hessian, displacement, trial_gradient - gradient)
            evaluator.accept(chart.to_cartesian(trial_position), trial)
            position = trial_position
            state.update(position=position.tolist(), gradient=trial_gradient.tolist(),
                         hessian=updated.tolist(), hessian_exact=False, mode=mode.tolist(),
                         last_step_angstrom=step_rms, last_energy_change_hartree=energy_change)
            if error < .1 and step_rms > .8 * state['radius_angstrom']:
                state['radius_angstrom'] = min(max_radius, 1.5 * state['radius_angstrom'])
        else:
            state['radius_angstrom'] *= .5
            if not state['hessian_exact']:
                state.update(gradient=None, hessian=None)
        checkpoint()
        if evaluator.options.get('verbose'):
            print(f"Saddle iteration {state['iterations']}: E={evaluator.best['total_energy_hartree']:.12f} "
                  f"gradient={largest:.3e} accepted={accepted}", flush=True)
        if state['radius_angstrom'] < final_radius:
            return evaluator.best, False, 'Saddle trust radius exhausted before nuclear stationarity'
    return evaluator.best, False, 'Maximum number of saddle iterations reached'
