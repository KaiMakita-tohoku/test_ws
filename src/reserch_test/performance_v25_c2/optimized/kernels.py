"""Experimental polynomial kernels. Root solver and interval certification stay in v25."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np


def evaluate(coeff, powers, duration, duration_squared):
    result = np.empty((3, 3))
    for order in range(3):
        for joint in range(3):
            value = coeff[order, 0, joint] * powers[0]
            for index in range(1, 6 - order):
                value += coeff[order, index, joint] * powers[index]
            result[order, joint] = value
    result[1] /= duration
    result[2] /= duration_squared
    return result


def extrema(coeff, roots, counts, duration_powers, lo, hi):
    result = np.empty((3, 3, 2))
    for order in range(3):
        for joint in range(3):
            highest = 5 - order
            low = np.inf
            high = -np.inf
            for index in range(2 + counts[order, joint]):
                if index == 0:
                    point = lo
                elif index == 1:
                    point = hi
                else:
                    point = roots[order, joint, index - 2]
                    if not lo < point < hi:
                        continue
                value = coeff[order, highest, joint] + point * 0.0
                for degree in range(highest - 1, -1, -1):
                    value = coeff[order, degree, joint] + value * point
                value /= duration_powers[order]
                low = min(low, value)
                high = max(high, value)
            result[order, joint, 0] = low
            result[order, joint, 1] = high
    return result


def coefficients(plan):
    if not hasattr(plan, '_experimental_derivatives'):
        positions = plan.coeff
        derivative = np.zeros((3, 6, 3))
        derivative[0] = positions
        derivative[1, :5] = np.arange(1, 6)[:, None] * positions[1:]
        derivative[2, :4] = np.arange(2, 6)[:, None] * np.arange(1, 5)[:, None] * positions[2:]
        plan._experimental_derivatives = derivative
    return plan._experimental_derivatives


def numpy_values(coeff, powers, duration, duration_squared):
    # Accumulate in ascending order as in the reference.
    products = coeff * powers[None, :, None]
    result = np.add.accumulate(products, axis=1)[np.arange(3), [5, 4, 3]]
    result[1] /= duration
    result[2] /= duration_squared
    return result


def root_data(plan, reference_bounds):
    if not hasattr(plan, '_experimental_roots'):
        reference_bounds(plan, 0., plan.duration)
        roots = np.full((3, 3, 4), np.nan)
        counts = np.zeros((3, 3), dtype=np.int64)
        stationary = np.full_like(roots, np.nan)
        for order, group in enumerate(plan._bound_polynomials):
            for joint, (poly, points) in enumerate(group):
                counts[order, joint] = len(points)
                roots[order, joint, :len(points)] = points
                stationary[order, joint, :len(points)] = (
                    np.polynomial.polynomial.polyval(np.array(points), poly) / plan.duration**order)
        plan._experimental_roots = roots, counts, stationary, np.array([1., plan.duration, plan.duration**2])
    return plan._experimental_roots


def numpy_bounds(coeff, roots, stationary, duration_powers, lo, hi):
    endpoints = np.array([lo, hi])
    values = coeff[:, -1, :, None] + endpoints * 0.
    for index in range(4, -1, -1):
        values = coeff[:, index, :, None] + values * endpoints
    values /= duration_powers[:, None, None]
    interior = (lo < roots) & (roots < hi)
    lower = np.minimum(values.min(axis=2), np.where(interior, stationary, np.inf).min(axis=2))
    upper = np.maximum(values.max(axis=2), np.where(interior, stationary, -np.inf).max(axis=2))
    return np.stack((lower, upper), axis=-1)


def jit_functions():
    from numba import njit, prange
    value_kernel = njit(fastmath=False)(evaluate)
    bounds_kernel = njit(fastmath=False)(extrema)

    @njit(parallel=True, fastmath=False)
    def lane_bounds(coeff, roots, counts, duration_powers, intervals):
        result = np.empty((len(coeff), 3, 3, 2))
        for lane in prange(len(coeff)):
            result[lane] = bounds_kernel(
                coeff[lane], roots[lane], counts[lane], duration_powers[lane],
                intervals[lane, 0], intervals[lane, 1])
        return result

    return value_kernel, bounds_kernel, lane_bounds, njit(fastmath=False)(interval_coefficients)


@contextmanager
def variant(module, name, jit=None):
    if name == 'P0':
        yield
        return
    reference_bounds = module.Quintic.bounds

    def at(plan, time):
        x = np.clip(time / plan.duration, 0, 1)
        powers = np.array([x**index for index in range(6)])
        kernel = numpy_values if name == 'P1' else jit[0]
        result = kernel(coefficients(plan), powers, plan.duration, plan.duration**2)
        return tuple(result)

    def bounds(plan, start, end):
        roots, counts, stationary, duration_powers = root_data(plan, reference_bounds)
        coeff = coefficients(plan)
        lo, hi = start / plan.duration, end / plan.duration
        if name == 'P1':
            result = numpy_bounds(coeff, roots, stationary, duration_powers, lo, hi)
        else:
            result = jit[1](coeff, roots, counts, duration_powers, lo, hi)
        return [[module.I.rounded(*pair) for pair in group] for group in result]

    from importlib import import_module
    from contextlib import ExitStack
    kin = import_module(module.TwistKinematics.__module__)
    original = kin.TwistKinematics.coefficients

    def interval_tensor(self, s, t, ds=0, dt=0):
        if not isinstance(s, module.I) or not isinstance(t, module.I):
            return original(self, s, t, ds, dt)

        def pack(basis):
            return np.asarray([(x.lo, x.hi, 1.) if isinstance(x, module.I)
                               else (x, x, 0.) for x in basis])
        result = jit[3](self.coeff, pack(kin.basis(s, ds)), pack(kin.basis(t, dt)))
        return [module.I(*pair) for pair in result]

    with ExitStack() as stack:
        stack.enter_context(patch.object(module.Quintic, 'at', at))
        stack.enter_context(patch.object(module.Quintic, 'bounds', bounds))
        if name == 'P2':
            stack.enter_context(patch.object(kin.TwistKinematics, 'coefficients', interval_tensor))
        yield


def interval_coefficients(tensor, s, t):
    """Same i/j reduction and outward pad as TwistKinematics.coefficients."""
    result = np.empty((3, 2))
    for k in range(3):
        lo_sum = 0.
        hi_sum = 0.
        interval_sum = False
        for i in range(3):
            for j in range(3):
                scalar = tensor[i, k, j]
                if s[i, 2] == 0.:
                    left = scalar * s[i, 0]
                    right = left
                else:
                    a = scalar * s[i, 0]
                    b = scalar * s[i, 1]
                    lo, hi = min(a, b), max(a, b)
                    pad = 2e-14 * (1 + max(abs(lo), abs(hi)))
                    left, right = lo - pad, hi + pad
                if s[i, 2] == 0. and t[j, 2] == 0.:
                    lo = left * t[j, 0]
                    hi = lo
                else:
                    a = left * t[j, 0]
                    b = left * t[j, 1]
                    c = right * t[j, 0]
                    d = right * t[j, 1]
                    lo, hi = min(a, b, c, d), max(a, b, c, d)
                    pad = 2e-14 * (1 + max(abs(lo), abs(hi)))
                    lo, hi = lo - pad, hi + pad
                lo_sum += lo
                hi_sum += hi
                if s[i, 2] != 0. or t[j, 2] != 0.:
                    interval_sum = True
                if interval_sum:
                    pad = 2e-14 * (1 + max(abs(lo_sum), abs(hi_sum)))
                    lo_sum -= pad
                    hi_sum += pad
        result[k, 0], result[k, 1] = lo_sum, hi_sum
    return result
