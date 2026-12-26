"""Trilinear hex validity checks in Gmsh / VTK vertex order."""

import itertools

import numpy as np


_HEX_REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                           [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
                          dtype=np.float64)


def _hex_gradients(u, v, w):
    sign = 2 * _HEX_REFERENCE - 1
    a, b, c = (0.5 + sign * (np.array([u, v, w]) - 0.5)).T
    return sign * np.column_stack((b * c, a * c, a * b))


_HEX_BERNSTEIN = np.array([[1, 0, 0], [-0.5, 2, -0.5], [0, 0, 1]])
_HEX_BERNSTEIN_TO_SAMPLES = np.array([[1, 0, 0], [0.25, 0.5, 0.25], [0, 0, 1]])
_HEX_BERNSTEIN_HALVES = (
    np.array([[1, 0, 0], [0.5, 0.5, 0], [0.25, 0.5, 0.25]]),
    np.array([[0.25, 0.5, 0.25], [0, 0.5, 0.5], [0, 0, 1]]))
_HEX_SAMPLE_GRADIENTS = np.array([
    _hex_gradients(u, v, w)
    for u, v, w in itertools.product((0.0, 0.5, 1.0), repeat=3)])


def _hex_tensor_transform(grid, a, b, c):
    return np.einsum("ai,bj,ck,nijk->nabc", a, b, c, grid, optimize=True)


def _refine_hex_bounds(coeff, tolerance):
    """Certify all sub-boxes or find a nonpositive determinant in one.

    A Q1 hex has a determinant of degree at most two in each variable.
    Positive Bernstein coefficients bound it away from zero everywhere.
    A negative coefficient alone does not prove a fold, so test actual
    values while subdividing only the boxes still in doubt.
    """
    bad = np.zeros(len(coeff), dtype=bool)
    unresolved = np.zeros_like(bad)
    owners = np.arange(len(coeff))
    axes = (1, 2, 3)
    for _ in range(12):
        # Bisect along the direction with the largest second difference.
        # A thin fold in w should not require a dense grid in u and v.
        variation = [np.max(np.abs(np.diff(coeff, n=2, axis=i)), axis=axes)
                     for i in axes]
        direction = np.argmax(variation, axis=0)
        children = np.empty((2,) + coeff.shape)
        for axis in axes:
            selected = direction == axis - 1
            if not selected.any():
                continue
            lines = np.moveaxis(coeff[selected], axis, -1)
            for side, half in enumerate(_HEX_BERNSTEIN_HALVES):
                children[side, selected] = np.moveaxis(lines @ half.T, -1, axis)
        children = children.reshape(-1, 3, 3, 3)
        owners = np.tile(owners, 2)
        pending = ~np.all(children > tolerance[owners, None, None, None], axis=axes)
        if not pending.any():
            return bad, unresolved
        coeff, owners = children[pending], owners[pending]
        values = _hex_tensor_transform(coeff, *([_HEX_BERNSTEIN_TO_SAMPLES] * 3))
        bad[owners[np.any(values <= 0, axis=axes)]] = True
        # Bound work even on nearly singular cells. Never let exhausted
        # work budgets count as proof of either sign.
        crowded = np.bincount(owners, minlength=len(bad)) > 16
        unresolved |= crowded & ~bad
        keep = ~(bad | unresolved)[owners]
        if not keep.any():
            return bad, unresolved
        coeff, owners = coeff[keep], owners[keep]
    unresolved[owners] = True
    return bad, unresolved


def _hex_inversion_certificate(nodes, orientation):
    """Masks for proven inversion/degeneracy and unresolved Q1 hexes."""
    inverted = np.zeros(len(nodes), dtype=bool)
    unresolved = np.zeros_like(inverted)
    axes = (1, 2, 3)
    for start in range(0, len(nodes), 4096):
        span = slice(start, start + 4096)
        local = nodes[span] - nodes[span, :1]
        jacobian = np.einsum("nki,skj->nsij", local, _HEX_SAMPLE_GRADIENTS)
        samples = (np.linalg.det(jacobian) * orientation[span, None]).reshape(-1, 3, 3, 3)
        bad = np.any((samples <= 0) | ~np.isfinite(samples), axis=axes)
        coeff = _hex_tensor_transform(samples, *([_HEX_BERNSTEIN] * 3))
        tol = 64 * np.finfo(np.float64).eps * np.max(np.abs(coeff), axis=axes)
        positive = np.all(coeff > tol[:, None, None, None], axis=axes)
        candidates = np.flatnonzero(~(positive | bad))
        if len(candidates):
            bad[candidates], unresolved[start + candidates] = _refine_hex_bounds(
                coeff[candidates], tol[candidates])
        inverted[span] = bad
    return inverted, unresolved
