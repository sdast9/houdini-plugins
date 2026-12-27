"""Independent display metrics on the file's linear corner cells, in SOP order."""


def _row_norm(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(denominator),
                     where=denominator > 0)


def _cell_shape(family, xyz):
    """Signed scaled Jacobian and shortest / longest physical edge.

    Tets use the sqrt(2) normalization. Hexes sample all eight corners and
    the center. These diagnostics never replace the inversion certificate.
    """
    if family == "tet":
        edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        lengths = np.stack([_row_norm(xyz[:, a] - xyz[:, b]) for a, b in edges])
        products = [lengths[i] * lengths[j] * lengths[k]
                    for i, j, k in ((0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5))]
        score = _ratio(np.sqrt(2.) * _tet_volume6(xyz), np.maximum.reduce(products))
    else:
        # Each of four parallel edges is oriented in its positive local axis.
        axes = (((0, 1), (3, 2), (4, 5), (7, 6)),
                ((0, 3), (1, 2), (4, 7), (5, 6)),
                ((0, 4), (1, 5), (2, 6), (3, 7)))
        directions = [np.stack([xyz[:, b] - xyz[:, a] for a, b in axis]) for axis in axes]
        lengths = np.concatenate([_row_norm(v) for v in directions])
        def scaled(a, b, c):
            return _ratio(_dot(np.cross(a, b), c), _row_norm(a) * _row_norm(b) * _row_norm(c))
        score = scaled(*(v.mean(axis=0) for v in directions))
        for i, j, k in ((0, 0, 0), (0, 1, 1), (1, 1, 2), (1, 0, 3),
                        (2, 2, 0), (2, 3, 1), (3, 3, 2), (3, 2, 3)):
            score = np.minimum(score, scaled(directions[0][i], directions[1][j], directions[2][k]))
    return score, _ratio(lengths.min(axis=0), lengths.max(axis=0))


def _put_shape_metrics(geo, cells, primary, points):
    count = sum(len(cells[f]["corners"]) for f in primary)
    values = np.empty((2, count), dtype=np.float32)
    offset = 0
    for family in primary:
        conn = cells[family]["corners"]
        for start in range(0, len(conn), 16384):
            xyz = points[conn[start:start + 16384]]
            stop = offset + len(xyz)
            values[:, offset:stop] = _cell_shape(family, xyz)
            offset = stop
    if not np.isfinite(values).all():
        raise hou.NodeError("Shape measurements overflowed. Check coordinate units.")
    for label, rows in zip(("__msh_sj", "__msh_ratio"), values):
        geo.addArrayAttrib(hou.attribType.Global, label, hou.attribData.Float, 1)
        geo.setGlobalAttribValue(label, rows.tolist())
    sj, ratio = values
    return (f"Corner cells • min scaled Jacobian {sj.min():.5g} (prim {sj.argmin():,}) "
            f"• min edge ratio {ratio.min():.5g} (prim {ratio.argmin():,})")
