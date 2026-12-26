"""Bulk point initialization shared by the two mesh readers."""


def _create_mesh_points(geo, points):
    """Fill an empty geometry while avoiding a Python handle per point."""
    positions = np.ascontiguousarray(points, dtype=np.float64)
    if len(positions) < 4096:
        geo.createPoints(positions)
        return
    generate = hou.sopNodeTypeCategory().nodeVerb("pointgenerate")
    generate.setParms({"npts": len(positions)})
    generate.execute(geo, [])
    geo.setPointFloatAttribValuesFromString(
        "P", positions.tobytes(), float_type=hou.numericData.Float64)
