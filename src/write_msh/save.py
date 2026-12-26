def _writer_mesh(node, path=None):
    if node.input(0) is None:
        raise hou.NodeError("Connect a tetrahedral mesh to the input.")
    geo = node.geometry()
    if geo is None or node.errors():
        raise hou.NodeError("The input could not cook. Check the upstream SOP.")
    attribute = node.evalParm("tag_attribute").strip()
    return _write_sop_volume_msh(
        geo, path, allow_hexes=False, orient=node.evalParm("flip"),
        tag_attributes=("class", *_SOP_VOLUME_TAGS), allow_tag_zero=True,
        tag_attribute="" if attribute == "auto" else attribute, preview=path is None)


def _writer_error(exc):
    if hou.isUIAvailable():
        hou.ui.displayMessage(str(exc), severity=hou.severityType.Error)
        return False
    if isinstance(exc, hou.NodeError):
        raise exc
    raise hou.NodeError(str(exc)) from exc


def check_mesh(node):
    """Validate without requesting a path, creating folders or writing a mesh."""
    try:
        stats = _writer_mesh(node)
    except (hou.Error, OSError) as exc:
        return _writer_error(exc)
    labels = ", ".join(map(str, stats["tags"]))
    if stats["n_groups"] > len(stats["tags"]):
        labels += ", …"
    how = stats["tag_attribute"] or "no attribute, using tag 0"
    count = stats["n_groups"]
    region = "region tag" if count == 1 else "region tags"
    lines = [f"{stats['n_tets']:,} tetrahedra  •  {stats['n_points']:,} points",
             f"{count:,} {region} from {how}  ({labels})"]
    if stats["tag_shift"]:
        lines.append(f"All region tags will shift by +{stats['tag_shift']} to avoid negative IDs.")
    if stats["n_names"]:
        lines.append(f"Original volume names preserved: {stats['n_names']:,}.")
    if stats["n_negative"]:
        action = "will flip for Gmsh" if node.evalParm("flip") else "will keep negative orientation"
        lines.append(f"{stats['n_negative']:,} tetrahedra {action}.")
    if stats["n_skin"]:
        lines.append(f"{stats['n_skin']:,} surface polygons will be skipped.")
    lines.append("No file was written.")
    message = "\n".join(lines)
    if hou.isUIAvailable():
        if hou.ui.displayMessage(message, title="Check Mesh", buttons=("Close", "Copy Report"),
                                 default_choice=0, close_choice=0) == 1:
            hou.ui.copyTextToClipboard(message)
    else:
        print(message)
    return stats


def save_geo(node):
    """Write on demand and leave the SOP's pass-through geometry intact."""
    try:
        path = node.evalParm("file_to_save").strip()
        if not path:
            raise hou.NodeError("Choose an output .msh file in File to Save.")
        if os.path.isdir(path) or path.endswith(("/", "\\")):
            raise hou.NodeError("File to Save needs a filename, for example solid.msh.")
        if os.path.splitext(path)[1].lower() in (".hip", ".hiplc", ".hipnc", ".hda",
                                                 ".hdalc", ".hdanc", ".otl"):
            raise hou.NodeError("Choose a .msh file. Cannot replace a Houdini scene or asset.")
        stats = _writer_mesh(node, path)
    except (hou.Error, OSError) as exc:
        return _writer_error(exc)

    regions = "region" if stats["n_groups"] == 1 else "regions"
    message = (f"Wrote {stats['n_tets']:,} tetrahedra in {stats['n_groups']:,} "
               f"{regions} to {path}")
    if hou.isUIAvailable():
        hou.ui.setStatusMessage(message, severity=hou.severityType.ImportantMessage)
    else:
        print(message)
    return True
