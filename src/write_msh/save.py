def _writer_mesh(node, path=None):
    if node.input(0) is None:
        raise hou.NodeError("Connect a solid mesh to the input.")
    geo = node.geometry()
    if geo is None or node.errors():
        raise hou.NodeError("The input could not cook. Check the upstream SOP.")
    mode = node.parm("export_mode").evalAsString()
    if path and mode != "linear" and os.path.splitext(path)[1].lower() != ".msh":
        raise hou.NodeError("Choose a .msh file as the destination.")
    if mode == "preserve":
        return _preserve_msh(node, geo, path)
    if mode == "tagged":
        return _tagged_msh(node, geo, path)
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
    except (hou.Error, OSError, MshParseError, ValueError, OverflowError, struct.error) as exc:
        return _writer_error(exc)
    if stats.get("mode") == "preserve":
        operation = (f"Update {stats['n_moved']:,} moved nodes. Retain reference entity metadata."
                     if stats["n_moved"] else "Exact copy, including every original element and group.")
        lines = [f"MSH {stats['version']}  •  {stats['n_points']:,} nodes  •  "
                 f"{stats['n_names']:,} physical names", operation]
        if stats["curved"]:
            lines.append("Original higher-order connectivity retained.")
        lines.append("No file was written.")
        _show_check_mesh(lines)
        return stats
    labels = ", ".join(map(str, stats["tags"]))
    if stats["n_groups"] > len(stats["tags"]):
        labels += ", …"
    how = stats["tag_attribute"] or "no attribute, using tag 0"
    count = stats["n_groups"]
    region = "region tag" if count == 1 else "region tags"
    lines = [f"Tetrahedra {stats['n_tets']:,}  •  Hexahedra {stats['n_hexes']:,}  •  "
             f"Points {stats['n_points']:,}",
             f"{count:,} {region} from {how}  ({labels})"]
    if stats["tag_shift"]:
        lines.append(f"All region tags will shift by +{stats['tag_shift']} to avoid negative IDs.")
    if stats["n_names"]:
        lines.append(f"Original volume names preserved: {stats['n_names']:,}.")
    if stats["n_negative"]:
        action = "will be flipped for Gmsh" if node.evalParm("flip") else "will be kept"
        lines.append(f"Negative orientations that {action}: {stats['n_negative']:,}.")
    if stats.get("mode") == "tagged":
        lines.append(f"MSH 4.1 binary includes {stats['n_skin']:,} boundary polygons "
                     f"and {stats['n_surface_names']:,} surface names.")
        restored = stats["original_components"]
        if restored is not None:
            lines.append(f"Original precision for {restored:,} of {3 * stats['n_points']:,} "
                         "coordinate values. Edits and new nodes use the input positions.")
        else:
            lines.append("Coordinates use the current input positions.")
    elif stats["n_skin"]:
        lines.append(f"{stats['n_skin']:,} surface polygons will be skipped.")
    if stats.get("n_uncertain"):
        lines.append(f"Review {stats['n_uncertain']:,} uncertain hexes before simulation.")
    lines.append("No file was written.")
    _show_check_mesh(lines)
    return stats


def _show_check_mesh(lines):
    message = "\n".join(lines)
    if hou.isUIAvailable():
        if hou.ui.displayMessage(message, title="Check Mesh", buttons=("Close", "Copy Report"),
                                 default_choice=0, close_choice=0) == 1:
            hou.ui.copyTextToClipboard(message)
    else:
        print(message)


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
    except (hou.Error, OSError, MshParseError, ValueError, OverflowError, struct.error) as exc:
        return _writer_error(exc)

    regions = "region" if stats["n_groups"] == 1 else "regions"
    message = (f"Wrote {stats['n_tets']:,} tetrahedra in {stats['n_groups']:,} "
               f"{regions} to {path}")
    if stats.get("mode") == "preserve":
        message = f"Verified {stats['n_points']:,} original node IDs and saved MSH {stats['version']} to {path}"
    elif stats.get("mode") == "tagged":
        message = (f"Wrote {stats['n_tets'] + stats['n_hexes']:,} solids and "
                   f"{stats['n_skin']:,} faces to {path}")
    if hou.isUIAvailable():
        hou.ui.setStatusMessage(message, severity=hou.severityType.ImportantMessage)
    else:
        print(message)
    return True
