def _build_source(info):
    if not isinstance(info, dict):
        return {}
    sources = info.get("sources")
    source = sources.get("polyfem") if isinstance(sources, dict) else None
    return source if isinstance(source, dict) else {}


def _solver_info_report(parent):
    """Explicit user action only. Do not execute a scene's binary on load or check."""
    binary = _resolved_binary(parent.evalParm("polyfem_bin").strip())
    if not binary or not os.path.isfile(binary):
        raise hou.NodeError("Choose a PolyFEM executable in PolyFEM Binary.")
    try:
        result = subprocess.run([binary, "--build_info"], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, errors="replace", timeout=5)
        if result.returncode:
            raise hou.NodeError(f"{binary} could not report its build "
                                f"(exit {result.returncode}). Check that this version "
                                "supports --build_info.")
        info = json.loads(result.stdout)
        source = _build_source(info)
        if not source:
            raise ValueError("No PolyFEM source information in the build report")
        digest = _file_digest(binary)
    except subprocess.TimeoutExpired as exc:
        raise hou.NodeError("Solver Info timed out after 5 seconds. Check PolyFEM Binary.") from exc
    except (OSError, ValueError, RecursionError) as exc:
        raise hou.NodeError(f"Could not inspect {binary}. {exc}") from exc

    label = str(source.get("commit") or "unrecorded")
    if source.get("dirty"):
        label += " (local source changes)"
    lines = [f"PolyFEM  {label}"]
    details = [f"Selected executable  {binary}", f"SHA-256  {digest}",
               f"Asset  {parent.type().definition().libraryFilePath()}"]
    build = info.get("build")
    if isinstance(build, dict):
        config = [build.get(k) for k in ("configuration", "target_system", "threading")]
        lines.append("  •  ".join(str(v) for v in config if v))
    output = _output_dir(parent)
    manifest = _manifest(output) if output else {}
    if isinstance(manifest, dict) and manifest:
        recorded = _build_source(manifest.get("build"))
        process = manifest.get("process")
        exe = process.get("executable") if isinstance(process, dict) else None
        previous = exe.get("sha256") if isinstance(exe, dict) else None
        if isinstance(previous, str) and re.fullmatch(r"[0-9a-fA-F]{64}", previous):
            comparison = ("Matches the executable used for these results."
                          if previous.lower() == digest else
                          "Different executable from the one used for these results.")
            details.extend(["", f"Recorded executable  {exe.get('path') or 'unknown'}",
                            f"SHA-256  {previous}"])
        else:
            comparison = "No executable hash recorded. An exact match cannot be checked."
        lines.extend(["", comparison, f"Recorded PolyFEM revision  {recorded.get('commit') or 'unknown'}"])
    else:
        lines.extend(["", "No readable run manifest in this Working Directory."])
    return "\n".join(lines), "\n".join(details)


def solver_info_text(parent):
    return "\n\n".join(_solver_info_report(parent))


def solver_info(kwargs):
    try:
        summary, details = _solver_info_report(kwargs["node"])
    except hou.NodeError as exc:
        _message(_error_text(exc), severity=hou.severityType.Error)
        return None
    report = summary + "\n\n" + details
    if hou.isUIAvailable():
        if hou.ui.displayMessage(summary, title="Solver Info", details=details,
                                 buttons=("Close", "Copy Report"),
                                 default_choice=0, close_choice=0) == 1:
            hou.ui.copyTextToClipboard(report)
    else:
        print(report)
    return report
