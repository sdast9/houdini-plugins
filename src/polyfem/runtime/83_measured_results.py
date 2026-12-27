"""Resolve the solver's actual collection for checkpoint continuations.

The runner is also embedded in unrelated assets. The resume input does not set the output
filename; the checkpoint's saved filename wins even after moving the run.
"""

def _mechanics_results_pvd(parent):
    configured = results_pvd(parent)
    if not _resume_checkpoint(parent):
        return configured
    folder = os.path.abspath(os.path.join(parent.evalParm("working_dir"), "output"))
    manifest = _manifest(folder)
    try:
        completed = manifest["completion"]
        effective = manifest["input"]["effective"]
        if (manifest["schema"] != "polyfem.run-manifest"
                or completed.get("status") != "completed" or completed.get("exit_status") != 0
                or not effective["input"]["checkpoint"]["path"]):
            return configured
        saved = effective["output"]["paraview"]["file_name"]
        # Use only a local filename. A relocated manifest may still name its
        # old absolute working directory, even on another operating system.
        name = os.path.basename(saved.replace("\\", "/"))
        if name and name.lower().endswith(".pvd") and "\0" not in name:
            return os.path.join(folder, name)
    except (KeyError, AttributeError, TypeError):
        pass
    return configured


class _ResumedOutput:
    """Present the saved collection to the shared runner without editing any parameters."""

    def __init__(self, node, filename):
        self._node = node
        self._filename = filename

    def __getattr__(self, name):
        return getattr(self._node, name)

    def evalParm(self, name):
        if name == "paraview_file_name":
            return self._filename
        return self._node.evalParm(name)


def open_mechanics_results(kwargs):
    node = kwargs["node"]
    pvd = _mechanics_results_pvd(node)
    if pvd != results_pvd(node):
        kwargs = dict(kwargs, node=_ResumedOutput(node, os.path.basename(pvd)))
    return open_results(kwargs)
