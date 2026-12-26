"""Use the companion launcher and its durable exit code for both OptState buttons."""


def _optimizer_build(node):
    binary = _resolved_binary(node.evalParm("polyfem_bin").strip())
    if not _binary_ok(node):
        raise hou.NodeError("Select an executable PolyFEM Binary on Main, or set POLYFEM_BIN.")
    try:
        raw = subprocess.run([binary, "--build_info"], capture_output=True, timeout=10, check=True)
        build = json.loads(raw.stdout)
        enabled = build["build"]["options"]["POLYFEM_WITH_OPTIMIZATION"]
    except (ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        raise hou.NodeError("This binary did not report optimization support via --build_info. "
                            "Choose a Fable build with POLYFEM_WITH_OPTIMIZATION=ON.") from exc
    if str(enabled).upper() not in ("ON", "1", "TRUE"):
        raise hou.NodeError("Select a PolyFEM build with POLYFEM_WITH_OPTIMIZATION=ON.")
    return binary, build


def _fit_files(record):
    names = [_RECORD, "params.json", "state.json", "domain.msh", "sidesets.txt"]
    if record["fit"].get("marker_count"):
        names.extend(("measurements.csv", "target.txt"))
    if record["fit"]["subdivided"]:
        names.append("original.msh")
    return names


def _launch_fit(kwargs, terminal):
    node = kwargs["node"]
    try:
        binary, build = _optimizer_build(node)
        params = _prepare_inputs(node, "run" if terminal else "background")
        if not params:
            return None
        source = Path(params).parent
        output = str(source.parent / "output")
        # OptState validates functional objects separately. The fork's strict
        # root schema rejects /functionals/* before that check. Never add --ns
        # to the ordinary forward launcher or accept arbitrary optimizer files.
        args = [binary, "--ns", "-j", params, "--log_level", str(node.evalParm("log_level"))]
        if node.evalParm("max_threads"):
            args += ["--max_threads", str(node.evalParm("max_threads"))]
        record = _read_json(source / _RECORD)
        hashes = {name: _digest_file(source / name) for name in _fit_files(record)}
        _write_json(os.path.join(output, "optimization-inputs.json"),
                    dict(schema="polyfem.fit.launch.1", files=hashes, build=build))
        # OptState writes iteration files even on failure, and does not emit
        # a forward run-manifest. Keep the exit status across scene reloads.
        script = write_launch_script(str(source), output, args)
        log = os.path.join(output, _TERMINAL_LOG)
        proc = None
        if terminal:
            command = terminal_command(script)
            if not command:
                raise hou.NodeError("No terminal found. Use Run Background.")
            subprocess.Popen(command)
        elif platform.system() == "Windows":
            with open(script, "a") as handle:
                handle.write('set /p fit_exit=<"..\\output\\.polyfem_exit_status"\nexit /b %fit_exit%\n')
            # The batch file switches into input before launching PolyFEM.
            with open(log, "w") as stream:
                proc = subprocess.Popen(["cmd.exe", "/d", "/c", Path(script).name], cwd=output,
                                        stdout=stream, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            with open(script, "a") as handle:
                handle.write('exit "$status"\n')
            proc = subprocess.Popen([script], cwd=source, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        run = _register_run(node, "terminal", output, log, popen=proc, binary=binary)
        _status("PolyFEM optimization started. Open Results after completion to inspect the fit.")
        return run
    except _INPUT_ERRORS as exc:
        _set_run_status(node, _diagnostic(exc))
        _message(str(exc))
        return None


def launch_field_background(kwargs):
    if kwargs["node"].evalParm("simulation") in _OPT:
        return _launch_fit(kwargs, False)
    return run_background(kwargs)


def launch_field_terminal(kwargs):
    if kwargs["node"].evalParm("simulation") in _OPT:
        return _launch_fit(kwargs, True)
    return write_params(kwargs)


def fit_run_status(node):
    status = node.evalParm("run_status")
    path = _output_dir(node)
    if not path or not os.path.isfile(os.path.join(path, "optimization-inputs.json")):
        return status
    seen = re.findall(r"Saving iteration (\d+)", _log_tail(os.path.join(path, _TERMINAL_LOG)))
    progress = "iteration " + seen[-1] if seen else "optimization"
    return (status.replace("setting up and solving the first time step", progress)
                  .replace("before the first time step was done", "during " + progress))
