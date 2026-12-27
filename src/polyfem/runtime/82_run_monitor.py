# An opt-in monitor. All reads stay under the selected output directory.
# Ordinary polling never imports Qt or parses a second copy of the manifest.

def _run_guidance(reason):
    """Suggest investigations, never change physics or tolerances."""
    text = str(reason or "").lower()
    if any(t in text for t in ("intersect", "inverted", "flipped", "negative jacobian")):
        return ("Inspect the starting pose and Mesh Report. Isolate invalid cells, "
                "check mirrored transforms and inspect gaps between bodies.")
    if any(t in text for t in ("resource limit", "out of memory", "bad_alloc",
                               "memory limit", "time limit", "disk full", "space left")):
        return ("Check free disk space, available memory and resource limits. "
                "Preserve completed frames and choose a new working directory before retrying.")
    if any(t in text for t in ("singular", "factoriz", "positive definite", "rank deficient")):
        return ("Press Check Setup. Look for free rotations, disconnected parts, "
                "near-incompressibility and inconsistent material units.")
    if any(t in text for t in ("iteration limit", "line search", "line-search", "converge",
                               "step too small", "stagnat")):
        return ("Check supports and open pressure patches. Inspect the last accepted "
                "step and changes in contact. Compare a smaller load increment while "
                "keeping the original convergence criteria.")
    if any(t in text for t in ("checkpoint", "hdf5", "hdf file")):
        return ("Verify the checkpoint and solver build. Use the intact checkpoint "
                "and a fresh destination. Keep the source run available.")
    if any(t in text for t in ("schema", "json", "unknown key", "invalid key")):
        return ("Check Solver Info and Extra params.json. Preview the exported "
                "settings with Write params.json Only in a new folder.")
    if any(t in text for t in ("permission denied", "file not found", "no such file")):
        return ("Check the working folder, mesh, binary and referenced files. "
                "Confirm read and write access on the machine running the solve.")
    return ""


def _monitor_steps(manifest, count=60):
    steps = manifest.get("steps")
    if not isinstance(steps, list):
        return []
    rows = []
    previous = None
    for raw in steps[-count - 1:]:
        if not isinstance(raw, dict):
            continue
        termination = raw.get("termination")
        contact = raw.get("contact")
        solves = raw.get("subsolves")
        last = solves[-1] if isinstance(solves, list) and solves else None
        def number(source, name):
            value = source.get(name) if isinstance(source, dict) else None
            return value if _valid_run_time(value) else None
        when = number(raw, "time")
        step = number(raw, "step")
        dt = None
        if previous and when is not None and step == previous[0] + 1:
            dt = when - previous[1]
        accepted = raw.get("outcome") == "accepted"
        if accepted and when is not None and step is not None:
            previous = step, when
        rows.append((step, when, dt, number(termination, "iterations"),
                     number(last, "gradNorm"), number(contact, "active_count"),
                     number(raw, "wall_seconds"), str(raw.get("outcome") or "—")[:48]))
    return rows[-count:]


def _monitor_snapshot(node, cache=None):
    """Use producer-reported values. Missing nonlinear history is normal for linear runs."""
    output = _output_dir(node)
    if not output:
        return ["Choose a Working Directory to monitor a run."], []
    run = _run_for(node, output)
    path = os.path.join(output, "run-manifest.json")
    manifest = {}
    note = ""
    try:
        st = os.stat(path)
        # Do not let a previous run's final statistics leak into a new launch.
        key = (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if run and st.st_mtime < run["started"] - 0.5:
            note = "Waiting for the current run to write its first record."
        elif st.st_size > 32 * 1024 * 1024:
            note = "Large run record. Use Open Log to inspect the step history."
        elif cache is not None and cache.get("key") == key:
            manifest = cache["manifest"]
        else:
            value = _read_json(path)
            if value is None:
                note = "Run record unavailable or still being written."
            else:
                manifest = value
                if cache is not None:
                    cache.update(key=key, manifest=manifest)
    except OSError:
        note = "No run record available in this output folder."
    completion = manifest.get("completion")
    completion = completion if isinstance(completion, dict) else {}
    rows = _monitor_steps(manifest)
    status = str(completion.get("status") or "No recorded outcome")
    summary = [run_status_text(run) if run else status.capitalize()]
    details = []
    if run and run.get("result") is None:
        progress = run.get("progress")
        if progress and 0 < progress[0] < progress[1]:
            # Use medians of completed steps, not startup time or assumed dt.
            seconds = [r[6] for r in rows[-8:] if r[7] == "accepted"
                       and r[0] and r[6] is not None and r[6] > 0]
            if len(seconds) >= 2:
                eta = float(np.median(seconds)) * (progress[1] - progress[0])
                details.append(f"About {_elapsed(eta)} left at recent step costs")
        # The child Popen handle prevents sampling a recycled or saved PID.
        child = run.get("popen")
        if child is not None and child.poll() is None:
            try:
                import psutil
                rss = psutil.Process(child.pid).memory_info().rss
                details.append(f"Solver memory {rss / 2**20:,.0f} MiB")
            except (ImportError, OSError):
                pass
            except psutil.Error:
                pass
    peak = completion.get("peak_rss_mb")
    if _valid_run_time(peak) and peak > 0:
        details.append(f"Recorded peak RSS {peak:,.1f} MB")
    times = [r[2] for r in rows if r[7] == "accepted" and r[2] is not None and r[2] > 0]
    if len(times) >= 2:
        cuts = sum(b < a * (1 - 1e-8) for a, b in zip(times, times[1:]))
        if cuts:
            details.append(f"Smaller time increments {cuts} (visible history)")
    if details:
        summary.append("   •   ".join(details))
    if note:
        summary.append(note)
    if manifest and not rows:
        summary.append("No nonlinear steps recorded. Linear runs can finish without them.")
    reason = str(completion.get("message") or "").strip()
    if reason:
        summary.append(reason[:512])
    if (run and run.get("result") and run["result"][0] != 0) or status in ("failed", "stopped"):
        suggestion = _run_guidance(reason or summary[0])
        if suggestion:
            summary.append(suggestion)
    return summary, rows


_MONITOR_LABELS = ("Step", "Time", "Δt", "Iterations", "‖gradient‖", "Contacts", "Wall (s)", "Outcome")


def _monitor_text(value):
    if value is None:
        return "—"
    return format(value, ".6g") if isinstance(value, float) else str(value)


def run_monitor(kwargs):
    """One automatically retiring monitor per node, even after HDA reload."""
    node = kwargs["node"]
    if not hou.isUIAvailable():
        return _monitor_snapshot(node)
    from PySide6 import QtCore, QtWidgets
    windows = hou.session.__dict__.setdefault("polyfem_monitors", {})
    key = node.sessionId()
    if key in windows:
        windows[key].showNormal()
        windows[key].raise_()
        return windows[key]
    dialog = QtWidgets.QDialog(hou.qt.mainWindow())
    dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
    dialog.resize(860, 428)
    layout = QtWidgets.QVBoxLayout(dialog)
    summary = QtWidgets.QLabel()
    summary.setTextFormat(QtCore.Qt.PlainText)
    summary.setWordWrap(True)
    summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    layout.addWidget(summary)
    table = QtWidgets.QTableWidget(0, len(_MONITOR_LABELS))
    table.setHorizontalHeaderLabels(_MONITOR_LABELS)
    table.verticalHeader().hide()
    table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
    layout.addWidget(table)
    hint = QtWidgets.QLabel("Latest 60 records. Gradient norm is from the last subsolve. "
                            "It does not measure physical force balance. A dash means unavailable.")
    hint.setWordWrap(True)
    layout.addWidget(hint)
    footer = QtWidgets.QHBoxLayout()
    copy = QtWidgets.QPushButton("Copy Report")
    close = QtWidgets.QPushButton("Close")
    footer.addWidget(copy)
    footer.addStretch()
    footer.addWidget(close)
    layout.addLayout(footer)
    timer = QtCore.QTimer(dialog)
    cache = {}
    def update():
        try:
            dialog.setWindowTitle("Run Monitor  •  " + node.path())
            lines, rows = _monitor_snapshot(node, cache)
        except hou.ObjectWasDeleted:
            dialog.close()
            return
        except (hou.Error, ValueError, OSError) as exc:
            lines, rows = [f"Cannot read the current run. {exc}"], []
        summary.setText("\n".join(lines))
        if rows != cache.get("rows"):
            at_end = table.verticalScrollBar().value() == table.verticalScrollBar().maximum()
            table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                for c, value in enumerate(row):
                    table.setItem(r, c, QtWidgets.QTableWidgetItem(_monitor_text(value)))
            if at_end:
                table.scrollToBottom()
            cache["rows"] = rows
    def copy_report():
        entries = ["\t".join(_MONITOR_LABELS)]
        entries.extend("\t".join(map(_monitor_text, r)) for r in cache.get("rows", ()))
        hou.ui.copyTextToClipboard(summary.text() + "\n\n" + "\n".join(entries))
    def retire(*_):
        timer.stop()
        if windows.get(key) is dialog:
            windows.pop(key, None)
    close.clicked.connect(dialog.close)
    copy.clicked.connect(copy_report)
    dialog.finished.connect(retire)
    windows[key] = dialog
    timer.timeout.connect(update)
    update()
    timer.start(1000)
    dialog.show()
    return dialog
