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


_SLOPE_STOP = "Configured directional-derivative tolerance reached"
_MONITOR_STOPS = {
    _SLOPE_STOP: "Slope",
    "Gradient vector norm too small": "Gradient",
    "Relative gradient vector too small": "Rel. gradient",
    "Iteration limit reached": "Iteration limit",
    "Change in parameter vector too small": "Step size",
    "Relative change in parameter vector too small": "Rel. step",
    "Change in cost function value too small": "Energy",
    "Newton decrement too small": "Decrement",
    "Search direction not a descent direction": "Direction",
    "Line search failed": "Line search",
    "Objective or gradient function returned NaN": "NaN",
    "Update direction could not be computed": "Direction",
}


def _monitor_stop(termination, error=None):
    # Keep the recorded explanation. A numerical status code alone cannot
    # distinguish an accepted slope stop from an invalid search direction.
    record = termination if isinstance(termination, dict) else {}
    for reason in (record.get("termination_reason"), record.get("exception"), error):
        if isinstance(reason, str) and reason.strip():
            return " ".join(reason[:512].split()) or None
    return None


def _monitor_stop_label(reason):
    if not reason:
        return "—"
    if reason.startswith("No free degrees of freedom"):
        return "Prescribed"
    if "reached iteration limit" in reason.lower():
        return "Iteration limit"
    if "line search failed" in reason.lower():
        return "Line search"
    return _MONITOR_STOPS.get(reason, "Other")


_MONITOR_LAG = {"not converged": "Not met", "converged": "Met", "pending": "Pending"}


def _monitor_lag(step):
    raw = step.get("lagging")
    if not isinstance(raw, dict):
        return None
    state = raw.get("state")
    if not isinstance(state, str) or state not in _MONITOR_LAG:
        return None

    def number(name):
        v = raw.get(name)
        return v if _valid_run_time(v) and v >= 0 else None

    return (state, number("iteration"), number("updated_lag_residual_norm_objective"),
            number("tolerance"))


def _monitor_lag_notice(manifest):
    # Inspect all recorded steps only when the file changes. An earlier
    # missed check still matters after that row scrolls out of the table.
    steps = manifest.get("steps")
    if not isinstance(steps, list):
        return ""
    count = 0
    first = None
    for step in steps:
        if not isinstance(step, dict) or step.get("outcome") != "accepted":
            continue
        lag = _monitor_lag(step)
        if lag and lag[0] == "not converged":
            count += 1
            if count == 1 and _valid_run_time(step.get("step")):
                first = step["step"]
    if not count:
        return ""
    where = f" (first at step {_monitor_text(first)})" if first is not None else ""
    noun = "step" if count == 1 else "steps"
    return (f"Lagging did not converge in {count} accepted {noun}{where}. "
            "Check force balance and the log before relying on these results.")


def _monitor_lag_tip(lag):
    state, iteration, residual, target = lag
    return (f"Lagging update {_monitor_text(iteration)} · {state}\n"
            f"Residual {_monitor_text(residual)} · tolerance {_monitor_text(target)}\n"
            "This checks the updated model after the subsolve, for example friction. "
            "The residual is in objective units.")


def _monitor_iterations(solves, termination, accepted):
    """An accepted step can have several constraint and lagging solves."""
    def count(record):
        value = record.get("iterations") if isinstance(record, dict) else None
        return value if type(value) is int and value >= 0 else None

    if accepted and isinstance(solves, list) and solves:
        values = [count(entry) for entry in solves]
        if None not in values:
            return sum(values)
        if len(values) > 1:
            return None  # A partial sum would understate this step's cost.
    return count(termination)


def _monitor_stop_details(termination, solves):
    """Count only explicit slope stops before the last recorded subsolve."""
    def derivative(item):
        value = item.get("directional_derivative") if isinstance(item, dict) else None
        return value if _valid_run_time(value) else None

    count = 0
    last = value = None
    if isinstance(solves, list):
        for i in range(len(solves) - 1):
            if _monitor_stop(solves[i]) == _SLOPE_STOP:
                count += 1
                last, value = i + 1, derivative(solves[i])
    return derivative(termination), count or None, last, value


def _monitor_stop_tip(reason, info):
    final, count, index, earlier = info
    lines = [reason or "No final reason recorded"]
    if final is not None:
        lines.append("Final directional derivative " + _monitor_text(final))
    if count:
        lines.append(f"Earlier slope stops {count} · last at subsolve {index}")
        if earlier is not None:
            lines.append("Directional derivative there " + _monitor_text(earlier))
    return "\n".join(lines)


def _monitor_steps(manifest, count=60, stop_details=None):
    if stop_details is not None:
        stop_details.clear()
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
        if stop_details is not None:
            stop_details.append(_monitor_stop_details(termination, solves))
        rows.append((step, when, dt, _monitor_iterations(solves, termination, accepted),
                     number(last, "gradNorm"), number(contact, "active_count"),
                     number(raw, "wall_seconds"), str(raw.get("outcome") or "—")[:48],
                     _monitor_stop(termination, raw.get("error") if not accepted else None),
                     _monitor_lag(raw)))
    rows = rows[-count:]
    if stop_details is not None:
        del stop_details[:-count]
    if any(row[9] for row in rows):
        return rows
    return [row[:9] for row in rows]


def _monitor_solver(manifest):
    """Use the solver's record even when the user has since edited the node."""
    def section(parent, key):
        value = parent.get(key)
        return value if isinstance(value, dict) else {}

    def token(section, key):
        value = section.get(key)
        return value.strip()[:96] if isinstance(value, str) else ""

    solver = section(manifest, "solver")
    nonlinear = section(solver, "nonlinear")
    effective = section(section(manifest, "input"), "effective")
    loads = section(effective, "boundary_conditions").get("pressure_boundary")
    return (token(section(solver, "linear"), "solver"),
            token(nonlinear, "solver"), token(nonlinear, "line_search"),
            isinstance(loads, list) and bool(loads))


def _monitor_snapshot(node, cache=None, stop_details=None):
    """Use producer-reported values. Missing nonlinear history is normal for linear runs."""
    if stop_details is not None:
        stop_details.clear()
    output = _output_dir(node)
    if not output:
        return ["Choose a Working Directory to monitor a run."], []
    run = _run_for(node, output)
    path = os.path.join(output, "run-manifest.json")
    manifest = {}
    lag_notice = ""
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
            lag_notice = cache.get("lag_notice", "")
        else:
            value = _read_json(path)
            if value is None:
                note = "Run record unavailable or still being written."
            else:
                manifest = value
                lag_notice = _monitor_lag_notice(manifest)
                if cache is not None:
                    cache.update(key=key, manifest=manifest, lag_notice=lag_notice)
    except OSError:
        note = "No run record available in this output folder."
    completion = manifest.get("completion")
    completion = completion if isinstance(completion, dict) else {}
    rows = _monitor_steps(manifest, stop_details=stop_details)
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
    linear, method, search, pressure = _monitor_solver(manifest)
    if linear or search:
        details.extend(item for item in (linear, search) if item)
    if details:
        summary.append("   •   ".join(details))
    by_slope = [row[0] for row in rows if row[7] == "accepted" and row[8] == _SLOPE_STOP]
    if by_slope:
        named = ", ".join(_monitor_text(i) for i in by_slope[:6])
        if len(by_slope) > 6:
            named += f" and {len(by_slope) - 6} more"
        noun = "Step" if len(by_slope) == 1 else "Steps"
        summary.append(f"{noun} {named} stopped on slope tolerance. Check force balance. "
                       "Tightening the gradient tolerance alone can leave this stop unchanged.")
    if lag_notice:
        summary.append(lag_notice)
    if note:
        summary.append(note)
    if manifest and not rows:
        summary.append("No nonlinear steps recorded. Linear runs can finish without them.")
    reason = str(completion.get("message") or "").strip()
    if reason:
        summary.append(reason[:512])
    steps = manifest.get("steps")
    latest = steps[-1] if isinstance(steps, list) and steps else None
    if rows and rows[-1][7] == "failed_attempt" and isinstance(latest, dict):
        rollback = latest.get("rollback")
        if isinstance(rollback, dict) and rollback.get("performed") is True:
            where = f"Step {_monitor_text(rows[-1][0])}" if rows[-1][0] is not None else "Last attempt"
            if rollback.get("verified") is True:
                summary.append(f"{where} failed. The solver verified rollback to the previous state.")
            else:
                summary.append(f"{where} failed. Rollback was attempted without confirmed recovery.")
    if (run and run.get("result") and run["result"][0] != 0) or status in ("failed", "stopped"):
        suggestion = _run_guidance(reason or summary[0])
        if pressure and any(word in reason.lower() for word in
                            ("iteration limit", "line search", "line-search", "converge",
                             "step too small", "stagnat", "factoriz", "positive definite")):
            hint = _pressure_settings(linear, method, search)
            if hint:
                suggestion = (
                    "Check supports and pressure rims. An open follower load can give "
                    "a nonsymmetric system." + hint + " Use a fresh folder. Verify force balance.")
        if suggestion:
            summary.append(suggestion)
    return summary, rows


_MONITOR_LABELS = ("Step", "Time", "Δt", "Iterations", "Last ‖grad‖", "Contacts", "Wall (s)", "Outcome", "Stop reason")


def _monitor_text(value):
    if value is None:
        return "—"
    return format(value, ".6g") if isinstance(value, float) else str(value)


def _monitor_report(summary, rows, stop_details=None):
    lag = rows and len(rows[0]) > 9
    extra = ("Lagging", "Lag updates", "Lag residual (objective)", "Lag tolerance") if lag else ()
    include = (stop_details is not None and len(stop_details) == len(rows)
               and any(d[0] is not None or d[1] for d in stop_details))
    if include:
        extra += ("Final directional derivative", "Earlier slope stops",
                  "Last earlier slope subsolve", "Derivative at that subsolve")
    entries = ["\t".join(_MONITOR_LABELS + extra)]
    for i, row in enumerate(rows):
        fields = row[:9]
        if lag:
            fields += row[9] or (None,) * 4
        if include:
            fields += stop_details[i]
        entries.append("\t".join(map(_monitor_text, fields)))
    return summary + "\n\n" + "\n".join(entries)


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
    dialog.resize(966, 466)
    layout = QtWidgets.QVBoxLayout(dialog)
    summary = QtWidgets.QLabel()
    summary.setTextFormat(QtCore.Qt.PlainText)
    summary.setWordWrap(True)
    summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    layout.addWidget(summary)
    table = QtWidgets.QTableWidget(0, len(_MONITOR_LABELS))
    table.setHorizontalHeaderLabels(_MONITOR_LABELS)
    table.horizontalHeaderItem(3).setToolTip(
        "Accepted steps sum all reported subsolve iterations. "
        "Failures show only the count in the final stop record, when available.")
    table.horizontalHeaderItem(4).setToolTip("Gradient norm from the last recorded subsolve.")
    table.horizontalHeaderItem(len(_MONITOR_LABELS) - 1).setToolTip(
        "Final stop for this step. Hover for the solver message, signed derivative "
        "and earlier slope stops when recorded.")
    table.verticalHeader().hide()
    table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
    # A new stop summary can change the height above the table in the
    # next layout pass. Only follow the tail for an already pinned view.
    follow = QtCore.QTimer(table)
    follow.setSingleShot(True)
    follow.timeout.connect(table.scrollToBottom)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
    for column in (0, 3, 5, 7, 8):
        header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
    layout.addWidget(table)
    hint = QtWidgets.QLabel("Latest 60 records. Hover over Stop reason or Lagging for details. "
                            "The last subsolve’s gradient alone cannot establish force balance. "
                            "A dash means unavailable.")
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
        stop_details = []
        try:
            dialog.setWindowTitle("Run Monitor  •  " + node.path())
            lines, rows = _monitor_snapshot(node, cache, stop_details=stop_details)
        except hou.ObjectWasDeleted:
            dialog.close()
            return
        except (hou.Error, ValueError, OSError) as exc:
            lines, rows = [f"Cannot read the current run. {exc}"], []
            stop_details.clear()
        bar = table.verticalScrollBar()
        at_end = bar.value() == bar.maximum()
        message = "\n".join(lines)
        summary_changed = message != summary.text()
        if summary_changed:
            summary.setText(message)
        changed = rows != cache.get("rows") or stop_details != cache.get("stop_details")
        if changed:
            columns = len(rows[0]) if rows else len(_MONITOR_LABELS)
            if table.columnCount() != columns:
                table.setColumnCount(columns)
                if columns > len(_MONITOR_LABELS):
                    label = QtWidgets.QTableWidgetItem("Lagging")
                    label.setToolTip("Did the updated model meet its tolerance? Hover for values.")
                    table.setHorizontalHeaderItem(9, label)
                    header.setSectionResizeMode(9, QtWidgets.QHeaderView.ResizeToContents)
            table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                for c, value in enumerate(row):
                    text = _monitor_text(value)
                    if c == 7 and value == "failed_attempt":
                        text = "Failed attempt"
                    if c == 8:
                        text = _monitor_stop_label(value)
                    if c == 9 and value:
                        text = _MONITOR_LAG[value[0]]
                    item = QtWidgets.QTableWidgetItem(text)
                    if c == 9 and value:
                        item.setToolTip(_monitor_lag_tip(value))
                        if value[0] == "not converged":
                            font = item.font()
                            font.setBold(True)
                            item.setFont(font)
                    if c == 8 and (value or stop_details[r][0] is not None or stop_details[r][1]):
                        import html
                        tip = html.escape(_monitor_stop_tip(value, stop_details[r]))
                        item.setToolTip("<p>" + tip.replace("\n", "<br>") + "</p>")
                        if value == _SLOPE_STOP:
                            font = item.font()
                            font.setBold(True)
                            item.setFont(font)
                    table.setItem(r, c, item)
            cache.update(rows=rows, stop_details=stop_details)
        if at_end and (changed or summary_changed):
            table.scrollToBottom()
            follow.start(0)
    def copy_report():
        hou.ui.copyTextToClipboard(_monitor_report(
            summary.text(), cache.get("rows", ()), cache.get("stop_details")))
    def retire(*_):
        timer.stop()
        follow.stop()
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
