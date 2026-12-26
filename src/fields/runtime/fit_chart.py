"""Optimization history. All data and tools live inside this asset."""
_FIT_WINDOWS = {}


def _fit_plot_series(history, key):
    values = np.array([row[key] for row in history], dtype=np.float64)
    if key == "relative_rms":
        values *= 100.
    return values


def _paint_fit(painter, rect, values, marker, log_scale):
    from PySide6 import QtCore, QtGui

    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.fillRect(rect, QtGui.QColor("#192129"))
    graph = QtCore.QRectF(rect).adjusted(92, 22, -30, -58)
    if graph.width() < 1 or graph.height() < 1:
        return
    scaled = np.log10(values) if log_scale else values
    low, high = float(scaled.min()), float(scaled.max())
    pad = .05 * (high - low or abs(low) or 1.)
    low, high = low - pad, high + pad
    align = QtCore.Qt.AlignmentFlag
    ink = QtGui.QColor("#d3dee3")
    graph_line = QtGui.QColor("#374550")
    last = len(values)-1

    def x(i):
        return graph.left() + graph.width() * (i/last if last else .5)

    def y(v):
        return graph.bottom() - graph.height() * (v-low)/(high-low)

    for row in range(5):
        tick = low + row * (high-low)/4
        pos = y(tick)
        painter.setPen(graph_line)
        painter.drawLine(QtCore.QLineF(graph.left(), pos, graph.right(), pos))
        painter.setPen(ink)
        text = f"{10**tick:.3g}" if log_scale and -300 < tick < 300 else (
            f"10^{tick:.3g}" if log_scale else f"{tick:.4g}")
        painter.drawText(QtCore.QRectF(3, pos-12, 81, 24), align.AlignRight | align.AlignVCenter, text)
    for index in np.rint(np.linspace(0, last, min(last+1, 7))).astype(int):
        painter.drawText(QtCore.QRectF(x(index)-32, graph.bottom()+2, 64, 22), align.AlignCenter, str(index))
    painter.drawText(QtCore.QRectF(graph.left(), graph.bottom()+25, graph.width(), 22), align.AlignCenter,
                     "Optimization iteration")
    points = [QtCore.QPointF(x(i), y(v)) for i, v in enumerate(scaled)]
    painter.setPen(QtGui.QPen(QtGui.QColor("#54c6c0"), 2.25))
    painter.drawPolyline(QtGui.QPolygonF(points))
    if last < 60:
        painter.setBrush(QtGui.QColor("#54c6c0"))
        for point in points:
            painter.drawEllipse(point, 1.5, 1.5)
    accent = QtGui.QColor("#ffac59")
    painter.setPen(QtGui.QPen(accent, 1.2, QtCore.Qt.DashLine))
    painter.drawLine(QtCore.QLineF(x(marker), graph.top(), x(marker), graph.bottom()))
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(accent)
    painter.drawEllipse(points[marker], 5., 5.)


def _fit_window(node, history):
    from PySide6 import QtCore, QtGui, QtWidgets

    sid, folder = node.sessionId(), _folder(node)
    last = len(history)-1

    def current():
        obj = hou.nodeBySessionId(sid)
        try:
            if obj and _folder(obj) == folder:
                return obj
        except _INPUT_ERRORS:
            pass
        return None

    class Plot(QtWidgets.QWidget):
        def paintEvent(self, event):
            painter = QtGui.QPainter(self)
            try:
                _paint_fit(painter, self.rect(), self.series, self.index, self.log_scale)
            finally:
                painter.end()

        def mousePressEvent(self, event):
            if event.button() != QtCore.Qt.LeftButton:
                return
            obj = current()
            if not obj:
                return
            fraction = (event.position().x()-92)/max(1, self.width()-122)
            step = int(round(max(0., min(fraction, 1.))*last))
            if obj.evalParm("frame_mode") == "playbar":
                hou.setFrame(obj.evalParm("start_frame") + step)
            elif not (obj.parm("frame_mode").keyframes() or obj.parm("result_step").keyframes()):
                obj.setParms(dict(frame_mode="step", result_step=step))
            else:
                _status("This step is animated. Select it with the existing control.")
                return
            obj.parm("view_results").set(1)
            self.window().follow()

    class Chart(QtWidgets.QDialog):
        def __init__(self):
            super().__init__(hou.qt.mainWindow())
            self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            self.setWindowTitle(f"PolyFEM   ·   Fit History   /   {node.name()}")
            self.setMinimumSize(480, 340)
            self.resize(650, 416)
            layout = QtWidgets.QVBoxLayout(self)
            controls = QtWidgets.QHBoxLayout()
            self.metric = QtWidgets.QComboBox()
            for name, key in (("RMS error", "rms"), ("Error as % of target", "relative_rms"),
                              ("Objective", "objective"), ("Peak point error", "peak_error"),
                              ("Minimum cell ratio", "min_volume_ratio"), ("Minimum rest coordinate", "min_coordinate"),
                              ("Maximum rest coordinate", "max_coordinate"), ("Young’s modulus", "E")):
                if key in history[0] and (key != "E" or "min_coordinate" not in history[0]):
                    self.metric.addItem(name, key)
            self.log = QtWidgets.QCheckBox("Log scale")
            self.log.setChecked(True)
            self.value = QtWidgets.QLabel()
            controls.addWidget(self.metric)
            controls.addWidget(self.log)
            controls.addStretch(1)
            controls.addWidget(self.value)
            layout.addLayout(controls)
            self.plot = Plot()
            self.plot.setCursor(QtCore.Qt.CrossCursor)
            layout.addWidget(self.plot, 1)
            layout.addWidget(QtWidgets.QLabel("Click the graph to inspect an iteration. The marker follows Results."))
            self.plot.index = 0
            self.metric.currentIndexChanged.connect(self.change_series)
            self.log.toggled.connect(self.change_series)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.follow)
            self.timer.start(200)
            self.change_series()

        def change_series(self):
            self.plot.series = _fit_plot_series(history, self.metric.currentData())
            positive = bool(np.all(self.plot.series > 0))
            self.log.setEnabled(positive)
            if not positive:
                self.log.setChecked(False)
            self.plot.log_scale = positive and self.log.isChecked()
            self.follow(force=True)

        def follow(self, force=False):
            obj = current()
            if not obj:
                self.close()
                return
            mode = obj.evalParm("frame_mode")
            step = (int(hou.frame())-obj.evalParm("start_frame") if mode == "playbar"
                    else obj.evalParm("result_step") if mode == "step" else last)
            index = max(0, min(step, last))
            if force or self.plot.index != index:
                self.plot.index = index
                self.value.setText(f"Iteration {index}   ·   {self.plot.series[index]:.7g}")
                self.plot.update()

        def closeEvent(self, event):
            self.timer.stop()
            _FIT_WINDOWS.pop(sid, None)
            super().closeEvent(event)

    return Chart()


def show_fit_history(kwargs):
    node = kwargs["node"]
    try:
        sim, _, _ = _result_context(node, make_collection=True)
        if sim not in _OPT:
            raise hou.NodeError("Open an optimization to inspect its history.")
        history = _read_json(_folder(node) / "output" / "optimization.json")["history"]
        if not hou.isUIAvailable():
            return history
        old = _FIT_WINDOWS.get(node.sessionId())
        if old is not None:
            old.close()
        window = _fit_window(node, history)
        _FIT_WINDOWS[node.sessionId()] = window
        window.show()
        window.raise_()
        return window
    except _RESULTS_ERRORS + (ImportError,) as exc:
        _message(str(exc))
        return None
