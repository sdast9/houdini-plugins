"""Optional, read-only data review and explicit source-column mapping. Houdini UI only."""
_IB_WINDOWS = {}


def ib_window(node, key, title, width, height):
    from PySide6 import QtWidgets as W, QtCore as C
    token = (node.sessionId(), key)
    old = _IB_WINDOWS.get(token)
    if old is not None:
        old.close()
    dialog = W.QDialog(hou.qt.mainWindow())
    dialog.setWindowTitle("PolyFEM   /   "+title+"    ·    "+node.name())
    dialog.setAttribute(C.Qt.WA_DeleteOnClose,True)
    dialog.setMinimumSize(610,420)
    dialog.resize(width,height)
    dialog.setStyleSheet("""
      QDialog {background:#23292d; color:#ebf1f4}
      QDialog QLabel {color:#e8eff3; background:transparent}
      QDialog QLabel#heading {font-weight:600; font-size:19px}
      QDialog QLabel#subtitle {color:#b9cad1}
      QDialog QLabel#feedback {color:#ffbd88}
      QDialog QTableView {background:#1c2226; alternate-background-color:#252d32;
          border:1px solid #39474d; gridline-color:#37444b; color:#edf4f7;
          selection-background-color:#236266; selection-color:white}
      QDialog QHeaderView::section {background:#303a40; color:#c9d6dc; padding:5px; border:0}
      QDialog QPushButton#apply {background:#23736f; color:white; border:0; padding:7px 15px; border-radius:4px}
      QDialog QPushButton#apply:hover {background:#2c8b84}
    """)
    def done(*args):
        if _IB_WINDOWS.get(token) is dialog:
            _IB_WINDOWS.pop(token,None)
    dialog.finished.connect(done)
    _IB_WINDOWS[token] = dialog
    dialog.box = W.QVBoxLayout(dialog)
    dialog.box.setSpacing(10)
    dialog.box.setContentsMargins(18,16,18,16)
    return dialog


def ib_label(dialog, text, style="subtitle"):
    from PySide6 import QtWidgets as W, QtCore as C
    label = W.QLabel()
    label.setObjectName(style)
    label.setTextFormat(C.Qt.PlainText)
    label.setText(text)
    label.setWordWrap(True)
    dialog.box.addWidget(label)
    return label


def ib_map_source(node, group, index):
    def raw(key):
        p = node.parm(f"{group}_{key}{index}")
        ib_require(p is not None,"This channel has moved. Reopen Map Columns.")
        return p.unexpandedString() if key in ("map","table") and not p.keyframes() else p.evalAsString()
    if raw("source") == "csv":
        source = Path(raw("file")).expanduser()
        ib_require(source.is_file(), "Choose a readable table first.")
        text = source.read_text(encoding="utf-8-sig")
    else:
        ib_require(group == "data" and raw("source") == "table","Choose a CSV, TSV or pasted table.")
        text = raw("table")
    text = text.lstrip("\ufeff").strip(" \r\n")
    ib_require(text, "Choose a table with column headings.")
    return raw("name"), raw("map"), text


def ib_column_names(group):
    if group == "case":
        return ("case","value","role","kind","unit","region","support","dx","dy","dz","lock","weight","enabled","note")
    return ("case","id","value","component","kind","unit","sigma","weight","region","scope","role","frame",
            "x","y","z","point","i","j","k","coord_unit", *_IB_COLUMNS,
            "x2","y2","z2","i2","j2","k2","shear","rho","group","enabled","note")


def ib_map_columns(kwargs):
    node = kwargs["node"]
    try:
        match = re.fullmatch(r"(data|case)_columns(\d+)", kwargs["parm"].name())
        ib_require(match is not None, "Open Map Columns from an experiment or a data channel.")
        group, index = match.groups()
        name, mapping, text = ib_map_source(node,group,index)
        old = ib_aliases(mapping,name)
        tokens = ib_column_names(group)
        reader = csv.reader(io.StringIO(text), delimiter="\t" if "\t" in text.splitlines()[0] else ",", strict=True)
        header = [s.strip() for s in next(reader)]
        folded = [s.lower() for s in header]
        ib_require(all(folded) and len(set(folded)) == len(header), "Use unique, nonempty source column names.")
        rows = list(itertools.islice((r for r in reader if any(r)),3))
        ib_require(rows and all(len(r)==len(header) for r in rows),"Check the number of values in the first three rows.")
        if not hou.isUIAvailable():
            return header
        from PySide6 import QtWidgets as W, QtCore as C
        dialog = ib_window(node,group+index,"Map Columns",880,570)
        ib_label(dialog,("Measurement " if group=="data" else "Experiment ")+index+"   /   "+name,"heading")
        ib_label(dialog, "Choose the meaning of each source column or skip it explicitly. "
                 +("Use value for the selected quantity. Use ux for displacement, fx for grip force, probe_force for axial indentation or exx for strain. "
                   "You can type a component uncertainty such as sigma_ux." if group=="data" else
                   "Include case and value. For tracked boundary motion and nodal forces, value scales the readings."))
        table = W.QTableWidget(len(header),2+len(rows))
        table.setAlternatingRowColors(True)
        table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        table.setHorizontalHeaderLabels(["Source header","Use as"]+[f"Row {i+1}" for i in range(len(rows))])
        table.verticalHeader().setDefaultSectionSize(34)
        table.setColumnWidth(0,190)
        table.setColumnWidth(1,194)
        table.horizontalHeader().setStretchLastSection(True)
        dialog.box.addWidget(table,1)
        dialog.pickers = []
        examples = {"-":"Skip this column", "value":"Selected quantity", "case":"Experiment name",
                    "id":"Sample ID", "unit":"Measurement unit", "sigma":"Uncertainty", "role":"Fit or check",
                    "point":"Rest point ID", "i":"Pixel column", "j":"Pixel row", "k":"Slice",
                    "group":"Error group", "rho":"Shared error"}
        allowed = set(tokens)|{"-"}
        if group == "data":
            allowed.update(prefix+key for key in _IB_COLUMNS for prefix in ("sigma_", "weight_", "unit_"))
        for i, (title,key) in enumerate(zip(header,folded)):
            table.setItem(i,0,W.QTableWidgetItem(title))
            for j, record in enumerate(rows):
                table.setItem(i,j+2,W.QTableWidgetItem(record[i]))
            choice = W.QComboBox()
            choice.setEditable(True)
            choice.setInsertPolicy(W.QComboBox.NoInsert)
            choice.setMaxVisibleItems(15)
            choice.addItem("Choose a column…","")
            for k in ("-",*tokens):
                choice.addItem(k+("    "+examples[k] if k in examples else ""),k)
            desired = old.get(key, key if key in allowed else "")
            at = choice.findData(desired)
            if at >= 0:
                choice.setCurrentIndex(at)
            else:
                choice.setEditText(desired)
            table.setCellWidget(i,1,choice)
            dialog.pickers.append(choice)
        feedback = ib_label(dialog, "The mapping changes this node only. Your original table stays intact.")
        bar = W.QHBoxLayout()
        bar.addStretch(1)
        cancel = W.QPushButton("Cancel")
        cancel.clicked.connect(dialog.reject)
        apply = W.QPushButton("Use Mapping")
        apply.setObjectName("apply")
        def commit(*args):
            try:
                ib_require((name,mapping,text)==ib_map_source(node,group,index),
                           "The source or header mapping changed. Reopen Map Columns.")
                edits = []
                for src,box in zip(folded,dialog.pickers):
                    dest = (box.currentData() if box.currentText()==box.itemText(box.currentIndex())
                            else box.currentText().strip().lower())
                    ib_require(dest in allowed, f"Choose a meaning or skip {src!r}.")
                    if src != dest:
                        edits.append(src+"="+dest)
                stream = io.StringIO()
                csv.writer(stream,lineterminator="\n").writerow(edits)
                new = stream.getvalue().rstrip()
                data = ib_table(text,name,new)
                if group=="case":
                    ib_require(all("case" in r and "value" in r for r in data),
                               "Every enabled load step needs case and value.")
                else:
                    ib_require(all(bool("value" in r) != bool(set(r)&set(_IB_COLUMNS)) for r in data),
                               "Use one value or one or more measured components per row.")
                param = node.parm(f"{group}_map{index}")
                ib_require(not param.keyframes() and not param.isLocked(),"Header Mapping must be an editable constant.")
                with hou.undos.group("Map inverse study columns"):
                    param.set(new,follow_parm_reference=False)
                dialog.accept()
            except _IB_UI_ERRORS as exc:
                feedback.setStyleSheet("color:#ffbd88")
                feedback.setText(str(exc))
        apply.clicked.connect(commit)
        bar.addWidget(cancel)
        bar.addWidget(apply)
        dialog.box.addLayout(bar)
        dialog.show()
        return dialog
    except _IB_UI_ERRORS as exc:
        return ib_error(node,exc)


def ib_inspector(node, study):
    """Virtual table keeps full-field tracking data usable without creating one widget per sample."""
    from PySide6 import QtWidgets as W, QtCore as C, QtGui as G
    dialog = ib_window(node,"review","Review Measurements",1040,640)
    rows = study.rows
    prediction = None
    note = "Unloaded coordinates and converted measurements are shown in model units."
    if node.evalParm("view_results"):
        try:
            root, data, _ = ib_finished(node)
            if rows:
                source = root/"measurements.csv"
                ib_require(ib_file_sha(source)==data["measured_digest"],"Saved readings changed.")
                with source.open(encoding="utf-8",newline="") as stream:
                    prediction = [float(r["predicted"]) for r in csv.DictReader(stream)]
                ib_require(len(prediction)==len(rows),"Saved count changed.")
                note = "Verified predictions at the saved parameters. Error / σ uses predicted minus measured."
        except _IB_UI_ERRORS as exc:
            prediction = None
            note = "Showing inputs only. "+str(exc)
    ib_label(dialog,f"{len(rows):,} values    /    {len(study.cases)} experiments    /    "
             f"{len(rows)-int(study.fit.sum()):,} held out","heading")
    ib_label(dialog,note)
    bar = W.QHBoxLayout()
    dialog.selects = []
    for key, label in (("case","All experiments"),("channel","All channels"),("role","Both sets")):
        box = W.QComboBox()
        box.addItem(label,None)
        for value in dict.fromkeys(r[key] for r in rows):
            box.addItem(({"fit":"Training","check":"Held out"}.get(value,value) if key=="role" else value),value)
        bar.addWidget(box)
        dialog.selects.append((key,box))
    dialog.query = W.QLineEdit()
    dialog.query.setPlaceholderText("Find sample, quantity, region or frame")
    dialog.query.setClearButtonEnabled(True)
    bar.addWidget(dialog.query,1)
    dialog.box.addLayout(bar)
    columns = ["Experiment","Set","Channel","Sample","Quantity","Measured","σ","Unit"]
    if prediction is not None:
        columns += ["Predicted","Error / σ"]
    columns += ["Location or region","Frame","Weight","Group","ρ","End point","Scope","Shear"]
    def position(x):
        return ", ".join(f"{q:.6g}" for q in x)
    class Model(C.QAbstractTableModel):
        def __init__(self):
            super().__init__(dialog)
            self.ids = range(len(rows))

        def rowCount(self, parent=C.QModelIndex()):
            return 0 if parent.isValid() else len(self.ids)

        def columnCount(self, parent=C.QModelIndex()):
            return 0 if parent.isValid() else len(columns)

        def headerData(self, i, direction, role):
            if role == C.Qt.DisplayRole:
                return columns[i] if direction==C.Qt.Horizontal else str(self.ids[i]+1)

        def data(self, idx, role):
            if not idx.isValid() or idx.row()>=len(self.ids):
                return None
            i = self.ids[idx.row()]
            r = rows[i]
            col = columns[idx.column()]
            if role == C.Qt.ForegroundRole:
                if col=="Set":
                    return G.QColor("#ffbd88" if r["role"]=="check" else "#6ddcc9")
                if col=="Error / σ" and abs(prediction[i]-r["observed"])>2*r["sigma"]:
                    return G.QColor("#ffbd88")
            if role not in (C.Qt.DisplayRole,C.Qt.ToolTipRole):
                return None
            val = [r["case"],"Held out" if r["role"]=="check" else "Training",r["channel"],r["sample"],
                   (r["kind"].replace("_"," ")+" "+r["component"]).rstrip(),r["observed"],r["sigma"],r["unit"]]
            if prediction is not None:
                val += [prediction[i],(prediction[i]-r["observed"])/r["sigma"]]
            val += [position(r["pos"]) if r["pos"] is not None else r["region"],r["frame"],
                    study.weights[i],r["group"],r["rho"],position(r["end"]) if r["end"] is not None else "",
                    r["scope"],r["shear"]]
            item = val[idx.column()]
            return str(item) if isinstance(item,str) or role==C.Qt.ToolTipRole else f"{item:.7g}"

    table = dialog.table = W.QTableView()
    model = Model()
    table.setModel(model)
    table.setAlternatingRowColors(True)
    table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    table.setHorizontalScrollMode(W.QAbstractItemView.ScrollPerPixel)
    table.verticalHeader().setDefaultSectionSize(26)
    for i,k in enumerate(columns):
        table.setColumnWidth(i,{"Set":82,"σ":76,"Unit":54,"Quantity":139,"Location or region":181,
                                 "End point":166,"ρ":60,"Sample":80}.get(k,108))
    dialog.box.addWidget(table,1)
    footer = ib_label(dialog,"")
    def refresh(*args):
        active = [(k,b.currentData()) for k,b in dialog.selects if b.currentIndex()>0]
        query = dialog.query.text().strip().casefold()
        model.beginResetModel()
        model.ids = [i for i,r in enumerate(rows) if all(r[k]==v for k,v in active)
                     and (not query or query in " ".join(r[k] for k in ("sample","kind","component","region","group","frame","scope","shear")).casefold())]
        model.endResetModel()
        footer.setText(f"{len(model.ids):,} of {len(rows):,} rows    ·    Length {study.units.labels['length']}    ·    "
                       f"Force {study.units.labels['force']}    ·    Stress {study.units.labels['stress']}    ·    "
                       "Weight includes the case and balancing settings.")
    for _, box in dialog.selects:
        box.currentIndexChanged.connect(refresh)
    dialog.query.textChanged.connect(refresh)
    refresh()
    summary = W.QPlainTextEdit(study.summary())
    summary.setReadOnly(True)
    summary.setMaximumHeight(108)
    dialog.box.addWidget(summary)
    close = W.QPushButton("Close")
    close.clicked.connect(dialog.accept)
    dialog.box.addWidget(close,0,C.Qt.AlignRight)
    dialog.show()
    return dialog
