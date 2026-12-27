"""Choose Gmsh boundaries without accidentally constraining a measurement."""


def _boundary_label(name):
    # A Gmsh label is data. Never introduce HScript expansion or a multi-line
    # expression when a file-supplied label is put in an editable string parm.
    return " ".join(str(name).split()).replace("$", "＄").replace("`", "｀")[:160]


def _pick_boundaries(parent, pending, skipped, unmatched):
    from PySide6 import QtCore, QtWidgets
    dialog = QtWidgets.QDialog(hou.qt.mainWindow())
    dialog.setWindowTitle("Gmsh Surfaces  •  " + parent.name())
    dialog.setObjectName("polyfem_gmsh_surfaces")
    many = len(pending) > 8
    dialog.resize(590, 485 if many else 195 + 23 * len(pending))
    layout = QtWidgets.QVBoxLayout(dialog)
    title = QtWidgets.QLabel("Choose named surfaces to import as sidesets.")
    layout.addWidget(title)
    search = QtWidgets.QLineEdit()
    if many:
        search.setPlaceholderText("Find by name, tag or subdomain")
        search.setClearButtonEnabled(True)
        layout.addWidget(search)
    box = QtWidgets.QListWidget()
    layout.addWidget(box)
    for vol, tag, label, _, count in pending:
        item = QtWidgets.QListWidgetItem(
            f"{label}    •    Tag {tag}    •    Subdomain {vol}    •    {count:,} faces")
        item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
        item.setCheckState(QtCore.Qt.Unchecked if many else QtCore.Qt.Checked)
        box.addItem(item)
    row = QtWidgets.QHBoxLayout()
    def select(state):
        with QtCore.QSignalBlocker(box):
            for j in range(box.count()):
                if not box.item(j).isHidden():
                    box.item(j).setCheckState(state)
        status()
    for text, state in (("All shown" if many else "All", QtCore.Qt.Checked),
                        ("Clear shown" if many else "None", QtCore.Qt.Unchecked)):
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(lambda unused=False, value=state: select(value))
        row.addWidget(button)
    row.addStretch()
    count = QtWidgets.QLabel()
    row.addWidget(count)
    layout.addLayout(row)
    if skipped or unmatched:
        note = QtWidgets.QLabel(
            f"Already present and left unchanged: {skipped}. "
            f"Interior or unmatched faces skipped: {unmatched}.")
        note.setWordWrap(True)
        layout.addWidget(note)
    fixed = QtWidgets.QCheckBox("Fix all three displacement components on the selected surfaces")
    layout.addWidget(fixed)
    hint = QtWidgets.QLabel()
    hint.setWordWrap(True)
    layout.addWidget(hint)
    footer = QtWidgets.QDialogButtonBox()
    create = footer.addButton("Create", QtWidgets.QDialogButtonBox.AcceptRole)
    footer.addButton(QtWidgets.QDialogButtonBox.Cancel)
    layout.addWidget(footer)
    footer.accepted.connect(dialog.accept)
    footer.rejected.connect(dialog.reject)
    def chosen():
        return [v for i, v in enumerate(pending) if box.item(i).checkState() == QtCore.Qt.Checked]
    def status(*_):
        items = chosen()
        hidden = sum(box.item(i).isHidden() and box.item(i).checkState() == QtCore.Qt.Checked
                     for i in range(box.count()))
        hidden_note = f" ({hidden} hidden)" if hidden else ""
        count.setText(f"{len(items)} selected{hidden_note}  •  {sum(v[4] for v in items):,} faces")
        create.setEnabled(bool(items))
        create.setText("Create Fixed Supports" if fixed.isChecked() else "Create Measurements")
        hint.setText("Each selected surface will be held at zero displacement." if fixed.isChecked()
                     else "Measurement only. No loads or supports will be added. "
                          "Add conditions later in the sideset controls.")
    def filter_list(text):
        words = text.casefold().split()
        for i in range(box.count()):
            item = box.item(i)
            item.setHidden(not all(w in item.text().casefold() for w in words))
        status()
    if many:
        search.textChanged.connect(filter_list)
    box.itemChanged.connect(status)
    fixed.toggled.connect(status)
    status()
    try:
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return [], False
        return chosen(), fixed.isChecked()
    finally:
        dialog.deleteLater()
