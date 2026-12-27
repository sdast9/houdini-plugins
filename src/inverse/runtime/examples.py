"""Editable synthetic studies and blank calibration tables. No user measurements leave the host."""
def ib_set_group(node, group, rows):
    count, keys = _IB_FIELDS[group]
    node.parm(count).set(0)
    node.parm(count).set(len(rows))
    for i, row in enumerate(rows, 1):
        for key, value in row.items():
            if key not in keys:
                continue
            name = f"{group}_{key}{i}"
            if key in _IB_TRIPLES:
                node.parmTuple(name).set(value, follow_parm_references=False)
            else:
                node.parm(name).set(value, follow_parm_reference=False)


def ib_table_text(rows):
    stream = io.StringIO()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().rstrip()


def ib_example(node, key):
    section = node.type().definition().sections()["Examples.json"].contents()
    recipe = json.loads(section)[key]
    with hou.undos.group("Set up inverse biomechanics example"):
        for k in (*_IB_OPTIONS, "thickness", "size", "divisions", "show_fibers", "show_probe", "color_mode", "cutaway",
                  "deformation", "show_samples", "glyph_scale", "view_case", "profile", "steps",
                  *("tube_"+item for item in _IB_TUBE)):
            node.parm(k).revertToDefaults()
        node.setParms(dict(example=key, mesh_source=recipe["mesh"], size=recipe.get("size", 1.),
                           divisions=recipe.get("divisions",2), view_results=0,
                           show_fibers=int(key in ("tube", "tracking", "inclined","mixed", "indentation")),
                           refine=recipe.get("refine", "off"), guide_text=ib_wrap(recipe["note"])))
        if recipe.get("settings"):
            node.setParms(recipe["settings"])
        node.parm("run_path").set("")
        node.parm("run_status").set("Ready")
        node.parm("view_summary").set("Setup shows the reference geometry.")
        units = {"length": "mm", "stress": "MPa", "force": "N", **recipe.get("units", {})}
        node.setParms({k+"_unit": v for k, v in units.items()})
        ib_set_group(node, "region", recipe.get("regions", []))
        ib_set_group(node, "material", recipe["materials"])
        ib_set_group(node, "case", recipe["cases"])
        ib_set_group(node, "extra", [dict(row, case=c["name"]) for c in recipe["cases"] for row in c.get("extra", [])])
        ib_set_group(node, "frame", recipe.get("frames", []))
        channels = []
        for ch in recipe["channels"]:
            if "rows" in ch:
                ch.update(source="table", table=ib_table_text(ch["rows"]))
            channels.append(ch)
        ib_set_group(node, "data", channels)
        variables = []
        for v in recipe["variables"]:
            owner, prop = v["target"].rsplit(".", 1)
            variables.append(dict(v, owner=owner, key=prop))
        ib_set_group(node, "variable", variables)
        ib_set_group(node, "link", [])
        for name, value in (("setup_report", "Use Check Setup to inspect the new study."),
                            ("data_summary", "Open Preview Data to inspect the example."),
                            ("result_report", "Run to calculate this example.")):
            node.parm(name).set(value)
    return ib_check({"node":node})


def ib_load_example(kwargs):
    node = kwargs["node"]
    try:
        ib_require(not ib_running(node), "Wait for the running study or stop it first.")
        return ib_example(node, node.evalParm("example"))
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_guide(kwargs):
    message = (
        "1. Start with a synthetic example or choose an unloaded mesh. Decide on model units.\n\n"
        "2. Enter known loads and supports on Experiments. Positive pressure acts into the solid. "
        "For indentation set the probe geometry, depth and at least two increments on Solver. "
        "Use a different name for each independent load. Reserve one for prediction.\n\n"
        "3. On Data, add one channel per instrument. Use CSV, pasted rows, a single value or SOP "
        "attributes. A channel can mix components. Leave missing readings blank. Set uncertainty "
        "in the same units as the readings. Define image coordinates on Registration.\n\n"
        "4. Use Fit to choose a few coefficients and physical limits. Check Sensitivity before "
        "fitting an uncertain combination. Then choose Fit Parameters, Check Setup and Run Background. "
        "For a difficult load, try four Load Increments on Solver and compare with eight.\n\n"
        "5. Open Results and View Report. Check error, rank, alternative starts, held-out cases "
        "and mesh sensitivity. Reproduce the experiment before interpreting tissue properties.\n\n"
        "The help card includes input conventions, examples and restrictions.")
    if hou.isUIAvailable():
        hou.ui.displayMessage(message, title="Inverse biomechanics")
    return message


def ib_templates(kwargs):
    node = kwargs["node"]
    try:
        dest = ib_next_path(node, "templates")
        dest.mkdir(parents=True, mode=0o700)
        tables = {
            "boundary_motion": "case,point,ux,unit\npull,1,0.05,mm\npull,3,0.06,mm\n",
            "nodal_forces": "case,point,fx,fy,unit\npull,1,3,0,N\npull,3,2,0,N\n",
            "load_series": "case,role,kind,value,unit,dx,dy,dz\npull_1,fit,force,5,N,1,0,0\npull_2,check,force,8,N,1,0,0\n",
            "grip_force": "case,region,fx,fy,fz,unit,sigma\npull,xmax,5,,,N,0.05\n",
            "gauge_pressure": "case,pressure,unit,sigma\ncompress,15,mmHg,0.5\n",
            "registered_3d": "case,id,x,y,z,ux,uy,uz,unit,sigma\npull,A,0.8,0.5,0.5,0.04,0,0,mm,0.001\n",
            "camera_2d": "case,id,frame,i,j,du,dv,unit,sigma\npull,A,camera,15,20,2.5,0,px,0.1\n",
            "image_strain": "case,frame,i,j,kind,euu,evv,euv,unit,sigma\npull,camera,15,20,image_green,5.125,0,0,%,0.1\n",
            "regional": "case,kind,scope,region,component,value,unit,sigma\npull,small,volume,body:1,xx,5,%,0.1\npull,displacement,surface,xmax,x,0.05,mm,0.001\n",
            "diameter": "case,x,y,z,x2,y2,z2,distance,unit,sigma\ninflate,-4,0,6,4,0,6,8.32,mm,0.01\n",
        }
        example = json.loads(node.type().definition().sections()["Examples.json"].contents())["indentation"]
        tables["indentation_depths"] = ib_table_text([
            dict(case=r["name"], value=r["value"], unit=example["units"]["length"], role=r["role"])
            for r in example["cases"]])+"\n"
        for key, ch in zip(("indenter_force", "indentation_front", "indentation_side"), example["channels"]):
            tables[key] = ib_table_text([dict(r, unit=ch["unit"], sigma=ch["sigma"]) for r in ch["rows"]])+"\n"
        for name, text in tables.items():
            (dest/(name+".csv")).write_text(text, encoding="utf-8")
        arrays, _ = IBCapture(node).load_mesh()
        m = IBMesh(arrays)
        with (dest/"rest_nodes.csv").open("w", encoding="utf-8", newline="") as f:
            np.savetxt(f, np.c_[np.arange(m.n), m.x], fmt="%d,%.17g,%.17g,%.17g", header="point,x,y,z", comments="")
        (dest/"README.txt").write_text(
            "Rows are synthetic examples of column layouts. Replace values and match case names, frames, units, "
            "grip type and registration to your study. Use either point or coordinates from rest_nodes.csv. "
            "Never interpret imported zeroes as missing values. For registered images set i, j and optionally k. "
            "For boundary_motion supply every driven point and only the prescribed components. "
            "For nodal_forces enter the actual point loads, without dividing by area. "
            "For the indentation CSVs load Spherical Indentation to set the two camera frames and regions. "
            "Use one indentation case with the depths CSV and a file on each of the three Data channels. "
            "See the asset help for conventions.\n", encoding="utf-8")
        node.parm("data_summary").set(f"Example tables and reference coordinates written to\n{dest}")
        return str(dest)
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_preview_data(kwargs):
    node = kwargs["node"]
    try:
        study = IBStudy(*IBCapture(node).collect())
        values = [f"{len(study.rows):,} scalar readings. Model units after conversion."]
        for r in study.rows[:8]:
            values.append(f"{r['case']} · {r['kind']} {r['component']}   {r['observed']:.6g} ± "
                          f"{r['sigma']:.4g} {r['unit']}   {r['role']}")
        text = "\n".join(values)
        node.parm("data_summary").set(ib_wrap(text))
        if hou.isUIAvailable():
            return ib_inspector(node,study)
        return text
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)
