"""Houdini-facing experimental design. Reuse the Fields & Flow tab and callback conventions."""
import hou

from fields.parms import _add, _tab, _button, _info, _text, _number


def menu(name, label, choices, help, selected=None):
    keys = tuple(k for k, _ in choices)
    return hou.StringParmTemplate(name, label, 1, default_value=(selected or keys[0],),
                                  menu_items=keys, menu_labels=tuple(v for _, v in choices), help=help)


def integer(name, label, default, lo, hi, help):
    return hou.IntParmTemplate(name, label, 1, default_value=(default,), min=lo, max=hi,
                               min_is_strict=True, help=help)


def path(name, label, help, directory=False):
    return hou.StringParmTemplate(name, label, 1, default_value=("$HIP/polyfem/$OS/" if directory else "",),
                                  string_type=hou.stringParmType.FileReference,
                                  file_type=hou.fileType.Directory if directory else hou.fileType.Any,
                                  tags={} if directory else {"filechooser_mode": "read"}, help=help)


def sop(name, label, help):
    return hou.StringParmTemplate(name, label, 1, string_type=hou.stringParmType.NodeReference,
                                  tags={"opfilter": "!!SOP!!", "oprelative": "."}, help=help)


def multi(name, title, group, help, count=1):
    m = hou.FolderParmTemplate(name, title, folder_type=hou.folderType.MultiparmBlock, default_value=count)
    m.setHelp(help)
    _add(m, hou.ToggleParmTemplate(group+"_use#", "Use #", default_value=True,
                                   help="Exclude a row temporarily without deleting it."))
    return m


def only(field, *tokens):
    return "{ "+" ".join(field+" != "+v for v in tokens)+" }"


_REGION = ("Select xmin, xmax, ymin, ymax, zmin or zmax. Use tag:10 for an exterior facet ID, "
           "body:2 for a volume ID, box:patch for a named region or group:patch for a SOP group. "
           "Surfaces require all nodes in a point group. Box selection uses facet or cell centers.")
_CASE = "Enter the experiment name or the unique case from a load series."
_CSV = ("CSV or tab-separated values with a header. Blank components are unobserved. "
        "Press Write Templates on Data for the supported columns.")
_MAP = ("Optional header mappings, separated by commas. Example  Load Cell=fx, Run=case, Timestamp=- . "
        "A dash explicitly excludes a column. All other columns must be recognized.")
_UNITS = ("Leave blank for model units. Examples include mm, N, kPa, MPa, mmHg, %, mL or px. "
          "Uncertainty is expressed in the same units as the measurement.")
_ROLES = (("fit", "Fit · Use in Search"), ("check", "Hold Out · Predict Only"))
_CONTROLS = (("force", "Total Force"), ("traction", "Uniform Traction"),
             ("displacement", "Prescribed Displacement"), ("pressure", "Follower Pressure"),
             ("tracked","Tracked Boundary Motion · CSV"), ("nodal","Nodal Forces · CSV"))
_LAWS = (("linear", "Linear Elastic"), ("neo", "Neo-Hookean"), ("corot", "Fixed Corotational"),
         ("mr", "Mooney–Rivlin"), ("ogden", "Ogden · One Term"),
         ("hgo", "Neo-Hookean + HGO Fibers"), ("goh", "Neo-Hookean + Dispersed Fibers"))
_KEYS = (("E", "Young’s Modulus · E"), ("nu", "Poisson Ratio · ν"), ("angle", "Fiber Angle · Degrees"),
         ("elevation", "Fiber Elevation · Degrees"),
         ("k1", "Fiber Stiffness · k₁"), ("k2", "Fiber Exponent · k₂"), ("kappa", "Dispersion · κ"),
         ("c1", "Mooney–Rivlin · c₁"), ("c2", "Mooney–Rivlin · c₂"), ("k", "Mooney–Rivlin · k"),
         ("alpha", "Ogden Exponent · α"), ("mu", "Ogden · μ"), ("D", "Ogden · D"),
         ("load", "Experiment Load or Travel"))
_OBS = (("displacement", "Displacement"), ("force", "Grip Force · Applied to Specimen"),
        ("probe_force", "Indenter Force · On the Probe"),
        ("pressure", "Measured Pressure · Unknown Load"), ("contact_pressure", "Mean Compressive Grip Pressure"),
        ("nominal_stress", "Nominal Grip Stress"), ("moment", "Grip Moment"), ("position", "Current Position"),
        ("green", "Green–Lagrange Strain"), ("small", "Infinitesimal Strain"), ("log", "Logarithmic Strain"),
        ("almansi", "Euler–Almansi Strain"), ("engineering", "Engineering Strain"), ("stretch", "Stretch Ratio"),
        ("image_green", "Image Plane · Green–Lagrange"), ("image_small", "Image Plane · Infinitesimal"),
        ("image_log", "Image Plane · Logarithmic"), ("image_almansi", "Image Plane · Euler–Almansi"),
        ("image_engineering", "Image Plane · Engineering"),
        ("jacobian", "Local Volume Ratio · J"), ("distance", "Landmark Distance / Diameter"),
        ("extension", "Gauge Length Change"), ("gauge", "Gauge Engineering Strain"),
        ("volume", "Tissue Volume"), ("volume_change", "Tissue Volume Change"),
        ("volume_ratio", "Tissue Volume Ratio"), ("cavity_volume", "Volume Inside Closed Skin"),
        ("area", "Surface Area"), ("area_change", "Area Change"), ("area_ratio", "Surface Area Ratio"))
_AXES = tuple((k, k.upper()) for k in ("x", "y", "z", "u", "v", "w", "xx", "yy", "zz", "xy", "xz", "yz",
                                        "uu", "vv", "ww", "uv", "uw", "vw")) + (
    ("norm", "Magnitude"), ("max", "Maximum Principal"), ("min", "Minimum Principal"),
    ("r", "Radial"), ("t", "Circumferential"), ("a", "Axial"), ("rr", "Radial · RR"),
    ("tt", "Hoop · TT"), ("aa", "Axial · AA"), ("rt", "Shear · RT"), ("ta", "Shear · TA"), ("ra", "Shear · RA"))


def main_tab():
    t = _tab("main_tab", "Main")
    _add(t, menu("example", "Example", (
        ("grip", "Start Here · Fit a Stiffness"), ("tube", "Pressurized Wall · Angle and Stiffness"),
        ("indentation", "Spherical Indentation · Force and Image Strain"),
        ("mixed", "Force + Images + Strain · Mesh Study"),
        ("tracking", "3D Tracking · Crossing Fibers"), ("inclined", "3D Tracking · Inclined Fibers"),
        ("camera", "2D Tracking on a 3D Solid"),
        ("regions", "Two Regions · Different Materials"), ("gauge", "Pressure and Deformation"),
        ("ambiguity", "Why One Pull Can Be Ambiguous")),
        "Choose a worked example. Load Example replaces the study controls and keeps your solver and run folder."))
    _add(t, _button("load_example", "Load Example", "ib_load_example",
                    "Populate editable controls and measurement tables. Previous runs remain on disk. Undo as one step.", True))
    _add(t, _button("guide", "Quick Guide", "ib_guide", "Read the short workflow, units and measurement conventions."))
    _add(t, _info("guide_text", "Start", "Check Setup → Run Background → Open Results\n"
                  "Start at 60 MPa. Expect about 100 MPa.", "2-5",
                  "To use your own data, specify the geometry and units, the controlled loads and the observed response."))
    _add(t, path("polyfem_bin", "PolyFEM Binary",
                 "Choose the fork's PolyFEM_bin. New nodes check POLYFEM_BIN, POLYFEM_MECHANICS_BIN and the search path in that order."))
    _add(t, path("working_dir", "Working Directory", "Every run gets a new folder. Keep private data on local storage.", True))
    _add(t, _button("review", "Review Measurements", "ib_preview_data",
                    "Filter the interpreted data by role, case and channel. Includes predictions after Open Results."))
    _add(t, _button("check_setup", "Check Setup", "ib_check",
                    "Read the mesh, data, load coverage, registration and parameter bounds without solving.", True))
    _add(t, _button("write_inputs", "Write Inputs", "ib_write",
                    "Snapshot the study and export the starting PolyFEM inputs without running the fit."))
    _add(t, _info("setup_report", "Setup", "Choose geometry, loads and measurements.", "2-8",
                  "Measurements, coverage and warnings for the current setup."))
    _add(t, _button("run_background", "Run Background", "ib_launch",
                    "Start a private worker. Houdini stays responsive. Frozen fits are replayed on all cases.", True))
    _add(t, _button("stop_run", "Stop", "ib_stop", "Request cancellation and preserve the best estimate.", True))
    _add(t, _button("refresh_run", "Refresh", "ib_refresh", "Read the latest progress and solve count."))
    _add(t, _info("run_status", "Run Status", "Ready", "2-5", "Background progress and convergence information."))
    _add(t, _button("show_results", "Open Results", "ib_open", "Display the last verified result on this node.", True))
    _add(t, _button("report", "View Report", "ib_report_button", "Open a local interactive calibration report.", True))
    _add(t, _button("folder", "Show Files", "ib_files_button", "Reveal CSVs, run log and reusable solver inputs."))
    _add(t, _info("result_report", "Last Fit", "No results opened.", "2-6",
                  "Fitted physical values, data rank and held-out errors."))
    return t


def mesh_tab():
    t = _tab("mesh_tab", "Mesh")
    _add(t, menu("mesh_source", "Rest Geometry", (("cube", "Cube · 3D"), ("tube", "Hollow Tube · 3D"),
                ("square", "Square · 2D"), ("pad", "Tissue Pad · 3D"), ("msh", "Gmsh File"), ("sop", "Houdini SOP")),
                "Use unloaded material coordinates. Registered tracking may be 2D even when the solid is 3D."))
    demo = only("mesh_source", "cube", "square", "pad")
    _add(t, integer("divisions", "Divisions", 2, 1, 24, "Cells along each side. The graded tissue pad uses an even count from 4 to 48 and half as many through its thickness."), demo)
    _add(t, _number("size", "Side Length", 1., "Side length in model units.", .01, 50), demo)
    _add(t, _info("pad_note", "Tissue Pad", "Half as thick as it is wide. Use even divisions, starting at 4.\n"
                 "Press on zmax and support zmin.", "2-3", "Cells concentrate around the top center. "
                 "Increase divisions and compare responses before interpreting a fit."), only("mesh_source","pad"))
    tube = only("mesh_source", "tube")
    for key, label, val in (("inner", "Inner Radius", 4.), ("outer", "Outer Radius", 5.), ("length", "Length", 12.)):
        _add(t, _number("tube_"+key, label, val, "Rest dimensions in the selected length unit.", .01, 50.), tube)
    for key, label, default, lo in (("sectors", "Around", 12, 6), ("layers", "Through Wall", 1, 1),
                                   ("rings", "Along Axis", 2, 1)):
        _add(t, integer("tube_"+key, label, default, lo, 48, "Tube subdivisions. Axis runs along Z."), tube)
    _add(t, _info("tube_notes", "Surfaces", "Bore tag:10   ·   Outer wall tag:20\n"
                 "Use zmin and zmax for the two ends.\n"
                 "Layer IDs start at 1 at the bore.", "3-4", _REGION), tube)
    _add(t, path("msh_file", "Gmsh File", "Linear triangles in XY or tetrahedra. Physical groups become tags."),
         only("mesh_source", "msh"))
    _add(t, sop("source_sop", "Source SOP", "Use Tet Conform or flat XY triangles. Coordinates are SOP-local."),
         only("mesh_source", "sop"))
    _add(t, _text("body_attribute", "Body Attribute", "Entity", "Optional integer primitive IDs for region assignment."),
         only("mesh_source", "sop"))
    own = only("mesh_source", "msh", "sop")
    _add(t, _number("mesh_scale", "Coordinate Scale", 1., "Multiply the source mesh to convert into model lengths.", 0., 10.), own)
    _add(t, path("body_file", "Override Body IDs", "Optional one integer per cell in input order, e.g. volumes1.txt."), own)
    _add(t, path("side_file", "Override Sidesets", "Optional space-separated tag followed by zero-based face vertices."), own)
    _add(t, menu("length_unit", "Length", tuple((s,s) for s in ("mm","cm","m","um")), "The model and calibrated image coordinate unit."))
    _add(t, menu("stress_unit", "Stress", tuple((s,s) for s in ("MPa","kPa","Pa","GPa")), "Material constants and tractions."))
    _add(t, menu("force_unit", "Force", tuple((s,s) for s in ("N","mN","kN","uN")), "Resultant grip and total applied forces."))
    _add(t, _number("thickness", "2D Thickness", 1., "Only for planar models. Converts per-depth forces and areas to totals.",
                    .001, 20.), "{ mesh_source == tube } { mesh_source == cube }")
    multi_box = multi("regions", "Box Regions", "region", "Use box:name on other tabs. Includes element or facet centers.", 0)
    _add(multi_box, _text("region_name#", "Name", "patch", _REGION))
    _add(multi_box, _number("region_rmin#", "Minimum", (0., 0., 0.), "Lower XYZ corner.", -10, 10))
    _add(multi_box, _number("region_rmax#", "Maximum", (.5, 1., 1.), "Upper XYZ corner.", -10, 10))
    _add(t, multi_box)
    return t


def materials_tab():
    t = _tab("materials_tab", "Materials")
    a = multi("materials", "Materials", "material",
              "Use a single law with independent coefficients in multiple subregions. One all row can fill unassigned cells.")
    _add(a, _text("material_name#", "Name", "tissue", "Use a unique name. This is the owner on the Fit tab."))
    _add(a, _text("material_region#", "Region", "all", "Use all for remaining cells. "+_REGION))
    _add(a, menu("material_law#", "Material", _LAWS, "Choose the common law. For fibers, k₁ applies to each family."))
    for k, title, default, lo, hi, models, tip in (
        ("E", "Young’s Modulus", 60., 0., 500., ("linear","neo","corot","hgo","goh"), "Matrix stiffness in model stress units."),
        ("nu", "Poisson Ratio", 0., -.5, .49, ("linear","neo","corot","hgo","goh"), "Between −1 and 0.5. Check mesh locking near 0.5."),
        ("c1", "c₁", 18., 0., 100., ("mr",), "Mooney–Rivlin coefficient in stress units."),
        ("c2", "c₂", 7., 0., 100., ("mr",), "Mooney–Rivlin coefficient in stress units."),
        ("k", "Volumetric k", 100., 0., 1000., ("mr",), "PolyFEM volumetric coefficient in stress units."),
        ("alpha", "α", 2., .01, 10., ("ogden",), "Positive one-term Ogden exponent."),
        ("mu", "μ", 50., 0., 1000., ("ogden",), "Ogden shear parameter in stress units."),
        ("D", "D", .01, 0., 1., ("ogden",), "Compressibility in inverse stress units."),
        ("k1", "Fiber Stiffness k₁", 50., 0., 500., ("hgo","goh"), "Stiffness parameter per family, in stress units."),
        ("k2", "Fiber Exponent k₂", 3., 0., 50., ("hgo","goh"), "Dimensionless exponential parameter."),
        ("kappa", "Dispersion κ", .1, 0., 1/3, ("goh",), "Zero for aligned fibers, at most one third."),
        ("elevation", "Elevation", 0., -89., 89., ("hgo","goh"), "Out-of-plane inclination in degrees. "
         "Positive toward the projected sheet normal or radially outward on a tube. Both families share this tilt."),
        ("angle", "Fiber Angle", 25., -90., 90., ("hgo","goh"), "Reference fiber angle in degrees. For symmetric pairs use 0 to 90.")):
        _add(a, _number("material_"+k+"#", title, default, tip, lo, hi), only("material_law#", *models))
    fiber = only("material_law#", "hgo", "goh")
    _add(a, hou.ToggleParmTemplate("material_pair#", "Symmetric ± Angle", default_value=False,
          help="Emit two families sharing one angle and the same stiffness per family."), fiber)
    _add(a, menu("material_orientation#", "Reference Frame", (("constant","Uniform"),("cylinder","Cylindrical"),
          ("field","Per-Element Vectors")), "Fit an angular offset from this reference field."), fiber)
    _add(a, _number("material_base#", "Zero-Angle Direction", (1.,0.,0.), "Reference line at zero degrees.", -1,1),
         fiber+" "+only("material_orientation#","constant"))
    _add(a, _number("material_axis#", "Axis", (0.,0.,1.), "Cylinder axis, or axis crossed with the reference fiber for the positive tilt direction.", -1,1), fiber)
    _add(a, _number("material_origin#", "Axis Origin", (0.,0.,0.), "The fiber turns from circumferential toward axial.", -10,10),
         fiber+" "+only("material_orientation#","cylinder"))
    field = fiber+" "+only("material_orientation#","field")
    _add(a, _text("material_field#", "SOP Fiber Attribute", "fiber", "Vector primitive attribute on the input cells."), field)
    _add(a, path("material_file#", "Or Vector File", "Overrides the attribute. Headerless XYZ rows for every input cell in mesh order."), field)
    _add(a, _text("material_normal#", "SOP Sheet Normal", "", "Optional primitive vector field. The positive "
          "tilt normal is its projection perpendicular to the fiber. Leave blank to use the common axis."), field)
    _add(a, path("material_normal_file#", "Or Normal File", "Optional headerless XYZ rows for local sheet normals. "
          "Overrides the normal attribute. Supply one row per input cell."), field)
    _add(t, a)
    return t


def _choice_text(name, label, default, choices, help):
    return hou.StringParmTemplate(name, label, 1, default_value=(default,), menu_type=hou.menuType.StringReplace,
                                  menu_items=tuple(k for k, v in choices), menu_labels=tuple(v for k, v in choices),
                                  help=help)


def region(name, label, default):
    return _choice_text(name, label, default,
                        (("xmin","Min X"), ("xmax","Max X"), ("ymin","Min Y"), ("ymax","Max Y"),
                         ("zmin","Min Z"), ("zmax","Max Z"), ("all","All Cells"), ("skin","Exterior"),
                         ("tag:10","Tube · Inside"), ("tag:20","Tube · Outside")), _REGION)


def _condition_controls(m, prefix):
    extra = prefix == "extra"
    kind = prefix+"_kind#"
    choices = _CONTROLS+(("fixed","Fixed Support"),) if extra else _CONTROLS+(("indentation","Spherical Indentation"),)
    hide = "{ "+kind+" == fixed }" if extra else ""
    _add(m, menu(kind, "Known Input" if not extra else "Condition", choices,
                 "Pressure is positive into the solid. Force is a total spread over the reference surface. "
                 "A load can also be fitted as a bounded nuisance variable."))
    _add(m, region(prefix+"_region#", "Driven Region", "xmax"))
    _add(m, _number(prefix+"_value#", "Magnitude", 0. if extra else 5.,
                    "Positive pressure or indentation compresses the solid. For a sphere enter depth below geometric "
                    "touch. In a series the value column takes precedence.",
                    -20, 20), hide+" { "+kind+" == tracked } { "+kind+" == nodal }")
    _add(m, path(prefix+"_nodes#", "Nodal Readings",
                 "CSV with zero-based point, optional case and unit, plus ux,uy,uz for tracked motion or "
                 "fx,fy,fz for forces. Use only measured components. Cover all driven nodes for motion."),
         only(kind,"tracked","nodal"))
    _add(m, _number(prefix+"_multiplier#", "Reading Scale", 1.,
                    "Unitless multiplier of the input row values. In a load series, value replaces this scale. "
                    "Fit as an experiment load if needed.", -2.,2.),
         only(kind,"tracked","nodal"))
    _add(m, _text(prefix+"_unit#", "Input Unit", "", _UNITS), hide)
    _add(m, _number(prefix+"_direction#", "Direction", (1.,0.,0.), "Normalized before multiplying by magnitude.", -1., 1.),
         only(kind,"force","displacement","traction"))
    _add(m, menu(prefix+"_lock#", "Constrained Axes",
                 tuple((k, k.upper() if k!="all" else "All components") for k in
                       ("all", "x", "y", "z", "xy", "xz", "yz")), "Leave the remaining components free to slide."),
         only(kind, *(("displacement","fixed") if extra else ("displacement",))))


def cases_tab():
    t = _tab("cases_tab", "Experiments")
    _add(t, _info("case_note", "Independent Cases", "Each load starts from the same rest shape.\n"
          "For force, prescribe grip travel or probe depth.", "2-4",
          "Static snapshots cannot represent loading history or viscoelastic hysteresis."))
    a = multi("experiments", "Load Cases", "case", "Independent static experiments on the same specimen.")
    _add(a, _text("case_name#", "Case Name", "pull", "A unique name shared with Data. For series the CSV supplies the names."))
    _add(a, menu("case_source#", "Input", (("single", "One Load"), ("csv", "Load Series · CSV")),
                 "Supply case and value for each independent snapshot. For nodal readings, value is the scale."))
    _add(a, path("case_file#", "Series File", _CSV), only("case_source#", "csv"))
    _add(a, _button("case_columns#", "Map Columns", "ib_map_columns",
                    "Preview the series and choose what each column means."), only("case_source#", "csv"))
    _add(a, _text("case_map#", "Header Mapping", "", _MAP), only("case_source#", "csv"))
    _add(a, menu("case_role#", "Use For", _ROLES,
                 "An entire held-out experiment stays outside the search until the final parameters are frozen."))
    _add(a, _text("case_support#", "Fixed Regions", "xmin", "Comma-separated fully fixed sets. May be empty if "
                  "other conditions prevent rigid motion. "+_REGION))
    _condition_controls(a, "case")
    show = only("case_kind#", "indentation")
    _add(a, _info("case_probe_note#", "Depth", "Magnitude is depth from first geometric touch.\n"
                  "Use at least two Load Increments on Solver.", "2-3",
                  "Travel equals clearance plus depth. Zero depth puts the rigid tip on the unloaded surface. "
                  "The frictionless barrier acts slightly before touch. Probe geometry uses model lengths."), show)
    _add(a, menu("case_placement#", "Probe Location", (("center", "Center of Flat Patch"),
                 ("target", "Point on Flat Patch"), ("axis", "Point and Outward Axis")),
                 "For a planar surface the area centroid or a supplied target sets the tip. "
                 "For an exposed curved surface provide a point and a supporting outward normal."), show)
    _add(a, _number("case_target#", "Touch Point", (5.,5.,5.), "Point on the driven region in unloaded model coordinates.",
                    -10.,10.), show+" { case_placement# == center }")
    _add(a, _number("case_axis#", "Outward Axis", (0.,0.,1.), "Points out of the specimen toward the probe. "
                    "The probe travels in the opposite direction.", -1.,1.), show+" { case_placement# != axis }")
    _add(a, _number("case_radius#", "Probe Radius", 6., "Radius in model length units. Keep depth below the radius.",
                    .01,20.), show)
    _add(a, _number("case_clearance#", "Initial Clearance", .08, "Initial distance from tip to unloaded surface, "
                    "in model lengths. Must be at least the contact distance.", 0.,1.), show)
    _add(a, menu("case_formulation#", "Contact Formulation", (("classic","Classic IPC"),
                 ("convergent","Area-Weighted IPC · Improved Max")),
                 "Classic uses unweighted squared-distance barriers. Area-weighted IPC also enables the physical "
                 "barrier and improved max operator. Verify the solver build and compare resolutions."), show)
    _add(a, _number("case_dhat#", "Contact Distance", .04, "IPC barrier activation distance in model lengths. "
                    "Use a distance small compared with the indentation and nearby surface features. Check sensitivity.",
                    0.,.2), show)
    _add(a, integer("case_segments#", "Probe Resolution", 16, 3, 48,
                    "Segments per quarter circle. The rigid surface contains 8 times the square of this number of "
                    "triangles. Double it to check sensitivity."), show)
    _add(a, _number("case_barrier_mpa#", "Barrier Scale (MPa)", 6.4,
                    "Numerical parameter in MPa. Classical IPC stiffness equals this stress in model units divided "
                    "by the contact distance. Area-weighted IPC uses the converted stress directly. "
                    "Fixed during fitting. Check sensitivity separately.", .01,100.), show)
    _add(a, _number("case_weight#", "Case Weight", 1., "Positive multiplier on this case's contribution.", .01, 10))
    _add(t, a)
    b = multi("conditions", "Additional Conditions", "extra", "Prescribe more disjoint grips, loads or supports.", 0)
    _add(b, _text("extra_case#", "Apply to Case", "pull", _CASE+" A single * applies to all cases."))
    _condition_controls(b, "extra")
    _add(t, b)
    return t


def data_tab():
    t = _tab("data_tab", "Data")
    _add(t, _button("templates", "Write Templates", "ib_templates",
                    "Write sample tables with headers and source coordinates into a new folder.", True))
    _add(t, _button("preview", "Preview Data", "ib_preview_data",
                    "List imported values after unit conversion and verify positions against the reference mesh."))
    _add(t, _info("data_summary", "Preview", "Blank cells are missing. Zeros are readings.\n"
                  "Put known pressure or force on Experiments.", "2-6",
                  "Open Data Preview to see the interpreted values."))
    m = multi("channels", "Measurements", "data", "Use several complementary channels without resampling to common points.")
    _add(m, _text("data_name#", "Channel", "travel", "Unique instrument or data source name."))
    _add(m, menu("data_source#", "Source", (("single","Single Reading"), ("csv","CSV / TSV File"),
          ("table","Paste a Table"), ("sop","Houdini Point Attribute")), "Use a file, pasted data, a tracking SOP or one reading."))
    _add(m, path("data_file#", "Measurement File", _CSV), only("data_source#","csv"))
    _add(m, hou.StringParmTemplate("data_table#", "Table", 1, default_value=("case,ux\npull,0.05",),
          tags={"editor":"1","editorlines":"4-10"}, help=_CSV), only("data_source#", "table"))
    _add(m, _button("data_columns#", "Map Columns", "ib_map_columns",
                    "Match the original headers with model quantities and units. Leaves the file untouched."),
         only("data_source#","csv","table"))
    _add(m, _text("data_map#", "Header Mapping", "", _MAP), only("data_source#","csv","table"))
    _add(m, sop("data_sop#", "Tracking SOP", "Rest positions in SOP-local model coordinates. Supply the measured attribute."),
         only("data_source#", "sop"))
    _add(m, _text("data_attr#", "Point Attribute", "u",
                  "Float, 2D/3D displacement or symmetric strain in xx yy xy or xx yy zz xy xz yz order."),
         only("data_source#", "sop"))
    _add(m, menu("data_basis#", "Attribute Axes", (("world","Model XYZ"),("frame","Frame UVW")),
                 "For displacement vectors or symmetric strain components. Scalar attributes use Component. "
                 "Image-plane strain always uses U and V. Reference positions P stay in model coordinates."),
         only("data_source#", "sop"))
    _add(m, _text("data_case#", "Case", "pull", _CASE+" The case column takes precedence."))
    _add(m, menu("data_kind#", "Measured Quantity", _OBS,
                 "Named columns like ux and fx specify their own quantity. For exx or ett select a strain convention here. "
                 "Image-plane strains use the projected 2×2 deformation gradient."))
    _add(m, menu("data_probe_component#", "Load Cell Axis", (("axial","Axial · Compression Positive"),
                 ("x","World X"), ("y","World Y"), ("z","World Z"), ("u","Frame U"),
                 ("v","Frame V"), ("w","Frame W"), ("norm","Resultant Magnitude")),
                 "Force of the tissue on the moving indenter. Axial means projection on the outward axis. "
                 "In wide tables probe_force is axial and probe_fx, probe_fy and probe_fz are signed world components."),
         only("data_kind#", "probe_force"))
    _add(m, menu("data_component#", "Component", _AXES, "XYZ are model axes. UVW use the chosen frame. "
                 "R and T are radial and circumferential about the frame's W axis. Scalar totals ignore this menu."),
         only("data_kind#", "force", "moment", "position", "displacement", "nominal_stress", "small", "green",
              "log", "almansi", "engineering", "stretch", "image_green", "image_small", "image_log",
              "image_almansi", "image_engineering"))
    _add(m, menu("data_shear#", "Shear Convention", (("tensor","Tensor · Eij"), ("engineering","Engineering · 2 Eij")),
                 "Applies to off-diagonal entries of the selected strain tensor."),
         only("data_kind#", "small", "green", "log", "almansi", "image_green", "image_small", "image_log", "image_almansi"))
    _add(m, menu("data_scope#", "Sampling", (("auto","Automatic"),("point","Point or Landmarks"),
          ("surface","Surface Region"),("volume","Solid Region")),
          "Automatic uses coordinates for points, plane and tag names for faces, and box or body names for cells."),
         "{ data_kind# == probe_force }")
    _add(m, region("data_region#", "Measured Region", "xmax"),
         "{ data_kind# == probe_force } { data_scope# == point } { data_source# == sop } { data_kind# == distance } { data_kind# == extension } { data_kind# == gauge }")
    _add(m, _text("data_frame#", "Frame", "world", "Use world or the name of a frame on Registration."))
    _add(m, _number("data_pos#", "Rest Position", (1.,.5,.5), "First registered location in model length units.", -10,10),
         "{ data_kind# == probe_force } { data_source# != single } { data_scope# != point data_kind# != distance data_kind# != extension data_kind# != gauge }")
    _add(m, _number("data_end#", "Second Position", (0.,.5,.5), "Second landmark in model lengths.", -10,10),
         "{ data_source# != single } "+only("data_kind#","distance","extension","gauge"))
    _add(m, _number("data_value#", "Observed Value", .05, "Measured response in the channel unit.", -5,5),
         only("data_source#", "single"))
    _add(m, _text("data_unit#", "Measurement Unit", "", _UNITS))
    _add(m, _number("data_sigma#", "Uncertainty σ", .001,
                    "Positive measurement error scale in the observed unit. CSV sigma or sigma_ux overrides it.", 0.,1.))
    _add(m, _number("data_weight#", "Weight", 1., "Positive importance multiplier. Disable the channel to omit it.", .01,10))
    _add(m, _number("data_rho#", "Shared Error ρ", 0.,
                    "Correlation between readings of the same component in a case and channel. "
                    "Use the CSV group column to split independent patches. Enter 0 for independence. "
                    "Use a value below 1 estimated from repeat measurements.", 0.,.99))
    _add(m, menu("data_role#", "Use For", (("inherit","Use Experiment Setting"),)+_ROLES,
                 "Hold out an independent response even on a training load. An entire check case stays held out."))
    _add(t, m)
    return t


def registration_tab():
    t = _tab("registration_tab", "Registration")
    _add(t, _info("frame_notes", "Coordinates", "Rest mesh x,y,z   ·   Image i,j,k\n"
          "Index (0,0,0) is at Origin. W = U × V.\n"
          "Use du,dv for in-plane motion only.", "3-5",
          "Supply existing tracks or strains. Use registered reference coordinates and compatible strain definitions."))
    m = multi("frames", "Image / Gauge Frames", "frame", "Shared by channels. Each frame has a calibrated origin and basis.", 0)
    for p in (_text("frame_name#", "Frame Name", "camera", "Use this exact name on Data."),
              _number("frame_origin#", "Origin", (0.,0.,0.), "Image origin or moment pivot in model length units.", -10,10),
              _number("frame_u#", "U Direction", (1.,0.,0.), "Physical direction of increasing image column.", -1,1),
              _number("frame_v#", "V Direction", (0.,1.,0.), "Physical direction of increasing row. Orthogonal to U.", -1,1),
              _number("frame_spacing#", "Pixel / Voxel Size", (1.,1.,1.), "Model lengths along U, V and W.", 0.,2.)):
        _add(m, p)
    _add(t, m)
    return t


def fit_tab():
    t = _tab("fit_tab", "Fit")
    v = multi("variables", "Unknowns", "variable", "Choose a few physical coefficients. Leave unmeasured quantities fixed.")
    _add(v, _text("variable_owner#", "Material or Case", "tissue", "Material name, or case name for a fitted load. "
                  "Separate names by commas to share one value. Use equal initial values."))
    _add(v, menu("variable_key#", "Parameter", _KEYS, "A fitted load uses the primary input and model units."))
    _add(v, _number("variable_min#", "Lower Bound", 10., "Physical lower limit. Starts come from Materials or Experiments.", -100,500))
    _add(v, _number("variable_max#", "Upper Bound", 300., "Physical upper limit. Angles for symmetric pairs span at most 0°–90°.", 0,1000))
    _add(v, menu("variable_scale#", "Search Scale", (("auto","Automatic"),("log","Logarithmic"),("linear","Linear")),
                 "Automatic uses log coordinates for positive stiffness and linear coordinates for angles and loads."))
    _add(v, hou.ToggleParmTemplate("variable_regularize#", "Include a Prior", help="Add a quadratic physical-parameter penalty."))
    _add(v, _number("variable_prior#", "Prior Mean", 100., "Independent prior knowledge in physical units.", -100,500),
         "{ variable_regularize# == 0 }")
    _add(v, _number("variable_prior_sd#", "Prior SD", 25., "Uncertainty of the prior. Large values constrain less.", 0.,100),
         "{ variable_regularize# == 0 }")
    _add(t, v)
    links = multi("links", "Regional Regularization", "link", "Penalize differences between two regions in the same units.", 0)
    _add(links, _text("link_first#", "First", "tissue.E", "Material name and coefficient, e.g. inner.angle."))
    _add(links, _text("link_second#", "Second", "patch.E", "Second region and coefficient, e.g. outer.angle."))
    _add(links, _number("link_sd#", "Difference SD", 10., "Standard deviation of the plausible difference. Angles use degrees.", 0.,100.))
    _add(t, links)
    _add(t, menu("loss", "Loss", (("soft_l1","Soft L1 · Robust"), ("huber","Huber · Robust"),
          ("quadratic","Weighted Least Squares")), "Robust penalties reduce the influence of unusually large residuals."))
    _add(t, _number("threshold", "Robust Scale", 2., "Transition scale in measurement standard deviations.", .1,10.),
         "{ loss == quadratic }")
    _add(t, menu("balance", "Contribution", (("channel","Balance Cases and Channels"),("sample","Per Measurement")),
                 "The first option averages the weighted loss in each case and data channel. "
                 "The second counts every scalar, so a dense camera field can dominate a single force."))
    _add(t, integer("starts", "Starting Points", 1, 1, 20, "User's guess plus deterministic Latin hypercube starts."))
    _add(t, integer("iterations", "Iterations per Start", 16, 1, 100, "Each iteration can require several forward simulations."))
    _add(t, hou.ToggleParmTemplate("angle_check", "Check Complementary Angle", default_value=False,
          help="For one paired fiber material, predict each response again at 90° minus the frozen angle. "
          "Compare the change to the measurement uncertainty. No refitting or selection is performed."))
    _add(t, menu("refine", "Mesh Check", (("off","Off"), ("split","Subdivide Elements · Preserve Shape"),
          ("tube","Rebuild Tube · Double Resolution")), "Replay frozen parameters on a denser mesh. "
          "Compare every channel to its uncertainty. Rebuilding a tube also improves the curved boundary."))
    return t


def advanced_tab():
    t = _tab("advanced_tab", "Solver")
    _add(t, integer("limit", "Search Solve Budget", 600, 1, 3000, "Maximum solver calls for search, sensitivities, profiling and noise refits. "
                    "Post-fit checks add up to four general and four contact replays per case."))
    _add(t, integer("load_steps", "Load Increments", 1, 1, 16, "One applies each load directly. Try 4 for a difficult "
                    "nonlinear equilibrium. Each case ramps all forces, pressures and motions together from rest. "
                    "Checks every increment and compares the final state with the data. Increases time and disk use."))
    _add(t, menu("probe_check", "Probe Sensitivity", (("off", "Off"), ("all", "All Four Checks"),
                 ("resolution", "Double Probe Resolution"), ("distance", "Halve Contact Distance"),
                 ("stiffness", "Double Barrier Scale"), ("increments", "Double Load Increments")),
                 "Repeat each indentation at frozen parameters. Vary one setting at a time and compare responses "
                 "against their measurement uncertainties. The tissue mesh stays fixed." ))
    _add(t, _number("timeout", "Seconds per Solve", 180., "Time limit for one solver call, including all increments.", 1,3600))
    _add(t, integer("threads", "Threads per Solve", 1, 1, 16, "Single-threaded evaluation is the reproducible default."))
    _add(t, _number("fd", "Difference Step", .0005, "Fraction of the normalized bound interval. Check sensitivity to solver noise.", .00001,.01))
    _add(t, _number("tolerance", "Fit Tolerance", 1.e-5, "Projected gradient and normalized step stopping test.", 1.e-8,.001))
    _add(t, _number("equilibrium", "Force Balance Limit", 1.e-5, "Reject large free residual or net elastic forces. "
                    "Reconstructing external forces includes loads applied to constrained nodes.", 1.e-8,.001))
    _add(t, integer("seed", "Random Seed", 17, 0, 1000, "Reproduce extra starts and noise refits."))
    _add(t, integer("noise_runs", "Noise Refits", 0, 0, 100,
                    "Optional parametric bootstrap. Simulate training measurements at the best fit with Gaussian "
                    "noise set by σ and ρ, then refit each from the best estimate. Counts against the solve budget. "
                    "Helps assess measurement noise only. Zero turns this off."), "{ mode != fit }")
    _add(t, integer("profile", "Profile Unknown", 0, 0, 10, "0 disables profiling. Choose the one-based enabled unknown. "
                    "Hold it fixed across its range, refitting all others to assess alternatives."), "{ mode != fit }")
    _add(t, integer("steps", "Profile Samples", 7, 3, 41, "The fitted point is also included."),
         "{ profile == 0 } { mode != fit }")
    _add(t, path("worker_python", "Worker Python", "Optional Python 3.10+ with NumPy. Blank uses the Houdini hython executable."))
    _add(t, _info("numerical_note", "Scope", "Load stalls? Try 4 increments.\n"
          "Check units, supports and mesh density.\n"
          "Full rank cannot prove uniqueness.", "3-5", "See Help for scientific limits."))
    return t


def result_tab():
    t = _tab("results_tab", "Results")
    experiment = integer("view_case", "Experiment", 1, 1, 10, "Case number in the setup summary. Includes expanded CSV rows.")
    experiment.setScriptCallback("kwargs['node'].hdaModule().ib_view_info(kwargs)")
    experiment.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    _add(t, experiment)
    _add(t, menu("color_mode", "Field", (("displacement","Displacement Magnitude"), ("reaction","Grip Force Magnitude"),
          ("contact","Tissue Contact Force · Nodal"),
          ("strain","Maximum Principal Green Strain"), ("hoop","Circumferential Green Strain · Z Axis"),
          ("jacobian","Local Volume Ratio · J"), ("regions","Material Region"), ("E","Young’s Modulus"),
          ("angle","Fiber Angle"), ("elevation","Fiber Elevation"), ("k1","Fiber Stiffness"), ("residual","Measurement Error / σ")),
          "Measurement error uses markers for spatial observations. Region averages remain in the report."))
    _add(t, _number("deformation", "Displacement Scale", 1., "Zero displays the reference geometry. One displays the actual solution.", 0.,5.))
    _add(t, hou.ToggleParmTemplate("show_probe", "Show Indenter", default_value=True,
          help="Display the faceted rigid tool and loading axis on indentation cases. "
          "Use a displacement scale of one to inspect physical separation."))
    _add(t, hou.ToggleParmTemplate("show_fibers", "Show Fiber Families", default_value=False,
          help="Draw the two independently transported line fields on the surface."))
    _add(t, hou.ToggleParmTemplate("show_samples", "Show Tracking Points", default_value=True,
          help="Display predicted marker positions, colored by normalized discrepancy when available."))
    _add(t, _number("glyph_scale", "Marker Scale", 1., "Display size relative to specimen extent.", .05,5.))
    _add(t, hou.ToggleParmTemplate("cutaway", "Cut Away Front Half", default_value=False,
          help="Inspect the interior by removing cells above the selected plane."))
    _add(t, menu("cut_axis", "Cut Axis", (("y","Y"), ("x","X"), ("z","Z")), "Cartesian plane normal."), "{ cutaway == 0 }")
    _add(t, _number("cut_fraction", "Depth", .5, "Keep cell centers below this fraction of the rest extent."), "{ cutaway == 0 }")
    _add(t, _button("to_reader", "Read PVD", "ib_reader", "Open the selected frozen case in Read PVD 1.0.", True))
    _add(t, _button("apply_fit", "Apply Fitted Values", "ib_apply", "Copy verified results to this node in a single undo step."))
    _add(t, _button("inspect_samples", "Extract Measurement Points", "ib_extract",
                    "Create a linked Geometry object. Inspect one point per scalar in the Geometry Spreadsheet. "
                    "Regions use their weighted centroids. Gauges use their first endpoint."))
    _add(t, _button("restart", "Restart from Best", "ib_restart",
                    "Start a new run using the best accepted values. Only the search solve budget, "
                    "iterations per start and seconds per solve can change."))
    _add(t, hou.StringParmTemplate("run_path", "Saved Run", 1, string_type=hou.stringParmType.FileReference,
              file_type=hou.fileType.Directory, help="Folder of a completed or interrupted run. Use its matching study."))
    _add(t, _info("view_summary", "View", "The output SOP has the clean mesh.", "2-5",
                  "Current view, field range and case."))
    return t


def templates():
    group = hou.ParmTemplateGroup()
    group.append(menu("mode", "Study", (("fit","Fit Parameters"), ("sensitivity","Check Sensitivity"),
                      ("forward","Predict from Fixed Values")), "Estimate parameters, check experimental design or run forward cases."))
    group.append(hou.MenuParmTemplate("view_results", "Viewport", ("model","fit"), ("Setup","Saved Prediction"),
                 default_value=0, help="Show boundary assignments or the last completed prediction."))
    for tab in (main_tab(), mesh_tab(), materials_tab(), cases_tab(), data_tab(), registration_tab(),
                fit_tab(), advanced_tab(), result_tab()):
        group.append(tab)
    return group
