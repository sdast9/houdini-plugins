"""Houdini interface. Keep running controls together and hide irrelevant physics."""
import hou


def _options(help, callback=None, join=False):
    opts = dict(help=help, join_with_next=join)
    if callback:
        opts.update(script_callback=f"hou.phm().{callback}(kwargs)",
                    script_callback_language=hou.scriptLanguage.Python)
    return opts


def _add(parent, template, hide="", disable=""):
    if hide:
        template.setConditional(hou.parmCondType.HideWhen, hide)
    if disable:
        template.setConditional(hou.parmCondType.DisableWhen, disable)
    parent.addParmTemplate(template)


def _menu(name, label, items, help, callback=None):
    return hou.StringParmTemplate(name, label, 1, default_value=(items[0][0],),
                                  menu_items=tuple(key for key, _ in items),
                                  menu_labels=tuple(value for _, value in items),
                                  **_options(help, callback))


def _button(name, label, function, help, join=False):
    return hou.ButtonParmTemplate(name, label, **_options(help, function, join))


def _text(name, label, default, help):
    defaults = default if isinstance(default, tuple) else (default,)
    return hou.StringParmTemplate(name, label, len(defaults), default_value=defaults,
                                  help=help)


def _number(name, label, default, help, lo=0.0, hi=1.0):
    default = default if isinstance(default, tuple) else (default,)
    return hou.FloatParmTemplate(name, label, len(default), default_value=default,
                                 min=lo, max=hi, help=help)


def _info(name, label, value, lines, help):
    parm = hou.StringParmTemplate(name, label, 1, default_value=(value,), help=help,
                                  tags={"editor": "1", "editorlines": lines})
    parm.setConditional(hou.parmCondType.DisableWhen, "{ working_dir != __polyfem_read_only__ }")
    return parm


def _tab(name, title):
    return hou.FolderParmTemplate(name, title, folder_type=hou.folderType.Tabs)


def _only(*modes):
    return "{ " + " ".join("simulation != " + x for x in modes) + " }"


SCALARS = ("laplace", "diffusion", "electric", "helmholtz")
FLOW = ("stokes", "navier")
OPT = ("fit_material", "fit_shape")
HIDE_OPT = "{ simulation == fit_material } { simulation == fit_shape }"
SAVED_OPT = "{ result_mode != fit_material result_mode != fit_shape }"
MARKERS = "{ simulation == fit_material measure_source == points }"
ONLY_MARKERS = "{ simulation != fit_material } { measure_source != points }"
TRANSIENT = "{ simulation != diffusion transient == 0 } " + _only("diffusion", "thermo", *FLOW)
FORMULA = ("Enter a number or a PolyFEM formula. Use x, y, z in mesh coordinates and t during "
           "transient solves. Use ^ for powers. Leave Z at zero on an XY domain.")
XYZ = ("0", "0", "0")


def _main():
    tab = _tab("main_tab", "Main")
    _add(tab, hou.StringParmTemplate("polyfem_bin", "PolyFEM Binary", 1,
         string_type=hou.stringParmType.FileReference, file_type=hou.fileType.Any,
         tags={"filechooser_mode": "read"},
         help="Choose PolyFEM_bin from the Fable fork. New nodes use POLYFEM_BIN when set."))
    _add(tab, hou.StringParmTemplate("working_dir", "Working Directory", 1,
         default_value=("$HIP/polyfem/$OS/",), string_type=hou.stringParmType.FileReference,
         file_type=hou.fileType.Directory,
         help="Each run has input/ and output/. Repeat runs use a new numbered folder to preserve existing files."))
    _add(tab, hou.SeparatorParmTemplate("sep_setup"))
    _add(tab, _button("check_setup", "Check Setup", "check_setup_button",
                      "Check the mesh, boundary coverage, formulas and material values without writing files.", True))
    _add(tab, _button("write_inputs", "Write Inputs", "write_params_only",
                      "Check and export params.json, the mesh, sidesets and run description without starting PolyFEM."))
    _add(tab, _info("setup_report", "Setup", "Start with the example mesh or choose your own on Mesh.\n"
                    "Check Setup lists boundary coverage and warnings.", "2-8",
                    "Last check or write. Review the facet counts before running."))
    _add(tab, hou.SeparatorParmTemplate("sep_run"))
    _add(tab, _button("run_background", "Run Background", "launch_field_background",
                      "Check, write and run PolyFEM while keeping Houdini responsive.", True))
    _add(tab, _button("run_terminal", "Run Terminal", "launch_field_terminal",
                      "Run with the existing PolyFEM terminal launcher and keep the terminal log."))
    _add(tab, _info("run_status", "Run Status", "Ready", "1-4",
                    "Progress and exit status from PolyFEM. Show Log displays recent messages."), HIDE_OPT)
    fit_status = hou.StringParmTemplate("fit_status", "Run Status", 1,
        default_expression=("hou.pwd().hdaModule().fit_run_status(hou.pwd())",),
        default_expression_language=(hou.scriptLanguage.Python,), tags={"editor": "1", "editorlines": "1-4"},
        help="An exit status of zero allows review. Open Results to check the residual and final model.")
    _add(tab, fit_status, _only(*OPT), "{ working_dir != __polyfem_read_only__ }")
    _add(tab, _button("stop_run", "Stop", "stop_run",
                      "Stop the identified solver process for this folder. Completed frames remain on disk.", True))
    _add(tab, _button("show_log", "Show Log", "show_log", "Read the last 60 lines here.", True))
    _add(tab, _button("open_log", "Open Log", "open_log", "Open the full log in the system viewer."))
    _add(tab, hou.SeparatorParmTemplate("sep_open"))
    _add(tab, _button("show_results", "Open Results", "view_results",
                      "Display the completed field here. Use Results to change the step, field or cutaway.", True))
    _add(tab, _button("open_results", "Read PVD", "open_read_pvd",
                      "Inspect results in a separate Read PVD node. For optimization the PVD index is the iteration."))
    _add(tab, _info("result_report", "Last View", "No results opened.", "1-4",
                    "Field and full-domain range at the last Open Results click. Live values are detail attributes."))
    return tab


def _mesh():
    tab = _tab("mesh_tab", "Mesh")
    examples = "{ mesh_source == msh } { mesh_source == sop }"
    _add(tab, _menu("mesh_source", "Mesh Source",
                    (("demo", "Example — Automatic"), ("square", "Example — Unit Square"),
                     ("cube", "Example — Unit Cube"), ("msh", "Gmsh File (.msh)"),
                     ("sop", "Houdini SOP")),
                    "Automatic uses a 2D channel for flow and a 3D cube otherwise. "
                    "A single homogeneous material applies across all elements."))
    _add(tab, hou.IntParmTemplate("divisions", "Divisions per Axis", 1, default_value=(4,),
         min=2, max=12, min_is_strict=True,
         help="Split the unit square into 2 n² triangles or the cube into 6 n³ tetrahedra."), examples)
    _add(tab, hou.StringParmTemplate("msh_file", "Gmsh File", 1,
         string_type=hou.stringParmType.FileReference,
         tags={"filechooser_mode": "read", "filechooser_pattern": "*.msh"},
         help="Gmsh 2.2 or 4.1, ASCII or binary. Use a single linear family. Boundary tags are available on Sidesets."),
         "{ mesh_source != msh }")
    _add(tab, hou.StringParmTemplate("source_sop", "Source SOP", 1,
         string_type=hou.stringParmType.NodeReference, tags={"opfilter": "!!SOP!!", "oprelative": "."},
         help="Use XY polygons at Z = 0, or volume cells from Tet Conform, Tet Embed or a hex SOP. "
              "The current cooked points are read in SOP-local coordinates. Object transforms are not baked."),
         "{ mesh_source != sop }")
    _add(tab, _button("reload_mesh", "Show / Reload Boundaries", "refresh_mesh",
                      "Reread the mesh and display color-coded boundary facets. This does not write inputs."))
    _add(tab, _number("band_width", "2D Edge Width", .016,
                      "Draw pickable colored strips just outside the 2D mesh. Width is a fraction of the "
                      "longest span. Set zero for exact lines. These strips never enter the solver mesh.", 0., .04))
    _add(tab, _info("mesh_guide", "Mesh Guide",
                    "2D   Triangles or quads in XY at Z = 0\n3D   Tetrahedra or hexahedra\n"
                    "Use one cell family. Set boundary values on Sidesets.\n"
                    "Blue, orange and green mark sidesets 1, 2 and 3. Gray is unassigned.", "3-5",
                    "Use Check Setup for counts and Gmsh physical groups."), HIDE_OPT)
    _add(tab, _info("fit_mesh_guide", "Mesh Guide",
                    "Use triangles in XY or tetrahedra.\n"
                    "Each point must be distinct.\n"
                    "Only solver copies can be subdivided.", "3-4",
                    "The solver uses linear elements. Check Setup reports changes to the interior."), _only(*OPT))
    return tab


def _physics():
    tab = _tab("physics_tab", "Physics")
    _add(tab, hou.IntParmTemplate("order", "Solution Order", 1, default_value=(1,), min=1, max=2,
         min_is_strict=True, max_is_strict=True, help="1 = linear, 2 = quadratic. The input mesh stays linear."),
         _only(*SCALARS))
    _add(tab, _number("diffusivity", "Diffusivity", 1., "Positive D in length²/time. The Laplacian mass coefficient is 1/D."),
         _only("diffusion"))
    _add(tab, _number("epsilon", "Permittivity", 1., "Uniform positive permittivity in your consistent unit system."),
         _only("electric"))
    _add(tab, _number("wavenumber", "Wave Number k", 1., "Positive real wave number in inverse length. Wavelength = 2π/k.", 0., 10.),
         _only("helmholtz"))
    _add(tab, _text("rhs", "Scalar RHS", "0", "Native PolyFEM sign. For Laplace / Poisson, Δu = RHS. "
                    "For electrostatics, div(ε grad φ) = RHS. For diffusion, du/dt = D Δu − RHS. " + FORMULA),
         _only(*SCALARS))
    _add(tab, _text("biharmonic_rhs", "Biharmonic RHS", "1", "Mixed primary and auxiliary fields, both order 1. " + FORMULA),
         _only("biharmonic"))
    _add(tab, _number("viscosity", "Viscosity", 1., "Positive viscosity coefficient in the PolyFEM momentum equation."),
         _only(*FLOW))
    _add(tab, _number("density", "Density", 1., "Positive mass density in consistent units. "
                      "Steady Navier–Stokes uses a unit coefficient on convection.", 0., 1000.),
         _only(*FLOW, "thermo"))
    _add(tab, _text("body", "Flow RHS", XYZ, "Native vector RHS for the velocity space. " + FORMULA), _only(*FLOW))
    _add(tab, _info("flow_guide", "Flow Spaces", "Quadratic velocity, linear pressure.\n"
                    "All prescribed velocities must be compatible with incompressibility.", "2-3",
                    "Provide a free outlet when the inlet carries net flow."), _only(*FLOW))
    for name, label, default, help, lo, hi in (
            ("young", "Young’s Modulus", 20000., "Positive elastic modulus of the Neo-Hookean solid.", 0., 100000.),
            ("poisson", "Poisson Ratio", 0.3, "Greater than -1 and less than 0.5.", 0., 0.49),
            ("expansion", "Thermal Expansion", 0.0001, "Expansion coefficient per temperature unit.", 0., 0.001),
            ("reference", "Reference Temperature", 300., "Stress-free temperature T0.", 0., 500.),
            ("conductivity", "Thermal Conductivity", 1., "Positive conductivity in the temperature equation.", 0., 10.),
            ("capacity", "Specific Heat", 1., "Positive heat capacity per mass, used in transient solves.", 0., 10.)):
        _add(tab, _number(name, label, default, help, lo, hi), _only("thermo"))
    _add(tab, _text("heat_rhs", "Thermal RHS", "0", "Temperature-space RHS. Use a negative value to add heat. " + FORMULA),
         _only("thermo"))
    _add(tab, _menu("measure_source", "Match", (("surface", "Uniform Sideset Displacement"),
                    ("points", "Measured Points · CSV")),
                    "Fit one signed component over a sideset, or full vectors at measured mesh points."),
         _only("fit_material"))
    _add(tab, _number("fit_E", "Initial Young’s Modulus", 60.,
                      "Positive initial guess. The optimizer changes one uniform modulus using exp(x) times this value.",
                      0., 200.), _only("fit_material"))
    _add(tab, _number("shape_E", "Young’s Modulus", 100.,
                      "Fixed positive modulus. Only the selected rest coordinates are varied.", 0., 200.),
         _only("fit_shape"))
    _add(tab, _number("fit_nu", "Poisson Ratio", 0.,
                      "Held fixed. Enter a ratio greater than −1 and less than 0.5.", 0., .49), _only(*OPT))
    _add(tab, hou.StringParmTemplate("measurement_csv", "Measurements", 1,
         string_type=hou.stringParmType.FileReference, file_type=hou.fileType.Any,
         tags={"filechooser_mode": "read", "filechooser_pattern": "*.csv"},
         help="Use the template for this mesh. Enter displacement components in mesh units. Keep reference "
              "coordinates and point numbers unchanged. Each measured point has equal weight."), ONLY_MARKERS)
    _add(tab, _button("make_measurements", "Save Measurement Template", "measurement_template",
                      "Write rest coordinates and zero-based point IDs to a new measurements CSV in the working "
                      "folder. The Measurements field points at this new file."), ONLY_MARKERS)
    _add(tab, _info("marker_guide", "Point Data",
                    "Fill in ux, uy, uz for measured points.\n"
                    "In 2D use ux, uy and leave uz blank.\n"
                    "Skip unmeasured points and supports.\n"
                    "Keep point IDs and rest x, y, z intact.", "4-5",
                    "Use displacements in the same mesh-local axes as the source. Delete unused rows or leave "
                    "their displacement columns empty. Do not use deformed positions."), ONLY_MARKERS)
    axes = (("x", "X"), ("y", "Y"), ("z", "Z"))
    _add(tab, _menu("fit_axis", "Measure Displacement", axes,
                    "Compare this signed component over all of the measured edges or faces. Use X or Y in 2D."),
         _only(*OPT) + " " + MARKERS)
    for mode, parm, value in (("fit_material", "fit_target", .01), ("fit_shape", "shape_target", .011)):
        _add(tab, _number(parm, "Target Displacement", value,
                          "Uniform nonzero target in mesh length units. This is displacement under the load, "
                          "not the final position. Its sign must reflect the expected response.", -.02, .02),
             _only(mode) + " " + MARKERS)
    _add(tab, _menu("move_axis", "Move Rest Points Along", axes,
                    "The measured boundary points can each move in this direction. Other points remain fixed "
                    "in the rest mesh. A different measurement component may be selected."), _only("fit_shape"))
    _add(tab, hou.IntParmTemplate("fit_iterations", "Max Iterations", 1, default_value=(80,),
         min=1, max=200, min_is_strict=True, help="Native L-BFGS cap. Each saved iterate writes a full volume."),
         _only(*OPT))
    _add(tab, _info("fit_guide", "Example",
                    "Unit cube, unit traction, ν = 0.\n"
                    "At Max X, Ux = 1 / E.\n"
                    "Fit Ux = 0.01 starting at E = 60.\n"
                    "Expect E = 100.", "4-5",
                    "Single material, static linear elasticity. An independent linear estimate checks the final fit."),
         _only("fit_material") + " " + MARKERS)
    _add(tab, _info("shape_guide", "Example",
                    "The loaded end moves along X.\n"
                    "Target Ux = 0.011 at Max X.\n"
                    "Expect a rest length near 1.1.\n"
                    "Check mesh quality and RMS error.", "4-5",
                    "Unregularized shape optimization. The solution can be nonunique or distort elements."),
         _only("fit_shape"))
    return tab


def _sidesets():
    tab = _tab("sidesets_tab", "Sidesets")
    _add(tab, _menu("boundary_setup", "Boundary Setup",
                    (("example", "Example Boundaries"), ("custom", "Custom Sidesets")),
                    "Example conditions adapt to the selected physics. Custom sidesets retain your selections."))
    custom = "{ boundary_setup == custom } "
    _add(tab, _text("left", "Value at Min X", "0", FORMULA), custom + _only(*SCALARS))
    _add(tab, _text("right", "Value at Max X", "1", FORMULA), custom + _only(*SCALARS))
    _add(tab, _info("biharmonic_guide", "Example", "Zero primary value on the entire boundary.", "1-2",
                    "The default cutaway reveals the interior response."), custom + _only("biharmonic"))
    _add(tab, _text("cold", "Min X · Fixed End", "300", "Temperature at the clamped end. " + FORMULA),
         custom + _only("thermo"))
    _add(tab, _text("hot", "Max X · Free End", "310", "Temperature at the mechanically free end. " + FORMULA),
         custom + _only("thermo"))
    _add(tab, _menu("flow_example", "Flow Profile",
                    (("channel", "Channel Flow"), ("shear", "Simple Shear")),
                    "Channel applies a parabolic inlet at Min X, zero traction at Max X and no slip elsewhere. "
                    "Simple shear prescribes a linear X velocity on all faces."), custom + _only(*FLOW))
    _add(tab, _text("speed", "Peak X Velocity", "1", FORMULA), custom + _only(*FLOW))
    _add(tab, _number("fit_load", "Max X · Traction", (1., 0., 0.),
                      "Min X is fixed. Max X carries this force per unit area and is the surface target. "
                      "Use zero Z in 2D. Other boundaries are free.", -2., 2.), custom + _only(*OPT))
    _add(tab, _button("edit_boundaries", "Edit as Sidesets", "edit_boundaries",
                      "Populate Custom Sidesets from the current example for further editing."), custom)
    multi = hou.FolderParmTemplate("sidesets", "Sidesets", folder_type=hou.folderType.MultiparmBlock,
                                   default_value=0)
    multi.setHelp("Each enabled row assigns disjoint exterior facets.")
    _add(multi, hou.ToggleParmTemplate("enabled#", "Use #", default_value=True, join_with_next=True,
                                       help="Disable this row without losing its values."))
    _add(multi, _text("side_name#", "Name", "", "Label used in the preview, report and saved record."))
    _add(multi, _menu("region#", "Select", (("xmin", "Min X"), ("xmax", "Max X"), ("ymin", "Min Y"),
                      ("ymax", "Max Y"), ("zmin", "Min Z"), ("zmax", "Max Z"), ("all", "Entire Boundary"),
                      ("rest", "Remaining Boundary"), ("tag", "Gmsh Physical Tag"), ("group", "SOP Point Group"),
                      ("box", "Box by Facet Center"), ("faces", "Face / Edge Numbers")),
                      "Plane selections require all facet vertices within one millionth of the extent. Put Remaining Boundary last."))
    _add(multi, hou.IntParmTemplate("tag#", "Boundary Tag", 1, default_value=(1,),
         help="Physical line (2D) or surface (3D) tag. Check Setup lists available tags."), "{ region# != tag }")
    _add(multi, _text("group#", "Point Group", "", "Every vertex of the facet must belong to this Source SOP point group."),
         "{ region# != group }")
    for key, label, v in (("box_min#", "Box Min", 0.), ("box_max#", "Box Max", 1.)):
        _add(multi, _number(key, label, (v, v, v), "Inclusive mesh-space bounds on the center of each exterior facet."),
             "{ region# != box }")
    _add(multi, _text("faces#", "Faces", "", "Zero-based boundary_face numbers, e.g. 0-3 8. Repick after topology changes."),
         "{ region# != faces }")
    _add(multi, _button("pick#", "Pick Faces / Edges", "pick_faces",
                        "Select boundary primitives in a Scene View and press Enter."), "{ region# != faces }")
    _add(multi, _menu("scalar_bc#", "Condition", (("value", "Prescribed Value"), ("flux", "Normal Flux")),
                      "Dirichlet value or PolyFEM outward Neumann data. Use a prescribed value for biharmonic."),
         _only(*SCALARS, "biharmonic"))
    _add(multi, _text("value#", "Value / Flux", "0", FORMULA), _only(*SCALARS, "biharmonic"))
    _add(multi, _menu("flow_bc#", "Flow", (("wall", "No-Slip Wall"), ("velocity", "Prescribed Velocity"),
                      ("outlet", "Outlet · Zero Traction"), ("traction", "Applied Traction")),
                      "Wall sets zero velocity. Outlet sets zero vector Neumann data."), _only(*FLOW))
    _add(multi, _text("velocity#", "Velocity / Traction", XYZ, FORMULA),
         _only(*FLOW) + " { flow_bc# == wall } { flow_bc# == outlet }")
    _add(multi, _menu("temp_bc#", "Thermal", (("value", "Temperature"), ("flux", "Normal Flux"),
                      ("insulated", "Insulated")), "Temperature-space condition on these faces."), _only("thermo"))
    _add(multi, _text("temperature#", "Temperature / Flux", "300", FORMULA),
         _only("thermo") + " { temp_bc# == insulated }")
    _add(multi, _menu("support#", "Support", (("free", "Free"), ("fixed", "Fixed"), ("move", "Displacement")),
                      "Mechanical constraint on these same faces."), _only("thermo"))
    _add(multi, _text("motion#", "Displacement", XYZ, FORMULA), _only("thermo") + " { support# != move }")
    _add(multi, _menu("fit_bc#", "Mechanical", (("free", "Free"), ("fixed", "Fixed"),
                      ("traction", "Applied Traction")), "Clamp all components, apply a load, or leave free."),
         _only(*OPT))
    _add(multi, _number("traction#", "Traction", (1., 0., 0.),
                        "Constant applied force per unit area in mesh axes. Use zero Z in 2D.", -2., 2.),
         _only(*OPT) + " { fit_bc# != traction }")
    _add(multi, hou.ToggleParmTemplate("measure#", "Measure Displacement Here", default_value=False,
         help="Mark exactly one sideset. For shape optimization these same nodes can move in the rest mesh."),
         _only(*OPT) + " " + MARKERS, "{ fit_bc# == fixed measure# == 0 }")
    _add(tab, multi, "{ boundary_setup != custom }")
    _add(tab, _button("preview", "Show Boundaries", "refresh_mesh",
                      "Highlight all active sidesets and return to the setup view."))
    return tab


def _time():
    tab = _tab("time_tab", "Time")
    _add(tab, hou.ToggleParmTemplate("transient", "Transient", default_value=False,
         help="Add inertia and a time sequence. Diffusion always uses time."), _only(*FLOW, "thermo"))
    _add(tab, _number("tend", "End Time", 1., "Simulation starts at zero. Total duration in your time units.", 0., 10.), TRANSIENT)
    _add(tab, hou.IntParmTemplate("time_steps", "Time Steps", 1, default_value=(20,), min=1, max=100,
         min_is_strict=True, help="Uniform steps. The result includes step zero."), TRANSIENT)
    _add(tab, _menu("integrator", "Time Integrator", (("BDF1", "Backward Euler (BDF1)"), ("BDF2", "BDF2")),
                    "Backward differentiation for scalar diffusion and flow."), TRANSIENT + " { simulation == thermo }")
    _add(tab, _text("initial", "Initial Field", "0", "Initial solution throughout the domain. " + FORMULA), _only("diffusion"))
    _add(tab, _text("initial_velocity", "Initial Velocity", XYZ, FORMULA), _only(*FLOW) + " { transient == 0 }")
    _add(tab, _text("initial_temperature", "Initial Temperature", "300",
                    "Initial temperature throughout the solid. Newmark displacement and backward Euler temperature. " + FORMULA),
         _only("thermo") + " { transient == 0 }")
    return tab


def _results():
    tab = _tab("results_tab", "Results")
    _add(tab, _button("refresh_results", "Refresh Results", "view_results",
                      "Read the completed run and update the range summary. No solver is launched.", True))
    _add(tab, _button("back_to_setup", "Show Boundaries", "refresh_mesh",
                      "Return to the setup view while keeping the saved results."))
    _add(tab, _info("fit_report", "Final Fit", "Open Results to inspect the final fit and residual.", "4-6",
                    "Final model and root mean square displacement error, independent of the selected iteration."),
         SAVED_OPT)
    live = hou.StringParmTemplate("live_field", "Displayed Field", 1,
        default_expression=("hou.pwd().hdaModule().field_readout(hou.pwd())",),
        default_expression_language=(hou.scriptLanguage.Python,),
        tags={"editor": "1", "editorlines": "3-4"},
        help="Current field, full-domain range and displayed time or iteration. Low values are blue and high values orange.")
    _add(tab, live, "{ view_results == 0 }", "{ working_dir != __polyfem_read_only__ }")
    _add(tab, _button("show_fit_history", "Fit History", "show_fit_history",
                      "Plot a metric against the iteration index. Click to show the corresponding iterate.", True),
         SAVED_OPT)
    _add(tab, _button("export_fit", "Save Fitted Model", "export_fit",
                      "Save the final rest mesh on its original topology, sidesets, forward params.json "
                      "and iteration history in a new exports folder. The displayed step does not change the export."),
         SAVED_OPT)
    _add(tab, _info("fit_export_status", "Saved Model", "", "1-3",
                    "Run the saved params.json with the standard forward solver to check the result."),
         SAVED_OPT + ' { fit_export_status == "" }')
    _add(tab, _menu("frame_mode", "Show Step", (("last", "Last Step"), ("step", "Choose Step"),
                    ("playbar", "Houdini Playbar")), "Show a time step or optimization iteration. Step zero is the initial state."))
    _add(tab, hou.IntParmTemplate("result_step", "Step", 1, default_value=(0,), min=0, max=100,
         help="Step zero is the initial state."), "{ frame_mode != step }")
    _add(tab, hou.IntParmTemplate("start_frame", "First Frame", 1, default_value=(1,),
         help="Map this frame to step zero. Outside the sequence, hold the closest step."), "{ frame_mode != playbar }")
    field = _text("result_field", "Color Field", "auto", "Choose a field from the saved run. For shape optimization, compare motion of the rest mesh "
                  "with displacement under the applied load.")
    field.setItemGeneratorScript("hou.phm().result_menu(kwargs)")
    field.setItemGeneratorScriptLanguage(hou.scriptLanguage.Python)
    _add(tab, field)
    _add(tab, _menu("component", "Vector Display", (("auto", "Magnitude"), ("x", "X"), ("y", "Y"), ("z", "Z")),
                    "Vectors default to magnitude. Scalar values retain their sign. "
                    "Tensor gradients use the norm across all stored entries."),
         "{ result_field == auto result_mode != stokes result_mode != navier "
         "result_mode != fit_material result_mode != fit_shape } "
         "{ result_field == solution result_mode != fit_material result_mode != fit_shape } "
         "{ result_field == pressure } { result_field == temperature } "
         "{ result_field == auxiliary } { result_field == von_mises } "
         "{ result_field == solution_gradient result_mode == stokes } "
         "{ result_field == solution_gradient result_mode == navier }")
    _add(tab, hou.ToggleParmTemplate("show_vectors", "Show Vector Arrows", default_value=False,
         help="Overlay the chosen vector, or velocity, displacement, electric field or scalar gradient. "
              "The output and FIELD_RESULTS SOPs retain the original data without guides."))
    _add(tab, _number("arrow_length", "Arrow Length", .08,
                      "Longest arrow as a fraction of the displayed span. Lengths rescale at each step.", 0., .3),
         "{ show_vectors == 0 }")
    _add(tab, hou.IntParmTemplate("arrow_density", "Arrow Density", 1, default_value=(12,), min=1, max=40,
         min_is_strict=True, max_is_strict=True,
         help="Sampling grid divisions across the longest side. At most one arrow per occupied bin."),
         "{ show_vectors == 0 }")
    _add(tab, hou.ToggleParmTemplate("fixed_range", "Fixed Color Range", default_value=False,
         help="Use the same color limits across all steps. Blue is low and orange is high."))
    _add(tab, _number("limits", "Color Range", (0., 1.), "Minimum and maximum. Only colors are clipped."),
         "{ fixed_range == 0 }")
    _add(tab, _menu("section", "3D Cutaway", (("auto", "Automatic"), ("none", "Entire Exterior"),
                    ("x", "Cut X"), ("y", "Cut Y"), ("z", "Cut Z")),
                    "Show cells on the low side of a plane. Automatic reveals the biharmonic interior."),
         "{ result_dimension == 2 }")
    _add(tab, _number("cut_position", "Cut Position", 0.5,
                      "Relative position along the chosen axis. Whole cells are retained by their centers."), "{ result_dimension == 2 } { section == none } { section == auto result_mode != biharmonic }")
    _add(tab, hou.ToggleParmTemplate("deform", "Show Displacement", default_value=False,
         help="Add the displacement field for visualization. Shape iterations already display the current rest mesh."),
         "{ result_mode != thermo result_mode != fit_material result_mode != fit_shape }")
    _add(tab, _number("deform_scale", "Displacement Scale", 1., "Visual exaggeration only. The original vector remains available.", 0., 100.),
         "{ result_mode != thermo result_mode != fit_material result_mode != fit_shape } { deform == 0 }")
    _add(tab, hou.SeparatorParmTemplate("sep_csv"))
    _add(tab, _button("export_csv", "Export Step CSV", "export_samples",
                      "Write all VTU samples at the selected step under exports/. Includes original coordinates, "
                      "the displayed scalar and raw fields. Coincident points remain separate."))
    _add(tab, _info("csv_status", "Last CSV", "No samples exported.", "1-3",
                    "Sample count and path of the most recent CSV. A repeated export uses a new file."))
    return tab


def _output():
    tab = _tab("output_tab", "Output")
    _add(tab, hou.IntParmTemplate("max_threads", "Max Threads", 1, default_value=(1,), min=0, max=32,
         min_is_strict=True, help="One by default. Zero lets PolyFEM choose all available cores."))
    _add(tab, hou.MenuParmTemplate("log_level", "Log Level", ("trace", "debug", "info", "warning", "error"),
         ("Trace", "Debug", "Info", "Warning", "Error"), default_value=2,
         help="Info includes time-step progress. Trace and Debug produce larger logs."))
    _add(tab, hou.ToggleParmTemplate("write_log", "Save Solver Log", default_value=True,
         help="Write output/log.txt with PolyFEM's own logger. Background console output is kept separately."))
    _add(tab, hou.ToggleParmTemplate("gradients", "Export Gradients", default_value=True,
         help="Include field gradients in the VTUs. For electrostatics Open Results computes E = −grad φ."), HIDE_OPT)
    _add(tab, _info("output_guide", "Files",
                    "input/   params.json, domain.msh, sidesets.txt, fields.json\n"
                    "output/   VTU fields, VTM blocks, solver manifest, log\n"
                    "Open Results creates a one-frame PVD for steady cases.", "3-5",
                    "Outputs use VTK XML and Eigen SparseLU. All paths within params.json are relative."), HIDE_OPT)
    _add(tab, _info("fit_files", "Files",
                    "Inputs   params.json and state.json\n"
                    "Output   variables.txt and VTK files\n"
                    "Open Results checks each iteration.\n"
                    "Save Fitted Model exports a new case.", "4-6",
                    "Use an optimization-enabled build. The generated optimizer runs with --ns."), _only(*OPT))
    return tab


def templates():
    group = hou.ParmTemplateGroup()
    group.append(_menu("simulation", "Simulation",
                 (("laplace", "Laplace / Poisson"), ("diffusion", "Diffusion · Transient"),
                  ("electric", "Electrostatics"), ("helmholtz", "Helmholtz"),
                  ("biharmonic", "Biharmonic"), ("stokes", "Stokes Flow"),
                  ("navier", "Navier–Stokes Flow"), ("thermo", "Thermoelasticity"),
                  ("fit_material", "Optimize · Fit Young’s Modulus"), ("fit_shape", "Optimize · Rest Shape")),
                 "Choose the physical problem. Example mesh and boundary conditions adapt automatically."))
    group.append(hou.MenuParmTemplate("view_results", "Viewport", ("setup", "result"),
                 ("Boundary Preview", "Saved Results"), default_value=0,
                 help="Switch between the input boundary map and the last completed run in the Working Directory."))
    for tab in (_main(), _mesh(), _physics(), _sidesets(), _time(), _results(), _output()):
        if tab.name() == "time_tab":
            tab.setTabConditional(hou.parmCondType.HideWhen, _only("diffusion", *FLOW, "thermo"))
        group.append(tab)
    group.append(hou.StringParmTemplate("result_mode", "Saved Simulation", 1, is_hidden=True))
    group.append(hou.IntParmTemplate("result_dimension", "Saved Dimension", 1, is_hidden=True))
    group.append(hou.IntParmTemplate("refresh_id", "Reload", 1, is_hidden=True))
    group.append(hou.StringParmTemplate("paraview_file_name", "PVD Name", 1,
                                         default_value=("fields.pvd",), is_hidden=True))
    return group
