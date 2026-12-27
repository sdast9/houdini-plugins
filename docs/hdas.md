# PolyFEM Houdini Pipeline — 2.0 Generation

Modernized HDAs targeting the local PolyFEM fork on **main**, including its
semi-implicit barrier mode (`polyfem/build/PolyFEM_bin`). The build installs
versioned definitions alongside legacy assets so existing nodes can retain their
old definitions; installed-library state should be checked in Houdini.

| asset | file | replaces |
| --- | --- | --- |
| `MSH_Reader::3.0` (SOP) | `sop_MSH_Reader.3.0.hdanc` | 2.2 |
| `stevenabramowitch::dev::PolyFEM::2.0` (Object) | `object_stevenabramowitch.dev.PolyFEM.2.0.hdanc` | 1.2 |
| `stevenabramowitch::dev::PolyFEMFields::1.0` (Object) | `object_stevenabramowitch.dev.PolyFEMFields.1.0.hdanc` | New companion |
| `stevenabramowitch::dev::PolyFEMInverse::1.0` (Object) | `object_stevenabramowitch.dev.PolyFEMInverse.1.0.hdanc` | New companion |
| `readPVD::1.0` (Object) | `object_readPVD.1.0.hdanc` | readPVD_higher_order 0.26 |
| `writeMSH::2` (SOP) | `sop_writeMSH.2.hdanc` | earlier standalone writeMSH |

[**PolyFEM Inverse Biomechanics**](inverse.md) fits regional material properties,
three-dimensional fiber directions and uncertain loads across static experiments.
Combine force and pressure readings with registered 2D or 3D motion and strain.
Start with one of ten editable examples, reserve a load for prediction, and inspect
the measured and predicted values in Houdini or in an offline report.
**Spherical Indentation** combines frictionless contact, a load cell and two image
views to show how force alone can hide the direction of the fibers.

[**PolyFEM Fields & Flow**](fields.md) runs Laplace / Poisson, diffusion,
electrostatics, Helmholtz, biharmonic, Stokes, Navier–Stokes and thermoelastic
problems. It can also fit Young’s modulus from displacement measurements
and optimize a selected boundary’s rest shape. See the [companion guide](fields.md)
for solved examples, CSV measurements, iteration plots and forward export.

Design notes: [SPEC_per_element_materials.md](per-element-materials.md) —
fiber models, composites, and per-element material data. **Implemented**
2026-07-30 (phases 0–4 and readPVD material/fiber support, including sign-aware
smoothing and dispersion coloring); the spec is kept as the rationale and
upstream-contract reference.

Everything is **built from source**: `src/` holds the Python modules, VEX,
OpenCL, and DialogScript sources; rebuild any time with

```bash
/Applications/Houdini/Current/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython src/build_all.py
```

**Standalone writeMSH.** Connect a solid SOP, choose **File to Save**,
preview with **Check Mesh** and click **Save to MSH**. The SOP passes
its input through. The default export writes Gmsh 2.2 ASCII tetrahedra.
**Fix Orientation** defaults on and corrects negative orientation. Turn it
off to keep the input vertex order.

The writer takes volume tags from a scalar primitive integer `class` first,
then `Entity`, `entity`, or `subdomain`. Tag 0 denotes an ungrouped region.
Direct PolyFEM SOP import takes `Entity`, `entity`, or `subdomain`, shifts
tags to positive integers when needed, and also accepts hexahedra.

Run `hython src/write_msh/build.py` from this directory to rebuild just the
project writer. The batch build also refreshes this project copy. Its user
`otls/` install step covers the five simulation pipeline assets.

## Inspect a mesh or run

The checks below run on demand. Each report has a **Copy Report** button.
Reports can include absolute file paths, so review them before sharing.

| Node | Action | What to look for |
| --- | --- | --- |
| MSH Reader | **Mesh Report** next to Reload | Mesh dimensions in file units, physical groups, warnings and groups to inspect. |
| writeMSH | **Check Mesh** before Save to MSH | Region IDs, tag shifts, orientation changes, skipped skin polygons and volume names. No destination is required. |
| PolyFEM | **Solver Info** below PolyFEM Binary | Compiled revision and an exact SHA-256 comparison with the executable recorded in the working directory's run manifest, when available. |
| Read PVD | **Check Sequence** under Source Block | Readable, missing and invalid steps, the first topology change and up to six examples of affected steps in Details. |

New **PolyFEM 2.0** nodes use `POLYFEM_BIN` when set. If it is blank or
unset, they use `POLYFEM_MECHANICS_BIN`. Set the latter in a Houdini
package for a mechanics-only default. You can still select any executable
on the node. Opening a saved scene preserves the recorded path, including
an empty path. Replacing the file at that path changes the executable a
saved node will run.

Use **Solver Info** only with a trusted executable. It runs `--build_info`
with a five-second timeout. **Check Setup** does not start a solver. It
checks for folder and file conflicts and distinguishes warnings from errors.
A matching hash identifies the binary. It does not establish that a model
is correct. Check your benchmarks when changing builds.
When reopening a finished run, **Run Status** uses the elapsed wall time
in the matching manifest. It omits the duration when unavailable, so time
since completion is never added to the solve.

For a mesh imported with MSH Reader, set **Region Attribute** to
`msh_physical_tag` to keep the original volume tags, including zero, and
the accompanying names from `msh_physical_names`. The default `auto`
keeps the attribute priority above. A typed custom attribute must be a
scalar integer primitive attribute. The default MSH 2.2 export keeps
linear tetrahedra only. A failed preview or validation leaves an existing
destination file intact. See the [mesh workflow](#mesh-workflow) for
named faces and original-file preservation.

**Updating a saved scene.** Keep the same asset paths when possible.
Restart Houdini or refresh asset libraries. A scene can load a definition
from the previous path or an **Embedded** copy inside a HIP. If controls
are missing, check the current definition in Asset Manager and select
the rebuilt library **after opening the scene**. Save a new copy.
Install the project `sop_writeMSH.2.hdanc` separately to use its new controls.
Existing operator type names and parameter names are unchanged.

## Mesh workflow

1. Open the Gmsh file with **MSH Reader**. For tagged surfaces enable
   **Import Physical Surfaces**. Review **Mesh Report** before editing.
   **Inspect Shape Quality** computes the scaled Jacobian and the ratio of
   shortest to longest edge on tetrahedron and hexahedron corners.
   **Flag Below** places cells failing either score in `msh_low_quality`.
   The default 0.2 is a starting point for visual review. Use
   **Highlight Flagged Cells** and hide surface polygons for interior work.
   Curved elements need separate validation.
2. In **writeMSH**, choose an export appropriate to the intended edit.
   **Preserve Original MSH** checks the original bytes, identities and
   loaded connectivity. With unchanged data it copies the original file
   exactly, including sparse IDs, high-order connectivity and physical
   names. Keep the source file or supply the same file via **Relocated
   Source**. For coordinate changes on supported linear solid meshes,
   enable **Update Positions**. Unsupported edits are refused.
   **Solids + Boundaries** rebuilds binary MSH 4.1 entities from linear
   tetrahedra or hexahedra and attached exterior triangles or quads.
   **Use Original Precision** checks MSH Reader's source and restores
   unchanged coordinates by node ID. Edited components keep the SOP
   values. Turn it off to use the SOP positions throughout. Ordinary
   geometry without an MSH Reader record uses the current positions.
   Check tags, names and connectivity in a new file. General CAD entity
   structure and higher-order interpolation require the original mesh.
3. Point **PolyFEM** at the verified mesh. Use **Create Sidesets from Gmsh
   Surfaces** to select groups by name, tag and subdomain. Check the
   selection count when filtering. The default creates named measurements
   without loads or constraints. **Create Fixed Supports** explicitly
   fixes all three displacement components. Existing sidesets are retained.
   Check warnings for unmatched faces. If the mesh changes after staging,
   reload it and verify the selections before export.

## Mechanics and recovery

* Use **Check Setup** to review independent rigid motions per connected
  component, units, near-incompressibility, pressure rims and possible
  surface crossings. A point restraint alone can still allow rotation.
  Contact may supply restraint later. The static pair test stops at 64
  pairs and does not establish clearance, containment or self-contact.
* **Robust Armijo** remains the default line search. An open pressure
  patch can stall with an energy line search. For a controlled comparison
  select **Residual Backtracking** and use a fresh run folder. Verify the
  applied load, reactions, step convergence and sensitivity to increments.
* An open follower load may also give a nonsymmetric system. LLT and
  LDLT assume symmetry. If Newton still stalls, compare **Solver >
  Linear > Eigen::SparseLU**. Change one setting at a time and confirm
  the recorded method in **Run Monitor**. SparseLU can require more
  memory. On a skew tetrahedron with two follower loads, the automatic
  choice on the tested Mac was AccelerateLDLT. It stopped at the
  iteration limit on step 3. SparseLU finished all 16 steps in one
  Newton iteration apiece before the obstacle was added. This result
  is specific to that test. Neither option changes automatically.
  Check Setup groups faces by pressure and time law before counting open edges.
  Two adjoining named patches with identical loads can form a single
  closed surface. For an open follower load, **Check Setup** can offer
  **Set Residual Backtracking** and **Set Eigen::SparseLU**. **Keep Settings**
  is the default. Each action updates one Newton setting and refreshes
  the report. Undo restores the previous value. No simulation starts and
  no output files change. Use a fresh comparison folder when you run.
  These actions leave locked and animated parameters alone and stay
  hidden for active runs, checkpoint resumes, extra JSON overrides and
  topology problems such as open cavities or nonmanifold loads.
* **Run Monitor** shows recent steps, progress, resource use and stop
  reasons. Hover over a reason or use **Copy Report** for the recorded text
  and signed directional derivative when available. A final **Gradient**
  label can follow an earlier slope stop. The tooltip and copied report
  identify how many earlier subsolves explicitly stopped on slope and
  the last such subsolve, numbered from one, with its derivative when
  available. A dash means no value was recorded for that entry.
  For accepted steps, **Iterations** sums the recorded subsolves if all
  counts are available. **Last ‖grad‖** comes from the final subsolve.
  For failed attempts, the count comes from the stop record when available.
  A failed step can include a recorded exception in place of a stopping
  test. If the solver verifies rollback, the monitor reports recovery of
  the previous state. Check separately for a saved checkpoint on disk.
  An accepted **Slope** step met the configured Newton directional
  derivative tolerance. For accurate slope labels during lagging, use the
  [updated monitor output](https://github.com/sdast9/polyfem/commit/8896f8c247e5a1e36fa0cafe28b945fc3fd28611)
  or a later solver. Tightening only the gradient tolerance can
  leave this stop unchanged. **Direction** denotes a different solver
  message. A dash means the reason was unavailable. Check applied
  loads, inertia, contact and reactions separately. A subsolve gradient
  alone cannot establish force balance. Keep the original run for
  comparison when checking convergence in a fresh folder.
* When applicable, **Lagging** shows whether the solver met its separate
  tolerance after updating a term such as friction. A step can be
  accepted with **Not met**. The summary also checks earlier recorded
  steps outside the visible table. Hover over Lagging to see the update
  number, residual and tolerance. **Copy Report** includes these values
  for displayed rows. The residual is in objective units and the
  recorded tolerance may be scaled. Check the run log and force
  balance before relying on the result.

### Carry measurements through a checkpoint

Use the [updated checkpoint writer](https://github.com/sdast9/polyfem/commit/11c5fb38970b41a34d11be100426f6b6412bf2ec)
for fixed and semi-implicit contact. It clears an unused stiffness limit
that could contain arbitrary values in older files. A resumed solve keeps
the active stiffness and, for classic adaptive contact, its saved limit.

For sliding contact, use the [saved-velocity fix](https://github.com/sdast9/polyfem/commit/643c4381125274c118d6200f47d0a74465c00523)
or a later build that includes it. On the first resumed frame, earlier
builds could show zero friction with implicit Euler or the wrong direction
with Newmark and BDF2. Both nodal and contact-only outputs can be affected.
Compare against the uninterrupted run or regenerate from the checkpoint
with a corrected build. Reopening the old visualization alone cannot
restore those values.

Use a solver with [checkpoint measurement support](https://github.com/sdast9/polyfem/commit/d007947285534bcbdce33825f0dbc11a29edc62e).
The option is off by default. Older builds can run ordinary scenes.

1. Name at least one sideset. On **Output** enable **Restart JSON**,
   **Keep Measurements in Checkpoints**, **Nodal Forces** and Volume
   output. Keep body IDs for identification and save the solution on
   the nodes. The original solve writes a compact measurement record next
   to the input settings. The solver checks its identity before including
   it in the self-contained HDF5 checkpoints.
2. Resume a checkpoint into a new folder. After successful completion use
   **Open Results**. This follows the collection recorded in the checkpoint
   even if the node suggests another filename. A continuation from an old
   checkpoint can lack named measurements.
3. To move the results, take the complete output folder, including the
   PVD, VTM and Volume files, `run-manifest.json` and
   `houdini-readback.json`. Open its PVD in Read PVD. **Time Mapping**
   can follow the saved times at the current scene frame rate. A start at
   0.5 seconds is frame 11 at 20 fps and frame 13 at 24 fps for a run
   starting at frame 1 and unit time scale.
4. Use **Force Curves** to inspect the measured reaction. The reader
   verifies the matching records and Volume files before restoring
   measurements. Earlier missing steps are gaps, including when old
   output files are still present. A changed file can invalidate a chart.
   Restore the matching files, refresh and use **Show Chart** again.
   These checks detect accidental substitutions. They do not establish
   authorship or the scientific validity of a model.

## Compare and replay results

* To compare across runs, select **Compare Results** and set **Compare
  With** to **Another PVD at the Same Time**. Select the reference PVD.
  The selected primary block must have matching connectivity, ordered
  rest positions, identifiers and compatible field components. Recorded
  units must agree. When missing, check them before explicitly confirming.
  The reader performs no interpolation, registration or unit conversions.
  **Exact Time** is the default. **Nearest Within Limit** requires a
  positive gap. Ties, duplicate matches and invalid comparisons are
  reported. Inspect the actual time gap. Refresh after either run changes.
* Pick a primary point, give it a **Name**, press **Save Point** and
  save the HIP. **Recall** checks the saved point against the mesh.
  **Export Probe Histories** writes the current field and any paired
  values, time, original point index, identifiers and row status to
  **History File**. Check `status` for gaps. For paired runs the separate
  `comparison_units` column records the matching units or your explicit
  confirmation. Missing values stay missing. Keep the file with
  your source results. It includes the source paths.
* **Read Ahead** can prepare one adjacent step after showing step zero
  or moving in sequence. It skips live runs, small transfers and low-memory
  conditions. To loop the same view repeatedly enable **Cache Finished
  Views** as well as **Cache Frames**. Display edits can invalidate the
  finished views. Start with the option off for interactive adjustments.
  Both caches share the estimated frame budget. Parsed arrays, in-flight
  data, Houdini geometry, GPU buffers and other nodes also need memory.
  Shorten the playback interval when the whole sequence cannot fit.
* On a Mac, try **Sustain Playback on Mac** if long sequences stall during
  Play. It is off by default. Each displayed frame read can request user
  activity until the cook finishes or fails. This may use more power and
  still allows idle sleep. It skips scrubbing, live runs, headless and worker
  reads, Low Power Mode and serious thermal pressure. The data, viewport
  and system load still affect playback speed.
* Multi-block display keeps one primary mesh. Only sampled markers from
  other enabled blocks join the display. Each marker has its own shape
  and range. Probe the primary, or promote a secondary block to inspect
  its full geometry. Hidden and empty layers have no selectable marker
  groups. Cross-run differences apply to the primary.

## Verification scripts

Use Houdini's hython and a matching PolyFEM build.

For the numerical checks, use the isolated invocation in
[the simulation test guide](../tests/simulation_oracle_pipeline.md)
with the appropriate script name. Start each script with fresh preferences
and a new output directory. The pressure and measurement checks need a
[checkpoint-capable build](https://github.com/sdast9/polyfem/commit/11c5fb38970b41a34d11be100426f6b6412bf2ec).

* `test_residual_mechanics.py` checks an open pressure face, continuation
  and a separate constrained contact equilibrium.
* `test_pressure_contact_pulse.py` combines those effects. A clamped
  tetrahedron moves into and out of contact range of a rigid triangle
  during a pressure pulse. Its gap stays positive.
  Compare the numerical solution with scalar equilibrium at each of the
  17 saved times, including contact at steps 2 through 14. Resume at
  step 8 and require the same results in XML and HDF. This test uses
  stricter stopping settings on its own model. Choose settings for
  each problem's units and scale.
* `test_pressure_coupled.py` moves the apex in all three directions
  under two distinct pressures. A separate computation uses the two
  current face vectors and reduces the normal contact balance to a
  scalar root. Check the unobstructed case, the active obstacle and a
  translated and rotated copy in both encodings, including restarts.
* `test_checkpoint_measurements.py` checks named force curves through
  relocation, changed output strides and file substitution.

```bash
hython tests/test_inverse_biomechanics.py
hython tests/test_inverse_indentation.py
hython tests/test_polyfem_hda.py         # end-to-end: scene -> json -> sim -> pvd
hython tests/test_write_msh_hda.py       # packaged writeMSH on Tet Conform / Tet Embed
hython tests/test_mesh_inspection.py     # sparse quality groups and tagged round trips
hython tests/test_setup_inspection.py    # binary identity, invalid work paths and JSON
hython tests/test_readpvd_sequence.py    # block gaps, replacement, recovery and cleanup
hython tests/test_readpvd_playback.py    # preload, time mapping, cuts, data parity and cache limits
hython tests/test_sideset_conditions.py  # every sideset condition reaches PolyFEM
hython tests/test_check_setup.py         # Check Setup, confirmed against the solver
hython tests/test_improved_max.py        # Remove Duplicate Contacts: export, refusal, run
hython tests/test_run_feedback.py        # Run Status, Stop, Open Results, paths
hython tests/test_subdomains_reload.py   # physical groups, reload, Duplicate
hython tests/test_stale_settings.py      # nothing outlives a removed mesh, sideset or condition
hython tests/test_display_chain.py       # cost of a transform edit at 384k tets
hython tests/test_readpvd_first_look.py  # first look, output defaults, HDF5
hython tests/test_help_cards.py          # help cards parse
hython tests/test_time_curves.py         # keyed load curves, the timeline
hython tests/test_animated_obstacles.py  # keyframed obstacle motion
hython tests/test_force_curves.py        # reaction/contact force curves
hython tests/test_export_mesh.py         # Read PVD: deformed mesh -> .msh
hython tests/test_export_data.py         # Read PVD: data over time -> .xlsx
hython tests/test_readpvd_hda.py         # result loading incl. Contact block
hython tests/test_legacy_import.py       # old params.json migration
hython tests/test_polyfem_materials.py   # fiber models, composites, per-element data
hython tests/test_readpvd_materials.py   # material fields + fiber visualization
hython tests/test_patch1_fixes.py        # 2026-11-19 review Patch 1 regressions
hython tests/test_patch2_fixes.py        # 2026-11-19 review Patch 2 regressions
hython tests/test_ux_improvements.py     # 2026-11-19 UX improvements (3-axis BC inputs, Run Summary, etc.)
```

## MSH_Reader 3.0

Inspect the following primitive groups in a Blast or Group SOP. A group
appears only when there are affected cells. No element is silently repaired.

* `msh_invalid_cells` identifies nonpositive tetrahedra and hexahedra
  with a detected nonpositive Jacobian in the file's corner geometry.
* `msh_uncertain_hexes` marks cells that the bounded trilinear test
  could not certify. An unresolved cell needs inspection.
* `msh_precision_loss` flags geometry damaged by rounding positions to
  Houdini's float32 storage. Recenter or rescale the source when necessary.

These checks use the corner geometry. They cannot certify curved
higher-order interiors, material validity, or suitability for a solve.

* **No gmsh dependency** (the pip auto-install flow is gone): native numpy
  parser for MSH v2.2 and v4.1, ASCII and binary, validated against the gmsh
  API on multi-volume meshes with physical groups. MSH 4.0 (and any other
  version) is refused by name: re-save as 4.1.
* Physical groups (2026-11-14 review): tags are read without the sign Gmsh
  writes for a group holding an entity with reversed orientation
  (`Physical Surface(5) = {1, -2}` is one group 5); partitioned 4.1 meshes
  take their groups from `$PartitionedEntities`; parametric node blocks are
  read. An element in several physical groups is loaded once, in its first
  group (the one PolyFEM assigns), with a warning naming the groups. MSH 2.2
  writes such an element once per group: the reader loads one copy and
  records the others in `msh_duplicate_elements` (detail), and the PolyFEM
  node's Check Setup refuses that mesh, because PolyFEM reads every copy
  and stops with "Elements 0 and 1 are the same element".
* Warnings (ignored prisms/pyramids, shared groups, duplicate copies) show on
  the asset itself, and malformed or truncated files, elements that point at
  a missing node, and files without elements stop with a named error.
* Higher-order meshes keep every node as a point (mid-edge nodes are loose
  points): point numbers follow the file's nodes, which the PolyFEM node
  relies on.
* Orientation (2026-11-15): tetrahedra are built as Gmsh corners
  `[1,2,3,0]`, positive by Houdini's convention (`measuredvolume` > 0);
  before, `[1,3,2,0]` made every tet inside out. Read PVD builds its tets the
  same way (its supplementary blocks also built hexahedra twisted), boundary
  faces point outward, and the PolyFEM node's surface keeps its face
  numbering, so sideset picks saved in scenes keep their faces.
* numpy bulk point creation + compiled VEX prim construction. The highest
  supported mesh dimension is emitted as the primary topology: tet/hex,
  tri/quad, or line.
* Same attribute contract as 2.2 (`msh_pt_id`, `Entity` with the +1 shift,
  `ElementNum`, `centroid` — hex centroids now use all 8 corners; 2.2 used 7).
  Since 2026-10-01 it also writes each element's physical tag as in the file
  (`msh_physical_tag`, 0 = no group) and the file's `$PhysicalNames`
  (`msh_physical_names`, JSON), which the PolyFEM node numbers its
  subdomains from.
* New: optional import of **2D physical groups** as polygons with a
  `surface_entity` attribute (gmsh-authored sidesets visible in Houdini;
  automatic mapping into PolyFEM sidesets is a planned follow-up).
* ~1M tets: **1.1 s** (2.2: 11 s, plus the gmsh install requirement).

## PolyFEM 2.0

Targets the current build's strict-validated schema — the old fork keys
(`adaptive_barrier_stiffness_multiplier`) are gone.

* **Barrier Stiffness Mode** menu: *Semi-Implicit* (default; per-contact
  stiffness with gap-band trim + stall restart — the robust mode),
  *Adaptive* (classic IPC), *Fixed*. Advanced semi-implicit knobs in a
  collapsed folder.
* **Augmented Lagrangian**: `hessian_scaled` initial weight (default on) or a
  manual value; `scaling` / `max_weight` / `eta` are real controls now
  (1.2 hardcoded them).
* **New collision-free IDs**: volume id = `1000*geo + vol`; sideset id =
  `vol_id*10000 + sideset*100 + 1`, shared by every condition of the
  sideset; faces that lie in several sidesets get `vol_id*10000 + n`;
  obstacle id = `100000 + 1000*geo`. (1.2's string concatenation collided:
  geo 1/vol 12 == geo 11/vol 2.)
* **Sideset export rewritten**: boundary faces carry their mesh node tags
  (stamped by VEX at build time) and are written with PolyFEM's own vertex
  numbers; export is a bulk numpy dump; tri and quad faces go to **separate
  files** (mixed tet/hex meshes were broken before); files are emitted as
  `{"file": ...}` selection-list entries.
* **Sideset picking is scoped to one subdomain**: on a multi-material mesh,
  picking faces for a subdomain's sideset hides that geometry's *other*
  subdomains for the duration of the pick (a Visibility SOP per subdomain, so
  primitive numbering is untouched). Without it every entity stayed in the way
  — the material interface was unreachable behind the outer subdomain, and a
  face picked on the wrong entity was silently dropped at export. Such a pick
  now warns, and one made *entirely* on another subdomain is an error instead
  of an empty sideset. `*` still means "every face of this subdomain".
* **Fiber models and composites**: `HGOFiber`, `HGODispersion` (dispersion
  `kappa`, smooth switch `k_chi`), `ActiveFiber`, `IsochoricNeoHookean`, and
  **Composite (Matrix + Fiber Families)** = `MaterialSum`. Fiber families
  support a ±θ symmetric pair (one toggle emits two rotated children sharing
  k1/k2/kappa — the standard GOH layout).
* **Per-element material data**: fiber directions and any dispersion value can
  come from a Houdini prim attribute (centroid-matched, so any SOP-authored
  field works), an external file (legacy `.vtk` `CELL_DATA VECTORS`, or
  csv/txt), or one of two procedural presets — **Cylindrical** (radial /
  circumferential / longitudinal about an axis; the vessel frame, and the ±θ
  rotation axis can follow the same cylinder's wall normal for the classic
  artery layout) and **Curve Tangent** (every element follows a centreline
  curve — the tendon/ligament/muscle line of action). Exported as one shared
  `input/fibers.vtk` (one `VECTORS` array per
  family) plus `input/pe_*.txt`, indexed by PolyFEM's global element id.
  Validated before writing: missing attributes, wrong row counts, zero/NaN
  directions, out-of-range kappa, degenerate ±θ axes, and mixed tet/hex meshes
  (where Houdini's and PolyFEM's element orders diverge) all fail with the
  offending element numbers.
* **See what the solver gets**: per-element data is stamped onto the elements
  (`fiberdata_<geo>`) and drawn as fiber hedgehogs (*Fiber / Material Display*
  per geometry, with a line cap that decimates automatically); the surface can
  be colored by subdomain, dispersion, or fiber direction. The same data is
  what the exporter writes, so the viewport cannot disagree with the run.
  This deliberately follows PolyFEM's coordinate convention: the geometry
  transform moves the mesh only, while reference fibers `a0` remain unchanged
  in simulation/world coordinates. Fiber-SOP element matching is performed
  against the untransformed mesh first, so applying a geometry transform cannot
  invalidate an otherwise matching source field or silently rotate its values.
* **Typed selections without picking**: type into any sideset *Base Group*
  field — `axis:+z:0.99`, `box:[0,0,0],[1,1,1]`, `sphere:[0,0,0],0.5`,
  `plane:[0,0,1],[0,0,0.5]` — evaluated on face centres with PolyFEM's own
  rules and exported as the faces they select (see *Sideset conditions*
  below).
* **Loads that change over time** (2026-10-02): every sideset condition has
  a *Time Curve* -- the value as entered, a ramp from 0 to the value, or an
  *Animated multiplier* keyframed on Houdini's timeline -- exported as
  PolyFEM interpolation tables sampled at every time step. Houdini time is
  simulation time (Time tab: *Start Frame*, *Time Scale*). See *Time curves,
  moving obstacles and force curves* below.
* **Moving obstacles**: keyframe an obstacle's transform like any Houdini
  object; a translation is exported as displacement tables, a rotation or
  scaling as a mesh sequence of the posed obstacle.
* **Nodal forces for force curves**: *Output > Nodal Forces* (on for new
  nodes) writes the per-term nodal forces Read PVD sums over sidesets and
  obstacles; `input/hda_scene.json` records the timeline, the obstacles'
  keyframes and the sets.
* **Run buttons** (Main tab): *Check Setup*, *Write params.json Only*, *Run
  in Terminal* (PolyFEM in a terminal window, through a quoted script), *Run
  in Background* (headless, `output/log.txt`). *Run Status* follows either
  run (time step, simulated time, and at the end what the exit status
  means); *Stop*, *Open Log*, *Show Log* and *Open Results* (a Read PVD node
  on the run) sit below it. See *First-time use* below.
* **Compressed HDF5 output is the default.** PolyFEM writes each result frame
  as VTK-HDF while keeping the same `.pvd` collection workflow. On the
  611,914-tet uniaxial case this reduced one frame from 2.227 GB to 238 MB
  (89.3% less). Turn *Use HDF5* off only for an older downstream tool that
  requires XML `.vtu` files. Where the Read PVD node could not read HDF5 (no
  h5py and no bundled reader for the platform) the node writes XML instead
  and Check Setup says so.
* Adaptive remeshing settings write the current `/space/remesh` schema and
  round-trip when importing a previous `params.json`.
* Display chain rebuilt for scale: one Entity-colored boundary surface per
  geometry instead of per-volume node forests; object/subdomain color
  swatches remain independently editable.
* `read_params` restores the new schema and **imports legacy params.json**
  (geometry/transforms/materials/time/contact/solver mapped; sidesets must be
  re-selected since the id scheme changed).
* Tolerance defaults updated to the rescaled-tolerances solver semantics.
* **Provenance** (2026-09-14, RB-12): every exported `params.json` carries a
  `provenance` block — Houdini version, the asset type and library file with
  its SHA-256, the scene file and the export time — which the solver copies
  into `output/run-manifest.json` (`producer`), next to the build identity,
  executable hash, input/mesh hashes and per-step history it records for
  every run. Needs a PolyFEM build of `1f6f826fa` or later; earlier strict
  builds refuse the unknown key.

## readPVD 1.0

### Working with large results

1. Select the PVD and the **Source Block**. Leave **Display Boundary Surface
   Only** on for routine playback. On a fixed mesh the reader reuses the
   exterior connectivity. It keeps the point fields for probes and analysis.
2. Set the playback range to the interval you want to study. On **Main**,
   leave **Cache Frames** on and use **Preload Playback** once the simulation
   has finished and **Follow Running Simulation** is off. It loads the steps
   that whole frames can actually show, once each, without moving the playhead.
   **Cache Status** shows the number held and the estimated capacity.
   With **Cache Finished Views** on, it shows the finished view count first.
   A saved view can skip the raw cache. Its count may then be unavailable.
   Pending counts update after a frame cooks. Checking status never loads
   a frame. Shorten the range if the steps will not fit. Preloading stops at a gap,
   low available memory or the estimated limit.
3. Use **Auto Range: All Frames** for a consistent scale over the run.
   It checks the entire collection, even with a short playback range.
   Press Esc during a scan to keep the previous limits. You can also
   interrupt preloading and keep the steps already prepared.
4. For a section through one part of an assembly, select its ID under
   **Display → Visible Bodies**, then press **Clip / Slice → Center on Visible**.
   The plane moves to the center of the uncut result's bounding box in the
   current rest or deformed view. It preserves the normal, slice thickness
   and section mode. A locked, animated or linked origin stays unchanged.

### Checking a sequence

**Check Sequence** decodes the selected block one step at a time without
evicting the interactive mesh cache, changing the playbar or editing the
selection. Press Esc to cancel. A missing Surface step, for example, stays
unavailable even when that step has Volume data. The reader preserves the
selection through temporary gaps, and range scans skip missing values.
Use **Refresh / Set Playbar** when late files arrive or after a rerun.
If the mesh changes, enable **Remeshing Mode**. With fixed topology, choose
a **Topology Frame** that contains the selected block.

### Input, analysis and display

* **VTK XML and VTK-HDF input**: the native numpy XML parser handles ascii,
  inline base64 and appended arrays, with or without zlib compression. It also
  reads PolyFEM's compressed `.hdf` frames, including nested material-field
  names and mixed cell types. The asset embeds the official h5py 3.16 wheels
  for Houdini 22's Python 3.13 on macOS (Apple silicon and Intel), Linux
  x86_64 (glibc 2.28+) and Windows x64, and extracts the one for the running
  platform to a versioned Houdini user cache on first HDF load; an h5py
  installed in Houdini's Python is preferred when present. Multi-GB inline-binary VTUs remain supported: XML is fed
  to expat in chunks and inline payloads are decoded on demand, so a 2 GB file
  does not build a 2 GB ElementTree.
* **Timeline and force curves** (2026-10-02): a run written by the PolyFEM
  node plays on that node's timeline (*Time Mapping: Automatic*; one frame
  per step otherwise), with the step and its simulation time shown under
  it. *Analysis > Force Curves* gives each sideset's and obstacle's reaction
  and contact force per step (CSV, readout, chart window).
* **Export** (2026-10-03): the deformed shape at any step as a `.msh` the
  PolyFEM node loads like the original mesh, and any field over time as an
  Excel workbook laid out for presentation plots. See *Read PVD export*
  below.
* **Topology caching**: topology is parsed once (configurable frame) and
  only P + fields upload per frame. ~1M tets: first cook 1.75 s, then
  **0.25 s per frame change**. A *Remeshing Mode* toggle rebuilds topology
  every frame for remeshing runs.
* **All point and cell fields forwarded generically** (no hardcoded name
  lists); original CellData remains on primitives and receives a point-averaged
  display copy only when no same-named PointData exists. PolyFEM's
  `cauchy_stess` spelling is aliased to `cauchy_stress*`. Field names are
  sanitized into legal Houdini attribute names and mapped back for display —
  PolyFEM namespaces material output with slashes
  (`MaterialSum/HGODispersion/kappa`), which **failed to load at all** before.
* **Fiber visualization**: fiber directions arrive as three scalar fields per
  model and are reassembled into vectors, listed per family in an *Analysis ▸
  Fibers* folder. Lines can be drawn as PolyFEM's unchanged simulation/world
  reference direction `a0`, the current direction `normalize(F·a0)` (undoing
  PolyFEM's column-major tensor flattening), or both;
  they live in their own stream so clipping never cuts them. Nodal smoothing is
  sign-aware — fibers are line fields, so a0 and −a0 are the same fiber and
  naive averaging would cancel them to nothing. Coloring a `kappa` field
  defaults to the [0, 1/3] range the preprocessing HDA uses, so the same value
  reads as the same color before and after a solve. Fiber lines also carry
  inspectable `fiber_stretch`, `fiber_isochoric_stretch`, `fiber_I4`,
  `fiber_I4bar`, and sign-invariant direction-change attributes, with color
  modes for stretch and direction change.
* **Source Block menu**: Volume / Surface (normals, sidesets, traction) /
  **Contact (contact & friction forces)** / Points — the Contact block is
  the one to watch when validating the semi-implicit barrier work.
* Derived quantities in VEX. From the deformation gradient `F` alone:
  volume ratio `J`; the right and left Cauchy-Green deformation tensors
  (`C = FᵀF`, `B = FFᵀ`); the right and left stretch tensors (`U = √C`,
  `V = √B`); principal stretches; and the standard strain measures —
  Green-Lagrange (`½(C−I)`), Almansi (`½(I−B⁻¹)`), logarithmic/Hencky
  (`½ ln C`), and infinitesimal. Adding a stress field yields the Cauchy-stress
  invariants, maximum shear stress, stress triaxiality, and both
  Piola-Kirchhoff stresses, plus sorted principal values for every tensor.
* The full stress set is derived from `F` plus *either* the Cauchy stress *or*
  the 1st Piola-Kirchhoff stress (Cauchy is reconstructed as `σ = (1/J) P Fᵀ`),
  so PolyFEM output can drop the redundant Cauchy/PK2 tensors and export just
  `F + pk1` — far less to write and parse — with everything still computed here.
* Principal-direction **line glyphs** can visualize the right or left
  Cauchy-Green tensor, Green-Lagrange strain, second Piola-Kirchhoff stress, or
  Cauchy stress. The first, second, and
  third principal directions can be shown
  independently. Glyphs support value-scaled, normalized, and maximum-length
  modes, per-direction length multipliers, optional arrowheads, sampling
  stride, and red tension / blue compression colors. Enabling glyphs (or
  switching tensors) auto-estimates a scale sized to the mesh: the estimate
  divides a geometric target (~half an average edge) by a representative
  principal-value magnitude of the selected tensor, so glyphs are sensibly
  sized whether the field is stress (~1e6) or strain (~1e-2) — the same
  unit-agnostic behavior as the 0.26 viewer's normalized ellipsoid glyphs.
  With **field smoothing** on, glyphs use **nodal tensor recovery**: the glyph
  tensor is averaged over each set of coincident (duplicated) vertices and
  re-decomposed, so every physical node has one consistent set of principal
  values/directions and a single glyph is drawn per node instead of a noisy
  stack of conflicting per-element glyphs.
* **Show/hide bodies**: a data-driven *Visible Bodies* toggle list (built from
  the PVD `body_ids`) isolates one or more bodies — leave it empty to show all,
  or toggle bodies on to hide the rest (e.g. drop an obstacle, isolate one
  part). Filtering happens before the result null, so the color range, probe,
  glyphs, and clipping all act on the visible bodies. The control is enabled
  only when the data has more than one body.
* **Field smoothing across elements** (optional): PolyFEM writes a
  discontinuous mesh (per-element duplicated nodes), so element-wise
  quantities such as stress are constant within each element and render as a
  flat color. A *Smooth Field Across Elements* toggle nodally averages the
  displayed scalar onto shared vertices (FEM recovery) for a continuous,
  interpolated field — preferring PolyFEM's own continuous `_avg` fields when
  one exists and falling back to a generic per-vertex average (which also
  smooths the reader's derived quantities). The coincidence groups are
  precomputed with the cached topology, so the per-frame cost is one
  vectorized group-average (~0.06 ms at 1540 points). Linear elements have no
  true sub-element variation; for that, raise PolyFEM's `vismesh_rel_area`
  sampling or element order so it writes a denser sampled mesh (handled
  natively).
* Color any scalar, vector, or tensor point field. Every vector field offers
  vector magnitude plus X, Y, and Z components. Tensor reductions include
  Frobenius norm, diagonal entries, first/second/third principal values
  ordered largest to smallest, trace, and determinant. *Auto Range: Current
  Frame* and *Auto Range: All Frames* both use the displayed reduced value.
  Range controls include outlier-resistant percentiles, symmetric signed
  ranges, range locking, logarithmic scaling, explicit invalid-value coloring,
  and a signed diverging-ramp preset. New nodes default to Houdini's "Infra-Red"
  ramp preset (blue→cyan→green→yellow→red, no black/white ends); saved scenes
  keep whatever ramp they had.
* Source-block, color-field, displayed-value, and glyph-tensor menus are
  generated from the PVD data. Availability scope defaults to **Current Frame**
  (fast: only the displayed frame is inspected on load, and a stale selection
  shows the Unavailable Field Color rather than erroring). Every Frame / Any
  Frame additionally scan the whole sequence for intermittent fields with
  coverage labels — these inspect every result frame and are labelled as slow,
  since the field list lives inside each file and cannot be discovered any
  other way.
  Options that were not exported are not shown; stale selections are replaced
  safely. Controls such as deformation and glyphs are disabled when their
  required data is unavailable. Operations that must scan the whole sequence
  (Auto Range: All Frames, the all-frames scopes) and Remeshing Mode are
  labelled to set expectations, as their cost is inherent.
* **Multi-Block** keeps one shaded mesh. On **Main**, choose the **Source
  Block** for full-resolution inspection, the probe, comparison, section
  caps and main legend. Turn on **Show Additional PVD Blocks** and select
  the other blocks to draw their samples as colored markers. For example,
  shade Volume by displacement and show Contact Forces as diamonds. Use
  **Fit Contact Range to This Step** to set the diamond colors independently.
  Surface uses dots, Points uses boxes and Volume uses hollow tetrahedra.
  The viewport legend adds separate marker keys when they fit. Toggle
  **Show Marker Keys with Viewport Legend** to hide them. The **Layers**
  readout lists each field, range, count and any skipped layers.
  * Marker colors use a separate linear ramp per block. Scalar values retain
    their sign. For vectors select a magnitude or component. For 3×3 tensors
    the same choices give the Frobenius norm or a diagonal entry. Marker size
    carries no physical meaning. Equal range limits give one midpoint color
    on the mesh, markers and corresponding legends. Show Deformed uses
    a layer's own displacement when present. Layers without one stay at rest.
  * **Visible Bodies** filters tagged samples and hides untagged layers
    during filtering. Clip and Slice test sample centers. If a distant block
    puts the scene center outside the primary bounds, the default cut starts
    at the primary center. A missing block, unreadable mesh, nonfinite
    position or missing field skips just that layer. Its controls retain
    their settings for the next valid step.
    Sideset markers omit PolyFEM's unassigned boundary ID. As a primary
    field, sidesets keep their raw IDs, skip smoothing and use **Unavailable
    Field Color** for unassigned faces. Range fitting excludes that ID.
  * **Max Markers per Block** defaults to 3,000. The reader divides the
    budget among visible bodies, reallocates spare capacity, then samples
    in file order within each body. Untagged blocks use file order alone.
    Only the first sampled row at an identical displayed position gets a
    marker. **Layers** shows displayed markers / eligible rows when they
    differ. A limit of zero considers every eligible row and may use
    substantial memory. **Fit Range** includes all eligible finite values
    before sampling. Switch Source Block to inspect a block in full.
  * In older scenes, supplementary meshes now appear as markers. Field,
    range and ramp choices carry over. The output groups
    `readpvd_block_<block>` contain the marker geometry. The internal
    `multi_block_display` SOP holds the exact sample centers with
    `pvd_block`, zero-based `readpvd_block_row` and the selected field under
    `readpvd_<block>_<field>` to avoid primary attribute collisions. Use
    `OUT_result` for undecorated primary geometry. Marker vertices are
    display geometry and should be excluded from quantitative analysis.
* The embedded viewer state provides a **click probe** for positions, selected
  values, displacement, body/sideset IDs, principal values, block names, and
  reference comparison values. The probe picks the primary result only (it
  ignores glyphs and other decorations), so it always reports real field data
  at the clicked vertex, and the marker follows that vertex as frames advance
  -- also while a clip or slice renumbers the displayed points (the probe keeps
  the vertex's `readpvd_point` id; a click on a cut point takes the nearest
  vertex).
* Reference-frame comparison supports current-minus-reference, absolute
  difference, and percentage change. *Reference Frame* and *Topology Frame*
  are Houdini frames: the step they show goes through *Time Mapping*, like the
  playbar. Interactive clipping planes and thin slices expose internal
  colored sections. **Limit Glyphs and Fibers** appears when either is on.
  Enable it to keep only vectors anchored on the retained side or inside
  the slab. Lines remain full length. Widen a very thin slice or reduce
  the stride if there are no sampled vertices in the section. The default
  retains all sampled glyphs and fibers on the visible bodies.
* *Auto Range: All Frames* computes limits directly from the displayed
  scalar without stepping the playbar. A complete min/max scan retains just
  the limits and file identities for a repeat. Changing a field, body,
  comparison, scale or input can require another scan. Percentiles use a
  bounded sample when exact storage would be too large. The color status
  reports sampling and skipped steps.
* Matching legends can be shown as renderable scene geometry, a screen-fixed
  viewport overlay, or both. The Scene Geometry legend is real geometry and is
  always visible (and renders); the Viewport Overlay is screen-fixed but is
  drawn by the node's viewer state, so it shows only while that state is active.
  The overlay leaves room for the viewport menus and axis marker. The
  probe readout moves to the opposite side. Short viewports adapt the bar
  height and label density without changing the requested settings.
  Selecting an overlay mode (or enabling the probe) activates the state
  automatically — no need to press Enter in the viewport — and a *Show Overlay
  In Viewport* button re-activates it; it persists through navigation until you
  select another node or change tools. For an always-on legend regardless of
  selection, use Scene Geometry. Legends support optional units and automatic,
  scientific, engineering, or fixed number formatting. A separate renderable
  XYZ gnomon is also available. Higher-order Lagrange tets are subdivided for
  display using vectorized index tables — tetra10/20/35 (P2/P3/P4) become
  8/27/64 P1 sub-tets that capture the element curvature, with all point fields
  carried onto the sub-tets (the 0.26 hand-built subdivisions, regenerated
  verbatim and vectorized). Orders above P4 fall back to the corner tet; for
  those, PolyFEM's `vismesh_rel_area` sampled output covers visualization.
* *Cache Frames* is on by default. Each cached step holds topology, positions
  and imported fields. Color, deformation, smoothing, glyphs and clipping
  update downstream. Reference steps, overlays and evicted steps can require
  more reads. *Cache Memory Limit* estimates how many steps fit from the
  largest frame measured since *Clear Cache*. A new node starts at the
  available system memory when created. Zero uses half the physical memory.
  Houdini keeps at least one frame, even if it exceeds the estimate.
  Parsed files, display geometry and other nodes also consume memory. Leave
  room for them when setting a budget. *Clear Cache* releases cooked frames
  and resets the estimate. The current frame can be cached again immediately.
  *Refresh / Set Playbar* keeps the cache while every cached frame still shows
  the same step from the same files; when a run was written again into the
  same folder, or a frame cached past the end of a running simulation now
  shows a newer step, it clears the cache and the frames are read again.
  The cache callbacks never unlock the asset instance; instances saved by
  older versions are unlocked and keep their old internals until *Match
  Current Definition*.
* *Display Boundary Surface Only* draws the true outer surface. PolyFEM
  duplicates vertices per element, so faces are matched by coincident vertex
  (and body) in the topology stage: 435k instead of 2.45M triangles on a
  612k-tet mesh. While a clip or slice is active every element face is drawn,
  so the cut shows values inside the body.

## Large result playback · December 2026

We measured the previous release (`27404dd37e98`) and this update in
separate Houdini Apprentice 22.0.508 sessions on an Apple M5 Max with
128 GiB and four Houdini threads. These are local measurements. Both
11-step datasets used a fixed topology and a boundary surface display.

| Desktop action | Completed VTU, 2.35M points | Generated VTK-HDF, 1.05M tets |
| --- | ---: | ---: |
| Select a file to first display | 9.79 s → 2.58 s | 10.26 s → 3.33 s |
| First visit to a new step | 693 ms → 374 ms | 1.07 s → 366 ms |
| Revisit a cached step | 384 ms → 124 ms | 411 ms → 52 ms |
| Edit the upper color limit | 342 ms → 73 ms | 407 ms → 49 ms |
| Play, new transitions per second | 1.76 → 2.77 | 1.11 → 3.14 |
| Play, cached transitions per second | 3.39 → 10.00 | 2.83 → 35.55 |

Each cell shows previous → updated. Action times are medians across two
sessions per build with 2 initial loads, 20 new steps, 32 revisits and
10 range edits. They include a geometry request, a redraw request and
two UI event-loop yields. Each session could cache all steps. The OS
file cache was uncontrolled. Timed actions were checked against the
previous geometry, displayed values and range settings.

Play used a separate session per build, a 6 GiB frame budget, real time
off and frame skipping off. It measured ten ordered timeline transitions
after the first step, then the median of three cached replays. These
rates measure Houdini frame events after cooking. They do not measure
GPU presentation. Larger fields, remeshing, filters and clipped geometry
can have different costs.

**Preload Playback** moves the wait to the beginning. On the completed
VTU it took 2.65 s to prepare the interval with the current frame
already displayed. The next pass took 994 ms and needed
no fresh frame reads. Playing the interval directly took
3.61 s on the first pass. Preloading helps when you
want to inspect motion without stopping for a new frame to load.

For a longer run, narrow the playback interval to the estimated capacity
shown by **Cache Status** before using **Preload Playback**. With 121
distinct generated million-tet steps and a 2 GiB frame budget, five
frames fit. A cached jump took 13 ms
versus 341 ms after eviction
in headless output cooks. The process also holds parsed data and other
Houdini allocations outside that budget.

With the same 2 GiB cache, a separate desktop playback test visited
all 120 transitions in order. The time from Play to the last frame
event fell from 213.28 s to 37.74 s.
The updated reader's 95th percentile interval was
333 ms in that pass.

**Check Sequence** reads every selected step and took
21.19 s in this long test.
The first **Auto Range** scan over all steps took
21.78 s. An unchanged
repeat took 9 ms.
You can cancel these full scans and keep using the current step.

## Earlier performance measurements

These historical examples use different meshes and settings. Measure actual
playback on your machine with the intended fields, cache and viewport.

| operation | old | new |
| --- | --- | --- |
| MSH import, 1M tets | 11 s (+gmsh install) | **1.1 s** |
| MSH parse only, 1M tets | — | 0.45 s |
| readPVD frame change, 1M tets | ~30–60 s (meshio + python loops) | **0.25 s** |
| sideset export | per-prim Python loops | numpy bulk |
| transform edit, 1.3M tets (display chain) | 7.2 s | **0.5 s** |
| show cylindrical fibers / edit with them shown, 384k tets | 12 s | **0.25 s** |
| export with per-element fibers, 384k tets | 11.1 s | **0.6 s** |

## Desktop checks for a new installation

1. Open a known solid in MSH Reader. Check **Mesh Report** against the
   expected groups and dimensions. For a tetrahedral mesh, connect
   writeMSH and compare **Check Mesh** with the original tags. Save to
   a new file and reimport it.
2. Create a PolyFEM node with a fresh working directory. Check the
   executable with **Solver Info**, import the solid and confirm the
   entity colors and transform handle. Pick a sideset and try an axis
   pattern such as `axis:+z:...`. Add a Dirichlet boundary condition.
   Try **Check Setup**, **Show Expert Controls** and the help card.
3. Test each launch method on an isolated example. Watch Run Status.
   Try Stop on a disposable job. Inspect the log and open a completed
   result. Reopen the scene and check that the recorded duration holds.
4. In Read PVD, check the sequence, scrub, preload a short interval
   and replay it. Try deformation, smoothing, both range buttons, the
   available glyph tensors, Contact, Visible Bodies and a centered cut.
   Compare the section with **Limit Glyphs and Fibers** on and off.
5. Show the scene legend, gnomon and overlay. Pick a point and scrub
   while watching the marker and readout. Check each overlay corner
   with the viewport menus and axes visible.

### PolyFEM Fork Controls (2026-11-20)

Selective PolyFEM fork constitutive models, nodal force BCs, and expert
solver/contact robustness controls exposed on `PolyFEM 2.0`
(`tests/test_polyfem_fork_controls.py`):

| Area | Controls |
| --- | --- |
| Materials | **`GrowthNeoHookean`**, **`InversionBarrier`**, and **`AMIPS`** added to *Material* (and `GrowthNeoHookean`/`AMIPS` to `MaterialSum` *Matrix Model*; existing menu indices preserved). `GrowthNeoHookean` exposes symmetric 3×3 natural-configuration inputs (`g11..g33`, `g12..g23`, numbers or TinyExpr) with Sylvester SPD validation; `InversionBarrier` exposes `JBarrierThreshold` both standalone and as an *Add Inversion Barrier* toggle inside `MaterialSum`; `AMIPS` exposes `weight` and `use_rest_pose`. |
| Boundary Conditions | **Nodal Force (`nodal_neumann_boundary`)** added to *Boundary Type* (index 5) for **Points** sidesets (`grouptype == 1`) with 3-axis expression boxes and time curves; refused cleanly on Faces sidesets while keeping face tractions refused on Points sidesets. |
| Solver & Contact (Expert Mode) | **AL Phase Budget (`RB-07`)** under *Solver ▸ Augmented Lagrangian* (`solver.augmented_lagrangian.budget`), **Generalized Stall Restart (`D8`) & Line-Search Failure Restarts** under *Solver ▸ Advanced* (`solver.advanced.stall_restart`, `line_search_failure_restarts`), and **Semi-Implicit Controller Options** under *Contact ▸ Barrier ▸ Semi-Implicit Options* (`clamped_contacts`, `gradient_balance_dofs`). All emit only when non-default so untouched scenes keep identical `params.json`, surface in *Check Setup* notes when modified while hidden, and round-trip cleanly on import. |

### Read PVD & MSH Reader Batch (2026-11-20)

Live run monitoring, higher-order hexahedral subdivision, and Gmsh mesh
introspection for `Read PVD 1.0`, `MSH_Reader 3.0`, `vtu_parser.py`, and
`msh_parser.py` (`tests/test_readpvd_msh_batch.py`):

| Asset | Improvement |
| --- | --- |
| Read PVD (`F7`) | **Follow Running Simulation:** new *Main ▸ Follow Running Simulation* toggle (`follow_running`) and *Poll Interval (s)* (`follow_interval`) periodically watch the PVD file for new timesteps, refresh the reader, jump the playbar to the latest completed step, and automatically stop when `run-manifest.json` reports completion |
| Read PVD / `vtu_parser` (`F11`) | **Q2/Q3 hexahedral subdivision:** vectorized positive-orientation subdivision tables (`HEX27_SUBDIV` → 8 sub-hexes, `HEX64_SUBDIV` → 27 sub-hexes for VTK type 72 `VTK_LAGRANGE_HEXAHEDRON`, plus `HEX27_TRIQUAD_SUBDIV` for VTK type 29 `VTK_TRIQUADRATIC_HEXAHEDRON`) render higher-order hex meshes curved instead of linear corner hexes |
| MSH Reader / `msh_parser` (`F10`) | **File order, surface metadata, groups & summary:** stamps `msh_element_order` (0-based file element index across mixed families), preserves lower-dimensional `$PhysicalNames` in `msh_surface_physical_names`, defaults `surface_entity` to `-1` on primary elements, supports 1D physical boundary lines on 2D meshes when *Import Physical Surfaces* is on, adds optional *Create Physical Groups* (`phys_<name>` / `surf_<name>`), tags loose/higher-order nodes in point group `msh_loose_nodes`, and adds a read-only *Mesh Summary* (version, dimension, counts, physical groups, loose nodes, and inverted-tet check) |

### PolyFEM Workflow Batch B (2026-11-20)

Direct Houdini SOP workflow, display-network upgrades, smart defaults, and
Output tab ergonomics for `PolyFEM 2.0` (`tests/test_polyfem_batch_b.py`):

| Feature | Details |
| --- | --- |
| **Direct Houdini SOP input (`F1`)** | Set **Mesh Source** to **Houdini SOP** and point **Source SOP** at the solid output of Tet Conform or Tet Embed. In Houdini 22.0.508, both have a single output. A Null wired to that output works as well. The HDA writes native tetrahedra or hexahedra to `<working_dir>/input/sop_geo<N>.msh` as Gmsh 2.2 ASCII with positive orientation and subdomains from the scalar integer primitive attribute `Entity`, `entity`, or `subdomain`. It skips accompanying polygon faces. **Reload SOP Mesh** re-exports and validates the file before replacing it. For **Obstacle (rigid)**, polygon SOPs export to `<working_dir>/input/sop_obs<N>.obj`. |
| **Rebuild Display Network & `OnLoaded` upgrade** | New **Main ▸ Rebuild Display Network** button rebuilds internal viewport SOPs (`surface_`, `entitycolor_`, `mindist_`, `fiberdata_`, `fiberviz_`, `null_`, and sideset `group_` chains) from the current asset definition while preserving all transforms, materials, subdomains, element reassignments, sidesets, and boundary conditions. `OnLoaded` checks `polyfem_display_version` and upgrades older saved `.hipnc` scenes automatically |
| **Smart defaults & non-destructive binary check** | New nodes automatically populate **PolyFEM Binary** from `$POLYFEM_BIN` (when set) and default **Working Directory** to `$HIP/polyfem/$OS/`. Mistyping `PolyFEM Binary` warns without wiping the entered path |
| **Output drawer promotions** | Promoted **Use HDF5** (`use_hdf5`), **Minimal Fields (derive in readPVD)** (`minimal_fields`), and **Nodal Forces (force curves)** (`forces_fields`) out of the collapsed *Options* / *Volume Specific Data* sub-drawers directly to the top level of *Output ▸ Paraview* |

### PolyFEM Workflow Batch A (2026-11-20)

Workflow usability and mesh-integration upgrades for `PolyFEM 2.0`
(`tests/test_polyfem_batch_a.py`):

| Feature | Details |
| --- | --- |
| **Time tab `Define Run By` menu** | Replaces the 3-checkbox matrix (`end_time_bool`, `time_inc_bool`, `num_timesteps_bool`, now hidden for script/scene compatibility) with a single 3-way **Define Run By** dropdown (*End Time & Time Increment (dt)*, *End Time & # of Timesteps*, *Time Increment (dt) & # of Timesteps*). `OnLoaded` migrates legacy scenes and *Import* restores the dropdown automatically |
| **Structured orthotropic elasticity** | `HookeLinearElasticity` and `SaintVenant` default to structured **Orthotropic (E1..E3, nu, G)** float tuples (`ortho_E`, `ortho_nu`, `ortho_G`) with positive-definite isotropic defaults (`E = 1e5`, `nu = 0.3`, `G = 38461.5`) instead of an unparseable placeholder string. `Check Setup` verifies compliance-matrix positive definiteness; **Raw Tensor List** mode remains available for 5-, 9-, or 21-number lists, and *Import* round-trips both modes |
| **Unit-aware Gravity (`-Y`) helper** | **Set Gravity (-Y)** and **Clear Body Load** buttons next to *Body Load (rhs = minus acceleration)* fill `[0, +g, 0]` (automatically scaled to *Global ▸ Units*, e.g. `9.81 m/s²`, `9810 mm/s²`, `981 cm/s²`, `0.00981 mm/ms²`) using PolyFEM's `rhs = -acceleration` sign convention |
| **Extra `params.json` overrides (`F6`)** | Collapsible **Global ▸ Extra JSON Overrides (Advanced)** multiline field deep-merges any JSON object into `params.json` at export time without overwriting sibling keys, with syntax/type validation in `Check Setup` |
| **Gmsh Physical Surfaces → Sidesets (`F2`)** | **Create Sidesets from Gmsh Surfaces** button on each non-obstacle Geometry reads 2D physical surface groups (`tri`/`quad` + `$PhysicalNames`) from the `.msh` file, matches them to boundary faces on `null_<geo>` by Gmsh node-tag sets, groups by subdomain, and creates sidesets idempotently |

### Pipeline review Patch 3 — Performance & Memory (2026-11-20)

Performance and memory optimizations across `Read PVD 1.0`, `PolyFEM 2.0`,
`MSH_Reader 3.0`, and `src/common/vtu_parser.py` (`tests/test_patch3_performance.py`):

| Asset | Optimization |
| --- | --- |
| Read PVD | **On-demand derived mechanics & Green-Lagrange eigendecomposition reuse:** new *Analysis ▸ Derived Fields Scope* menu (`on_demand` default vs `all`) uses a lightweight detail wrangle (`derived_prepare`) to allocate and compute only the derived attributes actually needed by the active *Color Field*, glyphs, fibers, and probe (avoiding ~780 B/point of unused tensors when viewing exported fields such as `von_mises`); Green-Lagrange eigenvalues/eigenvectors now reuse `C = FᵀF`'s eigendecomposition (`0.5 * (λ_C − 1)`) instead of running a redundant 6th `sorted_eigen` per point |
| Read PVD | **Step-keyed frame cache (`step_shift`):** a `timeshift` driven by `cache_frame(node)` sits downstream of `cache1`, so multiple Houdini frames mapping to the same PVD output step (under *Simulation Time* or past the last step) reuse one cached geometry instead of storing duplicate copies |
| Read PVD | **Faster glyphs, force readout, multi-block, topology, and viewport overlay:** `cook_glyph_recovery` runs `np.linalg.eigh` once per unique physical node before gathering onto duplicated vertices; `force_readout_text` reuses `_FORCE_CURVES` or a 64-entry LRU `_FORCE_FRAME_CACHE` (invalidated by `_invalidate_pvd_caches`, which now also unwraps nested tuple keys for `_SCAN_CACHE`); `cook_multi_blocks` evaluates color ramps via a 513-entry vectorized NumPy LUT instead of a per-vertex Python loop; `cook_topology` passes contiguous NumPy arrays directly to `geo.createPoints()`; `ViewerStateModule.onDraw` caches overlay bar, tick, and probe-marker geometry by layout/ramp/tick signature |
| `vtu_parser` | **Zero-copy `mmap` + payload-skipping `read_vtu_field_info`:** maps VTU files read-only, stops before `<AppendedData`, and jumps over uncompressed inline-binary `<DataArray>` payloads via `_predicted_close` instead of reading and regex-scanning gigabytes of base64 bytes |
| PolyFEM | **O(N) pure-NumPy centroid matcher, leaner display & shared Write/Run cache:** `_match_by_centroid`'s `scipy`-absent fallback uses a 3D spatial-grid hash (`_nearest_centroids_numpy`) with chunked exact fallback instead of an O(N²) broadcast matrix; `cook_fiber_data` defers `_volume_mask` until material display is active; `_prepare_inputs` shares resolved sideset plans, per-element material arrays, and obstacle surfaces across `Check Setup` and `build_params` / `write_scene_record` so each runs once per Write/Run |
| MSH Reader | **Bulk NumPy point & tag upload:** passes contiguous `float64` NumPy arrays directly to `geo.createPoints()` and uploads int32-range `msh_pt_id` via `setPointIntAttribValuesFromString()` without Python `.tolist()` boxing |

### UX improvements (2026-11-19)

Usability upgrades across `PolyFEM 2.0` and `Read PVD 1.0` (`tests/test_ux_improvements.py`):

| Asset | Improvement |
| --- | --- |
| PolyFEM | **Separate X / Y / Z expression boxes** (`bc_vec`, `ic_vec`, `obstacle_disp_vec`, `rhs_vec`) and unquoted scalar `value_` replace hand-typed JSON lists (`["0*t","0*t","0*t"]`). Enter plain numbers (`0`, `-0.01`) or PolyFEM TinyExpr expressions of `x, y, z, t` directly without brackets or quotes (quotes are still accepted if pasted). `Check Setup` validates TinyExpr syntax and PolyFEM's built-in helpers (`min`, `max`, `smoothstep`, `half_smoothstep`, `deg2rad`, `rotate_2D_x/y`, `if`, `compare`, `smooth_abs`, `sign`), and `OnLoaded` migrates legacy saved `.hipnc` scenes automatically |
| PolyFEM | **Viewport & setup polish:** disabled geometries (`Enabled = 0`) dim in the viewport (`Alpha = 0.25`); subdomain default colors use distinct bright hues instead of darkening with `1/vol`; transform sliders use usable ranges (`Rotate: -180..180`, `Scale: 0.01..10`); **Set dhat (0.001 × Diag)** button added next to *Calc Min Edge Length*; **Global ▸ Units** uses editable preset menus (`m/cm/mm/um`, `kg/g/tonne`, `s/ms`); **Linear Solver** / **Nonlinear Solver** are labeled clearly and Hypre/AMGCL `Max Iterations` and `Tolerance` are visible without Expert Mode |
| Read PVD | **Run diagnostics from `run-manifest.json`:** read-only **Run Summary** on *Main* (completion status, exit code, wall time, peak RSS, non-accepted steps, stall retunes, AL stagnations, continuation losses/split pairs), per-step diagnostic flags in **Simulation Time**, and CLI fallback to `run-manifest.json` units in Export |
| Read PVD | **Display & multi-node polish:** off-diagonal tensor entries (`XY`, `YZ`, `XZ`) added to *Field Value To Display*; toggling *Compare With Reference Frame* or changing *Visible Bodies* auto-ranges when unlocked; **Set Playbar Range on Refresh** toggle prevents multi-node playbar stomping; `start()` invalidates disk caches scoped to the node's own PVD folder; Help card updated with Comparison, Multi-Block, Glyphs, Fibers, Gnomon, and Run Summary |

### Pipeline review Patch 2 fixes (2026-11-19)

Follow-up polish, UX gating, validation, and parser/tooling hardening from the
same review across all three HDAs and `src/common/` (`tests/test_patch2_fixes.py`):

| Asset | What was wrong | Now |
| --- | --- | --- |
| PolyFEM | ViewerState left the selection bar hidden on exit, ignored object transforms when raycasting, ran raycasts on mouse-move against stale cached geometry, used 1-based `setMultiParmTab`, lacked an undo group for handle drags, and displayed `"1.0"` | `onExit` restores the selection bar; `onMouseEvent` raycasts only on `Picked` in local object space against live `all` geometry with 0-based tab index; `onHandleToState` groups undo; label updated to `2.0` |
| PolyFEM | DialogScript UI gaps: `"Barrier (ICP)"` typo, editable `min_edge`, float `num_timesteps`, negative Chebyshev `lower` min, hidden AMGCL `max_iter`, `swap_max_depth2` default mismatch (`1` vs `3`), raw snake_case labels in *Output ▸ Advanced*, missing gating on `integrator`, `Friction`, `Remeshing` subtabs, obstacle separators, composite fiber controls, `minimal_fields`/`materials_fields`, and contact-surface outputs | All labels, ranges, defaults, and `disablewhen`/`hidewhen`/`hidewhentab` conditions fixed to match `PythonModule.py` and PolyFEM's schema |
| PolyFEM | `reset_transform` left keyframes; lowering `num_geos` or *Revert* dropped data silently; `create_group` on an obstacle created orphan nodes; `< 2` Time toggles silently used hidden values; `> 99` sidesets overflowed `boundary_id`; `_read_element_file` choked on commas in `#` comments; `build_output` leaked contact-surface flags when contact was off; `check_setup` missed trim-band inversion, Wolfe `c2`, and custom resource limits on BVH; `_expert_notes` skipped `Rayleigh Damping` multiparm and flagged Hypre parms on AMGCL / linear parms on BFGS | Keyframes cleared; destructive edits prompt in UI; obstacle sidesets rejected; `< 2` Time toggles and `> 99` sidesets raise `NodeError`; comment-safe element file reader; contact outputs gated; `check_setup` & `_expert_notes` accurate |
| PolyFEM | Failed mesh reloads wiped the existing `geo_<N>` chain and 0-element meshes crashed; `_clear_run_files` left stale logs behind; finished `_runs()` entries blocked external `active_run` detection and `reattach_run`; `run_background` held the log FD open in the parent and didn't guard `Popen` `OSError` | New mesh is staged and validated before destroying the old chain (with 0-element guard); stale logs cleared; `active_run`/`reattach_run` handle finished runs; `Popen` wrapped and parent FD closed immediately |
| Read PVD | Status fields (`availability_status`, `color_status`, `reference_status`, `probe_readout`) were editable and `probe_readout` was single-line; many sub-controls stayed enabled when their parent mode was off; *Thin Slice* kept `[origin, origin + t]` instead of centering on the plane; switching to `log10` with `color_min <= 0` painted the mesh solid magenta; *Time Mapping* defaulted to *Automatic*, stretching the playbar to wall-clock frames (e.g. 1–25 for 4–10 steps at 24 fps) whenever `input/hda_scene.json` was present | Status fields read-only (`probe_readout` multiline); `DisableWhen` added across Main, Display, Analysis, Comparison, Probe, Clip/Slice, Legend, and Gnomon; *Thin Slice* symmetric `[origin - t/2, origin + t/2]`; switching to `log10` auto-ranges to positive values when unlocked; *Time Mapping* defaults to *One Frame per Output Step* (`0..N-1`) |
| Read PVD | 2D VTUs without `F_3` failed VEX derived quantities; `almansi_strain_eigenvalues` could divide by 0; glyph/fiber stride used discontinuous `@ptnum`; `visible_bodies` ignored commas and `Points` blocks; `multi_block_display` missed `dataepoch`, failed on `point` cells or `NaN` ramp lookups, and ignored `"displacement"`; Viewport Probe ignored object transforms; `probe_readout` ignored legend digits/format, duplicated `solution`, and hid smoothed values; `_mesh_field` missed `|J|` guard on PK1/PK2 and `von_mises` fallback; Force Chart marker/set mismatch and `export_data`/`open_export_data` edge cases | 2D-safe `F_1..F_3` guard; clamped Almansi denominator; `coincident_id`-based stride; comma & `Points`-block `visible_bodies`; `dataepoch`, `point`-cell, `NaN`, and `displacement` fixes in Multi-Block; local-space probe ray & `xform` marker; formatted/deduped/smoothed `probe_readout`; guarded PK1/PK2 & `von_mises` fallback; clamped chart marker & set validation; step-based `export_data` validation, `.xlsx` append in `open_export_data`, and extent-floored deformed-mesh conformity check |
| `vtu_parser` / `msh_parser` / build | `vtu_parser` ignored `BigEndian`, failed on VTK two-stream base64, `<AppendedData encoding="base64">`, and XML comments containing `<DataArray>`, and silently misread non-ZLib compressors; `msh_parser` lacked Gmsh P5 types `25`/`28`; `build_all.py` hardcoded macOS `~/Library/Preferences/houdini/22.0/otls` and `hda_build.py` overwrote `.hdanc` in place leaving `/obj/hda_build_container` behind | Full `BigEndian`, two-stream base64, base64 `AppendedData`, and XML-comment support with explicit `VtuParseError` on unsupported compressors; P5 tri/line types `25`/`28` added; portable `hou.homeHoudiniDirectory()`, atomic `.tmp` replace, UTF-8 reads, marker assertions, and build-node cleanup |

### Pipeline review Patch 1 fixes (2026-11-19)

A full code, math, and schema review across `PolyFEM 2.0`, `Read PVD 1.0`,
`MSH_Reader 3.0`, and `src/common/` found and repaired these high-severity
correctness and crash issues (`tests/test_patch1_fixes.py`):

| Asset | What was wrong | Now |
| --- | --- | --- |
| Read PVD / `vtu_parser` | After the 2026-11-15 positive-tet fix, every P2/P3/P4 Lagrange sub-tet in `TET10/20/35_SUBDIV` was inverted inside-out (`measuredvolume < 0`, inward normals, negative P3/P4 `element_volumes`); mixed-order Lagrange tets crashed with `IndexError`; 0-cell VTUs crashed with `ValueError` | All three subdivision tables use positive VTK orientation (matching P1); cells are grouped by `(ctype, n_nodes)`; 0-cell VTUs parse cleanly |
| Read PVD | `Show Glyph Arrowheads` read `point(0, "P", b)` on a newly added point (always `{0,0,0}`), drawing spikes to the world origin on only one end | Arrowheads use local endpoint positions and draw at both ends of each glyph |
| Read PVD | Viewport Overlay Legend clipped tick labels and title off-screen under the default `Upper Right` corner; 4 of 12 Scene Legend orientations (`YZ ±Z Up`, `XZ ±X Up`) used ZYX instead of XYZ Euler order; `autoplace_legend` clamped scale to 1.0 | Right-side corners place ticks/labels to the left of the bar with right-aligned text; all 12 rotations match Houdini's XYZ order; `autoplace_legend` scales proportionally to cm/mm models |
| Read PVD | `cache_frame_limit` never measured frame size during forward scrubbing (RAM grew unboundedly); `_mesh_point_field` dropped obstacle-omitted `*_avg` fields; `_TOPOLOGY_CACHE` ignored positions and `body_ids` | `cook_frame` records frame byte size (cleared by `clear_cache`); `_mesh_point_field` zero-pads shorter arrays like `cook_frame`; `_TOPOLOGY_CACHE` hashes points and `body_ids` |
| Read PVD | Excel export crashed (`IndexError`) on empty region + *Where the Max Is*, converted 3×3 `Tensor Determinant` as `stress^1` instead of `stress^3`, omitted units on per-element/node headers, and let a single `NaN` copy poison `np.bincount` averages | Empty regions emit empty cells cleanly; stress determinants scale by `ratio**3` (`MPa³`); per-item headers include units; unknown-unit integrals are not silently scaled; `np.isfinite` masks `bincount` |
| PolyFEM | `UnconstrainedOgden` defaulted `alphas` to `[0.0329e6]` and `mus` to `[6.82]` (swapped, causing instant overflow); `Check Setup` rejected multi-term shear with single `D` and missed `alpha == 0` / `m == 0` / `D == 0` | Defaults are `[2]`, `[0.0329e6]`, `[1e-7]`; `Check Setup` allows `len(Ds) >= 1` and refuses zero exponents or `D` |
| PolyFEM | Mixed-curve vector loads crashed `_merged_load` when any axis was constant; `GCP` + default `Semi-Implicit` passed `Check Setup` then aborted PolyFEM; `IncompressibleLinearElasticity` emitted invalid JSON; disabled geometries with per-element fibers wrote missing `fibers.vtk` references | Constant axes sum directly; `Check Setup` refuses `GCP + Semi-Implicit`, `IncompressibleLinearElasticity`, and transform shear; disabled geometries emit valid placeholders |
| PolyFEM | `damping` had no `disablewhen`, leaked hidden `phi`/`psi` onto `IsochoricNeoHookean` and bogus `damping_forces` onto other models, and wrote `phi`/`psi` inside `MaterialSum.models[0]` where PolyFEM ignores it | Direct-material damping only (including `IsochoricNeoHookean`), with matching `disablewhen` and explicit token gating |
| PolyFEM | *Split into Subdomains* wiped user picks when changing target subdomain, overwrote the entire mesh on empty `Elements to Move`, and left reused wrangles upstream of newer edits; static hex/quad `.msh` obstacles crashed `Write`; Windows `.bat` wrote `echo %ERRORLEVEL%>` (corrupting codes 0–9); `Clear All` / `Import` leaked stale parms and wiped scenes without asking; flat-folder `Import` set `working_dir` to parent | Selection preserved unless auto-fetched; empty selections refused; reused wrangles rewired downstream (`1..999`); hex/quad `.msh` obstacles supported; Windows uses `> status echo %ERRORLEVEL%`; UI confirms `Clear All`/`Import`; `clear_all_geos` reverts Geometry 1 and `read_params` resets global parms and keeps flat folders |
| `msh_parser` / `xlsx_writer` | Truncated binary MSH 2.2 looped infinitely until OOM; negative `ntags` raised `ZeroDivisionError`; MSH 2.2 kept signed physical tags; `write_moved_nodes` refused parametric MSH 4.1; `xlsx_writer.py` embedded raw U+FFFE/U+FFFF bytes and missed UTF-16 surrogates / `.tmp` cleanup | Truncation and negative `ntags` raise `MshParseError`; MSH 2.2 strips tag sign; parametric MSH 4.1 writes cleanly; `xlsx_writer` uses ASCII escapes, strips surrogates, refuses 0-sheet saves, and cleans `.tmp` on error |

### PolyFEM node review fixes (2026-11-14)

A review of the PolyFEM 2.0 node found these, each reproduced before the
fix; `tests/test_material_file_staging.py` and `check_value_ranges` in
`tests/test_check_setup.py` cover them (the staging test fails on the
previous sources).

| What was wrong | Now |
| --- | --- |
| A fiber or dispersion file was staged as `input/<its name>`, so `bodyA/dirs.vtk` and `bodyB/dirs.vtk` became one file and geometry 1 was exported with geometry 2's fibers, without a warning | Staging never replaces a different file another mesh or material file parameter uses; a clashing name gets `_<parameter>` appended (`dirs_fib_file2_1.vtk`); the same file chosen twice is shared |
| A user file named `fibers.vtk` (or `pe_kappa_1_1.txt`) took the name of a file *Write* creates: the first *Write* replaced it, then every *Write* and *Check Setup* failed with "VECTORS 'FIB_DIR1' not found" | Those names are never used for staging. A scene saved before, or a run imported before, that points at them has the file copied aside at the next *Write*. A file already replaced is reported by name, with what to do |
| *Skip Frames* 0 or below made PolyFEM stall before the first step while allocating memory (3.4 GB in 2 s); *CCD Tolerance* 0 made the collision check never finish; a negative friction coefficient ran | Strict minimums: *Skip Frames* 1, *CCD Tolerance* and *dhat* 1e-12, friction 0. Houdini clamps typed values, expressions and values in scenes saved before, so a lower value cannot reach `params.json` |

Follow-ups the same day (`tests/test_review_followups.py`, `check_save_log`
in `tests/test_run_feedback.py`; each fails on the previous sources):

| What was wrong | Now |
| --- | --- |
| End Time 0.14 with dt 0.02 ran 8 steps to t = 0.16: (0.14 − 0) / 0.02 is 7.000000000000001 in floating point and PolyFEM rounded it up | PolyFEM (sdast9/polyfem, `State.cpp`) takes a ratio that is a whole number up to roundoff (1e-12 relative) as that number; a real remainder still adds a step. The Time tab readout counts the same way. Needs a PolyFEM build from 2026-11-14 or later; an older one still runs the extra step |
| *Save Log* with *Run in Background* wrote every line of `output/log.txt` twice (PolyFEM's own log and the console capture shared the file) | `log.txt` is PolyFEM's own log; the console goes to `output/console_log.txt`. *Run Status* and *Open Log* follow `log.txt`, also with *Quiet* on |
| *Import* left *Max Iterations (AL Phase)* at the node's earlier value when the file had no AL budget of its own (it then uses the nonlinear one) | Set to the imported *Max Iterations* |
| *Import* brought a symmetric ±θ fiber family back as two file-based families, and a cylindrical, curve or attribute source as a file (same material, settings lost) | *Write* keeps each fiber subdomain's Material settings in `input/hda_scene.json`; *Import* restores them when they reproduce the imported material block and the per-element values in its files exactly, and otherwise keeps the file-based families with a note (for example when a SOP they read is gone) |
| *Adhesion Slip Velocity (epsa)* defaulted to 1.0, against PolyFEM's 0.001 and *Static Friction Velocity*'s 0.001 | Default 0.001 (user decision 2026-11-15). Houdini saves only values that differ from the default, so a scene saved with adhesion on and epsa left at 1.0 now writes 0.001; set 1.0 by hand to reproduce such a run |

### Read PVD review fixes (2026-11-14)

A review of Read PVD 1.0 found seven defects, each reproduced before the fix;
`tests/test_readpvd_review_fixes.py` checks every one.

| # | What was wrong | Now |
| --- | --- | --- |
| 1 | After a run was written again into the same folder, *Refresh* kept the old run on every frame already viewed (with *Cache Frames* on) | Each cached frame records the step and file identities it was read from; *Refresh* clears the cache when any differ, and the topology and frame stages read again |
| 2 | A frame viewed past the end of a running simulation kept showing the last step after *Refresh* brought its step in | Same record: the frame now shows a different step, so the cache is cleared |
| 3 | On the logarithmic color scale the legend ticks were spaced linearly (1, 50.5, 100 for colors at 1, 10, 100) | Ticks by equal factors on the log scale, in the scene and overlay legends |
| 4 | The probe stored a point number of the clipped display, which a clip renumbers as the deformed body moves through the plane, so it jumped to another vertex | Points carry a `readpvd_point` id from the topology stage; the probe stores it and reads from the result before clipping; a click on a cut point takes the nearest vertex of the same body |
| 5 | *Reference Frame* (and *Topology Frame*) were used as step numbers, though labelled and documented as Houdini frames; on the Simulation Time mapping frame 25 compared with step 25 | Both go through *Time Mapping*; the status line names the step and its time |
| 6 | Principal values of a non-symmetric tensor (deformation gradient) differed by up to 8 % between the viewport (VEX read part of the matrix) and *Auto Range* / the export (numpy, symmetric part) | The viewport takes the symmetric part too; they agree to float precision |
| 7 | The per element / node sheet with *Step on Screen* outside the exported steps had a header and an empty column | That step is read for the sheet only; an unreadable step keeps an empty column and a note |

### Settings that outlived what they belonged to (2026-11-13)

Removing a sideset or a condition with its own buttons always worked: the
group nodes, selection files, `params.json` and both records are rebuilt
without it. A review found the other ways out, where sidesets, conditions or
whole subdomains stayed behind or came back
(`tests/test_stale_settings.py`):

* **Emptying the Mesh File field kept subdomains 2 onwards.** An empty (or
  unsupported) path removed the geometry's nodes but none of its parameters,
  and the next mesh was a first load, which reset only subdomain 1's sideset
  and initial-condition counts. Subdomains 2+ kept their sidesets, conditions
  and initial conditions, and their picked face numbers were applied to the
  new mesh as they were: out of range was an error, in range constrained
  other faces without a word. A first load now starts every subdomain but the
  first from the defaults (subdomain 1 keeps its material, as before, and
  loses its sidesets and initial conditions, as before). The same holds after
  a mesh copy that failed and after a mesh with more than 999 groups.
  Emptying the field now says what happened instead of "Only .msh is
  supported".
* **A removed condition came back.** Every rebuild of the display chain
  (Apply Subdomain Change, Restore Mesh Subdomains, a reload, Duplicate
  Geometry) recreated the sideset group nodes, and a "new" group node on a
  sideset with no condition and an empty selection was given the default
  zero Dirichlet. Only adding a sideset does that now.
* **Restore Mesh Subdomains kept the subdomains it had added.** The element
  reassignments went, the subdomains Apply Subdomain Change created for them
  stayed (empty, with their material, sidesets and conditions; the subdomain
  count is not shown, so they could not be removed), and a sideset with a
  condition on one refused every export. They are removed with their
  settings, as a reload already did.
* **Obstacle on and off again moved settings between subdomains.** A reload
  matches subdomains by physical group, and in an obstacle chain it read the
  MSH Reader's `Entity` (the raw tag, +1 with untagged elements) as the
  subdomain number: with tags 2 and 3 the first subdomain took the second's
  material, sidesets and conditions and the second was reset; with untagged
  elements and tag 1 the two swapped. An obstacle chain is now matched by the
  sorted physical groups, which is how its subdomains were numbered. Tags
  1..N were never affected. Element reassignments are still lost when a
  geometry becomes an obstacle.
* **Clear All kept part of geometry 1.** Its transform was reset by setting
  values, which leaves channels in place: a keyframed obstacle left its
  animation to whatever was loaded or imported into geometry 1 next (Import
  starts with Clear All). The channels are deleted first, and the obstacle
  displacement, initial conditions and Enabled are reset too. The material of
  geometry 1's first subdomain is still kept.
* **A mesh regenerated over its staged copy was "the same file".** The
  reload hashed the staged file at reload time, so a mesh written straight
  over `input/<name>.msh` was compared with itself: picks were not followed
  to their faces and element reassignments were re-applied to the new mesh.
  The digest is now remembered on the node when the mesh is loaded (user data
  `polyfem_mesh_digest_<geo>`); scenes saved before fall back to the file
  once.
* **Selection tokens other than `N` and `N-M` were left out of the export.**
  A stepped range (`0-10:2`, `0-6:2,3`: what a regular selection is compacted
  to) or a group name was dropped, so the exported sideset was smaller than
  the one shown. Stepped ranges are now expanded as Houdini reads them (the
  test compares with `globPrims`), and anything else in a picked selection
  is refused by name.

A geometry with **Enabled** off still has its sidesets resolved and its
conditions and materials written: PolyFEM skips the mesh, and the settings are
kept for when it is enabled again (Import restores them). That stays as it is
(decided 2026-11-14). Check Setup used to skip such a geometry entirely, so a
broken sideset on it (or a missing mesh file) stopped Write with only "Error
generated by Python node." after Check Setup had passed. Check Setup now
reports what Write cannot export on a disabled geometry (no mesh file, mesh not
loaded, an animated transform on a body, a sideset that cannot be resolved) as
an error naming the geometry and the sideset; the run checks (materials,
constraints, contact) still skip it (`tests/test_check_setup.py`).

### Remove Duplicate Contacts (Improved Max) (2026-10-18)

* **What it does.** A new toggle on Contact ▸ IPC, off by default and
  Semi-Implicit only. It turns on IPC's improved max operator under the
  semi-implicit barrier. That removes the duplicate vertex–vertex term
  standard IPC adds where a surface point sits on (or within dhat of) a
  vertex of the other surface.
* **Why.** On meshes whose surface nodes line up across an interface, that
  term pushes node pairs apart sideways and shows up as spurious sliding.
  This was the MPM study's WP3C-1A-03; see the PolyFEM record
  `docs/improved-max-signed-parents-20261018.md`.
* **Needs:**
  * PolyFEM `sdast9/polyfem` `a54509955` or later; an older binary refuses
    the operator at start-up.
  * Coefficient Identity = Parent Candidate (the default). Check Setup and
    the exporter refuse Built Stencil by name.
* **Area Weighted under Semi-Implicit** now exports area weighting only,
  with the physical barrier off; PolyFEM refused the full convergent
  defaults in this mode. Adaptive and Fixed exports are unchanged: Area
  Weighted there is the full convergent formulation, which already includes
  the operator.
* **Status: experimental.** It was verified in 2D frictionless tests, and
  the HDA test runs it end to end on a 3D cube-on-slab with about 90 active
  contacts. 3D accuracy and friction are not yet validated.
* **Tests:** `test_improved_max.py` covers export in every mode, the
  refusal, the import round trip and a real run. Every test now honours a
  `POLYFEM_BIN` environment variable to use a binary other than
  `../polyfem/build/PolyFEM_bin`.

### Read PVD export: deformed mesh and data over time (2026-10-03)

A new **Export** tab on Read PVD with two output functions. Files go to the
run's `exports` folder, or to a chosen *Export Folder*. That folder sits next
to `input` and `output`, so a new run into the same folder leaves the exports
alone. Design and decisions:
`hda-review-work/readpvd-export-design-2026-10-02.md` (workspace).

#### Deformed Mesh

For each simulated geometry of the run, the export writes
`<mesh>_step<N>.msh` at the chosen step (*Step on Screen* or a *Step
Number*). The file is the mesh the PolyFEM node staged in `input/`, with only
its node coordinates moved to the step's deformed positions.

* **What stays the same**:
  * node tags and elements;
  * the Gmsh physical groups and their names (the subdomains);
  * the MSH version and encoding (2.2 or 4.1, ASCII or binary). Everything
    outside `$Nodes` is copied byte for byte; an ASCII `$Nodes` section is
    rewritten in the standard layout.
* **Coordinates**:
  * *Mesh File* (the default): the file's own coordinates. The export pulls
    back PolyFEM's rest transform (scale, rotate, translate, as `params.json`
    gives it). Pick the file as the geometry's *Mesh File* on the node that
    made the run: the shape sits where the deformed body was, and the node
    keeps the geometry's Transform, subdomain materials and picked sidesets.
  * *Simulation*: the Transform is already applied, and the file name ends in
    `_simulation`. Load it with no Transform.
* **Linear elements only** (user decision): a P2 or higher run's corners are
  moved, and the curvature of its edges is reported, not kept. On the coarse
  test bar the largest gap was 3.5 % of an edge length.
* **Refused by name**:
  * inverted or flat elements, listed by number;
  * a missing mesh file, or a curved (10-node) one;
  * a run without `params.json`;
  * sampled output (*Output > High Order Mesh* off);
  * copies of a node with different displacements.

  Every output element is matched to its mesh element by position. A mesh,
  transform or run that changed since the results were written is therefore
  refused, not written wrongly.
* **Stress-free**: the exported shape is a new rest shape. A simulation that
  starts from it starts without stress, strain or velocity, and the report
  says so. PolyFEM's initial conditions take one expression per body, so
  neither a stress state nor a per-node velocity can be carried over.

#### Data Over Time

An Excel workbook for presentation plots, with no charts in the file (user
decision). Its *Data* sheet has:

* one row per output step: Step, Time and the Houdini frame;
* one column per region × quantity × statistic;
* one header row that reads as a chart legend, such as
  *Cartilage: von Mises stress, max (kPa)*;
* numbers only: a missing value is an empty cell.

**Regions** form a list; with none, the whole model is measured. A region is
fixed on the undeformed shape, so the same material is followed at every
step. The kinds are:

* the whole model;
* bodies, named after their Gmsh groups;
* a sideset of the run record: its nodes, and the elements with a face on
  it;
* a box, a sphere or a half space (element centroids and nodes in the
  undeformed shape);
* one element or one node, by its `.msh` number.

Two options apply to them: *Only in Bodies* restricts a region to some
bodies, and *Set From Probe* uses the point clicked with the Probe tab's
probe.

**Quantities** form a list too; the first one follows the Display tab.
Available:

* any field Read PVD can color by, exported or derived, with the *Field
  Value To Display* values plus the off-diagonal entries xy, yz and xz;
* fiber stretch, isochoric stretch and I4 on fiber runs;
* the region's volume.

Each quantity is measured per element (the mean of its nodes in PolyFEM's
output, exact for linear elements) or per node (the mean of its copies, as
*Smooth Field* shows). Its statistics:

* max and min;
* volume-weighted mean and arithmetic mean;
* percentiles;
* integral and sum;
* RMS, standard deviation and count;
* where the max is.

Volumes are the current (deformed) or the rest ones.

**Units** (user decision): there are no unit labels until the run's unit
system is known.

* *Automatic* uses the units the PolyFEM node recorded (its *Units* on).
* Otherwise, choose the system: m-kg-s, mm-tonne-s, mm-kg-s or mm-g-s.
* Lengths, stresses, forces and time then convert (mm, kPa, MPa, mN, ms
  ...); volumes, velocities and integrals follow.

**Extra columns and sheets**:

* *Add Force Curves* appends Analysis > Force Curves (reaction, contact force
  and mean displacement per set) to the same table, so force against
  displacement plots from one table.
* *Values per Element / Node* adds a sheet with every element or node, its
  position and its value at chosen steps, for profiles and histograms.
* The *About* sheet names:
  * the run (its id, PolyFEM commit and input hash from `run-manifest.json`);
  * the regions;
  * the units;
  * what every statistic means.

A step that cannot be read (a run still writing, a damaged file) gives
empty cells and a note; the other steps are exported.

The writer is Read PVD's own: standard library only, nothing to install. It
streams rows into the zip file and checks Excel's sheet limits.

#### Cost

Like *Auto Range: All Frames*, the export reads every chosen step, with a
progress bar and Cancel.

* About 1.8 s per step on a 343k-element run with three quantities, two
  regions and a per-element sheet.
* 3.7 s for the deformed mesh of the 612k-element uniaxial run.

#### Under the hood

* The VTU / VTK-HDF parser keeps every cell's nodes, and which cell each
  display sub-tet came from.
* The MSH parser records each element's position among the file's elements
  (PolyFEM's order), and gained a writer for a copy with moved nodes.
* Read PVD now embeds the MSH parser and an `.xlsx` writer
  (`src/common/xlsx_writer.py`).
* Checked on PolyFEM's output (2026-10-02):
  * one volume cell per FE element, in FE order;
  * the copies of a node are bitwise identical;
  * PolyFEM's rest transform is reproduced to 3e-16.

#### Tests

All with real solver runs.

* `test_export_mesh.py`:
  * round trip of a rotated, unevenly scaled, translated two-subdomain bar:
    the reloaded geometry starts a new run at the deformed positions to
    4e-16, with the same body ids, stress-free;
  * Q1 hexes, a binary MSH 4.1 mesh, P2;
  * two geometries and an obstacle;
  * the four node writers;
  * every refusal.
* `test_export_data.py`:
  * uniaxial bar: every statistic equals E × strain at every step, the
    integral equals stress × volume, and the volume is 2 J;
  * the corner displacement, against its closed form;
  * every region kind;
  * time and frame columns, units, force-curve columns;
  * the per-element and About sheets;
  * a damaged step gives empty cells;
  * LibreOffice reads every sheet back;
  * exact P2 and hex volumes.
* Also run on eight `test_cases` runs (up to 612k elements, four geometries,
  dynamics): every mesh exported, none refused.

### Time curves, moving obstacles and force curves (2026-10-02)

Review items F3 and F4 of the 2026-10-01 review, and animated obstacles. The
user chose the design in `hda-review-work/F3-F4-obstacles-design-2026-10-02.md`
(workspace): Houdini time is simulation time, obstacles move by keyframed
transforms, force curves live in Read PVD, and PolyFEM takes time tables on
pressures (`sdast9/polyfem@ddb4579a3`).

* **The timeline.** Houdini time is simulation time: *simulation time =
  Start Time + (frame's time - Start Frame's time) x Time Scale* (Time tab:
  *Start Frame*, default 1, and *Time Scale*, default 1). A read-only
  *Timeline* line shows the frames the run spans. Keys are read at the
  run's step times as PolyFEM computes them (`t0 + k dt`, with `ceil((tend -
  t0) / dt)` steps), so changing dt or the number of steps never moves a
  curve or a motion in time; halving dt gives the same values at the shared
  steps. PolyFEM writes the initial, unloaded state at Start Time and
  applies the conditions from the first step on.
* **Time curves on conditions.** Each sideset condition has a *Time Curve*
  (appended after x/y/z, so saved scenes load unchanged): *Value as entered*
  (the default; exactly the export of before), *Ramp from 0 to the value*
  (over the whole run, or *Custom Ramp Times*), or
  *Animated multiplier (keyframes)* (*Multiplier [x, y, z]*, or one
  *Multiplier* for normal tractions and pressures). The curve multiplies the
  value, as PolyFEM's `interpolation` does; it is sampled at every step and
  written as `piecewise_linear` tables (constant ends; collinear samples
  dropped), one per component (`{"type": "none"}` where a component has no
  curve). Any channel works -- bezier, ease or linear keys, expressions,
  CHOP exports -- because the channel is evaluated, not its keys copied.
* **Merges** (P0's rules, with curves): each Dirichlet component keeps the
  curve of the condition that prescribes it, and two conditions prescribing
  one component with different curves are refused by name. Loads of one
  kind on the same faces with different curves are added into one table per
  component (value 1 x table, exact), which needs their values to be
  numbers; an expression value is refused by name.
* **Pressures**: *Pressure Boundary* and *Pressure Cavity* take a curve too;
  that needs PolyFEM `ddb4579a3` or later, which accepts `interpolation` on
  them and no longer stops with "File name too long" on long value strings
  (Check Setup notes the requirement).
* **Moving obstacles.** Keyframe an obstacle's Translate / Rotate / Scale /
  Pivot like any Houdini object (the viewport already follows them); its
  pose at the Start Frame is its rest pose. A translation is exported as
  `obstacle_displacements` tables (value `[1, 1, 1]` x the displacement of
  each component); a rotation or scaling as a PolyFEM `mesh_sequence`: the
  obstacle surface posed at every frame of the smallest whole-number frame
  rate on which every time step falls (dt 0.125 -> 8 frames per simulated
  second, 0.03 -> 100), written from the file's own float64 coordinates for
  `.obj` and `.msh` (the surface of a tet mesh, as PolyFEM extracts it).
  Refused by name: a dt needing more than 10 frames per step, keys plus a
  non-zero *Obstacle Displacement*, and an animated *simulated* body (its
  transform only places the rest shape). Check Setup says how each moving
  obstacle will be written.
* **Nodal forces.** *Output > Nodal Forces (force curves)* (the old
  *Forces* toggle, renamed) is on for new nodes; saved scenes keep their
  setting. It writes one field per term the scene has (elastic, body loads,
  pressure, contact, friction, inertia, damping); before, the Minimal Fields
  whitelist dropped every `*_forces` field even with the toggle on.
  `input/hda_scene.json` (next to `params.json`, ignored by PolyFEM) records
  the timeline, each moving obstacle's keyframes, and every sideset's faces
  and every obstacle's surface in simulation coordinates.
* **Read PVD plays the run on the timeline.** *Time Mapping*: *Automatic*
  (default: the PolyFEM node's timeline when the run has the record, one
  frame per step otherwise, so older runs and scenes behave as before),
  *Simulation Time* (own Start Frame / Time Scale) or *One Frame per Output
  Step*. A frame shows the last step at or before its simulation time;
  *Refresh* sets the playbar to the run's frames; *Simulation Time* shows
  the step on screen and its time (part of P2-9). *Cache Frames* keeps what
  each frame shows, so a step shown on several frames is held once per
  frame (*Cache Memory Limit* still bounds the total); one frame per step
  is the leaner choice for very large runs.
* **Force curves** (Read PVD *Analysis > Force Curves*). Per step and per
  set (every sideset, with or without a condition, and every obstacle):
  the *reaction* (minus the sum of every nodal force PolyFEM writes there:
  the force the prescribed displacement or obstacle motion applies), the
  *contact force* (contact + friction) and the mean displacement. Each node
  counts once (coincident output points merged per body; P2+ edge and face
  nodes included). *Compute Force Curves* writes `force_curves.csv` next to
  the PVD; *At This Frame* shows the values on screen; *Show Chart* opens a
  small Qt chart (force against displacement or time) whose marker follows
  the playbar. Not included: adhesion and Rayleigh-damping forces (PolyFEM
  does not write them; Check Setup notes it). Nodes on an edge between two
  sidesets count in both.
* **Import** restores every curve: exactly (keyframes) from the sideset
  record, and from `params.json` alone as linear keys reproducing the table
  at every step -- including PolyFEM's `piecewise_cubic`,
  `piecewise_constant`, `linear_ramp` and repeating tables, evaluated as
  PolyFEM does (before, Import dropped `interpolation` silently). Moving
  obstacles come back from the scene record (their keyframes); without it a
  displacement table becomes keys on Translate, and a mesh sequence its
  first frame, with a note.
* Tests (real solver runs): `test_time_curves.py` (keyed Dirichlet with ease
  keys reproduced at every step to roundoff; halving dt; ramp, Neumann, two
  added loads, normal traction and pressure each equal to the same load
  written as an expression of t; refusals; import round trips),
  `test_animated_obstacles.py` (a keyed translation equals the expression
  scene to 1e-15; a keyed rotation + push puts the obstacle where the
  expression scene does at every step; the frame rate follows dt; refusals;
  import), `test_force_curves.py` (uniaxial bar on symmetry planes: reaction
  = E A strain exactly, bottom equal and opposite; NeoHookean = mu (lambda -
  1/lambda) A; the reactions balance a traction and gravity; obstacle push:
  force on the obstacle = support reaction; dynamics include inertia; P2
  edge nodes and Q1 hex faces; Read PVD's mappings, CSV and chart). Also
  checked in a live Houdini 22 session: the controls each Time Curve mode
  shows, Run in Background -> Run Status -> Open Results on the timeline
  (playbar 1-25 for a 1 s run at 24 fps), the readout and the chart window
  following the playbar.

### First-time use: speed, run feedback, Check Setup, reload, help (2026-10-01)

The P1 items of the 2026-10-01 review: what stopped or misled a first-time
user, or cost seconds per edit. Each was reproduced first (scripts in the
review's `hda-review-work/scripts/`).

* **Transform edits are fast again (P1-1).** The display chain recomputed
  every element's centroid in a Python loop on each cook, and resolved fiber
  and dispersion sources even when nothing showed them: a translate or rotate
  edit cost 7.2 s at 1.3M tets, 12 s with a cylindrical fiber shown at 384k
  tets, and the export 11 s. Centroids now come from one compiled VEX pass
  (bitwise the old values), the sources are resolved only while a fiber or
  dispersion display is on, and the mixed tet/hex check counts primitive
  types. Measured: edit 0.5 s (1.3M tets; the rest is the surface
  extraction), 0.25 s with fibers shown, export 0.6 s, import 8.6 s -> 1.9 s.
  The exported files are byte-identical to before. The spurious NumPy
  "divide by zero in matmul" warnings of the cylindrical frame (P2-12) are
  gone with them.
* **Read PVD's first look (P1-2).** A loaded result kept the 0..1 range of a
  new node (one flat color for a 4 mm displacement) and opened on
  displacement, because the PolyFEM node's default Minimal Fields output has
  no exported von Mises. Now it opens on von Mises (exported, or
  `von_mises_derived`), ranges the colors over the frame on screen and the
  last frame (frame 0 is usually all zero), and frames the viewport; a new
  Color Field or Field Value To Display re-ranges the same way. Lock Displayed
  Range keeps a range. The range computation derives only the field it needs.
* **Run feedback (P1-3).** *Run Status* (Main tab) follows a run started by
  either button, about once a second: "Running: 12 of 40 time steps done
  (t = 0.3), 2 min 05 s", then "Completed in ...", or the meaning of the exit
  status -- 1 a named failure, not a crash (with PolyFEM's `PolyFEM
  stopped:` reason), 3 a resource limit (a safety stop; the written steps are
  intact), a signal a crash. It reads the solver process, its log and
  PolyFEM's run manifest; a reopened scene picks a run up again (OnLoaded).
  *Stop* ends the run (after asking), *Open Log* opens the log in the text
  editor, *Open Results* creates or reuses a Read PVD node on
  `output/<name>.pvd`, sets the playbar and frames it. A second run into a
  folder whose run is still going is refused, whichever node or session
  started it.
* **Check Setup (P1-4)**, a button on the Main tab that Write and Run also
  run first, lists every problem at once. Errors (PolyFEM could not run the
  scene): a 2D mesh, a mirrored (negative-scale) transform ("element 0 is
  flipped"), the Hooke/Saint Venant placeholder tensor (a JSON type error),
  impossible material values, hexahedra of order 4 or next to a lower-order
  element, a missing binary or mesh, conflicting sideset conditions, empty
  selections, inconsistent time settings. Warnings (legal, usually wrong): a
  body no Dirichlet condition holds in a quasistatic run ("Reached iteration
  limit"), a contact distance above 1% of the model size (1e-3 x diagonal is
  suggested), a solver other than Newton with contact. Notes: a sideset with
  faces but no condition, dhat above the shortest boundary edge, HDF5 output
  that falls back to XML, expert settings changed while hidden. Errors
  refuse Write and Run; warnings are confirmed once before a run (Run Anyway)
  and only reported by Write. Every error case is confirmed in the test by
  running the same setup through the real solver.
* **Paths (P1-5, CI-09).** *Run in Terminal* writes a script with every
  path quoted for its shell (`output/run_polyfem.command`, `.sh` on Linux,
  `.bat` on Windows) and opens it in a terminal; a space in the binary path
  or an apostrophe in the folder broke the AppleScript command before. Linux
  tries x-terminal-emulator, gnome-terminal, konsole, xfce4-terminal, then
  xterm. A Working Directory typed as `$HIP/sim` stays that way, and staged
  meshes and material files are stored as `$HIP/sim/input/...`, so a moved
  or shared project keeps its inputs. (Only the macOS script is run by the
  tests; the Windows and Linux scripts are checked for their quoting.)
* **Reload and Duplicate keep the setup (P1-6).** Picking a geometry's mesh
  again reset subdomain 2 onwards and every sideset. It now keeps every
  subdomain's settings, matched by physical group: the same file keeps
  everything, including element reassignments made with Apply Subdomain
  Change; a changed file keeps the groups it still has, moves picked faces
  to the same faces of the new file (by mesh node tags), and lists what it
  could not keep. *Duplicate Geometry* copies every parameter of the
  geometry (materials and fiber families, sidesets and their conditions,
  initial conditions, transform, display) and its element reassignments; it
  copied the material type and a few values before.
* **Body ids and contact forces on by default (P1-7).** *Body IDs* is on (one
  number per node), so Read PVD's Visible Bodies works; *Contact Forces* is on
  and written whenever contact is enabled. Scenes saved with the old
  defaults (both off) load with them on, since Houdini saves only values that
  differ from the default; this changes only what is written to output/.
  Read PVD's smoothing averages within one body where bodies touch.
* **Subdomains follow Gmsh physical groups (P1-8).** Subdomain numbers were
  the physical tags: tags {1, 100} made 100 subdomains and exported 98 empty
  materials, a tag of 1000 or more collided with the next geometry's ids, and
  one untagged element renumbered every subdomain. Subdomains are now the
  sorted physical groups, elements without a group last (tags 1 and 2 stay
  subdomains 1 and 2), and each subdomain's header shows its tag, name and
  element count. A scene saved with the old numbering is renumbered when its
  mesh is picked again (settings move with their group), and imported runs
  numbered the old way are compacted the same way.
* **Material fields named with `/` (P1-9)**, e.g. `HGODispersion/kappa`, work
  with Auto Range: All Frames and the reference comparison (raw names were
  compared with sanitized ones). Dispersion keeps its fixed 0..1/3 color scale
  on every range button.
* **HDF5 everywhere (P1-10).** Read PVD embeds the official h5py wheels for
  macOS (Apple silicon, Intel), Linux x86_64 and Windows x64 (checked
  against PyPI's SHA-256); where it still could not read HDF5, the PolyFEM
  node writes XML `.vtu` instead of HDF5 and Check Setup says so (*Use HDF5*
  itself is not changed).
* **Interface pass (P1-11).** Tabs are Main, Geometry, Time, Contact, Solver,
  Output, Global, Remeshing. Plain labels replace raw names and placeholders
  (Mesh File, Move to Subdomain, Subdomain/Obstacle Color, Young's Modulus E,
  Contact Distance (dhat), Friction Coefficient (mu), Body Load (rhs = minus
  acceleration), Material Axes (3x3), ...), buttons lost their question marks,
  the Material menus read "Neo-Hookean (recommended)" etc. (tokens and order
  unchanged, so saved scenes load the same), each material has a units line
  (SI, and mm-g-s), Import moved to the Main tab, and Refresh Per-Element
  Data shows only for fiber and composite materials. *Show Expert Controls*
  (Main tab, off) hides the Augmented Lagrangian, Rayleigh damping,
  Semi-Implicit options, AMGCL and Hypre settings, the Wolfe line search,
  the finite-difference gradient check and Output > Advanced. It only hides:
  values are kept and exported either way, and Check Setup lists expert
  settings that differ from their defaults while hidden. The test that
  forbids hidden controls in the Solver folder still holds -- nothing is
  hidden by flag -- and now also checks that every Expert condition is the
  separate group `{ expert_mode == 0 }` and that the toggle changes no
  exported value.
* **Help cards (P1-12)** for all three assets (press ? on the node): a
  quick start (mesh, material, sideset, condition, run, view), the gravity
  sign (`rhs` is minus the acceleration: gravity along -y is `[0, 9.81, 0]`),
  units, a troubleshooting table by exit status, and links to these docs.
* **Read PVD's internal parameters are hidden.** `cache_epoch`,
  `fiber_attribs` and eight `has_...` flags showed in the parameter list, and
  Cache Status and Memory could be typed over: their conditions read
  `{ 1 == 1 }`, which names no parameter, so Houdini ignored them. Internal
  parameters now carry the hidden flag, the status fields are read-only, and
  `test_readpvd_hda.py` / `test_polyfem_hda.py` check that every hide or
  disable condition on Read PVD and PolyFEM names a real parameter.
* Tests: `test_display_chain.py`, `test_readpvd_first_look.py`,
  `test_run_feedback.py`, `test_check_setup.py`,
  `test_subdomains_reload.py` and `test_help_cards.py` (new; real solver
  runs where physics is involved); `test_polyfem_hda.py` checks the
  interface pass; `test_polyfem_materials.py` turns a display on before it
  inspects the stamped per-element data.

### Sideset conditions: every condition acts (2026-10-01)

Fixes for the five highest-priority defects found in the 2026-10-01 review
of the assets. Each was reproduced with the real solver first; all of them
produced a wrong result or lost data **without any error** (PolyFEM exited
0).

* **Several conditions on one sideset now all act.** PolyFEM gives every
  boundary face one id (the first matching selection, and inside a selection
  file the first matching row) and honours one `dirichlet_boundary` entry and
  the first load entry of each kind per id. The asset gave every condition
  its own id, so the second condition on a sideset never reached a face: a
  top face with "hold x" + "push z" did not move. Now every condition of a
  sideset shares its id and is merged into the entries PolyFEM honours:
  Dirichlet components are combined (one entry, `dimension` = the union; a
  component prescribed twice must have the same value, `"0*t"` and `0` count
  as the same), loads of one kind are added, and a Neumann + Normal Aligned
  Neumann pair on the same faces is refused by name (PolyFEM replaces one by
  the other). Two pressure cavities on the same faces are refused too.
* **Overlapping sidesets combine.** A face in several sidesets used to keep
  only the lowest-numbered one (e.g. a picked "fixed" patch inside a `*`
  load sideset lost its prescription). Such faces now get one combined id
  carrying the conditions of all their sidesets, with the same merge rules.
  A Pressure Cavity sideset must not be split by an overlap (PolyFEM
  computes a cavity's volume from the faces sharing one id): that is refused
  by name. Typed selections (`axis`/`box`/`sphere`/`plane`) are evaluated
  here on face barycentres, exactly as PolyFEM evaluates them, so they take
  part in the same rules, and one that selects nothing is an error. A load
  on a *Points* sideset (which PolyFEM ignores) is refused.
* **Picked sidesets on meshes whose node tags are not 1..N.** PolyFEM
  numbers nodes `tag − 1` only when the tags are exactly 1..N, and by file
  position otherwise; the asset always wrote `tag − 1`, so picks on such
  meshes selected nothing. Selection files now hold PolyFEM's vertex
  numbers (offset, gapped and shuffled tags are tested).
* **Meshes with the same file name no longer replace each other.** Staging
  went by file name, so `a/part.msh` and `b/part.msh` both became
  `input/part.msh` and both geometries simulated the second mesh. A clashing
  name is now staged as `part_geo2.msh`; an identical file is shared.
* **An earlier run is not overwritten without asking.** *Import* points the
  working directory at the imported run, and *Write*/*Run* then replaced its
  inputs and results silently. When `output/` holds an earlier run, *Write
  params.json Only*, *Run PolyFEM* and *Run in Background* now ask:
  *Overwrite* (remembered for that node and folder), *Use a New Folder*
  (`<folder>_run2`, ...) or *Cancel*. Import forgets the approval; hython
  (no interface) proceeds and prints a note.
* **Export Report** (Main tab, read-only): what the last export applied to
  every sideset, and which faces were combined.
* **Import** restores sidesets exactly as entered — `*`, typed selections,
  picks, group types and every condition — from `input/hda_sidesets.json`, a
  record the export writes next to `params.json` (PolyFEM does not read it).
  The record is used only while `params.json` and the selection files are the
  ones it describes; otherwise the scene is rebuilt from `params.json` with
  the same per-face conditions (each combined id becomes a sideset of its
  own). Files written before this change import as before; a sideset that
  had several conditions gets a note that only the first one was applied by
  that run.
* Tests: `tests/test_sideset_conditions.py` (real solver runs: merged and
  added conditions equal their single-condition references, overlaps equal
  the control, refusals, node numbering, staging, the confirmation, and the
  import round trips); `test_polyfem_hda.py` and `test_sideset_selection.py`
  now expect file selections only and combined ids for overlaps.

### Force-weighted band: experimental, pair guard enforced (2026-09-28, EF-07)

* **Band Statistic** (Contact ▸ Barrier ▸ Semi-Implicit Options) now reads
  *RMS (production, recommended)* / *Force-Weighted (experimental)*. Production
  RMS is the default and the recommended choice.
* Choosing *Force-Weighted* shows a warning and always exports
  `collapse_guard_basis: pair`: the EF-07 study found that without it the
  force-weighted band loops on contact-dense scenes (the ball-burst run) and
  stops with "Final reduced solve did not converge"; with it every looping
  step measured completed. PolyFEM itself uses `pair` for this mode by default
  since `1cb1efc25`.
* The mode stays experimental. It first needs an agreed accuracy standard for
  trajectory-sensitive scenes, and repeat evidence on dynamic scenes not used
  for tuning, before it can be considered for adoption.
* Importing a params.json that asks for `collapse_guard_basis: proxy` notes it
  in the import report; the asset re-exports `pair`.

### Restart JSON writes its own state (2026-09-27)

*Restart JSON* now also exports `output/data/state` as
`../output/state_{:d}.hdf5`, so every step leaves the state file that its
`restart.json` names (before, with the *State* toggle off, `restart.json`
pointed at an empty path and a resume started from the undeformed mesh). The
per-step name keeps `restart.json` and its state consistent if the solver
dies between the two writes. On import, that per-step state does not switch
the *State* toggle on. Cost: three history vectors per step (about 16 MB per
step for a 217k-node mesh).

To continue a stopped run: `PolyFEM_bin -j <output>/restart.json` from any
folder. It needs PolyFEM `7dd45a606` or later: the restart keeps the
original dt and end time (older binaries re-derived dt from the
restart time when the scene used *End Time* + *Number of Time Steps*), the
paths are absolute, and `sim.pvd` keeps the original frame times. From
PolyFEM `c133948cf` the state file also carries the contact controller's
memory (barrier trim, per-contact stiffness caches, the realized friction
lag), so a resumed run matches the uninterrupted one to roundoff with or
without contact; older state files resume with a fresh controller and a
warning. Leave *Rest
Mesh* off unless remeshing: with it, `restart.json` replaces the scene
geometry by the bare rest mesh.

### Strong Wolfe line search (2026-09-22, BFGS audit stage 3)

* Solver ▸ *Line Search* now offers the feasibility-respecting **Strong Wolfe
  (opt-in)** search implemented in Stage 3 of the BFGS audit. Robust Armijo
  remains the recommended default; no solver policy or default changed.
* The asset exports and restores the complete `line_search/Wolfe` contract:
  curvature `c2`, growth factor and limit, evaluation budget, objective-change
  restart budget and approximate-Wolfe energy tolerance. Armijo `c`, its
  roundoff tolerance and Robust Armijo's relative tolerance remain visible
  because Wolfe uses them for its decrease test and safeguarded fallback.
* Step growth is not blind: the solver rebuilds and prices the longer contact
  sweep before evaluating it, and CCD, validity and the trial-displacement cap
  can stop growth earlier. The end-to-end asset test exports custom values,
  runs dense BFGS with `[BFGS][Wolfe]`, and round-trips all controls.
* Wolfe was appended to the menu so existing Houdini scenes keep the ordinal
  values of Armijo, Robust Armijo, Backtracking and None.

### Contact scenes: use Newton (2026-09-23)

* **Only Newton converges on contact scenes.** Measured on real scenes, the
  contact barrier makes the problem so stiff (condition numbers above 1e13)
  that L-BFGS, BFGS, ADAM and gradient descent stall far from the solution —
  not because of the line search. Worse, they used to *report* convergence:
  the solver's slope tolerance, which is a Newton-decrement test, was met by
  their tiny directions, and runs finished with exit 0 and 5–100 % wrong
  solutions. PolyFEM now applies that test (and the step-length tolerances)
  only to Newton, so these methods run until the gradient tolerance or their
  limits; see the PolyFEM record `docs/qn-contact-investigation-20260922.md`.
* With contact on and another method selected, the Solver folder shows a
  warning under the menu, and *Write* / *Run* warn once more. Nothing is
  refused: the methods stay available for experiments and contact-free scenes.
* The *Descent Direction Tolerance* tooltip now says what the setting does: it
  is Newton's convergence test (the predicted energy decrease), not an ascent
  guard.

### Nonlinear methods: only what the simulation can run (2026-09-22, BFGS audit stage 5)

* **The Solver menu offers seven methods, down from ten.** L-BFGS-B and MMA are
  box-constrained optimizers — PolyFEM uses them for shape and parameter
  optimization, and its simulation step cannot run them (the run stopped with
  `Unrecognized solver type`). Dense Newton needs a dense Hessian that
  PolyFEM's problems do not assemble (it stopped with `must be dense`, or with
  `Dense Hessian not implemented` once a dense linear solver was chosen). A
  scene saved with one of them loads with Houdini's own warning (*Parameter
  value … in solver_nl is invalid. Defaulting to 0.*), i.e. as Newton; a
  `params.json` that names one imports as Newton with the reason in the Import
  Report.
* **BFGS now runs from the asset.** Dense BFGS needs a dense linear solver and
  the Linear folder offers only sparse ones, so every BFGS export failed. With
  BFGS selected the asset exports `Eigen::LDLT` itself (the Linear *Solver*
  menu is disabled, and keeps its choice for the other methods); the menu
  label says what the help explains: a dense n × n matrix, small meshes only.
* **ADAM and Stochastic ADAM now take ADAM steps.** PolySolve's ADAM divided by
  zero on its first step, so both had always run as Gradient Descent (PolySolve
  fix in the BFGS audit's stage 5 record).
* The end-to-end test exports every offered method, checks that PolyFEM runs
  it (not merely accepts the JSON) and that it round-trips through the
  importer, and checks that each withdrawn method imports as Newton with its
  reason and is refused by name if run as written.

### Provenance block (2026-09-14, RB-12)

* `build_params` appends `provenance` (producer `houdini`, `producer_version`,
  `asset` = type name and `.hdanc` file, `asset_version`, `asset_sha256`,
  `scene`, `exported_at`) to the exported JSON; `read_params` treats the key
  as represented (it is regenerated at the next export). The end-to-end test
  checks that the exported file carries it and that the solver's manifest
  reproduces it as `producer`.

### Friction lag and budget (2026-09-13, RB-10)

* **Friction Iterations now defaults to 2** and the Semi-Implicit Options tab
  gained **Friction Lag** (Realized Force / Follow Stiffness), exported as
  `solver/contact/semi_implicit/friction_lag`. Friction is lagged one step
  behind the contact pressures; the RB-10 study measured that a single solve
  per step understates the friction work by a few percent on steady sliding
  and by about half when the load doubles each step, and that rescaling the
  lagged pressures with the barrier's trim (the historical behavior) can
  double the friction capacity for the rest of a step after a trim bump. Both
  controls carry tooltips; an untouched old scene now exports the new
  defaults, and importing a params.json that names the old settings restores
  them.

### Contact resource limits (2026-09-12, RB-05)

* **New on the Contact ▸ CCD Parameters tab: Resource Limits** (Automatic /
  Off / Custom) with *Max Grid Items* and *Max Candidate Pairs* for Custom.
  Before every trial step PolyFEM lists the surface-element pairs that might
  touch; with the Hash Grid or Brute Force broad phase that list can need
  gigabytes when a few points move very far in one Newton trial, and the OS
  then kills the run without a message (macOS never reports an allocation
  failure to the program). *Automatic* (the default, exported as `-1`) uses
  PolyFEM's built-in ceilings — 100 million grid items (≈ 2.4 GB) and
  50 million candidate pairs per pass (≈ 1.75 GB), thousands of times above
  what real scenes need — when the broad phase can enforce them; with BVH
  (this node's default broad phase), Spatial Hash or Sweep and Prune they are
  skipped with a note in the log, and BVH does not have the memory problem in
  the first place. *Off* exports `0`, *Custom* the two values. Every tooltip
  explains this for a first-time user; the Broad Phase tooltip now says which
  methods can blow up.
* **PolyFEM exit statuses are meaningful now.** A reached ceiling stops the
  run with exit status **3** and a plain-language explanation at the end of
  the log (steps already written are kept: reduce the time step or load
  increment, switch to BVH, or raise the ceiling); any other named failure
  (invalid input, a solver that stopped as configured, an option the binary
  lacks) exits **1** with `PolyFEM stopped: …`; an abort signal (−6 / 134) is
  a real crash. Use *Show Log* on the node to read the explanation.
* The end-to-end test checks the automatic default in the exported
  `params.json`, the Custom/Off round trips and that the new controls carry
  tooltips.

### Solver panel completion (2026-09-12)

* **The wired controls were not actually reachable.** The 2026-09-11 wiring
  inherited the 1.2 asset's visibility flags: the whole *Linear* tab, the
  *Line Search* tab and a hidden *Advanced* tab (the gradient finite-difference
  check) were `invisibletab`, and 21 individual controls were `invisible` —
  every per-method setting of the nonlinear solver (Newton residual tolerance
  and regularization weights, the PSD toggles, L-BFGS history, ADAM, erase
  probability) plus iterations per strategy, allow-out-of-iterations, the AL
  phase iteration limit, lagged regularization and the Jacobian threshold.
  Their values were exported, but only ever at their defaults. All are visible
  now; the hidden gradient-check tab was merged into Solver ▸ *Advanced* under
  a *Debugging* heading, and two hidden output toggles (*High Order Mesh*,
  *Jacobian Validity*) are visible as well. The end-to-end test now fails if
  any control or tab in the Solver folder is hidden.
* **Choosing a solver the binary lacks no longer aborts the run.** PolyFEM
  validates the linear solver against the list compiled into the binary;
  before, picking AMGCL, Pardiso or any `Eigen::Pardiso*` on a build without
  them stopped at startup with `invalid input json`. The exporter now writes
  `enable_overwrite_solver: true` with any non-automatic choice, so PolyFEM
  logs a warning and falls back to its default instead (the tooltip says so).
  The test exercises this with AMGCL on the reference build.
* **Hypre** gained *Strength Threshold* (theta) and *Nodal Coarsening*, and
  the exporter always writes `dimension: 3`: without it PolySolve builds
  scalar AMG for a 3-D elasticity system. On the quasistatic smoke, dimension 3
  with nodal coarsening halved the first solve (0.81 s vs 1.50 s) and cut the
  "large linear solve residual" events from 9 to 3, so *Nodal Coarsening*
  defaults on (PolySolve's own default is off). *Pre Max Iterations* is kept
  for compatibility; its tooltip now says the wrapper does not use it.
* **Nonlinear stopping criteria completed:** *Gradient Norm Type* (Euclidean /
  L2 / Linf), *Relative Gradient Norm Tolerance*, *Relative X Delta
  Tolerance*, *Newton Decrement Tolerance* and *Allow Non-Gradient
  Convergence* — every top-level key of PolySolve's nonlinear spec except
  `box_constraints` (optimization only). Augmented Lagrangian gained *Mass
  Lumping* (row_sum / hrz).
* **AMGCL** type menus, previously one entry each, now list AMGCL's runtime
  catalog (solver: cg, bicgstab, bicgstabl, gmres, lgmres, fgmres, idrs;
  smoother: chebyshev, gauss_seidel, damped_jacobi, spai0/1, ilu0/k/t;
  coarsening: smoothed_aggregation, aggregation, ruge_stuben,
  smoothed_aggr_emin). The Chebyshev-only settings hide for other smoothers
  and the coarsening controls moved into their previously empty group.
  Untested beyond export: the reference binary is built without AMGCL.
* The importer restores all of the above (menu tokens by name; `dimension`
  and `enable_overwrite_solver` are not controls).
* **Adaptive dhat / Min dist ratio moved to the GCP tab.** PolyFEM passes
  `use_adaptive_dhat` and `min_distance_ratio` only to the smooth (GCP)
  contact form; on the Barrier (ICP) tab they were a silent no-op. They now
  sit under *Geometric Contact (GCP)* next to the angle controls, disabled
  unless GCP is on, and the four GCP-only keys (`alpha_n`, `alpha_t`,
  `use_adaptive_dhat`, `min_distance_ratio`) are written to `params.json`
  only when `use_gcp_formulation` is true. The adaptive dhat is computed once
  from the rest shape (per element: min of dhat and ratio × rest distance to
  the nearest other surface); the tooltips say so.
* Validation: the 13 HDA test scripts pass; the end-to-end test additionally
  exports and runs Hypre (dimension 3), runs an unbuilt solver through the
  fallback, and round-trips the new controls through import.

### Solver wiring, new contact controls and tooltips (2026-09-11)

* **Every parameter now has a tooltip** written for a first-time user (what the
  control does, when to change it, units and typical values) on all three
  assets — 336 controls on PolyFEM 2.0, 133 on readPVD 1.0, 3 on MSH Reader
  3.0. Houdini's stock Transform/Render/Misc object parameters keep Houdini's
  own documentation.
* **The Solver folder is fully wired.** The linear solver (Automatic default,
  direct/iterative choice, preconditioner, per-solver iterations/tolerance,
  Pardiso matrix type, Hypre and AMGCL settings), the nonlinear method
  (Newton/Dense Newton regularization and PSD toggles, L-BFGS history, ADAM,
  stochastic erase probability), iterations per strategy, allow-out-of-
  iterations, the finite-difference gradient check, lagged regularization,
  inversion detection and the Jacobian threshold are now exported to
  `params.json` and restored on import. Previously these controls existed in
  the UI but were never read; they also carried invalid defaults
  (`residual_tolerance` 1e200, regularization weights −1) that were replaced
  by the PolyFEM spec defaults, so an untouched scene exports the same run as
  before. The AL folder's *Max Iterations* maps to the AL phase's own
  `nonlinear.max_iterations`. The line-search menu lost `ArmijoAlt` and
  `MoreThuente`, which this PolyFEM rejects; imports of old files map them to
  Armijo/Backtracking with a note.
* **New semi-implicit controls** (Contact ▸ Barrier ▸ Semi-Implicit Options):
  *Force Continuation* (default on) carries each contact's stiffness across
  steps so contact forces are continuous at step boundaries; *Continuation Max
  Ratio*; *Coefficient Identity* (parent candidate vs. historical stencil);
  *Trial Displacement Cap*; *Minimum Contact Stiffness*; and the stall
  restart's *Min Iterations* and *Stall Trim Factor*. The line search gained
  *Roundoff Tolerance* (PolySolve's energy-roundoff fallback). Rayleigh damping
  can now target friction.
* **Removed four dead controls** that had no PolyFEM key in this fork:
  `Force?` (AL), the `Traction Force` and `Pressure` output toggles, and the
  `Restart?` toggle (restart-from-state is not implemented for the elastic
  form; *Restart JSON* output remains). A duplicate PSD-projection toggle in
  the Solver folder was merged into the one under Nonlinear Settings.
  *Displaced Normals* is now honored on its own (before it only came along
  with *Normals*).
* Validation: the 13 HDA test scripts pass, including the end-to-end run of
  the real `PolyFEM_bin` with the fully exported solver block.

### Constraint floor retired (2026-09-07)

The Constraint Floor control and JSON export have been removed. Old saved/spare
node values are not read during export; imported JSON with a nonzero floor
produces a compatibility note and drops the setting on export. PolyFEM also
accepts the old key as ignored compatibility data, with a warning for nonzero
values. It cannot reactivate barrier deletion or direction projection.

Refresh Asset Libraries or restart Houdini to load the rebuilt definition.
CCD and the separate trial-displacement cap remain active. Retiring the floor
removes its known force/energy and prescribed-DOF defects; it does not certify
all remaining contact coefficients or whole-scene physical accuracy.

Validation: all 13 HDA test scripts passed, including legacy-floor import/export
and a leftover positive spare parameter. Solver validation passed 22 focused
cases / 1,189 assertions, five standard smokes and a legacy-positive input smoke.
