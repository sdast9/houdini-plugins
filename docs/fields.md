# PolyFEM Fields & Flow 1.0

Use this object for scalar fields, viscous flow, a heated solid and [native optimization](#optimization). Keep using [PolyFEM 2.0](hdas.md) for the solid mechanics, loads and contact workflow. The two objects can coexist in the same HIP.

## Start with a channel

1. Install `object_stevenabramowitch.dev.PolyFEMFields.1.0.hdanc` in your Houdini `otls` directory. To use the optional separate reader, install the matching `object_readPVD.1.0.hdanc` too. Restart Houdini or refresh asset libraries.
2. Save the scene. At `/obj` press **Tab**, create **PolyFEM Fields & Flow**, then choose **Stokes Flow**. On **Main** select the [PolyFEM fork's executable](https://github.com/sdast9/polyfem) `PolyFEM_bin`. New nodes pick up `POLYFEM_BIN` when it is set.
3. Leave the automatic mesh and example boundaries in place. View the unit square from the front. The left inlet is blue, the right outlet orange and the no-slip walls green. **Check Setup** should report 32 triangles and 16 outer edges with the default four divisions.
4. Click **Run Background**. Wait for completion in **Run Status**, then click **Open Results**. Use **Results → Show Vector Arrows** to check direction. Speed is zero at the walls and reaches 1 along the centerline.
5. Change **Color Field** to **Pressure**. With unit viscosity, the analytic pressure is `8*(1-x)`. Set viscosity to 0.75 and run again. Peak speed stays at 1 while the pressure drop falls to 6. The second run gets a new folder.

Choose **Show Boundaries** to resume setup. Use **Edit as Sidesets** to turn the current example into editable rows, including its actual inlet expression.

## Generate a solved example scene

From the repository root, run [the scene builder](../src/fields/example_scene.py)
in a new hython process. Provide an unused output directory.

```sh
hython src/fields/example_scene.py --solver /path/to/PolyFEM_bin --output ./FieldsDemo
```

Open `FieldsDemo/PolyFEM_Fields_and_Flow.hipnc`. Keep the adjacent `polyfem`
folder with it. The scene uses the Fields & Flow asset installed in Houdini.
Turn on one node's blue display flag at a time. Start on
Stokes Channel, compare Navier Stokes with pressure coloring, or show
Diffusion and scrub frames 1–21. The heated solid displays displacement at
100 times its actual size. The stored displacement is unchanged.

## Choose the simulation

| Simulation | Controls and assumptions | What to inspect |
| --- | --- | --- |
| Laplace / Poisson | `Δu = f`, where `f` is **Scalar RHS**. Use 0 for Laplace. | Signed `solution` and optional gradient. The default cube gives `u=x`. |
| Diffusion | `∂u/∂t = D Δu − f`. The mass coefficient is `1/D`. Choose positive diffusivity and specify the initial field. | Step 0 through **Time Steps**. Use a fixed range to see the field spread. |
| Electrostatics | `div(ε grad φ) = f` with uniform positive permittivity. | Potential in `solution`. With **Export Gradients**, the node also computes `electric_field = −grad φ`. |
| Helmholtz | `Δu + k²u = f` with real, positive wave number `k`. | Signed field. Refine relative to wavelength `2π/k` and check sensitivity near resonance. |
| Biharmonic | Mixed formulation, linear primary and auxiliary spaces. Prescribe the primary value on the entire exterior. | Compare `solution` and `auxiliary`. The automatic cutaway exposes the interior. |
| Stokes Flow | Quadratic velocity and linear pressure, viscous incompressible flow. | Velocity magnitude, components, `v`, pressure and optional gradients. |
| Navier–Stokes Flow | Same spaces with convection. A steady straight channel has zero convective term. | Check a second geometry or time history when studying the nonlinear term. |
| Thermoelasticity | Linear temperature and displacement spaces with a Neo-Hookean solid, thermal expansion and conductivity. | Temperature, displacement, von Mises stress and optional temperature gradient. **Show Displacement** can exaggerate motion for inspection. |
| Optimize · Fit Young’s Modulus | One positive modulus, fixed Poisson ratio, static linear elasticity. Match a uniform surface displacement or measured point vectors. | Fitted E, independent estimate, RMS error and displacement. |
| Optimize · Rest Shape | Vary one rest coordinate per point of the measured boundary. Fixed modulus and Poisson ratio. | Rest shape change, displacement under load, error and smallest element area or volume ratio. |

All fields use the numerical units of your input. Choose consistent units for length, mass, time, temperature and every dependent quantity. Temperature differences and the reference temperature must use the same scale. The solid's example constants are illustrative.

In steady Navier–Stokes the fork uses a unit coefficient on convection.
Changing **Density** alone does not multiply that term. For a dimensional
comparison, check the viscosity, pressure and forcing conventions against
your reference problem. The two flows use the same velocity and pressure
spaces, so a straight channel alone cannot establish a convection effect.

On triangles and tetrahedra the node requests quadrature order 2 for the
mixed biharmonic problem, twice the solution order for Helmholtz and 5 for
Navier–Stokes. These orders integrate the basis products in the auxiliary,
wave and convective terms on affine simplices. The solver selects its own
tensor-product and transient mass rules. Check spatial and time convergence
independently, especially for varying sources and distorted cells.

## Optimization

Both options use the fork's native adjoint optimizer with L-BFGS. Choose a
binary built with `POLYFEM_WITH_OPTIMIZATION=ON`. The node checks
`--build_info` before starting. These workflows cover a single static,
homogeneous **linear elastic** material, linear triangles or tetrahedra,
zero-displacement supports and constant surface tractions. Keep Young's
modulus and traction in the same stress units. Match displacement in mesh
length units. Poisson ratio is fixed and must lie strictly between −1 and 0.5.

### Start with an example

1. Choose **Optimize · Fit Young’s Modulus**. Keep the unit cube with Min X
   fixed, unit X traction at Max X and Poisson ratio zero. The displacement
   on Max X is `1/E`. **Run Background** starts at E = 60. **Open Results**
   should show E near 100 for a target of 0.01.
2. For **Optimize · Rest Shape**, keep E = 100 and change the target to
   0.011. Expect the unloaded length to reach about 1.1. Each measured
   point moves independently along **Move Rest Points Along**. Choose
   **Measure Displacement** separately to select the component being matched.
3. Use **Results → Fit History** to plot the RMS error, objective or fitted
   values. Click the curve to inspect an iteration. The marker follows the
   playbar in playbar mode. Step 0 is the initial model. **Final Fit** stays
   on the final iterate. **Rest Shape Change** shows the change in unloaded
   coordinates. **Show Displacement** adds the load response for viewing.

Generate four solved cases, including the nonuniform end shape and a
synthetic CSV from a separate forward solve, in a new directory.

```sh
hython src/fields/optimization_scene.py --solver /path/to/PolyFEM_bin --output ./Optimization
```

Open `Optimization/PolyFEM_Optimization.hipnc` with its adjacent folders.
Use one blue display flag at a time and scrub from frame 1. Shorter runs
hold their final frame. The measured-points example should recover E = 125.

### Match your data

Use **Edit as Sidesets** to start from the example, or define your own
supports and tractions. Fix a boundary on each disconnected component. Apply at least one
nonzero traction. A surface target uses **Measure Displacement Here** on one
free or loaded row. Keep moving rest points separate from fixed supports.
The signed target is a uniform displacement under this load. Its squared
error is integrated over the selected edges or faces. In shape mode that
measure changes with the current rest geometry.

For a material fit with spatially varying measurements, switch **Physics →
Match** to **Measured Points · CSV**. Choose the mesh first, then **Save
Measurement Template**. Keep the first four columns exactly as written.
Enter displacements in mesh-local axes. The template point numbers follow
the dense mesh order, which can differ from Gmsh tags. For example, a
measured point at (1, 0, 0) moving 0.01 along X could have this row.

```csv
point,x,y,z,ux,uy,uz
18,1,0,0,0.01,0,0
```

Use the point ID for your actual mesh. Supply the full vector at each
measured point. In 2D leave uz blank or zero. Leave all displacement
columns blank for fixed or unmeasured points, or omit their rows. Rows can
be shuffled. Duplicates, missing components and mismatched rest coordinates
are rejected. Each measured point contributes equally. These measurements
replace the surface target and may include interior points. The native
`node-target` input uses rest and loaded positions. The asset converts the
vectors and stores both input files in the run folder.

### Check and reuse a fit

On a surface fit, some measured cells touch several boundary faces. In
this fork the surface adjoint can count their shared nodes more than once.
The asset splits just these cells around an interior point in the solver
copy. **Check Setup** reports the count. The boundary and original indices
are preserved. With these constant coefficients and zero body force, the
affine P1 displacement on the parent cell also satisfies equilibrium at the
added interior point. Shape changes can distort those cells. Check **Min
cell ratio**, the smallest ratio of current to initial rest area or volume
in the solver mesh. Inverted and degenerate rest cells block readback.

The material variable is `log(E/E_initial)`. For the allowed linear model,
`u(E) = u_initial * E_initial/E`. An independent least-squares check computes
`E_initial * ⟨u_initial,u_initial⟩ / ⟨u_initial,target⟩`. The inner product
is the surface integral for the selected component or a sum of dot products
for measured vectors. The asset checks the scaling at every iterate and
requires final agreement within relative error 1e−5. A nonpositive
denominator gives no finite positive fit. The check tests the optimizer
against the same initial simulation. It cannot establish the correct
constitutive law, loading or physical uniqueness.

The reported RMS is weighted by current boundary area or length, or by
point count for measured vectors. The percentage uses the absolute target
or RMS measured magnitude. The surface objective divides the integrated
squared error by initial surface measure times target squared. The point
objective is half the sum of squared errors divided by the sum of squared
measured magnitudes. A nonzero residual can remain after convergence.
Review the error, input loads and mesh resolution. Rest-shape optimization
is unregularized and can have multiple solutions or strongly distorted
elements. Try a smaller target change or a different mesh if the line
search stops. This workflow does not include contact, dynamics, topology
changes or simultaneous identification of multiple parameters.

**Save Fitted Model** writes `exports/fitted/` or a new numbered folder.
It always uses the final iterate. Inspect `history.csv` and `fit.json`.
Rerun the fitted model on its original mesh connectivity with standard
forward validation from inside the exported `input/` directory.

```sh
/path/to/PolyFEM_bin -j params.json -o ../output/ --max_threads 1
```

### Optimizer files

The optimization input folder contains the native `params.json`, forward
`state.json`, mesh, sidesets, settings and any measurement files. When
subdivision is needed, `original.msh` records the original topology. The
fork validates objectives separately and its strict top-level schema
rejects the objectives list. Only the generated optimizer launch uses
`--ns`. Both launch buttons retain the actual exit status. The optimizer
has no usual forward manifest. A failed run can leave plausible iteration
files, so the asset requires a zero exit, launch hashes and complete,
finite, consistent iteration data before displaying it. Start such runs
with the HDA to keep the launch and exit records.

**Open Results** builds `fields.pvd` with one frame per iteration and
`optimization.json` with checks, history and output hashes. Each iteration
can take substantial disk space. The PVD index represents iteration.
The geometry includes `fit_iteration`, `fit_E` and `fit_rms`. Point fields
include the native displacement vector `solution` and, for shape runs, the
computed `shape_change` on the companion's own output. **Export Step CSV**
uses iteration and E columns in place of step and time. **Read PVD** can
inspect the original solver volumes.

## Try four known answers

* **Poisson.** Select the unit square, solution order 2, both end values 0, and scalar RHS 1. The solution is `x*(x-1)/2` with minimum −0.125. The X gradient is `x-0.5`.
* **Electric flux.** Use permittivity 2, RHS 0, and **Edit as Sidesets**. Leave the left value at 0. Change the right condition to **Normal Flux** with value 1. The potential is `x/2`, and the X electric field is −0.5.
* **Diffusion.** Set order 2, diffusivity 0.2, initial field `x^2`, end values `0.4*t` and `1+0.4*t`, end time 0.3 and three steps. At each step the field is `x^2+0.4*t`. At `x=0.5` the values are 0.25, 0.29, 0.33 and 0.37.
* **Shear.** Select either flow problem, the cube and **Simple Shear**. Set peak X velocity to 1. In transient mode set initial velocity to `y`, `0`, `0`. The profile `v=(y,0,0)` should persist.

### Check spatial resolution

The example meshes are intentionally small. For a useful refinement check,
choose **Biharmonic**, **Unit Square** and the default zero boundary values.
Enter this **Biharmonic RHS**.

```text
256*(24*(x^2*(1-x)^2+y^2*(1-y)^2)+2*(2-12*x+12*x^2)*(2-12*y+12*y^2))
```

The exact primary field is `256*x^2*(1-x)^2*y^2*(1-y)^2`. Its value and
normal derivative vanish at the perimeter. Its center is 1. The auxiliary
field is its Laplacian. Try 4, 8, 16 and 32 divisions. The center should
approach 1 under refinement. A successful solver exit on a coarse mesh can
still give a large error.

## Supply a mesh

The automatic examples use the XY square for flow and a tetrahedral cube for the other modes. You can select either one explicitly. Each side has **Divisions per Axis** cells before triangulation or tetrahedralization. Start small, especially for 3D quadratic flow.

**Gmsh File** accepts a linear domain in Gmsh 2.2 or 4.1, ASCII or binary. Use triangles or quadrilaterals in XY at Z = 0, or tetrahedra or hexahedra in 3D. Use one primary cell family and one material throughout. For optimization, choose triangles or tetrahedra with distinct point coordinates. The node writes a dense copy of the simulation cells, preserving the relationship between mesh indices and boundary selections. Physical boundary labels can select sidesets. Different volume labels do not create material regions.

**Houdini SOP** uses the currently cooked mesh in SOP-local coordinates. Bake any object transforms before selecting the SOP. For example, use Tet Conform to fill a closed surface, then select its output. A 3D surface alone does not provide volume cells. Eliminate disconnected or unreferenced points, degenerate cells and overlapping copies. Check mesh quality and boundary coverage on the actual geometry. The node normalizes cell orientation in the staged copy. It rejects proven folds or degeneracy and warns when the shared trilinear hexahedron test is inconclusive. Set the finite-element **Solution Order** on **Physics** for scalar problems.

## Assign boundary conditions

The preview colors sidesets in row order. Gray exterior facets have natural boundary conditions. Gray filling inside a 2D domain is a visual reference. **2D Edge Width** draws pickable strips outside each edge. Set the width to zero for exact lines. The strips do not enter the solve.

| Select | How it works |
| --- | --- |
| Min or Max X, Y, Z | Every vertex of an edge or face must be within one millionth of the corresponding axis extent from the limit. |
| Gmsh Physical Tag | Enter a boundary line tag in 2D or a surface tag in 3D. **Check Setup** lists the tags and names. |
| SOP Point Group | All vertices of a selected facet must belong to the named group. |
| Box by Facet Center | Includes centers on the box limits in mesh coordinates. |
| Face / Edge Numbers | Press **Pick Faces / Edges**, select primitives, then press Enter. Or type zero-based `boundary_face` indices such as `0-3 8`. Repick if connectivity changes. |
| Entire Boundary or Remaining Boundary | Select every facet or fill what earlier enabled rows leave unassigned. Put **Remaining Boundary** last. |

Rows must select disjoint facets. Neighboring rows may share vertices. Keep prescribed values consistent wherever they meet, including formulas at every time. Check Setup detects conflicting constants. Provide an anchor for each connected component and avoid singular systems.

- For a scalar, choose a prescribed value or outward Neumann data. Include at least one prescribed value. The mixed biharmonic problem needs values over the full boundary.
- For flow, choose no slip, prescribed velocity, zero traction outlet or applied traction. Unassigned walls permit natural flow conditions. Set solid walls explicitly. Inflow and outflow must be compatible with incompressibility.
- For thermoelasticity, choose a temperature, normal flux or insulation and, independently, a free, fixed or prescribed displacement on the same row. Provide both a mechanical support and a temperature constraint.

For optimization, enter numerical tractions. For forward fields, use a number or a PolyFEM expression per component. Available variables are `x`, `y`, `z` in 3D and `t` for time-dependent data. Examples include `4*y*(1-y)` and `sin(pi*t)`. Use `^` for powers, explicit multiplication and parentheses. Leave Z components at zero in XY. Initial expressions use coordinates only. Syntax checks cannot guarantee a formula will stay defined everywhere.

## Run and inspect

**Check Setup** evaluates the domain, controls, expressions and boundary coverage without writing. **Write Inputs** prepares the run without launching PolyFEM. **Run Background**, **Run Terminal**, **Stop**, **Show Log** and **Open Log** use the same launcher as PolyFEM 2.0. The default is one thread and Eigen SparseLU. Larger 3D problems can require substantial memory.

Diffusion always uses time. Enable **Transient** for flow and thermoelasticity. Diffusion and flow offer BDF1 and BDF2. Transient thermoelasticity uses Newmark for motion and backward Euler for temperature. End time divided by step count must be at least `1e-6` to distinguish saved PVD times. Use **Last Step**, **Choose Step** or **Houdini Playbar**. The first mapped frame is step 0. Outside the range the closest step is held.

**Open Results** uses the saved run type even if the live setup has changed. Low values are blue and high values orange. The numerical range covers the full domain, including cells hidden by a cut. **Fixed Color Range** affects colors only. A 3D cutaway keeps whole cells according to their centers. Scalars retain sign. Vectors default to magnitude, with X, Y and Z components available.

**Show Vector Arrows** follows the selected vector. With scalar coloring it shows velocity for flow, displacement for thermoelasticity, the electric field for electrostatics or the solution gradient for other scalar modes. Turn on **Export Gradients** before solving to obtain gradients. Arrows sample visible mesh points, with at most one representative per grid bin. They scale to the longest vector at each step. Compare numerical values or a fixed color range across time.

At object level, use the `FIELD_RESULTS` SOP inside the asset for the clean result surface and the `output` SOP for the active boundary/result geometry. Both exclude `vector_guides`. Point attributes include the saved fields, `Cd`, and `field_value`. Flow also exposes `v`. Detail attributes include `simulation`, `field_name`, `field_min`, `field_max`, `time` and `step`. Use the VTU files for full-domain numerical data. Display geometry may have multiple samples at the same coordinates.

**Export Step CSV** writes the current step to `exports/step_000000.csv` or a numbered sibling. This works in 2D and 3D. For forward runs each row contains a zero-based VTU sample index, step, time, original XYZ coordinates, the displayed scalar and all available raw fields. The CSV includes the computed electric field when available. It retains coincident element samples, even inside the volume or behind a cut. An unweighted average of rows is not a physical area or volume average.

**Read PVD** opens the companion reader with deformation and derived mechanics initially off. A one-component `solution` is a signed scalar. Only a displacement vector can move geometry. Use the reader for probing, additional display controls and exports. Its volume-based spreadsheet tool requires tetrahedral or hexahedral elements.

## Files and recovery

The default working folder is `$HIP/polyfem/$OS/`. Each completed run keeps its own inputs and output. Repeating a run or changing prepared inputs selects a sibling folder ending in `_run2`, `_run3` and so on. Select an earlier **Working Directory** to reopen its results. This changes the data being viewed and leaves the live input controls alone.

- `input/` holds `params.json`, `domain.msh`, `sidesets.txt` and the node's `fields.json` record.
- In forward runs `output/` holds the solver manifest, logs, VTM blocks and VTU data. A steady run gets a relative single-frame `fields.pvd` when first opened. Transient runs use the solver's collection.
- Keep both directories together. Opening checks completion, saved input hashes, time steps and volume references. A mismatch, failed solve or missing file warrants inspecting the log and source folder. The asset does not certify the physical model, numerical convergence or accuracy of arbitrary imported meshes.

The [forward tests](../tests/test_fields_hda.py) and [optimization tests](../tests/test_optimization_hda.py) exercise the example and custom setups, solver output and reader handoff. [Build instructions](../src/README.md) describe how the node is assembled.
