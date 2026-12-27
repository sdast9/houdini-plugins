# PolyFEM Inverse Biomechanics 1.0

**What can my experiment actually tell me?** Choose what you controlled, what you measured and which coefficients are unknown. This object-level Houdini asset repeatedly solves the physical model, compares the simulated observations with your data and tests the fitted model under loads you set aside.

The first example takes a 1 mm cube stretched by a known 5 N force. Its free end moves 0.05 mm. The node estimates the stiffness, then predicts the force needed to stretch the cube by 0.08 mm. The second measurement never enters the fit.

## First five minutes

1. Install [the inverse asset](../object_stevenabramowitch.dev.PolyFEMInverse.1.0.hdanc) in your Houdini `otls` folder and restart Houdini or refresh asset libraries. Save the HIP file. At object level create **PolyFEM Inverse Biomechanics**.
2. On **Main** choose a compatible [PolyFEM fork](https://github.com/sdast9/polyfem) executable. New nodes look for `POLYFEM_BIN`, then `POLYFEM_MECHANICS_BIN`, then `PolyFEM_bin` on the search path. Use a private working directory.
3. Choose **Start Here · Fit a Stiffness** and **Load Example**. This replaces this node’s study controls, keeps the solver and working directory and leaves prior run folders intact.
4. **Check Setup** checks the complete study. Review which faces are fixed and driven. **Review Measurements** shows the calibrated readings, units and fit or holdout assignment. **Write Inputs** optionally writes a fresh folder with the initial forward problems.
5. Press **Run Background**. Once complete, use **Open Results** and **View Report**. Young’s modulus should move from 60 to about 100 MPa. Under **Results**, change **Experiment** to 2. The predicted force should be about 8 N. For this special uniform bar with zero Poisson ratio, `E = force × length / (area × extension)`.
6. Open **Review Measurements** again. Filter to the held-out experiment. Compare the prediction, reading and signed error divided by uncertainty. To use the fitted values in the controls, duplicate the node first if you want to retain a direct link to the old setup.

This is a self-contained noncommercial Houdini 22 asset. It uses an external bounded optimizer in the embedded Python modules and invokes the regular PolyFEM CLI for each equilibrium. Use a fork build with `--build_info`, nodal elastic forces, physical pressure forces and VTU export. The tested source is [9f3070c0cda0](https://github.com/sdast9/polyfem/commit/9f3070c0cda08ca8a30ec86ed45ddaeafe2a53c5). The optimization extension is not invoked. The default worker uses Houdini’s `hython`. **Solver → Worker Python** also accepts Python 3.10+ with NumPy. No SciPy, remote service or notebook is required. The existing [Fields & Flow](fields.md) companion provides native linear material fitting and rest-shape design.

## Choose a worked study

All ten presets expose their data and settings. They use synthetic observations. Their numbers are checks on these specific models and meshes.

| Example | Try this | What to look for |
| --- | --- | --- |
| Start Here | Change the measured travel and fit again | A larger travel under the same pull implies a lower modulus |
| [Spherical Indentation](#spherical-indentation) | Compare the load cell and two cameras at 29° and 61° | Two fits can have the same force and opposite signs of surface strain. Check the coarse mesh error |
| Pressurized Wall | View experiment 3, enable fiber directions and cut away part of the wall | The tube combines bore diameter, axial force and hoop strain. On the generating grid the recovered families are near ±34.89° with stiffness 59.97 kPa |
| Force + Images + Strain | Switch divisions from 4 to 2 and compare the held-out load | Discretization can change inferred coefficients even at full local rank |
| 3D Tracking · Crossing Fibers | Toggle the marker errors on the third load | Nine 3D points per load. The synthetic pair is at ±34° with 42 kPa per family |
| 3D Tracking · Inclined Fibers | Inspect in-plane angle and elevation separately | A dispersed single family. The generating angles are 32° and 18°, stiffness 72 kPa and fixed dispersion 0.08 |
| 2D Tracking on a 3D Solid | Inspect the calibrated camera axes and pixel scale | A positive X motion appears as a negative V shift. This idealized example combines derived strains and motion for checking conventions |
| Two Regions | Remove the regional strain channel and check sensitivity | Two bonded halves have different stiffnesses, 100 and 200 MPa. Total extension alone cannot separate them |
| Pressure and Deformation | Inspect the units for the pressure gauge | Gauge and motion constrain a 5 MPa pressure and 100 MPa material in a synthetic cube |
| Why One Pull Can Be Ambiguous | Inspect local rank, then fix either force or stiffness | The single extension constrains a ratio. Many force and stiffness pairs fit equally well |

## Start from your measurements

Every case is a static equilibrium from the same unloaded mesh. Create a separate case for every independent test or selected static load level. The material is shared across cases. Give **Experiments** the inputs that drove the specimen. Put the independent responses on **Data**.

| Experimental record | Experiments | Data |
| --- | --- | --- |
| Spherical indenter | Prescribe depth from geometric touch | Axial or vector force on the probe, tracked displacements, regional strains |
| Load cell and grip travel | Prescribe measured travel | Signed grip reaction at that boundary |
| Force-controlled test with tracking | Prescribe total force, traction or nodal forces | Marker motion, gauge length or regional strain |
| Pressure-controlled inflation | Prescribe inward follower pressure on the internal surface and any axial motion | Diameter, wall movement, hoop strain, axial reaction or volume of a closed cavity |
| Uncertain pressure with a gauge | Fit the primary pressure amplitude inside physical bounds | Gauge reading with its uncertainty plus independent deformation |
| Tracked, nonuniform clamp | Supply motion at boundary nodes | Interior motion, a different component or force |
| Several load steps | Name each step in a load-series file | Use those same names in observation rows. Hold out a complete step |
| Spatially varying tissue | Assign material regions and local fiber coordinates | Fit the same parameters to all selected optical, volumetric and mechanical readings |

A pressure gauge observes a fitted applied pressure directly. The example has no fluid model. The separate **grip pressure** observable uses force per current area on a flat, fully constrained grip. A grip reaction is the force the grip exerts on the specimen. Reverse instrument readings if your load cell uses the opposite convention. A reaction measured at the opposite support under a known force may just repeat global equilibrium and reveal no stiffness information.

**Recommended order** · Start with one unknown and the fewest well-characterized loads. Use **Check Sensitivity** to decide what to free next. Compare alternative bounds, material laws and reference configurations on a copy of the node. Keep independent loads and evaluation criteria fixed.

## Reference geometry and regions

Use a registered reference specimen in SOP-local coordinates. Apply object-level transformations before sampling. The model accepts linear triangles in the XY plane at Z = 0 or linear tetrahedra. Choose a Gmsh file or independent SOP. The cube, square and hollow tube are procedural alternatives. Avoid repeated points, disconnected unsupported islands, inverted reference elements, interior surface tags and unused nodes. **Coordinate Scale** multiplies source positions into the model length unit. Transform external coordinates into that same frame.

| Selection | Meaning |
| --- | --- |
| `all` | Whole solid, or all cells remaining after more specific material assignments |
| `skin` | Entire exterior, including internal boundary components |
| `xmin` through `zmax` | Exterior facets whose vertices all lie on the specified extreme plane |
| `tag:10` | Surface ID from a Gmsh file, sideset file or tube. The tube bore is 10 and the outside is 20 |
| `body:2` | Cell tag, or the outer faces owned by those cells when used as a boundary |
| `box:gauge` | Cell or facet centers inside a named axis-aligned **Mesh** box. No partial-cell clipping |
| `group:grip` | SOP primitive group for cells. For a boundary use all vertices in a point group, or the boundary of the selected cell owners if only a primitive group exists |

Use **Sampling** to distinguish a surface from a volume when using group, body or box names. Regions must be nonempty. Explicit material regions cannot overlap. Boundary load faces must be disjoint. Supports must remove every rigid translation and rotation from each connected component. Shared edge nodes between grips require careful choice of constrained components.

For an external mesh, override cell tags with one integer per cell in original input order. A sideset file has one line per exterior edge or face, with a tag followed by its zero-based point IDs. For SOPs use integer primitive IDs, by default `Entity`. **Write Templates** writes `rest_nodes.csv` and ten starter data layouts to a new folder. The node numbers refer to the solver input, before any image interpolation or displacement.

## Load cases

Supported primary controls are total force, traction, displacement, follower pressure, tracked boundary motion, nodal forces and spherical indentation. For vector loads the direction vector is normalized, then multiplied by the signed magnitude. A total force is distributed uniformly per unit reference area. Traction is already force per area. Pressure acts normal to the **current** surface and is positive into the solid. On an inner wall this expands the bore. The HDA changes sign for PolyFEM’s outward-traction convention and uses residual backtracking for follower loads. Use a nonlinear material for follower pressure.

**Fixed Regions** is a comma-separated list of fully fixed regions. Leave it empty if other conditions supply all needed constraints. Use **Additional Conditions** for other supports or loads. A case name of `*` applies the condition across all experiments. For a moving grip lock only the axes whose motion is actually prescribed. A stretch with no transverse slip differs from one with free transverse motion.

**Load Increments** on **Solver** controls how each case reaches its endpoint. The default of 1 applies the prescribed load in a single static solve. For a difficult nonlinear problem try 4, then compare with 8. With 2–128 increments, PolyFEM starts at rest and scales all prescribed forces, tractions, pressures and motions together from 0 to 100%. It uses the preceding equilibrium as the starting point for each step. The worker checks the rest frame and every increment. Only final measurements enter the fit. The fraction is a load multiplier, not elapsed time. One case still uses one solver call, with a single timeout covering all its increments. More steps can require more time and storage.

**Try signed pressure.** Load **Pressurized Wall** and select **Predict from Fixed Values**. Remove the measurement channels and unknowns and turn off the mesh check. Use 24 sectors, 2 layers and 4 axial divisions, with the original radii (4 and 5 mm) and length (12 mm). Set HGO E to 100 kPa, ν to 0.35, k₁ to 60 kPa, k₂ to 3 and paired fibers to ±35°. Keep the lower end fixed and constrain Z on the upper end. Apply −2, 0 and +2 kPa to the bore (`tag:10`) as three separate experiments, with **Load Increments** at 4. Look for contraction, the original shape and expansion. On this 1,152-tetrahedron example, the direct negative pressure solve can stall. Check the displacement and minimum J at each fraction and compare the two step counts. Agreement alone cannot rule out buckling or establish stability.

A load series expands one control into many independent cases. Supply `case` and `value` on every active row. Optional overrides are `kind,region,support,lock,dx,dy,dz,unit,role,weight,enabled,note`. The following series prescribes travel in millimeters. The second case stays outside fitting.

```csv
case,kind,value,unit,region,support,dx,dy,dz,role
pull_1,displacement,0.05,mm,xmax,xmin,1,0,0,fit
pull_2,displacement,0.08,mm,xmax,xmin,1,0,0,check
```

For **Tracked Boundary Motion** or **Nodal Forces** also choose a CSV with `point` and the displacement columns `ux,uy,uz` or force columns `fx,fy,fz`. Include only the components you supply, consistent across the file for each case. Use every selected boundary node for prescribed motion. Missing components are free. For forces, each entry is the total on that node. Unlisted nodes receive no contribution from this load. Include `unit` as needed. Either put a case name on every row or omit the case column to reuse the field. For a load series, `value` replaces **Reading Scale** as a dimensionless multiplier. The fitted `load` variable is this multiplier for nodal data and the primary amplitude for the other controls.

## Spherical indentation

**Can two fiber directions feel the same to a load cell?** Load **Spherical Indentation · Force and Image Strain**. A rigid sphere pushes down on the center of a 10 × 10 × 5 mm pad with its base fixed. Two fiber families run at equal and opposite angles from X in the XY plane. The example uses the Holzapfel–Gasser–Ogden law with fixed fiber stiffness, nonlinearity and Poisson ratio. Change the starting matrix modulus or angle under **Materials** to explore alternative fits.

1. Under **Experiments**, inspect the three independent depths. Each starts with the probe 0.08 mm clear of the pad. The tip travels 0.53 mm to reach a depth of 0.45 mm. A positive depth is measured inward from geometric touch. A negative depth ends above the unloaded surface. The IPC barrier can act before geometric touch.
2. Under **Data**, preview the load cell and projected Green–Lagrange strains. The front view of `ymin` uses X and Z. The side view of `xmax` uses Y and Z. Each camera contributes two normal strains averaged over the reference face. The standard deviations are 0.01 N and 0.05 percentage points. The 0.45 and 0.85 mm cases provide ten scalar readings for fitting. All five readings at 1.10 mm are withheld.
3. Run the fit, then open **View Report**. On the generating mesh the model recovers about 80 kPa and 29° from 54 kPa and 46°. It predicts about 2.263 N at 1.10 mm. Step through each loading path and hide the sphere to see where nodal forces act. The intermediate states are simulated equilibria. Only the endpoint of each case is scored.
4. Inspect **Check Complementary Angle**. The frozen model at 61° also predicts 1.429 N at 0.85 mm. Its front horizontal strain is +1.48% where the 29° model predicts −1.11%. The two views reveal which direction stretches more. To isolate the ambiguity on a copy, disable both cameras, fix the matrix modulus at 80 kPa, and fit just the angle from 38° and 52° in separate runs. This comparison tests one alternative and cannot prove uniqueness.
5. Read the **Mesh Check** and **Probe Sensitivity** results. Subdividing the 160 tetrahedra into 1,280 at frozen coefficients changes the 1.10 mm prediction from about 2.263 N to 1.636 N. This exceeds the stated uncertainty by over 60 standard deviations. Some surface strains can even change sign on a different grid. The example deliberately trades accuracy for speed. Successful recovery on its own synthetic data does not qualify these coefficients for a specimen.

### Import a depth series

Use **Data → Write Templates** on the loaded example to export the four matching files. Keep the first experiment, change its source to a load series, and select `indentation_depths.csv`. Each row supplies one case with the same support and probe. Match the three Data channels to `indenter_force.csv`, `indentation_front.csv` and `indentation_side.csv`. Keep the surface regions, camera axes and projected strain measure from the example. Preview and verify the case names, signs, units and counts. Replace these synthetic values and calibrations with your own.

```csv
case,value,unit,role
light,0.45,mm,fit
firm,0.85,mm,fit
predict,1.10,mm,check
```

For a single reading choose **Indenter Force**. Positive axial compression is the force **on the probe** along its outward axis. A signed component can use a world axis or a calibrated frame. A grip reaction is the force applied **to the tissue**. Reverse a sensor sign when its convention differs. Correct for load-cell tare, compliance, contact origin and any preloading before using depth values. A calibrated but uncertain individual depth can also be fitted with the case's load parameter and plausible bounds. A load-cell reading alone generally cannot identify both depth and stiffness.

### Set up another specimen

- Choose a 3D tetrahedral mesh, a supported region and an exposed surface. A flat patch can use its area centroid or a supplied point on the patch. For a curved specimen choose **Point and Outward Axis**, supply a point on a selected triangle and an axis pointing toward the probe. The complete unloaded mesh must lie behind the supporting plane. The patch places the probe. It does not mask collisions on the rest of the specimen.
- Enter the radius, initial clearance and contact distance in model lengths. The clearance must be at least the contact distance. Depth must stay below the radius and specimen extent. The probe is an inscribed triangulated sphere with eight times the square of the chosen subdivision count in triangles. Check the measured facet gap and the ideal sphere gap separately. A negative ideal gap can reveal faceting error even with positive actual clearance.
- Use at least two **Load Increments**. Each equilibrium ramp begins at the unloaded shape. Additional pressures, forces and prescribed motions ramp together with probe travel. A sustained preload followed by indentation requires a different loading history. Increase **Seconds per Solve** for dense meshes or longer ramps.
- The default is classical frictionless IPC. The alternative enables area weighting, the improved maximum operator and the physical barrier. The barrier scale is a numerical stress in MPa. After unit conversion classical IPC divides it by the model contact distance. The area-weighted formulation uses the converted stress directly. Keep the physics and material constants fixed when checking sensitivity. Double probe resolution, halve contact distance, double barrier scale and double increments one at a time. Check for failed comparisons as well as large shifts.
- **Results → Show Indenter** controls display. The separate `INDENTER` output retains the physical tool. Tissue and probe each carry nodal `contact_force` in model force units. The worker verifies tool motion, opposing resultants and moments, geometric separation, support balance and positive deformation Jacobians. The offline report uses the solved geometry at true scale for contact. Local pressure reconstruction, friction inference, flexible tools and multiple simultaneous probes are outside this model.

**Read PVD** opens the selected endpoint. To inspect the full ramp, load that case’s `output/load_path.pvd` in Read PVD. The raw VTU vector is `contact_forces` in stress × length². In this example 1 kPa·mm² is 0.001 N. The inverse node’s `contact_force` is already converted to N. Repeated P1 points in the VTU can duplicate a tissue node. Sum over unique physical nodes or use `indentation.csv` for probe resultants.

## Data import

Use **Single Reading**, **Paste a Table**, **CSV / TSV File** or a tracking SOP. Every active data channel has its own name, case, source, default units, uncertainty, weight, role, frame and quantity. Row entries override defaults. Use UTF-8 text, a comma or tab delimiter, decimal points and one header. **Map Columns** previews the first three records and writes only the mapping on the HDA. Pick a destination for every header. You can skip unwanted columns explicitly. In the text field, `Test=case, Load X=fx, Notes=-` has the same effect. Quote an entire mapping pair that contains a comma.

Choose either a **long** record with `value` and a quantity, or a **wide** record with named components. Empty components are missing measurements. Zeroes are observations. A completely missing reading should be excluded with `enabled=0`. Values must be finite and uncertainties and weights positive. A long table can combine records in multiple units.

If a table includes a `case` or `role` column, fill it on each enabled row. Omit that column to use the channel default. A blank position in tracked data cannot stand in for a missing marker. Disable the row or explicitly select a region for an average. Keep trailing tabs for empty fields in TSV. Use component overrides such as `sigma_ux` with the matching wide column. For long records use `sigma`, `unit` and `weight`.

```csv
case,kind,scope,region,component,value,unit,sigma
pull_1,force,surface,xmax,x,5,N,0.05
pull_1,green,volume,box:gauge,xx,5.125,%,0.1
pull_2,force,surface,xmax,x,8,N,0.05
```

The following table describes two 3D tracking points on a 10 mm specimen. Set the experiment names, coordinate system and expected uncertainties for your own test.

```csv
case,id,x,y,z,ux,uy,uz,unit,sigma
stretch,M1,2.2,3.1,4.5,0.14,-0.02,0.01,mm,0.01
stretch,M2,6.5,2.0,7.6,0.42,-0.04,,mm,0.01
```

| Column or family | Interpretation |
| --- | --- |
| `case,id,role,enabled` | Experiment name, optional identifier, `fit` / `check` / `inherit` and enabled flag. A check case cannot supply fit readings |
| `scope,region` | `auto`, `point`, `surface` or `volume` and region name. For explicit positions use region `all` |
| `kind,component,value` | Scalar or selected directional reading. Use the quantities below |
| `unit,sigma,weight` | Measurement unit, one standard deviation in that unit, positive importance |
| `unit_ux,sigma_ux,weight_ux` | Per-component overrides. Substitute another named component as needed |
| `group,rho` | Independent patch ID and common within-patch correlation, explained below |
| `point` or `x,y,z` | Zero-based rest node or physical rest position. For planar solids use X and Y |
| `coord_unit` | Unit of the physical coordinates, independent of the response unit |
| `frame,i,j,k` | Named calibration and zero-based image or volume indices. Missing k selects the frame plane |
| `x2,y2,z2` or `i2,j2,k2` | Second endpoint of a gauge. Use distinct endpoints |
| `ux,uy,uz` or `du,dv,dw` | Displacement on model axes or calibrated frame axes |
| `probe_force` or `probe_fx,probe_fy,probe_fz` | Axial compression or signed force components on a rigid indenter. Long rows can select `u,v,w` or `norm` |
| `fx,fy,fz` and `mx,my,mz` | Force and moment on model axes. Use a long row and frame components for other axes |
| `exx,eyy,ezz,exy,exz,eyz` | Symmetric strain tensor on model axes. Select a strain measure |
| `euu,evv,eww,euv,euw,evw` | Symmetric tensor in the calibrated frame. For projected image strain use only `euu,evv,euv` |
| `err,ett,eaa,ert,era,eta` | Radial, circumferential and axial tensor components in a cylindrical frame |
| `shear` | `tensor` uses the off-diagonal component. `engineering` doubles it |
| `pressure,contact_pressure,distance,extension,gauge,jacobian,volume,volume_change,volume_ratio,cavity_volume,area,area_change,area_ratio` | Scalar columns use the corresponding measurement operation |

**Model units.** Choose length, force and stress on **Mesh**. The HDA converts total forces consistently with stress times area. For example, 1 kPa acting over 1 mm² is 0.001 N. Blank or `model` units mean the selected model unit. Supported inputs include metric lengths and forces, mPa through GPa, mmHg, cmH2O, bar, N/mm², N·mm, mL and powers of length. Preserve unit capitalization. For example, `mPa` is a millipascal and `MPa` is a megapascal. Similarly `mN` and `MN` differ by a factor of a billion. A strain of `5` in `%` is 0.05 internally. A strain of `5` in `1` means five. Supply uncertainty with the same scale. A pressure sensor and an image channel should normally use different uncertainties.

## Register 2D and 3D image tracking

Choose the direction of increasing column **U**, increasing row **V**, origin and spacing along each axis. The asset requires orthogonal U and V and constructs W as U cross V. Set the origin to the physical location of index (0,0,0), including any pixel-center offset. With a downwards image row axis, check the physical sign of W against slice order. Convert scanner and model coordinate conventions before import. Positions always refer to the **unloaded** specimen. No raw image tracking or automatic registration is performed.

```csv
case,frame,id,i,j,du,dv,unit,sigma
stretch,camera,M1,37,28,2.97,0.87,px,0.25
```

Here `px` scales the U and V displacements separately using each pixel dimension. For 3D voxel tracking add `k,dw`. Use an independent SOP with its point positions already in model coordinates and a floating point attribute for the readings. Scalars use **Component**. For vectors choose **Attribute Axes**. A symmetric three-tuple is XX, YY, XY and a six-tuple is XX, YY, ZZ, XY, XZ, YZ. The frame basis substitutes U,V,W. Projected strain uses UU, VV, UV. A channel has a common uncertainty unless a table supplies per-row or component overrides.

### Choose the right strain

The HDA recovers the continuum deformation gradient `F` from reference and solved element edges. It interpolates displacement barycentrically. Strain is constant inside each first-order cell. At an element interface it averages the contributing values by reference area or volume. Across a material interface consider a well-defined region on one side instead.

| Quantity token | Model operation |
| --- | --- |
| `displacement`, `position` | Displacement or deformed position along X/Y/Z or U/V/W. Frame positions subtract the frame origin. `norm` takes the resultant magnitude |
| `small` | Infinitesimal strain, sensitive to large rigid rotations |
| `green` | Green–Lagrange, one half of `FᵀF − I` |
| `log` | Material Hencky strain, the matrix logarithm of the right stretch |
| `almansi` | Euler–Almansi, one half of `I − (FFᵀ)⁻¹` |
| `engineering`, `stretch` | Length change per rest length or current/rest length of a material line |
| `image_green,image_small,image_log,image_almansi,image_engineering` | Apply the chosen operation to the 2×2 projected gradient `P F Pᵀ`, with U and V as the rows of P |
| `jacobian` | Local volume ratio, or local area ratio in 2D |

Use `xx,xy,zz,uv` and similar component names, or `min,max` for principal strains. The cylindrical basis has a fixed axis W through the frame origin. R is the normalized transverse rest radius, T is W cross R and A is W. Use `r,t,a` for directions, `rr,tt,aa,rt,ra,ta` for components. The hooped tube uses `tt`. Use a spatial frame appropriate for the measure when interpreting large rotations.

Projected image strain models an orthographic planar measurement. A rigid rotation out of that plane can shorten its 2D projection while the full 3D Green strain stays zero. For stereo motion with known depth use the 3D gradient and choose its frame components. Match the averaging window, smoothing, shear convention, reference time and strain definition used by the tracking software. A curved-surface, perspective or through-plane acquisition may require a separate observation model.

### Other measurements

| Quantity | What the model compares |
| --- | --- |
| `position`, `displacement` | Current material point location or change from its rest position. A region returns its reference-weighted mean vector, then the chosen component or magnitude |
| `force`, `moment` | Sum of grip reactions on unique selected nodes or sum of current lever arms crossed with these forces. The selected frame origin is the moment center |
| `nominal_stress` | Selected component of grip force divided by the original grip area |
| `contact_pressure` | Compressive normal resultant per current area on a flat, fully restrained grip. This gives one mean, without spatial contact mechanics |
| `pressure` | Pressure amplitude for a fitted pressure experiment |
| `distance`, `extension`, `gauge` | Distance between two deformed material points, change in distance or fractional change. Place opposite landmarks across a bore to track diameter |
| `volume`, `volume_change`, `volume_ratio` | Current tissue volume, change from reference, or current divided by reference. In 2D use area times the supplied fixed thickness |
| `area`, `area_change`, `area_ratio` | Current selected boundary area, change or ratio. In 2D this uses edge length times thickness |
| `cavity_volume` | Current enclosed volume of a single closed, connected, watertight skin. Select just the cavity boundary. Combining inner and outer skins or separate cavities is rejected. An open tube needs a different measurement, such as diameter |

Reaction recovery includes the contributions of external loads at constrained nodes. Select the complete physical grip. Adjacent regions sharing grip nodes can count the same nodal reactions twice if you sum their results. Check that the measured direction is constrained. A 2D moment must be normal to the plane.

Regional strain averages weight elements by reference volume or the adjacent facets by reference area. A point on an element interface can see several discontinuous element strains. The HDA reports this and uses reference-volume weighting at that location. To compare a finite tracking window, use a matching region or explicitly sample that window. Averaging a nonlinear strain can differ from computing strain from the averaged displacement gradient.

## Material and fiber design

Choose a common law and family layout for the specimen, then vary its coefficients and local coordinates by material region. Give each region a short unique name. A row for `all` fills unassigned cells. The forward problems use the following PolyFEM models.

| Model | Coefficients available as unknowns | Conventions |
| --- | --- | --- |
| Linear elasticity, Neo-Hookean, fixed corotational | `E,nu` | Young’s modulus in stress units, Poisson ratio strictly between −1 and 0.5 |
| Mooney–Rivlin | `c1,c2,k` | Stress units. `c2` can be zero |
| Unconstrained Ogden | `alpha,mu,D` | One term, positive exponent, stress scale and inverse-stress compressibility |
| HGO | `E,nu,k1,k2,angle,elevation` | Neo-Hookean matrix plus one or two `HGOFiber` terms. `k1` is stress **per family**, `k2` is dimensionless |
| GOH | HGO variables and `kappa` | `HGODispersion` with dispersion in [0, 1/3] |

Use tetrahedra for fiber laws. A 3D specimen can still use tracked 2D views. Match the strain energy, parameter definitions and units before importing constants from another solver. A second family adds a second energy contribution. Keep parameters such as compressibility or dispersion fixed if your tests cannot constrain them.

**Which direction is zero?** With a constant direction or per-element field, B is the unit reference fiber, C is the normalized cross product of the specified rotation axis with B, and N is B cross C. Provide a transverse axis or a local sheet normal that is never parallel to the fiber. For a cylinder, B is circumferential, C is axial and N points radially outwards.

For angle θ and elevation φ, both in degrees, the direction is

`cos(φ) [cos(θ) B ± sin(θ) C] + sin(φ) N`.

A single family uses the plus sign. A pair shares elevation and mirrors its in-plane angle. Use 0°–90° bounds for a pair and a range of at most 180° for a single family. Keep elevation strictly between −90° and 90°. Direction and its negative represent the same fiber axis. Align the signs of neighboring reference vectors and normals consistently, especially for nonzero tilt. The optimizer rotates the supplied directions by a regional offset. It does not estimate an arbitrary vector at every element.

For **Per-Element Vectors**, use a primitive vector attribute (default `fiber`) on the rest SOP and optionally a second primitive vector for sheet normals. Alternatively supply headerless XYZ rows, one per input cell in mesh order. Files override the corresponding attributes. Check the directions in the viewport and both families in the saved forward inputs.

### Choose what to estimate

1. Under **Fit → Unknowns**, enter the material name and choose the coefficient. Use the material values as the starting point. For a fitted load use the training case name and the primary load parameter. The load uses model units, or a dimensionless multiplier for a tracked or nodal field.
2. Use increasing, physically plausible bounds containing the starting value. **Automatic** uses logarithms for positive scale parameters and linear coordinates for angles, elevation, ν, κ, α, loads and bounds reaching zero. The search normalizes each chosen interval to [0,1].
3. To share one unknown exactly, enter comma-separated owners, such as `inner,outer`, with the same starting value. To allow differences, keep two unknowns and optionally use **Regional Regularization** between `inner.E` and `outer.E`. A difference SD of 20 kPa adds half the squared difference divided by (20 kPa)².
4. **Include a Prior** adds half the squared difference from a known mean divided by its variance. These penalties use physical units and ordinary differences, including for angles. Pick compatible angle branches across regions. State which priors and links you used. A strong prior can make a poorly observed coefficient look stable.

## Noise, weights and validation

For each fitted scalar, start with `z = (prediction − observation) / sigma` after unit conversion. Supply a positive **sigma** that reflects the repeatability of that instrument, reference, component and processing chain. A smaller number gives that reading more influence.

- **Balanced contribution** divides each case weight times reading weight by the number of scalars with that case, role and channel. This keeps one camera field with thousands of pixels from overwhelming one force measurement by count alone. Splitting a channel or changing the relative strength of a prior can therefore change a fit.
- **Per Measurement** omits that division. This is a useful choice for independent Gaussian errors with credible uncertainties, unit weights and weighted least squares.
- **Shared errors** use a common correlation `0 ≤ rho < 1` within a training block. A block shares case, channel, kind, component, frame and group ID. Leave `rho` at zero for independent errors. Within each block, the mean residual is divided by `sqrt(1 + (n−1) rho)` and deviations by `sqrt(1−rho)`. Use separate groups for distinct patches. A blank group combines matching rows. This does not model cross-component or cross-channel correlation. Avoid treating strains derived from the same tracks as independent evidence.
- **Loss** applies weighted least squares, Huber or soft L1 to the whitened residuals, then adds prior and regional penalties. The default soft L1 scale is 2 standard deviations. Investigate large residuals before relying on a robust loss.

The report shows signed error and **RMS / σ** based on ordinary standardized residuals, before correlation adjustment, weighting, robust loss and priors. Check physical errors and bias by channel as well. A low aggregate can hide an important localized miss.

### How the estimates are tested

**Predict from Fixed Values** evaluates the forward problem. **Check Sensitivity** examines the selected unknowns at their starting values. **Fit Parameters** uses bounded, damped Gauss–Newton steps with finite differences, robust reweighting and step acceptance based on simulated improvement. Additional starting points use a seeded Latin hypercube across the normalized bounds. Failed perturbations are retried at smaller scales. Inspect the stop reason for every start. A run can save a best estimate after hitting a limit or finding no improving feasible step.

**Keep an independent test.** A whole case or a subset of observations can be marked **Hold Out**. Only training observations enter the objective, sensitivities and noise refits. Final predictions use the frozen parameters. An unseen load is a stronger check of extrapolation than new readings from a load already used for fitting. If you use those errors to redesign the model, reserve a further test before claiming predictive performance.

**Local rank.** The sensitivity matrix differentiates whitened training residuals with respect to normalized parameters. Priors, robust factors and importance weights are excluded. Singular values above `max(1e-7, largest × 1e-5)` count toward numerical rank. The weakest combination, condition number, correlations and sensitivity by experiment help identify confounded coefficients. Bounds, finite-difference step, solver accuracy and scaling matter. Where full rank permits, the local SD uses linearized Gaussian error propagation back to physical parameters. It omits uncertainty in geometry, loads treated as exact, model form and registration.

**Profile Unknown** fixes one parameter across its interval and refits the rest. A flat valley, a boundary minimum or another good solution can matter more than a local SD. **Noise Refits** simulates training data around the fitted predictions using the supplied Gaussian SDs and correlations. Each draw starts at the nominal solution. The report summarizes successful draws with sample SD and 10th, 50th and 90th percentiles. Check failed draws and bound hits. These are exploratory conditional estimates. They do not include model bias or demonstrate a unique solution.

**Mesh Check** holds fitted values fixed and compares predictions to a finer mesh in measurement units and SDs. **Subdivide Elements** preserves the polygonal geometry and checks that selections transfer to the same child elements and facets. If the check fails, define a mesh-aligned region using body IDs or facet tags. Rebuilding a tube requires stable regions instead of box selections. **Rebuild Tube** doubles sectors, radial layers and axial resolution, changing the approximation of the curved wall. Differences above the measurement error merit a new fit on a finer mesh. Use more resolutions and test the inferred parameters themselves before claiming mesh convergence.

### An example of a convincing fit that still needs work

The **Force + Images + Strain** example uses 51 synthetic scalars generated on a 3,072-tetrahedron specimen. They combine two grip force components, six two-component image tracks and three regional Green strain components at each of three applied grip motions. Two motions train the material. The third tests it. Use the same measurements and settings and change **Divisions**.

| Divisions | Tetrahedra | E (kPa) | k1 (kPa) | Fiber angle | Local rank | Held-out RMS / σ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 48 | 101.14 | 56.56 | 27.29° | 3 / 3 | 2.71 |
| 4 | 384 | 103.64 | 69.37 | 30.28° | 3 / 3 | 1.17 |
| Generating mesh | 3,072 | 110 | 75 | 32° | — | — |

Both fits locally distinguish three parameters. The coarser estimate still misses the fiber stiffness by about 25%. This is why the examples show predictions on a new load and changes on a second grid alongside the fitted parameters. These values are synthetic numerical checks, with no experimental tissue validation.

### Which measurement breaks the ambiguity?

In a copy of **Force + Images + Strain** at four divisions, switch the grip channel’s **Data → Use For** to **Hold Out**. Leave its prescribed travel in **Experiments**. Compare the reaction on the third motion (`blind`) in each run. Filter by that case because the second run also holds out grip forces from the first two motions.

| Data used to fit | Fitted scalars | Local rank | Training RMS / σ | Third-motion force RMS |
| --- | ---: | ---: | ---: | ---: |
| Camera shifts and regional strain | 30 | 2 / 3 | 0.71 | 0.279 N |
| Same measurements plus grip force | 34 | 3 / 3 | 0.85 | 0.011 N |

For the force comparison, each axis has an SD of 0.01 N. In this prescribed-motion problem, multiplying both E and k₁ by 1.5 leaves the displacement field unchanged to numerical precision while multiplying grip forces by 1.5. The motion reveals relative stiffness and direction. The reaction supplies information on absolute scale. A known pressure or force can play a different role in a load-controlled experiment. Recheck rank for your own geometry and supports.

For background on how geometry and load paths shape an identification problem, see the [finite element model updating practice review](https://link.springer.com/article/10.1007/s11831-024-10200-9). An [example with heterogeneous soft tissues](https://www.sciencedirect.com/science/article/pii/S0045794921001425) uses full-field displacements and measured reactions. The numerical checks above use the built-in synthetic studies.

## Results, recovery and reuse

Each **Run Background** snapshots the input into a new numbered working folder. **Refresh** checks progress. **Stop** requests cancellation and retains the best available checkpoint. **Restart from Best** starts a new search from those coefficients using the same solver binary. You can adjust **Search Solve Budget**, **Iterations per Start** and **Seconds per Solve**. For example, when the budget runs out, increase it before pressing **Restart from Best**. The best estimate could still be the starting point. All measurements, bounds, load increments and other study settings must match. For a different problem, enter the starting values in a copy and launch a new run. To open the old results on the node, restore its original settings. The search budget includes finite differences, sensitivity, profiles and noise refits. Final replay, initial predictions and mesh checks can require up to three more forward solves per case. A larger number of independent unknowns can be expensive.

- **Open Results** checks the saved result and current study. Select an experiment under **Results**. View the predictions and fiber field, vary the display scale, or inspect a cutaway. Display exaggeration leaves all reported physical data unchanged.
- **Review Measurements** filters scalar rows by case, channel and role. **Extract Measurement Points** exposes the selected experiment through `MEASUREMENTS` with `observed`, `predicted`, `sigma`, `error`, `standardized_error`, `role`, `channel`, `rest` and `rest_end` among its attributes. A regional point marks a representative location, not a new pointwise reading.
- **View Report** opens local HTML. Rotate the preview, change the load case, toggle markers and fiber directions and compare like quantities. Filter measurements by experiment, quantity and training or held-out status. The preview samples up to 12,000 readings across measurement groups, including the largest absolute standardized error from each retained group. The full CSVs include all readings.
- **Read PVD** opens the selected case using the separately installed Read PVD 1.0 asset. **Apply Fitted Values** copies the result to supported material and individual experiment controls in a single undo step. External load tables remain unchanged. Transfer fitted series loads explicitly into a copy of the table.

| Run folder file | Purpose |
| --- | --- |
| `manifest.json`, `input/`, `setup.txt` | Solver identity, sources and frozen problem including reference geometry and converted inputs |
| `status.json`, `worker.log`, `evaluations.jsonl` | State, forward failures and trial history |
| `checkpoint.json`, `history.csv`, `frozen.json` | Latest accepted best, search history and parameter values fixed before final predictions |
| `indentation.csv`, `increments.csv` | Final contact and increment diagnostics including force, travel and clearance |
| `angle_check.csv`, `probe_checks.csv`, `probe_measurements.csv` | Optional complementary angle and frozen numerical comparisons |
| `results.json`, `report.html` | Summary, warnings and offline exploration |
| `increments.csv`, `best/case_001/output/load_path.pvd` | With multiple increments, review the equilibrium checks, minimum and maximum J and peak displacement by load fraction. The PVD includes the full path for that case. The ordinary solution files keep the endpoint |
| `parameters.csv`, `measurements.csv`, `groups.csv` | Estimated values, per-scalar errors and grouped accuracy in physical units |
| `sensitivity.csv`, `sensitivity.npz` | Per-channel contributions, whitened and physical derivatives, row indices and parameter order |
| `profile.csv`, `noise_refits.csv`, `noise_summary.csv`, `mesh_check.csv` | Optional diagnostics, available when the corresponding calculation succeeds |
| `material.npz`, `best/case_001/state.npz` | Cell coefficients, fiber fields, displacements, gradients, Jacobians, nodal reactions and sampled responses |
| `best/case_001/input/params.json`, `best/case_001/output/solution.vtu` | Replayable first forward problem and its solver output. Keep associated mesh, tags and vector files together |

**Data handling.** Work locally in a private directory. The snapshots, HIP files, logs and reports can contain measurements, locations, source paths and labels. De-identify them before sharing. Keep originals, units, coordinate transforms, imaging convention, instrument calibration, reference state and the chosen split with your research record.

## Limits and checks before interpretation

- P1 solid mechanics with independent static loads. The reference shape, geometry scale, constraints and camera mapping are assumed known. A living specimen with residual stress or a loaded reference may require a separate prestress or unloaded-shape analysis.
- There is no history-dependent viscoelastic fit, dynamic time integration, sliding contact inference, coupled fluid solve, raw-image tracking or automated registration. Use a different model if any of these processes dominates the test.
- Check that the deformed mesh and boundary motion are physical. The worker checks node and cell associations, finite output, positive deformation Jacobians, force balance and follower pressure export. For a completely unloaded, stress-free rest state with zero motion, the balance test allows machine roundoff relative to reference stress and geometry. Nonzero loads retain the relative force checks. These checks cannot certify the chosen law, effective boundary conditions or mesh resolution. Nearly incompressible first-order displacement elements can be overly stiff.
- Revisit units, signs, local measurements, independent holds, mesh sensitivity, starting points and parameter bounds before interpreting coefficients. A plausible animation, small residual or full local rank alone cannot establish material uniqueness or clinical validity.
