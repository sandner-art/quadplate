# QuadPlate

Parametric quad-clean panels and plating on any surface, as a Blender extension (add-on).

QuadPlate builds hard-surface panels (body, rims, steps, bolts and other parts) as clean quad meshes. You can
place them flat, on a face selection of an existing mesh, or wrapped onto another object (SubD targets
work without applying the modifier). Patterns lay out many panels at once and stay editable. Since 0.8 it also
builds tubes / exhausts, pods, smooth form panels and surface-hugging pipes, stacks elements on elements, and
prepares the result for a game-asset pipeline (watertight check, UVs, IDs, LODs, FBX / glTF). Since 0.9 it can
also union the elements with their surface into one watertight, quad-dominant mesh. 0.10 adds pipes that land on
the surface, railings, stacked (children-first) Union and automatic UV seams with overlap repair. 0.11 stitches
railing joints with quads and makes stacked Union cleaner. 0.12 adds Panel Lines (the edges of the control shape as
panel divisions, on subdivided and plain meshes) and the Custom Mesh type (place your own modelled mesh).

- Author: Dan Sandner ([sandner-art](https://github.com/sandner-art))
- Version: 0.12.0
- Blender: 5.2.0 or newer (tested on 5.2.0 and 5.2.3 LTS, Linux)
- License: GPL-3.0-or-later (see `LICENSE`)
- Home: https://github.com/sandner-art/quadplate

![Band, tyre and partial shell](docs/images/band_tyre_shell.jpg)

## Install

### From a release zip (recommended)

1. Download `quadplate-<version>.zip`.
2. In Blender, open **Edit > Preferences > Get Extensions**. Choose **Install from Disk** from the drop-down menu
   in the top right and pick the zip. You can also drag and drop the zip into the Blender window.
3. Make sure **QuadPlate** is enabled in the list.

QuadPlate then appears in **Add > Mesh**, in the Edit Mode **Mesh** menu, and on the 3D Viewport Sidebar (N) tab
**QuadPlate**. Blender installs extensions added this way into a local repository and does not update them
automatically. To upgrade, install the newer zip the same way.

To upgrade from the old **Quad Panel Generator** (0.1-0.5), first uninstall it. Both register the same per-object
settings, so they conflict when both are enabled. Files made with 0.1-0.5 load and rebuild in QuadPlate.

### From a GitHub "Download ZIP" of this repository

`blender_manifest.toml` sits in the repository root, so a source ZIP from GitHub also installs with Install from Disk.
Blender accepts an extension whose files are inside one folder in the archive. That source ZIP also contains
`docs/` and `tools/`, so release zips built with `tools/build.sh` are smaller and cleaner.

### Development install (live source, no zipping)

Link a clone into a user extensions repository so edits are picked up after a restart (or after
**Refresh Local** in Preferences > Get Extensions).

Linux / macOS:

```sh
git clone https://github.com/sandner-art/quadplate.git
# Linux (or $XDG_CONFIG_HOME/blender/5.2/... if set):
ln -s "$PWD/quadplate" ~/.config/blender/5.2/extensions/user_default/quadplate
# macOS:
# ln -s "$PWD/quadplate" ~/"Library/Application Support/Blender/5.2/extensions/user_default/quadplate"
```

Windows (run in a terminal; a junction does not need admin rights):

```bat
mklink /J "%APPDATA%\Blender Foundation\Blender\5.2\extensions\user_default\quadplate" C:\path\to\quadplate
```

The link must be named `quadplate`, the same as the manifest `id`. Create `extensions/user_default` if it does not
exist yet; Blender creates it the first time you install an extension. Then enable QuadPlate in
Preferences > Get Extensions. Another option is to add your own **Local Repository** in the Repositories section of
those preferences and put the link inside it.

Do not install a release zip and a development link at the same time.

## Build a release zip

```sh
tools/build.sh /path/to/blender      # -> dist/quadplate-<version>.zip, then validated
```

The script checks that `naming.py` `VERSION` matches `blender_manifest.toml` `version`. It then runs Blender's
`--command extension build` and `--command extension validate`. `docs/`, `tools/`, `dist/` and caches are left out
of the zip (`[build] paths_exclude_pattern` in the manifest).

All public names (add-on name, menu label, Sidebar tab, operator prefix, version) live in `naming.py`. To release,
bump `VERSION` there and `version` in `blender_manifest.toml`, then build.

### On GitHub

`.github/workflows/build.yml` runs both test files on every push (with the `bpy` module, 5.2.0 and 5.2.3), then
downloads Blender, runs `tools/build.sh` and uploads `quadplate-<version>.zip` as a workflow artifact. Pushing a tag
such as `v0.12.0` also attaches the zip to a GitHub release. `dist/` and `*.zip` are in `.gitignore`, so the zip is
never committed; it comes from the workflow. The workflow has not run on GitHub yet: check the Blender download
URL and the system packages on its first run.

## Using it

**Add a panel.** Use **Add > Mesh > QuadPlate**, or the Sidebar **QuadPlate** tab. Presets, outline (rectangle, rounded,
chamfered, convex polygon), profile and steps, parts (bolts, vents, hatches...) and everything else stay live.
Re-open the settings any time from the Sidebar while the panel is selected.

**From a selection.** In Edit Mode, select faces and use **Mesh > QuadPlate from Selection**. The panel follows the
selected patch and its border welds exactly to the surrounding mesh.

**On a surface.** Set the placement to a target object. QuadPlate reads the evaluated (SubD) target. You can place by
3D cursor, UV, cage face parameter or interactively (**Place on Surface**: click and drag on the target). Projection
modes are Normal, Closest, Axis, View, Direction, Cylinder and Sphere. You also get slide U/V, rotation, scale and
alignment options, plus live mirror X/Y/Z.

**Patterns.** **Add Pattern** creates an Empty controller that holds a template panel and its layout: Linear, Grid,
Radial, Along Curve (including Curve from Edge Loop) or Fill Selection. Count, gap or pitch, offset and seeded
variation stay live, and unchanged instances are kept when you edit.

**Hull workflow.** **Work Surface** realises the target, **Merge to Hull** welds stitched panels into a new hull object
(the sources are not changed), and **Follow Targets** rebuilds panels when the cage changes.

### New in 0.12.0: Panel Lines

![Panel Lines on a SubD cage (plates, skin with grooves) and on the same cage without subdivision](docs/images/panel_lines.jpg)

**Panel Lines** turns edges of the control shape (the cage) into panel divisions. It works on the subdivided
surface at any level and on the plain mesh, with the same lines.

1. In Edit Mode, select cage edges and use **Mark Lines** (Sidebar > *Panel Lines*, or the **Mesh** menu). Lines can
   also come from seams, sharp edges, creases, material borders or a **Face Angle**.
2. **Build Panel Lines** makes a new object (the target is not changed):
   - **Plates**: one closed plate per region between the lines, with **Gap**, **Height**, **Bevel** (chamfer or
     round), **Sink** and an optional **Support Loop**.
   - **Skin**: one connected surface with a **U** or **V** groove along every line (**Gap**, **Depth**, **Bevel**),
     optionally with **Lift** (embossed plates) and a **Shell Thickness** (a solid shell with an inner skin).
3. Settings stay live in the Sidebar, and **Follow Targets** rebuilds the result when the cage or the lines change.

How it builds:

- A region can have any shape, with poles and holes. Only the rows along its border change; the faces inside keep
  the topology of the surface. (Panel from Selection still needs a 4-sided grid.)
- **Level** picks the SubD level to build on (-1 = the modifier's, 0 = the cage itself). **Density** splits every
  face into quads without changing the shape. A surface with triangles or n-gons gets one split automatically, so
  the result is all quads.
- A line that ends inside a region becomes a slit (Plates) or a groove that runs out (Skin). Where n lines meet, the
  groove floor shares one vertex, so junctions are quads too.
- **Edge Clearance** widens the gap at hard concave and convex lines, so raised plates do not run into each other
  in an inner corner and groove walls do not cross under an outer edge.
- **Selected Regions Only** / **Pick Regions** builds plates only for the regions under the selected faces.

Plating caps and other regions that are no quad grid:

![Plates with rings on the n-gon caps of a cage, and the same caps as stepped recesses in a one-piece skin](docs/images/caps_front.jpg)

- **Plate from Faces** (Edit Mode, Sidebar > *Panel Lines* or the **Mesh** menu): select faces and get one plate
  over exactly that region. The selection outline is the panel line, so nothing has to be marked. It works on
  n-gon cage faces (a 5- or 8-sided cap), around poles and on any outline, where *Panel from Selection* refuses.
- **Rings** splits the region into concentric bands that follow its outline. **Ring Step** raises (or lowers) each
  band towards the middle: a stepped wheel cover or hatch with Plates, a stepped recess such as an exhaust or an
  intake with Skin (the middle sinks into the surface and the groove walls stay parallel).
- **Outline** reshapes the lines on the surface without changing the topology: *Smooth* (sleek outlines), *Circle*
  or *Ellipse* (every closed loop, including the rings). **Roundness** blends from the cage shape. If a fully
  round ring would fold a face, the roundness is eased automatically and the Sidebar says by how much.
- **Edit Cage** (Object Mode, on any generated object): goes straight into Edit Mode on its target; used again it
  returns and rebuilds. With **Tab Edits the Cage** switched on, Tab does this on generated objects. It is off by
  default and lasts for the session.

![Outline options on a cap, with and without rings](docs/images/outline_options.png)

Shaping the cage itself (truly round outlines):

![Left: the blocking. Right: the front cap rounded with Round Cage Loop, then plated with two rings](docs/images/round_cage_front.jpg)

- **Round Cage Loop** (Edit Mode on the cage, Sidebar > *Panel Lines* or the **Mesh** menu): select the faces of a
  cap and choose **Circle**, **Ellipse**, **Superellipse** or **Keep Outline** (flatten only). The cage vertices are
  moved until the *subdivided surface*, not the cage polygon, has that outline. Everything built on the cage
  follows, with Outline = As Cage and nothing eased.
- It is written to the shape key **QP Round**; the Basis keeps the blocking. The key's value (slider in the panel)
  blends between the two, and Follow Targets rebuilds the plates as it moves.
- **Holding Loop** = *Where Needed* (default) insets the region once when its outline runs along n-gon edges or has
  no cage vertex inside. Without it the surface between two outline vertices cannot be steered: an 8-sided cap
  stays about 6-10 % off a circle. This is the one change that is not in the shape key (it adds cage faces).
- **Even Spacing** spreads the outline vertices at equal steps, **Planar** puts the outline into its best plane,
  **Flat Cap** brings the inside into that plane too, **Adjust Neighbours** lets the cage vertices one edge outside
  move a little.
- If a shape would make the surface cut itself, gentler variants are tried (heights kept, places kept, outline
  vertices only). If all of them fold, that region is put back exactly as it was and the report says so.

Validity of the result:

- Every build is checked: quads only, no degenerate, folded, non-convex or flipped faces, manifold edges,
  consistent winding, closed shells with positive volume, no self-intersections. The Sidebar shows the result.
- Where a face fails, the corners around it slide less and the build runs again (the gap gets narrower there).
- What still fails is handled by **If Invalid**: *Leave Out* (default) drops the slit, groove or plate concerned,
  so the object you get is valid; *Keep and Flag* keeps everything and marks the faces (face attribute `qp_bad`).
- **Check Mesh** runs the same check on any mesh object as shown (modifiers applied) and selects problem faces.

Measured (Blender 5.2.3 and 5.2.0, `tests/test_lines.py`, 112 checks, all passed):

| Case | Result |
|---|---|
| SubD cube, every cage edge a line, levels 1-3 | 6 closed plates or 1 watertight skin, 100 % quads, 0 self-intersections |
| Same cage at level 0, plain cube, plain 4x4 box (belts, hard edges, a line over an edge) | 100 % quads, valid, no repair needed |
| Stepped block (concave + convex hard edges), lines by Face Angle | 8 plates / 1 skin, valid; without Edge Clearance 2 plates are left out |
| Plain cylinder with n-gon caps, with triangle fans | split into quads automatically: 3 / 26 closed plates, 100 % quads |
| Flat grid with a T junction, an L-shaped region and 2 line ends | 4 plates / 1 skin, valid; skin + Shell Thickness = 1 closed solid |
| 297 random line patterns on 5 mesh types, 5 modes | all valid and all quads; 50 needed the repair or Leave Out (217 of 41,868 line edges left out, no plate) |
| 8-sided cap of a SubD pod, Plate from Faces | 1 closed plate; with 2 rings 3 nested plates stepped by 30 mm each; as Skin a watertight stepped recess 160 mm deep; all quads, valid |
| Outline = Circle on that cap | the outline is 0.05 % off a circle (as cage: 12.7 %); with 2 rings eased to 75 %: 6.6 % off (as cage 23.8 %) |
| The asymmetric test cage (4 pentagons): front cap of two pentagons, both back pentagons | plates with rings and a one-piece skin with three stepped recesses: 100 % quads, valid |
| Round Cage Loop on that cage | front cap (8 cage vertices): outline 0.06 % off a circle and planar (as sent: 32.9 %; without a holding loop the best is 9.9 %); small back pentagon (5): 0.5 %; the large back pentagon wraps round the hull and is refused and put back (it would fold) |
| Round Cage Loop on an uneven 8-sided pod cap | 0.06 % off a circle (6.2 % without a holding loop); a plate on it 0.12 % off, valid, no repair; a ring on the old n-gon edge 6.4 %, with Outline = Circle 0.7 % |
| Monkey head, level 2, lines by angle (stress) | valid after leaving out 18 of 96 plates and 1 slit edge / 10 of 1,724 groove edges (U); V groove: nothing left out |

![Wireframes: plates and grooved skin on the SubD surface, plates on the plain cage](docs/images/panel_lines_wire.png)

Face attributes on the result: `qp_region` (region number), `qp_part` (0 top, 1 rim / wall, 2 bottom / inner skin,
3 groove floor), `qp_bad`. Materials are taken from the target faces. Finalize / Export Prep accepts the result
like any other mesh.

### Export Ground Truth (unreleased)

**Ground Truth** (Panel Lines box, next to Rebuild) writes the active Panel Lines object as one entry of a test
library: models with known answers, for scoring retopology, recovery, UV and segmentation tools against them. Into
the folder you choose it writes:

| File | Content |
|---|---|
| `<id>.json` | The manifest entry: id, family, seed, split, licence, all Panel Lines settings, the files, the truth and the mesh checks (manifold, watertight, zero-area and flipped faces, Euler characteristic) |
| `<id>.obj` | The result as shown, in world space |
| `<id>_surface.obj` | The subdivided surface it was built on (the target at the build level, limit surface) |
| `<id>_cage.obj` | The cage: the target as it enters its Subdivision modifier |
| `<id>.blend` | The target and the result, nothing applied, as the collection *QP Ground Truth* (append or link it) |
| `<id>_feature_edges.npy` | The cage edges that are panel lines, from the object's line sources and Face Angle |
| `<id>_creases.npy`, `<id>_artist_seams.npy` | Creased cage edges with their weight; cage edges marked as seams (when there are any) |
| `<id>_panels.npy` | For every face of the surface, the cage face it comes from (`qp_cage_face`) |
| `<id>_regions.npy` | For every face of the result, its region (`qp_region`); for Plates also written as `parts` |
| `<id>_face_roles.npy` | For every face of the result, `qp_part`: 0 top, 1 rim / wall, 2 bottom / inner skin, 3 groove floor |

The truth paths in the `.json` are relative to it; each `.npy` is one array (`numpy.load`). Modifiers after the
target's Subdivision modifier are not part of the truth. A generator script can call it directly:
`qp_truth.export_truth(context, lines_object, folder, model_id, family, split, seed, licence, params={...})`,
where `params` records the script's own settings in the manifest.

Tested in `tests/test_lines.py`, on a lined cube (Plates) and the monkey head (Skin, lines by angle): the cage,
surface, panels, regions, roles, lines, creases and seams match what QuadPlate built, and the `.blend` holds both
objects.

### New in 0.12.0: Custom Mesh type

![The same source on a 0.35 m cylinder: Rigid + Skirt, Full Conform, Rigid Selection](docs/images/custom_mesh.jpg)

**Type = Custom Mesh** places a mesh you modelled yourself like a built-in panel: on a surface, in patterns, with
Fill Selection, mirror and Follow Targets.

- **Source:** any mesh object, modelled flat: footprint in its local XY, +Z = height, origin = anchor. Modifiers
  and object scale are applied. UVs, materials and sharp edges are carried over. Editing the source rebuilds every
  panel and pattern that uses it.
- **Fit:** *True Size*, or *Fit to Width x Height* (heights are kept; rigid parts are scaled evenly so they stay round).
- **Conform:**
  - *Rigid*: the whole mesh keeps its shape.
  - *Full Conform*: every vertex follows the surface.
  - *Rigid Selection*: rigid parts keep their shape, each on the surface under its own centre; the rest conforms.
    **Rigid From** = *Vertex Group* (`qp_rigid`: weight 1 rigid, 0 conforms, in between blends) or *Loose Parts*
    (every separate shell except the main one). *Auto* uses the group if the source has it.
- **Seat** (rigid shells, and the whole mesh in Rigid):
  - *Skirt* (default): lifted until nothing digs in; an open bottom border gets a ring of quads down to the surface,
    a closed bottom has its base vertices dropped onto the surface.
  - *Sunk*: lowered until the whole base touches.
  - *Centre*: left where its frame puts it.
- **Density** splits every face into quads so the mesh can follow the curvature. Density 1 also turns triangles and
  n-gons into quads.
- Without a target (Wrap = None) the source is placed as modelled at the 3D cursor.

Every build runs the same validity check as Panel Lines, on the result and on the source, and reports edge stretch
and the gap / embed of rigid parts. Parts that sit on or in each other (bolts on a plate) are allowed; intersections
inside one shell are not.

Measured (Blender 5.2.3 and 5.2.0, `tests/test_custom.py`, 30 checks, all passed). Source: stepped plate
0.4 x 0.3 m, 12 mm thick, with four 28 mm bolts as loose parts, 220 quads. All 80 builds are valid and all quads.

| Target (radius in m) | Rigid: gap / embed before the seat | Full Conform: edge stretch mean / max, bolts out of round | Rigid Selection: edge stretch mean / max, bolts |
|---|---|---|---|
| Flat | 0 / 0 mm | 0 / 0 %, 0 % | 0 / 0 %, round |
| Cylinder 2.0 | 10.0 / 0 mm | 0.3 / 1.6 %, 1.5 % | 0.2 / 1.0 %, round, 0.6° off the normal |
| Cylinder 0.6 | 34.3 / 0 mm | 1.8 / 7.8 %, 7.4 % | 1.4 / 6.7 %, round, 0.6° |
| Cylinder 0.3 | 76.4 / 0 mm | 6.7 / 28.5 %, 22.9 % | 5.2 / 28.5 %, round, 0.9° |
| Sphere 0.5 | 67.0 / 0 mm | 4.3 / 12.2 %, 6.9 % | 3.2 / 10.2 %, round, 0.6° |
| Saddle | 18.0 / 32.0 mm | 1.7 / 6.0 %, 6.3 % | 1.6 / 4.0 %, round, 0.9° |
| Concave 0.6 | 0 / 34.3 mm | 0.7 / 4.8 %, 0.9 % | 0.9 / 4.8 %, round, 0.6° |
| SubD cube shoulder | 62.9 / 0 mm | 4.1 / 14.4 %, 6.6 % | 3.3 / 9.6 %, round, 6.8° |

- *Rigid* keeps every dimension, but a 0.4 m plate leaves a 10 mm gap already on a 2 m radius. Skirt closes it
  (base 0.6-1.2 mm under the surface on the seven analytic targets); Sunk buries the middle by the same amount instead.
- *Full Conform* has no gap, but round details go oval: 7 % on a 0.6 m radius, 23 % on 0.3 m.
- *Rigid Selection* has no gap and keeps the bolts exactly round and flat, standing within 1° of the local normal
  (6.8° on the SubD shoulder, where the surface turns under the bolt). The plate stretches about as much as in Full
  Conform. This is the default.

![Wireframes of the three modes at Density 2](docs/images/custom_mesh_wire.png)

### New in 0.11.0

![Railing joints, a landing end and feet stitched into the deck by Union, all quads (wireframe)](docs/images/union_railing_joints.jpg)

- **Union stitches railings with quads.** An element whose own shells cut each other (a railing: top rail, posts,
  mid rails) is now joined with itself by the quad stitcher instead of the exact boolean.
  - The top rail is the hub; posts and mid-rail pieces are stitched into it one by one. Each joint is tried on a
    copy first. Only a piece that would not stitch cleanly goes through the boolean.
  - Deck test (end posts with mirror, closed loop, Array pattern): **100 % quads** (0.10: 93.5 %), watertight,
    0 self-intersections, 4.2 s (0.10: 6.9 s). Hull test (landing ends, mirror, mid rail): **100 % quads** (0.10:
    98.4 %), 0 self-intersections.
- **Railing joints are built as clean T joints:**
  - with End Posts the top rail runs on past the end posts by rail radius + post radius;
  - posts stand right under the top rail's centre line and end on it;
  - mid rails follow the top rail and are split at the posts. Each piece ends inside a post, and with Landing ends
    the outer pieces end on the landing leg.

  A railing object therefore has more shells than in 0.10 (still 100 % quads, closed, no shell cuts itself).
- **Stacked Union is cleaner.** In the 3-level test stack, 46 of 61 elements are stitched (0.10: 38), with 98.40 %
  quads (0.10: 97.97 %) and **3 self-intersections** (0.10: 10; Blender's boolean alone leaves 8-12).
  - A pattern item standing on a coarse curved form is no longer cut through the form by the plane of a far face.
  - Folded junction rows are untangled by moving their border vertices along the surface.
  - A failed child no longer drags its stitched parent (and the parent's other children) into the boolean; only the
    junction rows of stitched elements count as touched.
  - When the result still has open edges, the retry also sends the elements next to those edges to the boolean
    (up to 5 attempts before everything goes through the boolean).
- **Railing feet on a coarse surface:** on a deck with 83 mm faces and 45 mm feet, the railing Union is now 100 % quads
  with 0 self-intersections (0.10: 15).
- Car, sub and rear demo unions stitch more elements too (car 99.48 % quads, sub 98.26 %, rear 99.54 %; all 0
  self-intersections).
- **Fixes:**
  - The hull landing pipe's flange no longer leaves a self-intersection in Union (now 0).
  - The edge bevel of a panel stays narrower than its shortest step (riser or ledge). Before, the two bevels of a
    narrow step could overlap and cut each other on curved targets.
    The edges are a little sharper there, so a tube standing across such an edge now gets the "footprint crosses a
    sharp feature" warning more often (level-3 test stack: 7 of its tubes instead of 3).
  - The relax step of one Union junction no longer moves the border of another junction next to it (two feet close
    together left self-intersections).

### New in 0.10.0

![Railings and landing pipes on a deck](docs/images/railing_deck.jpg)

- **Pipe landing ends.** In *Pipes / Ribs*, **Ends** can be *Cap*, *Land Both*, *Land Start* or *Land End*.
  - A landing end bends down to the surface on a smooth curve and meets it along the surface normal
    (**Landing Reach**, 0 = automatic).
  - The foot can be a **Flange** (round), a **Base Plate** (square) or None, with **Foot Size**, **Foot Thickness**
    and **Landing Sink**. The foot top follows a curved surface.
  - Too little height for a foot ("dives into the surface") and feet off the surface border are reported as
    warnings.
- **Railing mode.** Set *Pipes / Ribs* **Mode** to *Railing*; the curve is the rail line on the surface.
  - Top rail at **Rail Height**, with **Mid Rails** (count and radius).
  - **Posts** by Spacing or Count, with feet like the landing ends.
  - **Rail Ends:** *End Posts* or *Land*.
  - **Posts Up:** *Vertical* (posts stand vertical and turn into the foot on slopes) or *Surface Normal*.
  - Closed curves give a closed railing, and **Mirror** X / Y builds the other side.
  - Pipes and railings are 100 % quads, update live, work with Array patterns and go through Union.
- **Union: Stack Order *Children First*** (new default). Stacked elements are stitched into their parent first,
  then the parent (with them) into the surface.
  - In the 3-level test stack, 38 of 61 elements are now stitched instead of 0, and the result has 97.97 % quads
    instead of 95.41 %.
  - An element whose own shells cut each other (for example a railing: posts through rails) is joined with itself
    by the exact boolean, then stitched like any other element. Its feet stay quads.
  - Small non-manifold spots left by the boolean are repaired.
- **UVs:**
  - **Fix Overlaps** (Finalize, on by default) cuts seam rings at the silhouette of islands that fold over
    themselves (rolled lips), re-unwraps them and repacks. The car test goes from 19 overlapping faces to 0, the sub
    test from 86 to 0.
  - **Split Big Islands** has two new options: **Auto** cuts seams where they are least visible (undersides,
    creases, concave edges, plate borders) plus cuts from stretched areas to the island border; **Auto + X Plane**
    first splits at the X symmetry plane. Your own seams are kept. On the car test, mean area distortion drops from
    0.27 to 0.12.
  - The Finalize report now has UV metrics: islands, area and angle distortion, texel density spread, packing and
    overlaps.
- **Fixes:**
  - Finalized meshes no longer carry the internal per-corner attribute `qp_cage_st`. Blender listed it as a second
    UV map, and it could become the active one.
  - A tube on a stepped panel whose hidden skirt cut its own foot fillet is now rebuilt without the skirt (level-3
    stack: 6 self-intersections -> 0).

![Finalize: Split Big Islands and Fix Overlaps](docs/images/finalize_uv_options.png)
![Car UVs before / after Fix Overlaps and Auto + X Plane (overlaps in yellow)](docs/images/uv_overlap_fix_car.jpg)
![Railing feet and a landing end stitched into the deck by Union (wireframe)](docs/images/union_railing_feet.jpg)
![Sidebar: Railing settings](docs/images/sidebar_railing.png)

### New in 0.9.0

![Union at the rear tailpipes: plain join, Union, exact boolean (wireframe)](docs/images/union_tailpipes_compare.jpg)

- **Union Elements** (optional): Finalize > *Union Elements*, or the **Union Elements** button in the Sidebar
  (*Pipes, Export & Diagnostics* > Game Asset). It builds one new watertight mesh from the surface and the selected
  QuadPlate elements (the sources stay untouched). Each element is cut at its intersection curve with the surface
  it stands on, and a quad junction row (**Junction Margin**, optional **Junction Fillet**) stitches it in. Plate
  IDs, kinds and materials are kept. Elements the stitcher does not handle go through Blender's exact boolean
  (**Boolean Fallback**, on by default). Examples are pattern items that overlap each other, pipes with junctions
  and clamps, and rows that would fold. Each of these is listed with its reason in the Text
  `QuadPlate_Export_Report.json` together with the quad %, tris, ngons, minimum angle, slivers, non-manifold edges and
  self-intersections of the result. In the test scenes the result has fewer ngons and a higher quad share than a
  plain boolean (car 98.8 % vs 97.7 % quads), but it is slower, and only the stitched elements get quad junctions.
- **Form Edge Sink** (default 1 mm): the blend ring of a Form now dips slightly into the surface at its rim, so the
  form rises out of the surface along one intersection curve instead of lying coplanar on it (no z-fighting band).
  0 gives the 0.8 behaviour.
- Placement uses **split (corner) normals** for the anchor frame, so a tube on a flat-shaded or sharp-edged target
  stands straight near hard edges.
- **Constant Offsets** now also works on closed 360° bands (across the band only, so the seam still closes).
- **Open panels** take the **Chamfer** corner style between their closed sides.
- Pattern items report the right stacking level (Stacking box, Union order).

![Union Elements dialog and the Form Sink / Edge Sink row](docs/images/sidebar_union_dialog.png)

### New in 0.8.0

![Tailpipe clusters on the rear: Triangle, Grid and Hex patterns, mirrored](docs/images/rear_tailpipes.jpg)

- **Tube / Exhaust** type: Round / Oval or Rounded-Rect section, Wall, Length, filleted Foot, Sink, Rolled or Flat
  Lip, inner Depth with stepped Inner Rings and a Centre Boss. **Aim** = Surface Normal (+ Tilt) or **World Axis**
  (for example -Y, so exhausts stay parallel to the body axis on a curved rear; bent up to 80°).
- **Pod** type: Oval or Rounded-Rect cowl with a rolled Rim, a Well and an Inner element (None, Tube or a stepped
  Lens) - lamp, sensor and exhaust housings.
- **Form** type ("form panels"): smooth bumps that become part of the surface - Ellipsoid, Superellipse, Blister,
  Teardrop (NACA 00xx thickness footprint), Fairing. Form Height, Blend **G0 / G1 / G2** with Blend Width, and a
  closed skirt so every form is a watertight shell.
- **Patterns** for clusters: **Triangle** (rows 1, 2, 3 ...), **Hex** (staggered), **Ring** (+ centre), **Points**
  (offsets, or the vertices / children of an object). With Mirror X/Y/Z, **Mirror Mode** chooses **Copy** (exact
  mirror image) or **Re-project** (the twin is rebuilt on the target - use it on asymmetric bodies).
- **Pipes / Ribs** (Sidebar > *Pipes, Export & Diagnostics* > **Add Pipe / Rib**): sweeps a quad pipe, cable or rib
  along a curve or edge path, hugging a target at an offset; clamps with saddle feet, quad-sphere junctions where
  paths meet; live when the curve, settings or target change.
- **Stacking**: any QuadPlate element can be the target of another (a tube on a panel on a form, a pipe on a form).
  **Stacked Follow** rebuilds everything above an edited element, level by level; cycles are refused.
- **Exact chaining** of open panels (Chain To) and a footprint warning when a tube, pod or form crosses a sharp
  feature of its target.
- **Finalize / Export Prep**: bakes the selection into new game-ready meshes (the sources stay untouched): weld,
  open borders of stitched panels welded to their surface, interior / degenerate faces removed, small holes filled,
  **watertight report**; **UVs** with seams on plate borders and sharp angles, every non-disc island opened with a
  minimal cut, optional **Split Big Islands** (X / Y / Z plane), Angle Based or Conformal unwrap, packing, texel
  density; **Plate ID** colours; materials per element kind; Weighted / Smooth / Flat normals; **LODs**; optional
  triangulation; **FBX / glTF binary** export with a **re-import check**.
- **Diagnostics**: errors and warnings are logged; **Copy Report** puts a Markdown report (Blender / OS / add-on
  version, recent errors with tracebacks, the active object's settings) on the clipboard and into the Text
  `QuadPlate_Report.md`; **Save Report**, **Report to Text** and **Clear Log** sit next to it. Paste it into a bug
  report (see *Reporting bugs*). The old Quad Panel Generator add-on is detected in either enable order.

![Car concept: forms, pods, a stitched inset well, exhausts and a roof rail on a SubD body](docs/images/car_concept.jpg)

![Submarine concept: fairing sail, sonar dome, flank blisters, masts stacked on the sail, stern vents, deck cable](docs/images/submarine_concept.jpg)

![Pipes with clamps and a junction](docs/images/pipes_clamps.jpg)

![Finalize: Plate ID colours and the UV layout](docs/images/export_plate_ids.jpg)

![Sidebar: tube settings and the diagnostics box](docs/images/sidebar_tube_diagnostics.png)

### Modelling car bodies, ships and submarines

1. Model the base form as a low-poly quad cage with a Subdivision Surface modifier (lofted sections, a revolved
   profile, or hull lines). QuadPlate builds on the evaluated surface.
2. Add the big secondary volumes as **Form** panels: cabin (Superellipse), arches and blisters (Blister, mirrored
   with Re-project), scoops and fairings (Teardrop / Fairing), domes (Ellipsoid). G2 for smooth body transitions,
   G1 for stamped parts, G0 for bolted-on parts.
3. Make recesses from a cage-face selection (**QuadPlate from Selection**, Inset + Blend); they are stitched into
   the surface.
4. Place functional parts: Pods (lamps, sensors), Tubes (exhausts, vents, masts) with World Axis aim, in Triangle /
   Grid / Hex / Ring / Points patterns.
5. Stack detail on detail (masts on a sail, a plug in a well) and run pipes, rails and cables with clamps.
6. **Finalize / Export Prep** for the game mesh.

### New in 0.7.0

![Open panels chained into one welded strip](docs/images/open_strip.jpg)

- **Panel types** (Type box in the placement settings):
  - **Panel**: the standard closed panel.
  - **Open Panel**: switch off the rim on any of the L / R / B / T sides. With **Segments** > 1, several open
    panels share one projection and their open ends are welded into one strip (Gap 0). A Gap > 0 gives separate
    blocks. **Weld Open Ends** joins the open ends of separate open panels that face each other (matched
    boundary loops, snapped to the midpoint, optionally joined). Panels with the same cross-section can therefore
    be chained into longer trims: a geometric alternative to trim sheets.
  - **Band / Shell**: a strip laid around an axis of the target. At 360° the seam is welded into a closed ring
    (band, tyre). Less than 360° gives a partial shell. Segments with a gap give tread blocks. The width follows
    the arc length around the target.
  - Types are registered in `qp_types.py` (`register_type(key, label, description, build)`), so more panel
    types can be added there.
- **Inside / minus direction**: **Side = Inside** builds the panel on the other side of the surface (inside a tube,
  the back of a shell). **Offset** shifts the panel along the normal on that side (negative sinks it in). **Strict
  Direction** keeps the projection axis as given (−Z means from below) instead of flipping it automatically.
- **Edit after creation**:
  - **Surface Transform** is a modal tool: G / R / S move, rotate and scale a panel or pattern along the surface,
    X / Y lock an axis and Ctrl snaps.
  - **Nudge on Surface** buttons cover the same moves.
  - **Surface Items** (Hull Workflow) lists every panel and pattern on a target, so you can select one and edit it
    even when there are several. Each pattern keeps its own settings.
  - **Edit Pattern** jumps from any instance to its controller.
- **Projection guard**: panels that reach over sharp or strongly curved extremities, such as control-surface tips,
  used to get long spikes and self-intersections. Wrapped panels now keep a continuous mapping, which removes
  those artefacts in the test cases.

![Projection guard: before and after on a panel reaching over an extremity](docs/images/spike_fix_before_after.jpg)

![Sidebar: type, side and on-surface edit tools](docs/images/sidebar_type_side_edit.png)

## Known limits (0.12.0)

- **Panel Lines:**
  - The profile (half Gap + Bevel + Support Loop) must fit into the face row next to a line. Where faces are
    smaller, the profile is narrowed there (reported). Use a lower Level or smaller sizes. Rows are not removed to
    make room.
  - Lines follow cage edges only. A line cannot cut across faces.
  - A single loose line edge is ignored (a line needs 2 edges, or must reach another line or the mesh border). For
    U grooves this also holds for one loose edge standing on the mesh border.
  - A line that ends on a hard edge of a plain mesh, running along that edge, usually needs the repair or is left out.
  - Rings follow rows of faces, so their number is limited by the Level (a 5-sided cap has 2^(Level-1) rows), and
    a ring turns a corner inside one face where two sectors of an n-gon meet. A fully round ring folds that face:
    the roundness is eased (75 % on the test cap).
  - Outline = Circle / Ellipse is round as seen along the loop's own axis. On a strongly curved nose the loop is not
    planar, so it is not a circle in every view.
  - Round Cage Loop changes the hull around the cap, not only the outline (the front cap of the test cage moves
    up to 0.32 m at value 1). Use the shape key value to take less of it.
  - Round Cage Loop: the holding loop changes the cage topology and stays at shape key value 0. A ring that falls
    on the old n-gon edge inside the holding loop is not round by itself (6.4 % on the test cap); Outline = Circle
    brings it to 0.7 %.
  - Round Cage Loop: with only 5 outline vertices a circle is within 0.5 %; fewer than 4 are refused. A region that
    wraps round the hull cannot become a planar round shape and is refused.
  - Tab Edits the Cage was not tried in the interface (the shortcut entries are created and removed correctly).
  - Marked lines have no viewport overlay yet; use **Select Lines**, or mark seams / sharp edges and use those as
    the source.
  - Two cage faces that share two edges: marking one of the two edges marks both on a subdivided surface.
  - A target that cuts itself (reported) cannot give a result without self-intersections.
  - Union Elements does not stitch Panel Lines plates into the hull; they are separate closed shells.
- **Custom Mesh:**
  - The result has the topology of the source. A source with triangles or n-gons gives them back unless Density
    is 1 or more.
  - Large faces on strong curvature can fail the check (a 1.13 m plate with 14 cm faces on a SubD cube face does);
    this is reported with a hint to raise Density. Nothing is repaired automatically.
  - Rigid + Skirt on a closed-bottom source stretches the side walls down to the surface (76 mm at the edge of a
    0.4 m plate on a 0.3 m radius).
  - A vertex-group island inside a shell is blended, not seated: Seat applies to whole rigid shells only.
  - On a face selection the mesh is placed on top (Fill Selection: one per cage face). It is not stitched into the
    selection border.
  - Tiling a source along a strip, and Union stitching of custom panels, are not there yet.
  - Fit scales X and Y only; heights stay as modelled.

- **Union** is quad-dominant, not all quads. These go through Blender's exact boolean and keep its tris and ngons:
  - elements of the same stacking level that intersect each other (for example pattern items cutting a form);
  - pipe junctions and clamps;
  - railing pieces whose joint would fold or cut (none in the tests);
  - junction rows that would fold, footprints with two loops over one hole, items that cut through their parent.

  In the 3-level test stack, 15 of 61 elements still go through the boolean and 3 self-intersections remain where
  boolean pattern items sit a fraction of a millimetre on the stitched form (Blender's boolean alone leaves 8).
  Tube-to-tube joints give narrower bridge faces than tube-to-plate joints (railing unions: smallest angles under
  5 degrees, 19-35 faces under 10 degrees).
- A tube placed across a step edge of a stepped panel is not handled specially. The footprint warning flags it, and
  Union sends it to the boolean.
- **Railings:**
  - On steep, strongly curved surfaces, vertical posts leave a few folded faces in the foot fillet (3-4 in the
    hull test); use Posts Up = Surface Normal there.
- **Landing ends:** a landing end with too little height dives into the surface without a foot (warned).
- **UVs:**
  - Auto seams and Fix Overlaps cost time (car demo: Finalize 13.5 s -> 40 s with Auto + X Plane).
  - Auto places seams by visibility and stretch; it does not know about your texture layout.
- The footprint mapping uses interpolated normals; only the anchor frame uses split normals.
- Band height is measured along the band axis, not along the surface.
- Inside / Offset and the panel types apply to wrapped panels, not to selection panels.
- Two independently placed open panels are welded to the midpoint of their facing ends (Weld Open Ends), which is
  not exact; Segments and Chain To are exact.
- Merge to Hull does not fill the gaps between raised panels.
- The Finalize re-import check compares triangle counts and bounding boxes, not every vertex.

## Reporting bugs

Open an issue with the **Bug report** template. In Blender: Sidebar > QuadPlate > *Pipes, Export & Diagnostics* >
**Copy Report**, then paste the report into the issue. Please describe what you did and attach a small .blend if
you can.

## Tested versions

- Unreleased, Export Ground Truth: `tests/test_lines.py` (now 123 checks, 11 of them for the export) passed with
  Blender 5.2.0, 5.2.3 and 5.2.4 LTS and 5.3.0 as the `bpy` module, and `tests/test_custom.py` (30 checks) with
  5.2.0, 5.2.3 and 5.2.4, headless, Linux x64. `tests/*_results.json` are still those of the 0.12.0 runs below.
- 0.12.0 Panel Lines and Custom Mesh: `tests/test_lines.py` (112 checks) and `tests/test_custom.py` (30 checks,
  80 experiment builds) passed with Blender 5.2.3 LTS and 5.2.0 LTS as the `bpy` Python module, headless, Linux x64. Not yet run: the GUI (Sidebar drawing, Edit Mode buttons by mouse), a clean
  install of a 0.12.0 zip built with `tools/build.sh`, and the 0.4-0.11 regression suites. A smoke test of the
  older features (flat panel, tube, pod, form, pattern, panel from selection, pipe, railing, follow, Union,
  Finalize, Copy Report) gave the same results with 0.11.0 and 0.12.0 sources.
- The lines below are the 0.11.0 results.
- Blender 5.2.3 LTS, Linux x64: full headless test suites plus GUI tests on a virtual display.
- Blender 5.2.0 LTS and 5.2.3 LTS, Linux x64: a clean install of the 0.11.0 zip into an empty user folder passed
  the smoke test (enable; flat, surface, open-strip, band, inside panels; nudge; pattern edit; panel from
  selection; tube, aimed tube, pod, form; mirrored Triangle pattern; pipe with clamps; Finalize with FBX + glTF
  export and re-import; Union Elements; Copy Report; disable). The GitHub-style source ZIP and the development
  symlink passed the same test on 5.2.3.
- Windows and macOS have not been tested. The add-on is pure Python with no wheels or platform code.

## Repository layout

```
blender_manifest.toml   extension manifest (id quadplate)
__init__.py             UI, operators, properties, patterns, hull workflow, editing tools
naming.py               all public names + VERSION
panel_core.py           generator core (bmesh): outlines, profiles, parts, wrapping
panel_patch.py          panels built on a face selection (exact border weld)
qp_layout.py            pattern layouts
qp_surface.py           surface wrapping (evaluated targets, projections, guard, inside/band)
qp_types.py             panel type registry (Panel, Open Panel, Band / Shell)
qp_forms.py             Tube, Pod and Form types (ring meshes conformed to the target)
qp_pipes.py             pipes, cables, ribs, clamps, junctions, landing ends and railings along curves
qp_export.py            Finalize / Export Prep (clean, watertight report, UVs, IDs, normals, LODs, FBX / glTF)
qp_union.py             Union Elements: intersection curves, quad junction rows, stack order, self union, boolean fallback, quality metrics
qp_uv.py                UV seams by visibility / stretch, overlap repair, UV metrics
qp_lines.py             Panel Lines geometry: lines, regions, vertex fans, plates, grooved skin, validity check
qp_lines_ui.py          Panel Lines settings, operators and Sidebar panel
qp_truth.py             Export Ground Truth: a Panel Lines object as a test-library entry (manifest, meshes, truth arrays)
qp_custom.py            Custom Mesh type: source loading, rigid / conform / mixed mapping, seat, skirt
qp_cage.py              Round Cage Loop: fit the cage (shape key) so the subdivided outline is round, holding loop, fold guard
qp_diag.py              diagnostics log and the bug report text
.github/ISSUE_TEMPLATE/ bug report template
tools/build.sh          build + validate a release zip
.github/workflows/build.yml   tests on push, builds and validates the zip with Blender, attaches it to a v* tag release
tests/test_lines.py     Panel Lines tests (headless: blender -b --factory-startup --python tests/test_lines.py)
tests/test_custom.py    Custom Mesh tests and the conform experiment (same way)
docs/images/            README images
LICENSE                 GNU GPL v3
```

## References

- Blender Manual, Get Extensions (Install from Disk, drag and drop, local repositories):
  https://docs.blender.org/manual/en/latest/editors/preferences/extensions.html
- Blender Manual, How to Create Extensions (manifest, build/validate commands, files inside one folder):
  https://docs.blender.org/manual/en/latest/advanced/extensions/getting_started.html
- Blender Manual, Blender's Directory Layout (user directories per OS, `extensions` folder):
  https://docs.blender.org/manual/en/latest/advanced/blender_directory_layout.html
- Blender Manual, FBX (Legacy) (export options; the Python importer is deprecated in favour of the native one):
  https://docs.blender.org/manual/en/latest/files/import_export/fbx_legacy.html
- Blender Python API, `bpy.ops.export_scene` (FBX and glTF export operators):
  https://docs.blender.org/api/current/bpy.ops.export_scene.html
- NACA airfoil (4-digit thickness distribution, used for the Teardrop footprint):
  https://en.wikipedia.org/wiki/NACA_airfoil
- GNU General Public License v3: https://www.gnu.org/licenses/gpl-3.0.txt

(All read 2026-11-22.)

## License

Copyright (C) 2026 Dan Sandner.

QuadPlate is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
later version. It is distributed WITHOUT ANY WARRANTY. See `LICENSE` for the full text.
