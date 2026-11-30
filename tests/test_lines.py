# SPDX-License-Identifier: GPL-3.0-or-later
"""Panel Lines tests (0.12). Run headless, from the repository root:

    blender -b --factory-startup --python tests/test_lines.py
    python tests/test_lines.py                # with the 'bpy' module from PyPI (same version as Blender)

Every case builds plates and / or a skin and asserts the validity report of qp_lines.check(): 100 % quads, no degenerate,
folded, non-convex or flipped faces, manifold, consistent winding, closed shells with positive volume, no
self-intersections. Cases marked 'clean' must also pass without the repair or the leave-out fallback.
Exit code 1 when a case fails. Results: tests/test_lines_results.json."""
import sys, os, json, math, importlib.util, random

import bpy, bmesh
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def addon():
    for name, mod in list(sys.modules.items()):
        if name.split('.')[-1] == "quadplate" and hasattr(mod, "follow_flush"): return mod
    spec = importlib.util.spec_from_file_location("quadplate", os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    mod = importlib.util.module_from_spec(spec); sys.modules["quadplate"] = mod; spec.loader.exec_module(mod)
    return mod


QP = addon()
if not hasattr(bpy.types.Object, QP.NM.PROP + "_lines"): QP.register()
ql = sys.modules[QP.__name__ + ".qp_lines"]; qu = sys.modules[QP.__name__ + ".qp_lines_ui"]; lay = sys.modules[QP.__name__ + ".qp_layout"]
OPS = QP.NM.OP_PREFIX
RESULTS = []; FAILS = []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Object, QP.NM.PROP + "_lines"): QP.register()


def mark(ob, pred):
    bm = bmesh.new(); bm.from_mesh(ob.data)
    l = bm.edges.layers.int.get(ql.LINE_ATTR) or bm.edges.layers.int.new(ql.LINE_ATTR); n = 0
    for e in bm.edges: e[l] = int(bool(pred(e))); n += e[l]
    bm.to_mesh(ob.data); bm.free(); return n


def build(ob, level, opts, sources=('qp',), angle=0.0, density=0):
    bm, line, ok, mats, info = ql.surface_from_target(ob, level, sources, angle, density, False, lay.realise)
    try: return ql.build_lines(bm, line, opts, ok, mats)
    finally: bm.free()


def case(name, ob, level, opts, clean=True, expect=None, **kw):
    try:
        r = build(ob, level, opts, **kw)['report']; c = r['check']
    except Exception as e:
        FAILS.append(name); RESULTS.append(dict(name=name, error=str(e))); print(f"FAIL {name}: {e}"); return None
    helped = bool(r['repaired'] or r['dropped_regions'] or r['dropped_line_edges'])
    good = r['valid'] and c['pct_quad'] == 100.0 and (not clean or not helped)
    for k, v in (expect or {}).items():
        got = r.get(k, c.get(k))
        if got != v: good = False; print(f"     {name}: {k} = {got}, expected {v}")
    RESULTS.append(dict(name=name, ok=good, mode=r['mode'], regions=r['regions'], line_edges=r['line_edges'], line_ends=r['line_ends'], faces=c['faces'],
                        pct_quad=c['pct_quad'], shells=c['shells'], closed_shells=c['closed_shells'], open_edges=c['boundary_edges'],
                        min_angle=c['min_angle_deg'], max_warp=c['max_warp_deg'], slivers=c['slivers'], self_isect=c['self_isect'],
                        clamped=r['clamped'], repaired=r['repaired'], left_out_regions=r['dropped_regions'], left_out_edges=r['dropped_line_edges'],
                        problems=c['problems'], ms=r['build_ms']))
    print(f"{'ok  ' if good else 'FAIL'} {name:44s} {r['mode']:6s} regions {r['regions']:3d} faces {c['faces']:6d} quads {c['pct_quad']:5.1f} % shells {c['shells']:3d} "
          f"(closed {c['closed_shells']:3d}) open {c['boundary_edges']:4d} min angle {c['min_angle_deg']:5.1f} isect {c['self_isect']} "
          f"repaired {r['repaired']} left out {r['dropped_regions']}r/{r['dropped_line_edges']}e {'' if r['valid'] else c['problems']}")
    if not good: FAILS.append(name)
    return r


def check(cond, name):
    print(("ok   " if cond else "FAIL ") + name); RESULTS.append(dict(name=name, ok=bool(cond)))
    if not cond: FAILS.append(name)


def on(e, ax, val, lo=-9, hi=9):
    a, b = e.verts[0].co, e.verts[1].co; o = 1 - ax
    return abs(a[ax] - val) < 1e-5 and abs(b[ax] - val) < 1e-5 and min(a[o], b[o]) >= lo - 1e-5 and max(a[o], b[o]) <= hi + 1e-5


def box(cuts):
    reset(); bpy.ops.mesh.primitive_cube_add(size=2); ob = bpy.context.active_object
    if cuts:
        bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True); bm.to_mesh(ob.data); bm.free()
    return ob


def monkey_head():
    reset(); bpy.ops.mesh.primitive_monkey_add(); s = bpy.context.active_object
    bm = bmesh.new(); bm.from_mesh(s.data); seen = set(); comps = []
    for f0 in bm.faces:
        if f0 in seen: continue
        st = [f0]; seen.add(f0); c_ = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                for g_ in e.link_faces:
                    if g_ not in seen: seen.add(g_); st.append(g_); c_.append(g_)
        comps.append(c_)
    comps.sort(key=len)
    for c_ in comps[:-1]: bmesh.ops.delete(bm, geom=c_, context='FACES')        # the eyes cut through the head
    bm.to_mesh(s.data); bm.free()
    m = s.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 2
    return s


def geometry_tests():
    P = dict(mode='PLATES', gap=0.02, height=0.03, bevel=0.01, sink=0.005)
    S = dict(mode='SKIN', gap=0.02, depth=0.015, bevel=0.005)
    # flat grid: cross, T junction, L-shaped region, lines that end inside a region
    reset(); bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=2); g = bpy.context.active_object
    mark(g, lambda e: on(e, 0, 0.0) or on(e, 1, 0.0, -9, 0) or on(e, 1, 0.5, 0, 0.5) or on(e, 0, 0.5, 0.5, 9) or on(e, 0, -0.5, -0.5, 0.25))
    case("grid: plates", g, 0, P, expect=dict(regions=4, closed_shells=4, boundary_edges=0, line_ends=2))
    case("grid: plates, round bevel + support loop", g, 0, dict(P, bevel_segments=3, support=0.01))
    case("grid: plates, open (no bottom)", g, 0, dict(P, closed=False), expect=dict(closed_shells=0))
    case("grid: skin, U groove", g, 0, S, expect=dict(shells=1))
    case("grid: skin, V groove", g, 0, dict(S, groove='V'))
    case("grid: skin, lift (embossed)", g, 0, dict(S, lift=0.02, depth=0.0))
    case("grid: skin + thickness = one solid", g, 0, dict(S, thickness=0.05), expect=dict(shells=1, closed_shells=1, boundary_edges=0))
    # SubD cube: every cage edge a line, levels 1-3 (3-poles at the corners)
    for lvl in (1, 2, 3):
        reset(); bpy.ops.mesh.primitive_cube_add(size=2); c = bpy.context.active_object
        m = c.modifiers.new("Subdivision", 'SUBSURF'); m.levels = lvl; mark(c, lambda e: True)
        case(f"SubD cube level {lvl}: plates", c, lvl, dict(P, gap=0.03), expect=dict(regions=6, closed_shells=6, boundary_edges=0))
        case(f"SubD cube level {lvl}: plates, default sizes", c, lvl, dict(ql.DEFAULTS), expect=dict(regions=6, closed_shells=6))
        case(f"SubD cube level {lvl}: skin", c, lvl, S, expect=dict(shells=1, closed_shells=1, boundary_edges=0))
        case(f"SubD cube level {lvl}: skin + thickness", c, lvl, dict(S, thickness=0.06), expect=dict(shells=2, closed_shells=2, cavities=1))
    # the same cage without subdivision (level 0), and a plain cube
    case("SubD cube, level 0 (the cage): plates", c, 0, P, expect=dict(regions=6, closed_shells=6))
    c = box(0); mark(c, lambda e: True)
    case("plain cube: plates", c, 0, P, expect=dict(regions=6, closed_shells=6))
    case("plain cube: skin", c, 0, S, expect=dict(shells=1, closed_shells=1))
    case("plain cube: plates, density 2", c, 0, P, density=2, expect=dict(regions=6, closed_shells=6))
    # plain box with hard edges: designed layouts
    g_ = 0.02
    Pb = dict(mode='PLATES', gap=g_, height=g_ * 1.5, bevel=g_ * 0.5, sink=g_ * 0.25); Sb = dict(mode='SKIN', gap=g_, depth=g_ * 0.75, bevel=g_ * 0.25)
    hard = lambda e: e.calc_face_angle() > 0.1
    belt = lambda e: all(abs(v.co.y) < 1e-5 for v in e.verts)
    belt2 = lambda e: belt(e) or all(abs(v.co.x) < 1e-5 for v in e.verts)
    over = lambda e: belt(e) and min(v.co.x for v in e.verts) > -0.51 and min(v.co.z for v in e.verts) > 0.49
    for nm, pr in (("belt round the box", belt), ("two belts", belt2), ("hard edges", hard), ("hard edges + belts", lambda e: hard(e) or belt2(e)),
                   ("line over an edge, ending on the side", over), ("hard edges + line over an edge", lambda e: hard(e) or over(e))):
        b = box(3); mark(b, pr)
        for tag, o in (("plates", Pb), ("skin U", Sb), ("skin V", dict(Sb, groove='V')), ("skin + thickness", dict(Sb, thickness=0.08))):
            case(f"plain box 4x4, {nm}: {tag}", b, 0, o)
    # stepped block: concave and convex hard edges, lines from the face angle
    reset(); bpy.ops.mesh.primitive_cube_add(size=2); c = bpy.context.active_object
    bm = bmesh.new(); bm.from_mesh(c.data); bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(1, 0, 0))
    top = [f for f in bm.faces if f.normal.z > 0.9 and f.calc_center_median().x > 0]
    ex = bmesh.ops.extrude_face_region(bm, geom=top); bmesh.ops.delete(bm, geom=top, context='FACES_ONLY')
    bmesh.ops.translate(bm, vec=(0, 0, 0.6), verts=[v for v in ex['geom'] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:]); bm.to_mesh(c.data); bm.free()
    case("stepped block: plates", c, 0, P, sources=(), angle=30.0, density=2, expect=dict(regions=8, closed_shells=8))
    case("stepped block: tall plates (edge clearance)", c, 0, dict(P, height=0.12), sources=(), angle=30.0, density=2, expect=dict(regions=8))
    case("stepped block: skin", c, 0, S, sources=(), angle=30.0, density=2, expect=dict(shells=1, closed_shells=1))
    r = case("stepped block: tall plates without clearance (fallback)", c, 0, dict(P, height=0.12, concave_clear=False), clean=False, sources=(), angle=30.0, density=2)
    check(r is not None and r['dropped_regions'] > 0 and r['valid'], "without edge clearance the clashing plates are left out, the rest is valid")
    # n-gons and triangles on a plain mesh: split into quads automatically
    reset(); bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=1, depth=2); c = bpy.context.active_object
    case("cylinder with n-gon caps: plates", c, 0, P, sources=(), angle=30.0, expect=dict(regions=3, closed_shells=3))
    case("cylinder with n-gon caps: skin", c, 0, S, sources=(), angle=30.0, expect=dict(shells=1, closed_shells=1))
    reset(); bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=1, depth=2, end_fill_type='TRIFAN'); c = bpy.context.active_object
    case("cylinder with triangle fans, every side a plate", c, 0, P, sources=(), angle=10.0, expect=dict(regions=26, closed_shells=26))
    # torus and triangle cages
    reset(); bpy.ops.mesh.primitive_torus_add(major_segments=12, minor_segments=8); t = bpy.context.active_object
    m = t.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 2
    mark(t, lambda e: abs(e.verts[0].co.z) < 1e-4 and abs(e.verts[1].co.z) < 1e-4 or (e.index % 24 == 0))
    case("SubD torus: rings + cross lines, plates", t, 2, dict(P, gap=0.01, height=0.01, bevel=0.004, sink=0.002))
    case("SubD torus: rings + cross lines, skin", t, 2, dict(S, gap=0.01, depth=0.008, bevel=0.003))
    reset(); bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1); s = bpy.context.active_object
    m = s.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 2; mark(s, lambda e: e.index % 3 == 0)
    case("SubD icosphere (triangle cage): plates", s, 2, dict(P, gap=0.02, height=0.02))
    case("SubD icosphere (triangle cage): skin", s, 2, S)
    case("icosphere, plain: plates", s, 0, dict(P, gap=0.02, height=0.02))
    # stress: organic mesh with poles and open borders, lines by angle (the fallback may leave parts out)
    s = monkey_head()
    for nm, o in (("plates", dict(P, gap=0.006, height=0.008, bevel=0.003, sink=0.002)), ("skin U", dict(S, gap=0.006, depth=0.005, bevel=0.002)),
                  ("skin V", dict(S, gap=0.006, depth=0.005, bevel=0.002, groove='V'))):
        case(f"monkey head level 2, lines by angle (stress): {nm}", s, 2, o, clean=False, sources=(), angle=35.0)
    r = build(s, 2, dict(P, gap=0.006, height=0.008, bevel=0.003, sink=0.002, on_invalid='KEEP'), sources=(), angle=35.0)
    check(not r['report']['valid'] and sum(r['bad']) > 0, f"Keep and Flag: the same stress case is reported NOT valid and {sum(r['bad'])} faces are flagged")


def fuzz_tests():
    """random line patterns: the result must always be valid and all quads (repair and leave-out allowed)"""
    def meshes():
        reset(); bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=2); yield "grid", bpy.context.active_object, 0, 0.02
        reset(); bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=8); t = bpy.context.active_object; m = t.modifiers.new("s", 'SUBSURF'); m.levels = 2; yield "SubD torus", t, 2, 0.008
        reset(); bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8); yield "plain UV sphere", bpy.context.active_object, 0, 0.012
        t = box(3); yield "plain box 4x4", t, 0, 0.02
        t = box(2); m = t.modifiers.new("s", 'SUBSURF'); m.levels = 2; yield "SubD box 3x3", t, 2, 0.01
    runs = 0; valid = 0; helped = 0; none = 0; edges = 0; left = 0; regions = 0; left_r = 0
    for name, ob, lvl, g in meshes():
        for seed in range(4):
            for p in (0.1, 0.3, 0.5):
                rnd = random.Random(seed * 100 + int(p * 100)); mark(ob, lambda e: rnd.random() < p)
                for o in (dict(mode='PLATES', gap=g, height=g * 1.5, bevel=g * 0.5, sink=g * 0.25), dict(mode='PLATES', gap=g, height=g * 1.5, bevel=g * 0.5, bevel_segments=2, support=g * 0.5, sink=g * 0.25),
                          dict(mode='SKIN', gap=g, depth=g * 0.75, bevel=g * 0.25), dict(mode='SKIN', gap=g, depth=g * 0.75, bevel=g * 0.25, groove='V'),
                          dict(mode='SKIN', gap=g, depth=g * 0.75, bevel=g * 0.25, thickness=g * 3)):
                    try: r = build(ob, lvl, o)['report']
                    except ql.LinesError: none += 1; continue
                    runs += 1; ok_ = r['valid'] and r['check']['pct_quad'] == 100.0; valid += ok_
                    helped += bool(r['repaired'] or r['dropped_regions'] or r['dropped_line_edges'])
                    edges += r['line_edges'] + r['dropped_line_edges']; left += r['dropped_line_edges']; regions += r['regions_total']; left_r += r['dropped_regions']
                    if not ok_: print("     invalid:", name, seed, p, o, r['check']['problems'])
    print(f"fuzz: {runs} builds, {valid} valid and all quads; {helped} needed the repair or the fallback; left out {left} of {edges} line edges and {left_r} of {regions} regions; "
          f"{none} patterns had only loose edges (refused with a message)")
    RESULTS.append(dict(name="fuzz", runs=runs, valid=valid, helped=helped, left_out_edges=left, line_edges=edges, left_out_regions=left_r, regions=regions, refused=none))
    check(runs > 200 and valid == runs, "fuzz: every random pattern gives a valid all-quad result")


def ui_tests():
    rep_of = lambda o: json.loads(o["qp_lines_report"])
    reset(); bpy.ops.mesh.primitive_cube_add(size=2); cube = bpy.context.active_object; cube.name = "Hull"
    m = cube.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 3
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    check(getattr(bpy.ops.mesh, OPS + "_lines_mark")(action='MARK') == {'FINISHED'}, "ui: Mark Lines")
    bm = bmesh.from_edit_mesh(cube.data); l = bm.edges.layers.int.get(ql.LINE_ATTR); check(l is not None and sum(e[l] for e in bm.edges) == 12, "ui: 12 cage edges marked")
    check(getattr(bpy.ops.object, OPS + "_lines_add")(mode='PLATES') == {'FINISHED'}, "ui: Build Panel Lines from Edit Mode")
    ob = bpy.context.active_object; rp = rep_of(ob); c = rp['check']
    check(ob.get("qp_lines") == 1 and bpy.context.mode == 'OBJECT' and rp['valid'] and rp['regions'] == 6 and c['pct_quad'] == 100.0 and c['closed_shells'] == 6 and rp['level'] == 3,
          f"ui: plates on the level 3 surface: 6 closed shells, all quads, valid ({c['faces']} faces, {rp['ms']} ms)")
    check(all(a in ob.data.attributes for a in ("qp_region", "qp_part", "qp_bad")), "ui: face attributes qp_region, qp_part, qp_bad")
    q = qu.lines_settings(ob); n0 = len(ob.data.polygons)
    q.bevel_segments = 3; check(len(ob.data.polygons) > n0 and rep_of(ob)['valid'], "ui: live update (bevel segments)")
    q.level = 1; check(rep_of(ob)['level'] == 1 and rep_of(ob)['valid'], "ui: live update (level 1)")
    q.level = 0; rp = rep_of(ob); check(rp['valid'] and not rp['subdivided'], "ui: level 0 builds on the cage itself")
    q.level = -1; q.bevel_segments = 1
    q.mode = 'SKIN'; c = rep_of(ob)['check']; check(rep_of(ob)['valid'] and c['shells'] == 1 and c['watertight'] and c['pct_quad'] == 100.0, "ui: skin = one watertight all-quad surface")
    q.shell = 0.02; rp = rep_of(ob); c = rp['check']
    check(rp['valid'] and c['pct_quad'] == 100.0 and c['watertight'] and c['closed_shells'] == 2 and c['cavities'] == 1, "ui: skin + Shell Thickness on a closed target (outer + inner skin)")
    q.shell = 0.001; check("Shell Thickness" in str(ob.get("qp_live_error", "")), "ui: too thin a shell is refused with a message"); q.shell = 0.0
    check("qp_live_error" not in ob.keys(), "ui: error cleared")
    z0 = max(v.co.z for v in ob.data.vertices)
    cube.data.vertices[0].co.z -= 0.5; cube.data.vertices[1].co.z += 0.7; cube.data.update()
    out = QP.follow_flush(bpy.context, names={cube.name})
    check(ob.name in out.get('lines', []) and rep_of(ob)['valid'] and abs(max(v.co.z for v in ob.data.vertices) - z0) > 0.05 and cube.name in QP.followed_targets(),
          "ui: Follow Targets rebuilds the result after a cage edit")
    bpy.context.view_layer.objects.active = cube; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='DESELECT'); bpy.ops.object.mode_set(mode='OBJECT')
    cube.data.polygons[0].select = True; cube.data.polygons[3].select = True; bpy.ops.object.mode_set(mode='EDIT')
    getattr(bpy.ops.object, OPS + "_lines_add")(mode='PLATES', picked_only=True); o2 = bpy.context.active_object; rp = rep_of(o2)
    check(rp['regions'] == 2 and rp['valid'] and rp['check']['closed_shells'] == 2, "ui: Selected Regions Only builds 2 plates")
    getattr(bpy.ops.object, OPS + "_check_mesh")(); ck = json.loads(o2["qp_check"]); check(ck['valid'] and ck['pct_quad'] == 100.0, "ui: Check Mesh on the plates: valid")
    bpy.ops.mesh.primitive_cube_add(size=1); bad = bpy.context.active_object; bad.data.vertices[0].co = bad.data.vertices[7].co * 1.0; bad.data.vertices[1].co = (3, 3, 3); bad.data.update()
    getattr(bpy.ops.object, OPS + "_check_mesh")(); ck = json.loads(bad["qp_check"]); check(not ck['valid'] and any(p.select for p in bad.data.polygons), "ui: Check Mesh flags and selects the faces of a broken cube")
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1, depth=2)
    getattr(bpy.ops.object, OPS + "_lines_add")(mode='PLATES', src_qp=False, angle=math.radians(30)); rp = rep_of(bpy.context.active_object)
    check(rp['valid'] and rp['regions'] == 3 and rp['auto_quads'] and rp['check']['pct_quad'] == 100.0, "ui: plain cylinder with n-gon caps, lines by Face Angle: 3 plates, all quads")
    bpy.ops.mesh.primitive_plane_add(); r = None
    try: r = getattr(bpy.ops.object, OPS + "_lines_add")(mode='PLATES')
    except RuntimeError as e: r = str(e)
    check((r == {'CANCELLED'} or "no panel lines" in str(r)) and not any(o.name.startswith("QP_Lines_Plane") for o in bpy.data.objects), "ui: no lines -> refused with a message, nothing left behind")
    # --- Plate from Faces on an n-gon cap (a cage face that is no quad), rings, recess; Edit Target Cage
    reset(); bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=1, depth=3); cyl = bpy.context.active_object; cyl.name = "Pod"
    m = cyl.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 4
    cap = next(p.index for p in cyl.data.polygons if len(p.vertices) == 8 and p.normal.z > 0.5)

    def select_cap():
        for o in bpy.context.selected_objects: o.select_set(False)
        cyl.select_set(True); bpy.context.view_layer.objects.active = cyl
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE'); bpy.ops.mesh.select_all(action='DESELECT'); bpy.ops.object.mode_set(mode='OBJECT')
        for p in cyl.data.polygons: p.select = p.index == cap
        bpy.ops.object.mode_set(mode='EDIT')
    select_cap(); r = None
    try: getattr(bpy.ops.mesh, OPS + "_from_selection")()
    except RuntimeError as e: r = str(e)
    check(r is not None, "ui: Panel from Selection still refuses an 8-sided cap (it needs a quad grid)")
    if bpy.context.mode != 'EDIT_MESH': select_cap()
    r = getattr(bpy.ops.mesh, OPS + "_plate_selection")(); ob = bpy.context.active_object; rp = rep_of(ob); c = rp['check']
    check(r == {'FINISHED'} and rp['valid'] and rp['regions'] == 1 and c['closed_shells'] == 1 and c['pct_quad'] == 100.0 and rp['repaired'] == 0,
          f"ui: Plate from Faces on the 8-sided cap: 1 closed plate, all quads, valid ({c['faces']} faces)")
    q = qu.lines_settings(ob); q.rings = 2; q.ring_step = 0.03; rp = rep_of(ob); c = rp['check']
    zt = max(v.co.z for v in ob.data.vertices); q.ring_step = 0.0; z0_ = max(v.co.z for v in ob.data.vertices); q.ring_step = 0.03; rp = rep_of(ob); c = rp['check']
    check(rp['valid'] and rp['rings'] == 2 and rp['regions'] == 3 and c['closed_shells'] == 3 and c['pct_quad'] == 100.0 and abs((zt - z0_) - 0.06) < 0.004,
          f"ui: Rings 2, Ring Step +30 mm: 3 nested closed plates, the middle {(zt - z0_) * 1000:.0f} mm higher, valid")
    def off_round(o):
        """largest deviation of any plate-top border loop from its best circle (percent of the radius), measured about the cap axis"""
        me = o.data; reg = [d.value for d in me.attributes['qp_region'].data]; part = [d.value for d in me.attributes['qp_part'].data]
        ekey = lambda a, b: (a, b) if a < b else (b, a); tops = {}; rims = {}
        for p in me.polygons:
            if part[p.index] not in (0, 1): continue
            vs = list(p.vertices)
            for i in range(len(vs)): (tops if part[p.index] == 0 else rims).setdefault((reg[p.index], ekey(vs[i], vs[(i + 1) % len(vs)])), 0)
        par = {}

        def find(x):
            while par.setdefault(x, x) != x: par[x] = par[par[x]]; x = par[x]
            return x
        for k in tops:
            if k in rims: par[find(k[1][0])] = find(k[1][1])
        loops = {}
        for v in list(par): loops.setdefault(find(v), []).append(v)
        worst = 0.0
        for vs in loops.values():
            if len(vs) < 8: continue
            cx = sum(me.vertices[v].co.x for v in vs) / len(vs); cy = sum(me.vertices[v].co.y for v in vs) / len(vs)
            rr = [((me.vertices[v].co.x - cx) ** 2 + (me.vertices[v].co.y - cy) ** 2) ** 0.5 for v in vs]
            worst = max(worst, (max(rr) - min(rr)) / (sum(rr) / len(rr)) * 100)
        return worst
    d_cage = off_round(ob); q.outline = 'CIRCLE'; rp = rep_of(ob); d_circ = off_round(ob); ol = rp['outline']
    check(rp['valid'] and ol['loops'] == 3 and d_circ < 0.5 * d_cage and rp['check']['pct_quad'] == 100.0,
          f"ui: Outline = Circle with 2 rings: loops {d_circ:.1f} % off a circle (as cage: {d_cage:.1f} %), eased to {ol.get('eased_to', 1.0) * 100:.0f} % to stay valid, all quads")
    q.rings = 0; q.outline = 'CAGE'; d0 = off_round(ob); q.outline = 'CIRCLE'; rp = rep_of(ob); d1 = off_round(ob)
    check(rp['valid'] and rp['outline']['loops'] == 1 and 'eased_to' not in rp['outline'] and d1 < 0.5 and d0 > 5.0 and rp['repaired'] == 0,
          f"ui: Outline = Circle on the cap outline alone: {d1:.2f} % off a circle (as cage: {d0:.1f} %), valid, no repair")
    q.rings = 2
    q.outline = 'ELLIPSE'; check(rep_of(ob)['valid'] and rep_of(ob)['outline']['moved'] > 0, "ui: Outline = Ellipse: valid")
    q.outline = 'SMOOTH'; q.roundness = 0.5; check(rep_of(ob)['valid'] and rep_of(ob)['outline']['moved'] > 0, "ui: Outline = Smooth at Roundness 0.5: valid")
    q.outline = 'CAGE'; q.roundness = 1.0; check(abs(off_round(ob) - d_cage) < 1e-3, "ui: back to As Cage: the lines are where they were")
    q.ring_step = -0.004; check(rep_of(ob)['valid'] and rep_of(ob)['regions'] == 3, "ui: Ring Step below 0 on plates (clamped to a quarter of the height): valid")
    q.mode = 'SKIN'; q.ring_step = -0.08; rp = rep_of(ob); c = rp['check']
    check(rp['valid'] and c['shells'] == 1 and c['watertight'] and c['pct_quad'] == 100.0 and z0_ - max(v.co.z for v in ob.data.vertices if abs(v.co.x) < 0.15 and abs(v.co.y) < 0.15 and v.co.z > 0) > 0.12,
          f"ui: Skin with Ring Step -80 mm: one watertight skin with a stepped recess in the cap ({rp['repaired']} corners repaired, {rp['dropped_line_edges']} edges left out)")
    q.shell = 0.22; rp = rep_of(ob); check(rp["valid"] and rp["check"]["cavities"] == 1, f"ui: the recessed skin with Shell Thickness 0.22: valid solid shell {rp['check']['problems']} {ob.get('qp_live_error', '')}")
    q.shell = 0.05; check("Shell Thickness" in str(ob.get("qp_live_error", "")), "ui: a shell thinner than the recess is refused with a message"); q.shell = 0.0
    check(qu.target_of(ob) == cyl, "ui: target_of finds the cage of a Panel Lines result")
    for o in bpy.context.selected_objects: o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    r = getattr(bpy.ops.object, OPS + "_edit_target")()
    check(r == {'FINISHED'} and bpy.context.mode == 'EDIT_MESH' and bpy.context.edit_object == cyl and bpy.context.scene.get(qu.RETURN_KEY) == ob.name, "ui: Edit Target Cage goes into Edit Mode on the cage")
    bm = bmesh.from_edit_mesh(cyl.data)
    for v in bm.verts:
        if v.co.z > 1.0: v.co.z += 0.5
    bmesh.update_edit_mesh(cyl.data); z0 = max(v.co.z for v in ob.data.vertices)
    r = getattr(bpy.ops.object, OPS + "_edit_target")()
    check(r == {'FINISHED'} and bpy.context.mode == 'OBJECT' and bpy.context.active_object == ob and max(v.co.z for v in ob.data.vertices) - z0 > 0.3 and rep_of(ob)['valid'],
          "ui: used again it returns to the result, which is rebuilt on the edited cage")
    wm = bpy.context.window_manager
    check(hasattr(wm, "qp_tab_target") and wm.qp_tab_target is False and not qu._KEYMAPS, "ui: 'Tab Edits the Cage' is off by default and no Tab keymap entry exists")
    wm.qp_tab_target = True; n_on = len(qu._KEYMAPS); wm.qp_tab_target = False
    check(not qu._KEYMAPS and (n_on == 2 or wm.keyconfigs.addon is None), f"ui: switching it on adds the Tab entries ({n_on}; none in background mode without a key configuration), off removes them")
    getattr(bpy.ops.mesh, OPS + "_add")(preset='CUSTOM', wrap='OBJECT', wrap_object=cyl.name, panel_type='TUBE', place_mode='POINT', place_point=(0, 1, 0)); pn = bpy.context.active_object
    check(qu.target_of(pn) == cyl and qu.target_of(cyl) is None, "ui: target_of also resolves a surface panel, and nothing for the cage itself")
    ob = bpy.data.objects["QP_Lines_Pod"]; cube = bpy.data.objects.get("Hull") or cyl
    q = qu.lines_settings(ob)
    # Finalize takes the result like any other mesh
    for o in bpy.context.selected_objects: o.select_set(False)
    q.mode = 'PLATES'; q.ring_step = 0.02; ob.select_set(True); bpy.context.view_layer.objects.active = ob
    r = getattr(bpy.ops.object, OPS + "_finalize")(name="LinesTest", uv=True, plate_colors=True)
    fin = [o for o in bpy.data.objects if o.name.startswith("SM_LinesTest")]
    rp = json.loads(fin[0]["qp_export_report"]) if fin and fin[0].get("qp_export_report") else {}
    check(r == {'FINISHED'} and bool(fin) and rp.get("watertight") is True, f"ui: Finalize / Export Prep of the plates: watertight ({len(fin[0].data.polygons) if fin else 0} faces)")
    path = os.path.join(bpy.app.tempdir or "/tmp", "qp_lines_test.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path); bpy.ops.wm.open_mainfile(filepath=path)
    ob = bpy.data.objects["QP_Lines_Pod"]; bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    check(getattr(bpy.ops.object, OPS + "_lines_rebuild")() == {'FINISHED'} and rep_of(ob)['valid'], "ui: saved, reloaded, rebuilt")
    # --- Round Cage Loop: the cage itself is shaped (shape key), so the subdivided outline is truly round
    qcage = sys.modules[QP.__name__ + ".qp_cage"]
    def new_pod(name):
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=1, depth=3); o = bpy.context.active_object; o.name = name
        for v in o.data.vertices: v.co.x *= 1.0 + 0.25 * (v.co.y > 0.5)               # an uneven octagon
        m_ = o.modifiers.new("Subdivision", 'SUBSURF'); m_.levels = 3
        return o
    reset(); pod = new_pod("Pod2")
    capf = next(p.index for p in pod.data.polygons if len(p.vertices) == 8 and p.normal.z > 0.5); nf0 = len(pod.data.polygons)

    def pick_cap(ids):
        for o in bpy.context.selected_objects: o.select_set(False)
        pod.select_set(True); bpy.context.view_layer.objects.active = pod
        if bpy.context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE'); bpy.ops.mesh.select_all(action='DESELECT'); bpy.ops.object.mode_set(mode='OBJECT')
        for p in pod.data.polygons: p.select = p.index in ids
        bpy.ops.object.mode_set(mode='EDIT')
    pick_cap({capf}); r = getattr(bpy.ops.mesh, OPS + "_round_cage")(shape='CIRCLE', hold='OFF'); rr = json.loads(pod["qp_round_report"])[0]
    check(r == {'FINISHED'} and len(pod.data.polygons) == nf0 and rr['after']['off_pct'] > 3.0,
          f"ui: Round Cage Loop without a holding loop on an 8-sided cap: the outline stays {rr['after']['off_pct']:.1f} % off a circle (was {rr['before']['off_pct']:.1f} %)")
    bpy.ops.object.mode_set(mode='OBJECT'); pod = new_pod("Pod3"); base0 = [tuple(v.co) for v in pod.data.vertices]
    pick_cap({capf}); r = getattr(bpy.ops.mesh, OPS + "_round_cage")(shape='CIRCLE'); rr = json.loads(pod["qp_round_report"])[0]
    bm = bmesh.from_edit_mesh(pod.data); region = {f.index for f in bm.faces if f.select}; bpy.ops.object.mode_set(mode='OBJECT')
    kbs = pod.data.shape_keys.key_blocks
    check(r == {'FINISHED'} and rr['holding_faces_added'] == 8 and len(region) == 9 and rr['after']['off_pct'] < 0.3 and rr['after']['out_of_plane'] < 1e-4 and rr['before']['off_pct'] > 5,
          f"ui: Round Cage Loop (holding loop where needed): outline {rr['after']['off_pct']:.3f} % off a circle and planar (was {rr['before']['off_pct']:.1f} %), 8 cage faces added")
    check([k.name for k in kbs] == ["Basis", qcage.KEY_NAME] and kbs[1].value == 1.0 and all((pod.data.vertices[i].co - kbs[0].data[i].co).length < 1e-6 for i in range(len(pod.data.vertices)))
          and max((kbs[1].data[i].co - kbs[0].data[i].co).length for i in rr['loop']) > 0.05 and qcage.surface_folds(pod) == 0, "ui: written to the shape key 'QP Round' only (the Basis is the blocking with its holding loop); the surface does not cut itself")
    pick_cap(region); getattr(bpy.ops.mesh, OPS + "_plate_selection")(level=4); ob2 = bpy.context.active_object; rp = rep_of(ob2)
    d_round = off_round(ob2)
    check(rp['valid'] and rp['repaired'] == 0 and rp['outline']['shape'] == 'CAGE' and d_round < 0.5, f"ui: plate on the rounded cage (Outline as cage): {d_round:.2f} % off a circle, valid, no repair")
    q2 = qu.lines_settings(ob2); q2.rings = 1; q2.ring_step = 0.02; d_ring = off_round(ob2); q2.outline = 'CIRCLE'; rp = rep_of(ob2); d_ring2 = off_round(ob2)
    check(rp['valid'] and d_ring > 2.0 and d_ring2 < d_ring, f"ui: a ring on the old n-gon edge is {d_ring:.1f} % off; with Outline = Circle {d_ring2:.1f} %"
          + (f" (eased to {rp['outline']['eased_to'] * 100:.0f} %)" if rp['outline'].get('eased_to') else ""))
    q2.rings = 0; q2.outline = 'CAGE'
    kbs[1].value = 0.0; out = QP.follow_flush(bpy.context, names={pod.name}); d_block = off_round(ob2); kbs[1].value = 1.0; QP.follow_flush(bpy.context, names={pod.name})
    check(ob2.name in out.get('lines', []) and d_block > 3 * max(d_round, 0.1) and rep_of(ob2)['valid'], f"ui: shape key at 0 gives the blocking back ({d_block:.1f} % off) and the plates follow; back at 1 they are round again")
    # ellipse / superellipse on a plain mesh (no modifier): the cage vertices themselves go onto the shape
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=1, depth=1, location=(4, 0, 0)); pl = bpy.context.active_object
    for v in pl.data.vertices: v.co.x *= 1.6
    capp = [p.index for p in pl.data.polygons if len(p.vertices) == 12 and p.normal.z > 0.5]
    reps, ids, added = qcage.round_with_hold(pl, capp, 'OFF', 0.25, shape='SUPERELLIPSE', exponent=4.0)
    K = pl.data.shape_keys.key_blocks[qcage.KEY_NAME]; lp = reps[0]['loop']; a_, b_ = reps[0]['radius']
    cx = sum(K.data[i].co.x for i in lp) / len(lp); cy = sum(K.data[i].co.y for i in lp) / len(lp)
    dev = max(abs((abs((K.data[i].co.x - cx) / a_) ** 4 + abs((K.data[i].co.y - cy) / b_) ** 4) ** 0.25 - 1) for i in lp)
    check(added == 0 and not reps[0]['limit_fit'] and dev < 1e-4 and abs(a_ - 1.6) < 0.01 and abs(b_ - 1.0) < 0.05, f"ui: plain mesh, Superellipse: the 12 outline vertices lie on it ({dev * 100:.4f} % off), as wide and high as before")
    # a region that cannot be made round without folding the hull is put back
    reset(); bpy.ops.mesh.primitive_torus_add(major_segments=12, minor_segments=6); to = bpy.context.active_object; m = to.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 2
    wrap = [p.index for p in to.data.polygons if p.center.x > 0.2]; nfa = len(to.data.polygons); va = [tuple(v.co) for v in to.data.vertices]
    reps, ids, added = qcage.round_with_hold(to, wrap, 'AUTO', 0.25, shape='CIRCLE')
    okk = all(r.get('failed') for r in reps)
    check(qcage.surface_folds(to) == 0 and (not okk or (len(to.data.polygons) == nfa and all((Vector(va[i]) - to.data.shape_keys.key_blocks[qcage.KEY_NAME].data[i].co).length < 1e-6 for i in range(len(va))))),
          f"ui: half a torus as one region: {'refused and put back as it was' if okk else 'shaped'}; the surface never cuts itself")
    QP.unregister(); QP.register(); check(hasattr(bpy.types.Object, QP.NM.PROP + "_lines"), "ui: unregister / register")


def truth_tests():
    """Export Ground Truth: every file and truth array against what QuadPlate built"""
    import tempfile
    import numpy as np
    tr = sys.modules[QP.__name__ + ".qp_truth"]

    def read_obj(p):
        V, F = [], []
        for ln in open(p):
            if ln.startswith('v '): V.append([float(x) for x in ln.split()[1:4]])
            elif ln.startswith('f '): F.append([int(x) - 1 for x in ln.split()[1:]])
        return np.array(V), F

    def world(ob, P):
        M = np.array(ob.matrix_world); return P @ M[:3, :3].T + M[:3, 3]

    for name, make, mode, sources, angle in (("cube 4x4x4, two belts, a crease, seams", lambda: box(3), 'PLATES', ('qp',), 0.0),
                                              ("monkey head, lines by angle", monkey_head, 'SKIN', (), 35.0)):
        cage = make(); cage.location = (1.0, 2.0, 0.5)
        if cage.modifiers.get("Subdivision") is None: cage.modifiers.new("Subdivision", 'SUBSURF').levels = 2
        n_lines = mark(cage, lambda e: all(abs(v.co.z) < 1e-6 for v in e.verts) or all(abs(v.co.x) < 1e-6 for v in e.verts)) if 'qp' in sources else 0
        bm = bmesh.new(); bm.from_mesh(cage.data); cw = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
        n_cr = n_seam = 0
        if mode == 'PLATES':
            for e in bm.edges:
                if all(abs(abs(v.co.y) - 1) < 1e-6 and abs(abs(v.co.z) - 1) < 1e-6 for v in e.verts): e[cw] = 1.0; n_cr += 1
                if all(abs(v.co.y + 1) < 1e-6 for v in e.verts): e.seam = True; n_seam += 1
        bm.to_mesh(cage.data); bm.free()
        kw = dict(mode=mode, src_qp='qp' in sources, angle=math.radians(angle))
        ob, rep = qu.create_lines(bpy.context, cage, **kw)
        out = tempfile.mkdtemp(prefix="qp_truth_")
        bpy.context.view_layer.objects.active = ob
        r = getattr(bpy.ops.object, OPS + "_export_truth")(directory=out, seed=7)
        e = json.load(open(os.path.join(out, "qp_lines_" + cage.name.lower() + "_s0007.json")))
        t = e['truth']; ld = lambda k: np.load(os.path.join(out, t[k]))
        req = ("id", "family", "seed", "generator_version", "split", "files", "units", "bbox", "params", "truth", "licence", "checks")
        Vc, Fc = read_obj(os.path.join(out, t['cage'])); Vs, Fs = read_obj(os.path.join(out, e['files']['variants']['surface']))
        Vr, Fr = read_obj(os.path.join(out, e['files']['obj']))
        me, _ = lay.realise(cage, 2); cf = np.zeros(len(me.polygons), np.int32); me.attributes['qp_cage_face'].data.foreach_get('value', cf)
        Vq = world(cage, np.array([v.co[:] for v in me.vertices])); bpy.data.meshes.remove(me)
        res = ob.data; reg = np.zeros(len(res.polygons), np.int32); res.attributes['qp_region'].data.foreach_get('value', reg)
        role = np.zeros(len(res.polygons), np.int32); res.attributes['qp_part'].data.foreach_get('value', role)
        scale = float(np.ptp(Vq, axis=0).max())
        fe = ld('feature_edges')
        with bpy.data.libraries.load(os.path.join(out, e['files']['blend'])) as (src, _dst):
            in_blend = set(src.objects) if list(src.collections) == ["QP Ground Truth"] else set()
        check(r == {'FINISHED'} and all(k in e for k in req) and e['licence'] == "CC0-1.0" and e['seed'] == 7 and e['split'] == 'dev'
              and t['levels'] == 2 and t['scheme'] == 'cc' and t['limit_surface'] and e['checks']['valid'] and in_blend == {cage.name, ob.name},
              f"truth, {name}: the manifest, the .blend ({len(in_blend)} objects in its collection) and {sum(str(v).endswith('.npy') for v in t.values())} arrays")
        check(Fc == [list(p.vertices) for p in cage.data.polygons] and np.abs(Vc - world(cage, np.array([v.co[:] for v in cage.data.vertices]))).max() < 1e-6 * scale,
              f"truth, {name}: the cage is the target's cage ({len(Fc)} faces, world space)")
        check(len(Fs) == len(cf) and np.abs(Vs - Vq).max() < 1e-6 * scale and (ld('panels') == cf).all(),
              f"truth, {name}: the surface is the one QuadPlate built on, and panels = qp_cage_face ({len(Fs)} faces)")
        check(len(Fr) == len(res.polygons) and (ld('regions') == reg).all() and (ld('face_roles') == role).all()
              and (('parts' in t) == (mode == 'PLATES')),
              f"truth, {name}: regions and face roles per result face ({len(set(reg.tolist()))} regions); parts only for plates")
        if mode == 'PLATES':
            cr = ld('creases'); se = ld('artist_seams')
            check(len(fe) == n_lines and len(cr) == n_cr and len(se) == n_seam and set(cr[:, 2].tolist()) == {1.0},
                  f"truth, {name}: {len(fe)} line edges, {len(cr)} creases, {len(se)} seams, as marked")
        else:
            check(len(fe) == rep['cage_lines'] and 'artist_seams' not in t,
                  f"truth, {name}: {len(fe)} line edges, as QuadPlate found them by angle")
    reset(); bpy.ops.mesh.primitive_cube_add()
    check(not getattr(bpy.ops.object, OPS + "_export_truth").poll(), "truth: needs a Panel Lines object")


if __name__ == "__main__":
    print(f"QuadPlate {QP.NM.VERSION} Panel Lines tests, Blender {bpy.app.version_string}")
    geometry_tests(); fuzz_tests(); ui_tests(); truth_tests()
    out = os.path.join(ROOT, "tests", "test_lines_results.json")
    with open(out, "w") as fh: json.dump(dict(blender=bpy.app.version_string, addon=QP.NM.VERSION, failed=FAILS, results=RESULTS), fh, indent=1)
    n = len([r for r in RESULTS if 'ok' in r])
    print(f"\n{n - len(FAILS)} of {n} checks passed" + (f"; FAILED: {FAILS}" if FAILS else "") + f"  ->  {out}")
    sys.exit(1 if FAILS else 0)
