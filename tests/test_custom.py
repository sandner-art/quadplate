# SPDX-License-Identifier: GPL-3.0-or-later
"""Custom Mesh type tests and the conform experiment (0.12). Run headless from the repository root:

    blender -b --factory-startup --python tests/test_custom.py
    python tests/test_custom.py                # with the 'bpy' module from PyPI

Part 1 (experiment): one source (stepped plate 0.4 x 0.3 m with four bolts as loose parts) on 8 targets, in Rigid,
Full Conform and Rigid Selection, with the seats Skirt / Sunk / Centre; closed and open-bottom sources. Measured per
build: validity, edge stretch of the conforming part, bolt roundness / flatness / tilt, gap and embed.
Part 2: vertex-group blend, Fit, Density, triangles, patterns, Fill Selection, mirror, follow (target and source),
flat placement, live settings, errors, Finalize.
Results: tests/test_custom_results.json. Exit code 1 when a check fails."""
import sys, os, json, math, importlib.util

import bpy, bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def addon():
    for name, mod in list(sys.modules.items()):
        if name.split('.')[-1] == "quadplate" and hasattr(mod, "follow_flush"): return mod
    spec = importlib.util.spec_from_file_location("quadplate", os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    mod = importlib.util.module_from_spec(spec); sys.modules["quadplate"] = mod; spec.loader.exec_module(mod)
    return mod


QP = addon()
qc = sys.modules[QP.__name__ + ".qp_custom"]; ql = sys.modules[QP.__name__ + ".qp_lines"]
OPS = QP.NM.OP_PREFIX
BOLTS = ((-0.15, -0.1), (0.15, -0.1), (0.15, 0.1), (-0.15, 0.1))
RESULTS = []; FAILS = []; ROWS = []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Object, QP.NM.PROP + "_lines"): QP.register()


def check(cond, name):
    print(("ok   " if cond else "FAIL ") + name); RESULTS.append(dict(name=name, ok=bool(cond)))
    if not cond: FAILS.append(name)


def make_source(name="PlateSrc", bolts=True, open_bolts=False, group=False, W=0.4, H=0.3, th=0.012, open_plate=False, tris=False):
    """stepped plate (8 x 6 quads on top, raised middle) with four bolts (12-sided, quad caps) as loose parts"""
    bm = bmesh.new(); nx, ny = 8, 6

    def grid(z, flip):
        vs = [[bm.verts.new((-W / 2 + W * i / nx, -H / 2 + H * j / ny, z)) for j in range(ny + 1)] for i in range(nx + 1)]
        for i in range(nx):
            for j in range(ny):
                q = (vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]); bm.faces.new(q[::-1] if flip else q)
        return vs
    top = grid(th, False)
    ring_t = [top[i][0] for i in range(nx + 1)] + [top[nx][j] for j in range(1, ny + 1)] + [top[i][ny] for i in range(nx - 1, -1, -1)] + [top[0][j] for j in range(ny - 1, 0, -1)]
    if open_plate: ring_b = [bm.verts.new((v.co.x, v.co.y, 0.0)) for v in ring_t]
    else:
        bot = grid(0.0, True)
        ring_b = [bot[i][0] for i in range(nx + 1)] + [bot[nx][j] for j in range(1, ny + 1)] + [bot[i][ny] for i in range(nx - 1, -1, -1)] + [bot[0][j] for j in range(ny - 1, 0, -1)]
    n = len(ring_t)
    for i in range(n): bm.faces.new((ring_b[i], ring_b[(i + 1) % n], ring_t[(i + 1) % n], ring_t[i]))
    for i in range(2, nx - 1):
        for j in range(2, ny - 1): top[i][j].co.z += 0.006
    if bolts:
        for bx, by in BOLTS:
            k = 12; rad = 0.014; z0 = th; z1 = th + 0.012
            lo = [bm.verts.new((bx + rad * math.cos(2 * math.pi * a / k), by + rad * math.sin(2 * math.pi * a / k), z0)) for a in range(k)]
            hi = [bm.verts.new((bx + rad * math.cos(2 * math.pi * a / k), by + rad * math.sin(2 * math.pi * a / k), z1)) for a in range(k)]
            for a in range(k): bm.faces.new((lo[a], lo[(a + 1) % k], hi[(a + 1) % k], hi[a]))

            def cap(ring, z, flip):
                c = bm.verts.new((bx, by, z))
                for a in range(0, k, 2):
                    q = (c, ring[a], ring[a + 1], ring[(a + 2) % k]); bm.faces.new(q[::-1] if flip else q)
            cap(hi, z1, False)
            if not open_bolts: cap(lo, z0, True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if tris: bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if f.calc_center_median().x < 0])
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); ob.location = (5, 0, 0)
    if group:
        vg = ob.vertex_groups.new(name="qp_rigid")
        for v in me.vertices:
            if v.co.z > th + 0.003: vg.add([v.index], 1.0, 'REPLACE')                                   # the raised step: rigid
            elif abs(v.co.z - th) < 1e-6 and abs(v.co.x) < 0.151 and abs(v.co.y) < 0.101: vg.add([v.index], 0.4, 'REPLACE')   # one ring blends
    return ob


def _split_long(o):
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 0.5], cuts=39); bm.to_mesh(o.data); bm.free()


def target(kind):
    if kind == 'flat': bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=2)
    elif kind.startswith('cylinder'):
        R = float(kind.split()[1]); bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=R, depth=2.0, location=(0, 0, -R), rotation=(math.pi / 2, 0, 0), end_fill_type='NOTHING')
        _split_long(bpy.context.active_object)
    elif kind.startswith('sphere'):
        R = float(kind.split()[1]); bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=R, location=(0, 0, -R))
    elif kind == 'saddle':
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=80, y_subdivisions=80, size=1.6); o = bpy.context.active_object
        for v in o.data.vertices: v.co.z = 0.8 * (v.co.x ** 2 - v.co.y ** 2)
        o.data.update()
    elif kind.startswith('concave'):
        R = float(kind.split()[1]); bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=R, depth=2.0, location=(0, 0, R), rotation=(math.pi / 2, 0, 0), end_fill_type='NOTHING')
        o = bpy.context.active_object; _split_long(o); o.data.flip_normals(); o.data.update()
    elif kind == 'SubD shoulder':
        bpy.ops.mesh.primitive_cube_add(size=1.4, location=(0, 0, -0.7)); o = bpy.context.active_object
        m = o.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 3
    o = bpy.context.active_object; o.name = "T_" + kind.replace(" ", "_"); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for p in o.data.polygons: p.use_smooth = True
    return o


def place(src, tg, conform, seat='SKIRT', point=(0, 0, 0), **kw):
    for o in bpy.context.selected_objects: o.select_set(False)
    tg.select_set(True); bpy.context.view_layer.objects.active = tg
    getattr(bpy.ops.mesh, OPS + "_add")(preset='CUSTOM', wrap='OBJECT', wrap_object=tg.name, panel_type='CUSTOM', custom_source=src.name, custom_conform=conform,
                                        custom_seat=seat, place_mode='POINT', place_point=point, align='WORLD_X', surf_level=3, **kw)
    return bpy.context.active_object


def info_of(ob): return json.loads(ob["qp_type"])


def world(ob): return np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])


def measure(ob, src, tg):
    info = info_of(ob); W = world(ob); S = np.array([tuple(v.co) for v in src.data.vertices])
    dg = bpy.context.evaluated_depsgraph_get(); tree = BVHTree.FromObject(tg.evaluated_get(dg), dg); tmw = tg.matrix_world; inv = tmw.inverted()

    def height(p, off=0.0):
        loc, nr, fi, d = tree.find_nearest(inv @ Vector(p)); nr = np.array(tmw.to_3x3() @ nr); nr /= np.linalg.norm(nr)
        return float((np.asarray(p) - np.array(tmw @ loc)) @ nr) - off, nr
    out = dict(valid=info['valid'], pct_quad=info['check']['pct_quad'], faces=info['faces'], problems=info['check']['problems'],
               stretch_mean=(info['stretch'] or {}).get('mean_pct'), stretch_max=(info['stretch'] or {}).get('max_pct'),
               gap_before=round(info['max_gap'] * 1000, 2), embed_before=round(info['max_embed'] * 1000, 2), skirt_quads=info['skirt_quads'],
               base_dropped=info['base_dropped'], ms=info['ms'])
    rounds = []; tilts = []; planes = []
    for bx, by in BOLTS:                   # the 12 corners of each bolt's top ring
        idx = np.flatnonzero((np.abs(S[:, 2] - 0.024) < 1e-5) & (np.abs(np.hypot(S[:, 0] - bx, S[:, 1] - by) - 0.014) < 1e-4))
        if len(idx) != 12: continue
        Q = W[idx]; c = Q.mean(0); n = np.linalg.svd(Q - c)[2][2]
        rad = np.linalg.norm(Q - c, axis=1); rounds.append((rad.max() - rad.min()) / rad.mean() * 100); planes.append(float(np.abs((Q - c) @ n).max()) * 1000)
        tilts.append(math.degrees(math.acos(min(1.0, abs(float(n @ height(c)[1]))))))
    if rounds: out.update(bolt_out_of_round_pct=round(max(rounds), 2), bolt_top_warp_mm=round(max(planes), 3), bolt_tilt_deg=round(max(tilts), 1))
    hs = [height(W[i])[0] for i in np.flatnonzero(np.abs(S[:, 2]) < 1e-6)]
    out.update(base_low_mm=round(min(hs) * 1000, 2), base_high_mm=round(max(hs) * 1000, 2))
    return out


def experiment():
    kinds = ('flat', 'cylinder 2.0', 'cylinder 0.6', 'cylinder 0.3', 'sphere 0.5', 'saddle', 'concave 0.6', 'SubD shoulder')
    combos = (('RIGID', 'SKIRT'), ('RIGID', 'SUNK'), ('RIGID', 'CENTRE'), ('CONFORM', '-'), ('MIXED', 'SKIRT'), ('MIXED', 'SUNK'), ('MIXED', 'CENTRE'))
    for variant, skw in (("closed", {}), ("open bottom", dict(open_plate=True, open_bolts=True))):
        for kind in kinds:
            for conform, seat in combos:
                if variant == "open bottom" and seat not in ('SKIRT', '-'): continue
                reset(); src = make_source(**skw); tg = target(kind)
                try:
                    ob = place(src, tg, conform, 'SKIRT' if seat == '-' else seat, point=(0.45, 0, 0.0) if kind == 'SubD shoulder' else (0, 0, 0)); m = measure(ob, src, tg)
                except Exception as e:
                    FAILS.append(f"experiment {variant} {kind} {conform} {seat}"); print(f"FAIL {variant} {kind} {conform} {seat}: {e}"); continue
                m.update(source=variant, target=kind, conform=conform, seat=seat); ROWS.append(m)
                f = lambda v, n=2: "    - " if v is None else f"{v:6.{n}f}"
                print(f"{'ok  ' if m['valid'] else 'INV '} {variant:11s} {kind:13s} {conform:7s} {seat:6s} quads {m['pct_quad']:5.1f} % stretch {f(m['stretch_mean'])} / {f(m['stretch_max'])} % | bolts: out of round "
                      f"{f(m.get('bolt_out_of_round_pct'))} %, warp {f(m.get('bolt_top_warp_mm'), 3)} mm, tilt {f(m.get('bolt_tilt_deg'), 1)} deg | before seat: gap {m['gap_before']:6.2f} embed {m['embed_before']:6.2f} mm | "
                      f"base {m['base_low_mm']:7.2f} .. {m['base_high_mm']:6.2f} mm | skirt {m['skirt_quads']} dropped {m['base_dropped']} {m['problems'] or ''}")
    n = len(ROWS); v = sum(r['valid'] for r in ROWS); q = sum(r['pct_quad'] == 100.0 for r in ROWS)
    check(n == 80 and v == n and q == n, f"experiment: {v} of {n} builds valid, {q} all quads")
    mx = [r for r in ROWS if r['conform'] == 'MIXED']
    check(max(r['bolt_out_of_round_pct'] for r in mx) < 0.01 and max(r['bolt_top_warp_mm'] for r in mx) < 0.001, "Rigid Selection: bolts stay round and flat on every target")
    check(max(r['bolt_tilt_deg'] for r in mx if r['target'] != 'SubD shoulder') < 1.5, "Rigid Selection: bolts stand on the local surface normal (under 1.5 deg)")
    sk = [r for r in ROWS if r['seat'] == 'SKIRT' and r['source'] == 'closed' and r['target'] != 'SubD shoulder']
    check(all(-1.3 < r['base_low_mm'] and r['base_high_mm'] < 0.0 for r in sk), "Skirt (closed bottom): the whole base ends 0.6 - 1.2 mm under the surface, no gap")
    su = [r for r in ROWS if r['seat'] == 'SUNK' and r['conform'] == 'RIGID' and r['target'] != 'SubD shoulder']
    check(all(r['base_high_mm'] < 0.0 for r in su), "Sunk (rigid): no base vertex above the surface")


def feature_tests():
    # --- vertex group: the raised step stays flat, the plate rim conforms, one ring blends
    reset(); src = make_source(bolts=False, group=True); tg = target('cylinder 0.6')
    ob = place(src, tg, 'MIXED'); i = info_of(ob); W = world(ob); S = np.array([tuple(v.co) for v in src.data.vertices])
    step = np.flatnonzero(S[:, 2] > 0.015); Q = W[step]; c = Q.mean(0); n = np.linalg.svd(Q - c)[2][2]
    d0 = np.linalg.norm(S[step][:, None, :] - S[step][None, :, :], axis=2); d1 = np.linalg.norm(Q[:, None, :] - Q[None, :, :], axis=2)
    check(i['valid'] and i['rigid_from'] == 'vertex group' and i['blend_islands'] == 1 and i['rigid_shells'] == 0 and float(np.abs((Q - c) @ n).max()) < 1e-6 and float(np.abs(d1 - d0).max()) < 1e-6,
          f"vertex group: the weighted step keeps its exact shape (warp {float(np.abs((Q - c) @ n).max()) * 1000:.4f} mm), rest conforms, valid")
    ob2 = place(src, tg, 'CONFORM', point=(0, 0.5, 0)); Q2 = world(ob2)[step]; c2 = Q2.mean(0); n2 = np.linalg.svd(Q2 - c2)[2][2]
    check(float(np.abs((Q2 - c2) @ n2).max()) > 1e-3, f"  for comparison Full Conform bends the same step by {float(np.abs((Q2 - c2) @ n2).max()) * 1000:.2f} mm")
    r = None
    try: place(make_source(name="NoGroup", bolts=False), tg, 'MIXED', custom_rigid_from='GROUP', point=(0, -0.5, 0))
    except RuntimeError as e: r = str(e)
    check(r is not None and "vertex group" in r, "Rigid From = Vertex Group without the group: refused with a message")
    # --- fit, density, triangles
    reset(); src = make_source(); tg = target('sphere 0.5')
    ob = place(src, tg, 'MIXED', custom_fit='FIT', width=0.2, height=0.3); i = info_of(ob); W = world(ob)
    S = np.array([tuple(v.co) for v in src.data.vertices]); idx = np.flatnonzero((np.abs(S[:, 2] - 0.024) < 1e-5) & (np.abs(np.hypot(S[:, 0] + 0.15, S[:, 1] + 0.1) - 0.014) < 1e-4))
    rad = np.linalg.norm(W[idx] - W[idx].mean(0), axis=1)
    check(i['valid'] and i['size'] == [0.2, 0.3] and abs(rad.mean() - 0.007) < 1e-5 and (rad.max() - rad.min()) < 1e-6, "Fit to 0.2 x 0.3 m (0.5 x in X only): footprint fitted, bolts scaled evenly and still round")
    for d_, nf in ((1, 880), (2, 3520)):
        ob = place(src, tg, 'MIXED', custom_density=d_, point=(0, 0.01 * d_, 0)); i = info_of(ob)
        check(i['valid'] and i['faces'] == nf and i['check']['pct_quad'] == 100.0, f"Density {d_}: {i['faces']} faces, all quads, valid (max stretch {i['stretch']['max_pct']} %)")
    srct = make_source(name="TriSrc", tris=True)
    ob = place(srct, tg, 'MIXED', point=(0, 0.3, 0)); i = info_of(ob)
    check(i['check']['pct_quad'] < 100.0 and any("Density 1" in w for w in i['warnings']), f"source with triangles: kept ({i['check']['pct_quad']} % quads) and reported")
    ob = place(srct, tg, 'MIXED', custom_density=1, point=(0, -0.3, 0)); i = info_of(ob)
    check(i['check']['pct_quad'] == 100.0 and i['valid'], "  the same source at Density 1: all quads, valid")
    # --- UVs, materials and sharp edges are carried over
    reset(); src = make_source(); src.data.uv_layers.new(name="UVMap"); src.data.materials.append(bpy.data.materials.new("PlateMat")); src.data.materials.append(bpy.data.materials.new("BoltMat"))
    for p in src.data.polygons: p.material_index = 1 if p.center.z > 0.0125 and abs(abs(p.center.x) - 0.15) < 0.02 else 0
    tg = target('cylinder 0.6'); ob = place(src, tg, 'MIXED')
    check(len(ob.data.uv_layers) == 1 and [m.name for m in ob.data.materials] == ["PlateMat", "BoltMat"] and sum(p.material_index for p in ob.data.polygons) == sum(p.material_index for p in src.data.polygons),
          "UV map, material slots and face materials are carried over")
    # --- live settings on the placed object, rigid frame, sink
    q = QP.qp(ob); n0 = len(ob.name); name = ob.name
    q.custom_conform = 'RIGID'; ob = bpy.context.active_object if bpy.data.objects.get(name) is None else bpy.data.objects[name]; i = info_of(ob)
    check(i['conform'] == 'RIGID' and i['valid'], "live: Conform -> Rigid rebuilds the panel")
    q = QP.qp(ob); q.custom_seat = 'SUNK'; ob = bpy.data.objects.get(ob.name) or bpy.context.active_object; check(info_of(ob)['seat'] == 'SUNK', "live: Seat -> Sunk")
    q = QP.qp(ob); q.custom_conform = 'MIXED'; q.custom_frame = 'PANEL'; ob = bpy.data.objects.get(ob.name) or bpy.context.active_object; i = info_of(ob)
    check(i['valid'] and i['max_gap'] > 0.005, f"live: Rigid Frame -> Panel Anchor (bolts keep the anchor's direction: {i['max_gap'] * 1000:.1f} mm gap before the seat)")
    # --- follow: target edit and source edit
    q = QP.qp(ob); q.custom_frame = 'ISLAND'; q.custom_seat = 'SKIRT'; ob = bpy.data.objects.get(ob.name) or bpy.context.active_object
    z0 = world(ob)[:, 2].max()
    for v in tg.data.vertices: v.co.z -= 0.1
    tg.data.update(); out = QP.follow_flush(bpy.context, names={tg.name}); ob = bpy.data.objects.get(out['rebuilt'][0]) if out.get('rebuilt') else ob
    check(bool(out.get('rebuilt')) and abs(world(ob)[:, 2].max() - (z0 - 0.1)) < 1e-3, "Follow Targets: the panel follows a target edit")
    check(src.name in QP.followed_targets(), "the source object is followed too")
    tops = [v.index for v in src.data.vertices if v.co.z > 0.02]; zb = world(ob)[tops, 2].mean()
    for i_ in tops: src.data.vertices[i_].co.z += 0.02          # taller bolts in the source
    src.data.update(); out = QP.follow_flush(bpy.context, names={src.name}); ob = bpy.data.objects.get(out['rebuilt'][0]) if out.get('rebuilt') else ob
    hb = world(ob)[tops, 2].mean() - zb
    check(bool(out.get('rebuilt')) and 0.018 < hb < 0.0201 and info_of(ob)['valid'], f"editing the source rebuilds the panel (bolt tops {hb * 1000:.1f} mm higher)")
    # --- mirror
    q = QP.qp(ob); q.mirror_y = True
    mir = [o for o in bpy.data.objects if o.get("qp_mirror_of")]
    check(len(mir) == 1 and len(mir[0].data.polygons) == len(bpy.data.objects[mir[0]["qp_mirror_of"]].data.polygons), "mirror twin of a custom panel")
    # --- pattern from the placed panel, Fill Selection from the Sidebar settings
    reset(); src = make_source(W=0.2, H=0.15, bolts=False); tg = target('sphere 0.5'); src.scale = (0.5, 0.5, 0.5)
    ob = place(src, tg, 'MIXED'); i = info_of(ob)
    check(i['valid'] and i['size'] == [0.1, 0.075], "object scale of the source is applied (0.5 x)")
    for o in bpy.context.selected_objects: o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    r = getattr(bpy.ops.object, OPS + "_pattern_add")(); ctrl = bpy.context.active_object
    items = QP.pattern_items(ctrl) if hasattr(QP, "pattern_items") else []
    ok_ = [info_of(o) for o in items if o.get("qp_type")]
    check(r == {'FINISHED'} and len(ok_) >= 2 and all(x['type'] == 'CUSTOM' and x['valid'] for x in ok_), f"pattern of custom panels: {len(ok_)} instances, all valid")
    reset(); src = make_source(); bpy.ops.mesh.primitive_cube_add(size=2); cube = bpy.context.active_object; m = cube.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 3
    s = QP.qp(bpy.context.scene)
    with QP.quiet():
        s.wrap = 'OBJECT'; s.wrap_object = cube.name; s.panel_type = 'CUSTOM'; s.custom_source = src.name; s.custom_conform = 'MIXED'; s.custom_fit = 'FIT'; s.custom_density = 2
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE'); bpy.ops.mesh.select_all(action='DESELECT'); bpy.ops.object.mode_set(mode='OBJECT')
    for p in cube.data.polygons: p.select = p.index in (0, 5)
    bpy.ops.object.mode_set(mode='EDIT')
    try: r = getattr(bpy.ops.mesh, OPS + "_fill_selection")(); err = ""
    except RuntimeError as e: r = None; err = str(e)
    if bpy.context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    cus = [o for o in bpy.data.objects if o.get("qp_type") and info_of(o).get('type') == 'CUSTOM']
    check(r == {'FINISHED'} and len(cus) == 2 and all(info_of(o)['valid'] and info_of(o)['fit'] == 'FIT' for o in cus), f"Fill Selection: one fitted custom panel per selected cage face ({len(cus)}, {info_of(cus[0])['size'][0]:.2f} m wide, Density 2) {err[:120]}")
    with QP.quiet(): s.custom_density = 0
    for o in cus: o.select_set(False)
    q = QP.qp(cus[0]); i0 = info_of(cus[0])
    # (at Density 0 the same 1.13 m panels have 14 cm faces on this curvature and fail the check: this is reported)
    reset(); src = make_source(); bpy.ops.mesh.primitive_cube_add(size=2); cube = bpy.context.active_object; m = cube.modifiers.new("Subdivision", 'SUBSURF'); m.levels = 3
    ob = place(src, cube, 'MIXED', custom_fit='FIT', width=1.13, height=1.13, point=(0, 0, 1)); i = info_of(ob)
    check((not i['valid']) and any("raise Density" in w for w in i['warnings']) and "qp_bad" in ob.data.attributes, "a coarse source stretched over strong curvature is reported NOT valid with a hint (Density), faces flagged")
    # --- flat placement (no target), errors
    reset(); src = make_source()
    bpy.context.scene.cursor.location = (1, 2, 0.5)
    getattr(bpy.ops.mesh, OPS + "_add")(preset='CUSTOM', wrap='NONE', panel_type='CUSTOM', custom_source=src.name, place_cursor=True); ob = bpy.context.active_object; i = info_of(ob); W = world(ob)
    check(i['valid'] and abs(W[:, 0].mean() - 1.0) < 0.01 and abs(W[:, 2].min() - 0.499) < 1e-4 and len(ob.data.polygons) == len(src.data.polygons), "no target: the source is placed as modelled at the 3D cursor")
    for label, kw in (("no source", dict(custom_source="")), ("missing source", dict(custom_source="Nope"))):
        r = None; n_before = len(bpy.data.objects)
        try: getattr(bpy.ops.mesh, OPS + "_add")(preset='CUSTOM', wrap='NONE', panel_type='CUSTOM', **kw)
        except RuntimeError as e: r = str(e)
        check(r is not None and "Source" in r and len(bpy.data.objects) == n_before, f"{label}: refused with a message, nothing left behind")
    # --- Finalize takes it; unregister / register
    tg = target('sphere 0.5'); ob = place(src, tg, 'MIXED')
    for o in bpy.context.selected_objects: o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    r = getattr(bpy.ops.object, OPS + "_finalize")(name="CustomTest", uv=False); fin = [o for o in bpy.data.objects if o.name.startswith("SM_CustomTest")]
    check(r == {'FINISHED'} and bool(fin) and len(fin[0].data.polygons) > 0, "Finalize / Export Prep accepts a custom panel")
    QP.unregister(); QP.register(); check('CUSTOM' in sys.modules[QP.__name__ + ".qp_types"].TYPES, "unregister / register")


if __name__ == "__main__":
    reset()
    print(f"QuadPlate {QP.NM.VERSION} Custom Mesh tests, Blender {bpy.app.version_string}")
    experiment(); feature_tests()
    out = os.path.join(ROOT, "tests", "test_custom_results.json")
    with open(out, "w") as fh: json.dump(dict(blender=bpy.app.version_string, addon=QP.NM.VERSION, failed=FAILS, checks=RESULTS, experiment=ROWS), fh, indent=1)
    n = len(RESULTS)
    print(f"\n{n - len([f for f in FAILS if not f.startswith('experiment ')])} of {n} checks passed" + (f"; FAILED: {FAILS}" if FAILS else "") + f"  ->  {out}")
    sys.exit(1 if FAILS else 0)
