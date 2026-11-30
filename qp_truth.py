# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Dan Sandner (https://github.com/sandner-art/quadplate)
"""Export Ground Truth: a Panel Lines object as one entry of a test library of models with known answers.

Writes, into one folder, for an entry id:
  <id>.json            the manifest entry (the test-library manifest: id, family, seed, files, params, truth, checks)
  <id>.obj             the Panel Lines result as shown (world space)
  <id>_surface.obj     the subdivided surface it was built on (the target at the build level, limit surface)
  <id>_cage.obj        the cage: the target as it enters its Subdivision modifier
  <id>.blend           the target and the result, nothing applied, as the collection 'QP Ground Truth' (optional)
  <id>_<field>.npy     one array per truth field:
                         creases        (k, 3) float: cage vertex a, cage vertex b, crease weight
                         feature_edges  (k, 2) int:   cage edges that are panel lines (the object's line sources)
                         artist_seams   (k, 2) int:   cage edges marked as seams (only when there are any)
                         panels         (surface faces,) int: the cage face each surface face comes from
                         regions        (result faces,)  int: qp_region, the region between the lines
                         parts          (result faces,)  int: the same, written for Plates only (each region is a
                                                              plate of its own, a rigid part)
                         face_roles     (result faces,)  int: qp_part: 0 top, 1 rim / wall, 2 bottom / inner skin,
                                                              3 groove floor
The truth paths are relative to the .json. Modifiers after the target's Subdivision modifier are not part of it."""
import json, os, re
import numpy as np
import bpy
from . import naming as NM
from . import qp_lines as ql
from . import qp_surface as surf

FAMILIES = ("organic", "character", "hard_surface_panel", "mechanical", "architectural", "vehicle", "cad_like",
            "scan_like")
SPLITS = ("dev", "test", "stress")
CF_ATTR = "_qp_truth_cf"


class TruthError(Exception):
    pass


def entry_id(text):
    """a manifest id: lower case, digits, '_' and '-' only"""
    s = re.sub(r"[^a-z0-9_\-]+", "_", text.lower()).strip("_")
    return s or "model"


def _evaluated(ob, data=None, mods=None, keep_attrs=True):
    """the evaluated mesh of a temporary copy of ob (ob itself is not touched, so nothing rebuilds): data replaces its
    mesh, mods(copy) may change its modifiers. -> new mesh in ob-local coordinates"""
    tmp = ob.copy(); tmp.parent = None; tmp.matrix_world = ob.matrix_world.copy()
    if data is not None: tmp.data = data
    if mods is not None: mods(tmp)
    bpy.context.scene.collection.objects.link(tmp)
    try:
        dg = bpy.context.evaluated_depsgraph_get(); dg.update()
        return bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), preserve_all_data_layers=keep_attrs, depsgraph=dg)
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True)


def _cage_mods(tmp):
    """switch off the first Subdivision modifier and everything after it"""
    off = False
    for m in tmp.modifiers:
        if m.type == 'SUBSURF': off = True
        if off: m.show_viewport = False


def _surface_mods(sm, level):
    def f(tmp):
        tmp.modifiers.clear()
        if sm is None or level <= 0: return
        m = tmp.modifiers.new("Subdivision", 'SUBSURF')
        for k in ("subdivision_type", "quality", "uv_smooth", "boundary_smooth", "use_creases", "use_custom_normals"):
            if hasattr(sm, k): setattr(m, k, getattr(sm, k))
        m.levels = level; m.render_levels = level
        m.use_limit_surface = True                                  # as QuadPlate builds (qp_layout.realise)
    return f


def _arrays(me, mat):
    nv = len(me.vertices); P = np.empty(nv * 3, np.float64); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3)
    if nv:
        M = np.array(mat, np.float64); P = P @ M[:3, :3].T + M[:3, 3]
    F = [tuple(p.vertices) for p in me.polygons]
    E = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get('vertices', E)
    return P, F, E.reshape(-1, 2).astype(np.int64)


def _buffer(a, n):
    return np.zeros(n, np.int32 if a.data_type in ('INT', 'INT8') else np.float32 if a.data_type == 'FLOAT' else bool)


def _face_int(me, name):
    a = me.attributes.get(name)
    if a is None or a.domain != 'FACE' or a.data_type not in ('INT', 'INT8', 'FLOAT', 'BOOLEAN'): return None
    v = _buffer(a, len(me.polygons))
    if len(v): a.data.foreach_get('value', v)
    return v.astype(np.int64)


def _edge_values(me, name):
    a = me.attributes.get(name)
    if a is None or a.domain != 'EDGE' or not len(me.edges) or a.data_type not in ('FLOAT', 'BOOLEAN', 'INT', 'INT8'):
        return None
    v = _buffer(a, len(me.edges)); a.data.foreach_get('value', v)
    return v.astype(np.float64)


def write_obj(path, P, F, name):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# {NM.ADDON_ID} {NM.VERSION} ground truth\no {name}\n")
        fh.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in P))
        fh.write("".join("f " + " ".join(str(i + 1) for i in f) + "\n" for f in F))


def _checks(P, F):
    r = ql.check(P, F, isect=False)
    edges = {(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])) for f in F for k in range(len(f))}
    return dict(manifold=r['nonmanifold_edges'] == 0 and r['winding_errors'] == 0, watertight=bool(r['watertight']),
                zero_area_faces=int(r['degenerate']), inverted_faces=int(r['flipped']),
                euler=int(len(P) - len(edges) + len(F)), inverted_shells=int(r['inverted_shells']),
                pct_quad=r['pct_quad'], valid=bool(r['valid']), problems=list(r['problems']))


def export_truth(context, ob, folder, model_id="", family="hard_surface_panel", split="dev", seed=0,
                 licence="CC0-1.0", params=None, blend=True):
    """write the ground truth of the Panel Lines object ob into folder. params: extra generator parameters (a
    generator script's own settings) stored with QuadPlate's. -> (path of the .json, the manifest entry)"""
    if ob is None or not ob.get("qp_lines"): raise TruthError("Export Ground Truth: select a Panel Lines object")
    if family not in FAMILIES: raise TruthError(f"Export Ground Truth: family must be one of {', '.join(FAMILIES)}")
    if split not in SPLITS: raise TruthError(f"Export Ground Truth: split must be one of {', '.join(SPLITS)}")
    q = getattr(ob, NM.PROP + "_lines"); tg = bpy.data.objects.get(q.target)
    if tg is None or tg.type != 'MESH': raise TruthError(f"Export Ground Truth: target '{q.target}' not found")
    if ob.get("qp_live_error"): raise TruthError(f"Export Ground Truth: the object has an error: {ob['qp_live_error']}")
    if ob.mode == 'EDIT' or tg.mode == 'EDIT': raise TruthError("Export Ground Truth: leave Edit Mode first")
    mid = entry_id(model_id or f"{ob.name}_s{int(seed):04d}")
    folder = bpy.path.abspath(folder); os.makedirs(folder, exist_ok=True)
    sm = surf.subsurf_mod(tg)
    level = q.level if q.level >= 0 else (sm.levels if sm is not None and sm.show_viewport else 0)
    scheme = 'simple' if sm is not None and sm.subdivision_type == 'SIMPLE' else 'cc'
    sources = tuple(k for k in ql.SOURCES if getattr(q, "src_" + k))

    made = []
    try:
        cage = _evaluated(tg, mods=_cage_mods); made.append(cage)
        if level > 0 and sm is not None:
            cin = cage.copy(); made.append(cin)
            a = cin.attributes.new(CF_ATTR, 'INT', 'FACE')
            a.data.foreach_set('value', np.arange(len(cin.polygons), dtype=np.int32))
            srf = _evaluated(tg, data=cin, mods=_surface_mods(sm, level)); made.append(srf)
            panels = _face_int(srf, CF_ATTR)
        else:
            srf, panels = cage, np.arange(len(cage.polygons), dtype=np.int64)
        res = _evaluated(ob); made.append(res)

        Pc, Fc, Ec = _arrays(cage, tg.matrix_world)
        Ps, Fs, _ = _arrays(srf, tg.matrix_world)
        Pr, Fr, _ = _arrays(res, ob.matrix_world)
        if not Fr: raise TruthError("Export Ground Truth: the Panel Lines result is empty")
        line_idx, _pairs, _picked, _counts = ql.cage_lines(cage, sources, float(np.degrees(q.angle)))
        feature = Ec[sorted(line_idx)] if line_idx else np.zeros((0, 2), np.int64)
        cw = _edge_values(cage, "crease_edge")
        creases = (np.column_stack([Ec[cw > 0], cw[cw > 0]]) if cw is not None and (cw > 0).any()
                   else np.zeros((0, 3)))
        sw = np.array([e.use_seam for e in cage.edges], bool)
        seams = Ec[sw] if sw.any() else np.zeros((0, 2), np.int64)
        roles, regions = _face_int(res, "qp_part"), _face_int(res, "qp_region")
        if roles is None or regions is None: raise TruthError("Export Ground Truth: the result has no qp_part / qp_region")

        def npy(field, arr):
            fn = f"{mid}_{field}.npy"; np.save(os.path.join(folder, fn), arr); return fn
        write_obj(os.path.join(folder, f"{mid}.obj"), Pr, Fr, ob.name)
        write_obj(os.path.join(folder, f"{mid}_surface.obj"), Ps, Fs, tg.name + "_surface")
        write_obj(os.path.join(folder, f"{mid}_cage.obj"), Pc, Fc, tg.name)
        truth = dict(cage=f"{mid}_cage.obj", levels=int(level), scheme=scheme, limit_surface=bool(level > 0 and sm is not None),
                     creases=npy("creases", creases), feature_edges=npy("feature_edges", feature.astype(np.int64)),
                     panels=npy("panels", panels.astype(np.int64)), regions=npy("regions", regions),
                     face_roles=npy("face_roles", roles), panels_mesh="surface", regions_mesh="obj")
        if q.mode == 'PLATES': truth['parts'] = truth['regions']
        if len(seams): truth['artist_seams'] = npy("artist_seams", seams.astype(np.int64))
        files = dict(blend=f"{mid}.blend", obj=f"{mid}.obj", variants=dict(surface=f"{mid}_surface.obj"))
        if blend:
            _write_blend(os.path.join(folder, f"{mid}.blend"), (tg, ob))
        else:
            files['blend'] = ""
        rep = {}
        try: rep = json.loads(ob.get("qp_lines_report", "{}"))
        except Exception: pass
        qp = {k: (getattr(q, k) if not isinstance(getattr(q, k), float) else round(getattr(q, k), 6))
              for k in ('mode', 'level', 'density', 'gap', 'height', 'bevel', 'bevel_segments', 'sink', 'closed', 'support',
                        'depth', 'groove', 'lift', 'shell', 'relax', 'concave_clear', 'on_invalid', 'rings', 'ring_step',
                        'outline', 'roundness', 'picked_only', 'smooth_angle', 'angle')}
        qp['sources'] = list(sources); qp['built_level'] = int(level)
        entry = dict(id=mid, family=family, seed=int(seed), generator_version=f"{NM.ADDON_ID} {NM.VERSION}", split=split,
                     files=files, units="m", bbox=[round(float(x), 6) for x in (*Pr.min(0), *Pr.max(0))],
                     params=dict(quadplate=qp, regions_built=rep.get('regions'), **(params or {})),
                     truth=truth, licence=licence, checks=_checks(Pr, Fr))
        path = os.path.join(folder, f"{mid}.json")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(entry, fh, indent=1)
        return path, entry
    finally:
        for me in made:
            if me.name in bpy.data.meshes and me.users == 0: bpy.data.meshes.remove(me)


def _write_blend(path, objs):
    """the objects (and what they use) in a .blend of their own, nothing applied, as the collection 'QP Ground Truth'
    to append or link. Not as a scene: bpy.data.libraries.write of a Scene crashes Blender 5.2.0 and 5.2.3 (5.2.4 and
    5.3.0 are fine)"""
    c = bpy.data.collections.new("QP Ground Truth")
    try:
        for o in objs: c.objects.link(o)
        bpy.data.libraries.write(path, {c}, fake_user=True, compress=True)
    finally:
        bpy.data.collections.remove(c)
