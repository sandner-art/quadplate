# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Dan Sandner (https://github.com/sandner-art/quadplate)
"""v0.12 Panel Lines: settings, operators and the Sidebar panel around qp_lines (geometry) - marking cage edges as panel
lines, building / rebuilding the plates or the grooved skin, and the validity check of the result."""
import json, math, os, time
import numpy as np
import bpy, bmesh
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from . import naming as NM
from . import qp_lines as ql
from . import qp_layout as lay
from . import qp_surface as surf
from . import qp_diag as diag
from . import qp_cage as qcage
from . import qp_truth as truth

_BUSY = [False]
OUTLINE_ITEMS = [('CAGE', "As Cage", "the lines stay on the cage edges"),
                 ('SMOOTH', "Smooth", "the lines are smoothed along their length (sleek outlines; junctions and ends stay)"),
                 ('CIRCLE', "Circle", "every closed line loop becomes a circle on the surface (wheel covers, exhausts, portholes)"),
                 ('ELLIPSE', "Ellipse", "every closed line loop becomes an ellipse on the surface (cockpits, hatches)")]
_QUIET = [0]
ON_REBUILD = []         # callbacks(ob) after a rebuild (the add-on registers its cache invalidation here)


def lines_settings(ob):
    return getattr(ob, NM.PROP + "_lines")


def _err(e):
    return str(e) if isinstance(e, (ql.LinesError, ValueError)) else f"{type(e).__name__}: {e}"


def _lines_update(self, context):
    if _QUIET[0] or _BUSY[0]: return
    ob = self.id_data
    if not isinstance(ob, bpy.types.Object) or not ob.get("qp_lines"): return
    try:
        rebuild_lines(context, ob)
        if "qp_live_error" in ob: del ob["qp_live_error"]
    except Exception as e:
        ob["qp_live_error"] = _err(e); diag.log('ERROR', _err(e), 'lines', ob)


def _props():
    u = {'update': _lines_update}
    return dict(
        target=StringProperty(name="Target", default="", description="the object whose cage edges are the panel lines", **u),
        mode=EnumProperty(name="Mode", items=[('PLATES', "Plates", "one closed plate per region between the lines (separate shells in one object)"),
                                              ('SKIN', "Skin", "one connected surface with a groove along every line")], default='PLATES', **u),
        src_qp=BoolProperty(name="Marked Lines", default=True, description="edges marked with Mark Lines (edge attribute qp_line)", **u),
        src_seam=BoolProperty(name="Seams", default=False, description="UV seams are panel lines", **u),
        src_sharp=BoolProperty(name="Sharp", default=False, description="edges marked sharp are panel lines", **u),
        src_crease=BoolProperty(name="Creases", default=False, description="creased edges are panel lines", **u),
        src_material=BoolProperty(name="Material Borders", default=False, description="edges between two materials are panel lines", **u),
        src_pick=BoolProperty(name="Picked Region Outline", default=False, description="the outline of the picked faces (Pick Regions / Plate from Faces) is a panel line", **u),
        rings=IntProperty(name="Rings", default=0, min=0, max=12, description="split every built region into this many extra concentric bands, following its outline (wheel covers, exhausts, hatches). "
                          "The bands follow the rows of faces, so a higher Level gives more room", **u),
        ring_step=FloatProperty(name="Ring Step", default=0.0, min=-1.0, max=1.0, unit='LENGTH', precision=4,
                                description="height added per ring towards the middle: above 0 = stepped dome, below 0 = stepped recess (Skin: the middle sinks into the surface)", **u),
        outline=EnumProperty(name="Outline", items=OUTLINE_ITEMS, default='CAGE', **u),
        roundness=FloatProperty(name="Roundness", default=1.0, min=0.0, max=1.0, subtype='FACTOR', description="how far the lines move towards the Outline shape", **u),
        angle=FloatProperty(name="Face Angle", default=0.0, min=0.0, max=math.pi, subtype='ANGLE',
                            description="cage edges whose faces meet at this angle or more are panel lines (0 = off)", **u),
        level=IntProperty(name="Level", default=-1, min=-1, max=6, description="SubD level of the surface to build on (-1: the modifier's viewport level; 0: the cage itself)", **u),
        density=IntProperty(name="Density", default=0, min=0, max=3,
                            description="extra splits of every face into quads without changing the shape (a surface with triangles / n-gons gets one automatically)", **u),
        picked_only=BoolProperty(name="Picked Regions Only", default=False, description="Plates: build only the regions that contain a picked cage face (Pick Regions in Edit Mode)", **u),
        gap=FloatProperty(name="Gap", default=0.004, min=0.0, max=1.0, unit='LENGTH', precision=4, description="width of the gap / groove along a line", **u),
        height=FloatProperty(name="Height", default=0.006, min=0.0001, max=5.0, unit='LENGTH', precision=4, description="Plates: height above the surface", **u),
        bevel=FloatProperty(name="Bevel", default=0.002, min=0.0, max=1.0, unit='LENGTH', precision=4, description="bevel of the top edge", **u),
        bevel_segments=IntProperty(name="Segments", default=1, min=1, max=8, description="Plates: 1 = chamfer, more = round", **u),
        sink=FloatProperty(name="Sink", default=0.001, min=0.0, max=1.0, unit='LENGTH', precision=4, description="Plates: how deep the base goes below the surface", **u),
        closed=BoolProperty(name="Closed Shells", default=True, description="Plates: close every plate with a bottom (watertight solid)", **u),
        support=FloatProperty(name="Support Loop", default=0.0, min=0.0, max=1.0, unit='LENGTH', precision=4,
                              description="extra edge loop at this distance from the top edge: holds the shape under a later Subdivision Surface (0 = none)", **u),
        depth=FloatProperty(name="Depth", default=0.003, min=0.0, max=1.0, unit='LENGTH', precision=4, description="Skin: depth of the groove", **u),
        groove=EnumProperty(name="Groove", items=[('U', "U", "walls and a flat floor"), ('V', "V", "walls meet in the middle")], default='U', **u),
        lift=FloatProperty(name="Lift", default=0.0, min=0.0, max=5.0, unit='LENGTH', precision=4, description="Skin: raise the regions above the surface (embossed plates on one skin)", **u),
        shell=FloatProperty(name="Shell Thickness", default=0.0, min=0.0, max=5.0, unit='LENGTH', precision=4,
                            description="Skin: give the surface a thickness inwards, so the result is a solid shell (0 = none; more than 1.2 x Depth)", **u),
        relax=BoolProperty(name="Relax Border Rows", default=True, description="the two face rows next to a line give way a little, so wider profiles fit", **u),
        concave_clear=BoolProperty(name="Edge Clearance", default=True, description="widen the gap at hard concave / convex lines so neighbouring plates and grooves do not run into each other", **u),
        on_invalid=EnumProperty(name="If Invalid", items=[('SKIP', "Leave Out", "plates / grooves that still fail the check after the automatic repair are left out, so the result is valid"),
                                                          ('KEEP', "Keep and Flag", "keep everything; failing faces get the face attribute qp_bad (Select Problem Faces)")], default='SKIP', **u),
        smooth_angle=FloatProperty(name="Smooth Angle", default=math.radians(35.0), min=0.0, max=math.pi, subtype='ANGLE', description="edges sharper than this are marked sharp", **u),
    )


class QuadPlateLines(bpy.types.PropertyGroup):
    __annotations__ = _props()


_OPT_KEYS = ('mode', 'gap', 'height', 'bevel', 'bevel_segments', 'sink', 'closed', 'support', 'depth', 'groove', 'lift', 'relax',
             'concave_clear', 'on_invalid', 'rings', 'ring_step', 'outline', 'roundness')


def _sources(q):
    return tuple(k for k in ql.SOURCES if getattr(q, "src_" + k))


def rebuild_lines(context, ob):
    """build the mesh of a Panel Lines object from its target and settings; -> report dict (also in ob['qp_lines_report'])"""
    q = lines_settings(ob); t0 = time.perf_counter()
    tg = bpy.data.objects.get(q.target)
    if tg is None or tg.type != 'MESH': raise ql.LinesError(f"Panel Lines: target '{q.target}' not found")
    if tg == ob: raise ql.LinesError("Panel Lines: the target cannot be the result itself")
    _BUSY[0] = True
    try:
        sm = surf.subsurf_mod(tg)
        level = q.level if q.level >= 0 else (sm.levels if sm is not None and sm.show_viewport else 0)
        bm, line, ok, mats, info = ql.surface_from_target(tg, level, _sources(q), math.degrees(q.angle), q.density, q.picked_only, lay.realise)
        try:
            res = ql.build_lines(bm, line, dict({k: getattr(q, k) for k in _OPT_KEYS}, thickness=q.shell), ok, mats)
        finally:
            bm.free()
        me = ob.data
        ql.write_mesh(me, res, math.degrees(q.smooth_angle))
        me.materials.clear()
        for m in tg.data.materials: me.materials.append(m)
        ob.matrix_world = tg.matrix_world.copy()
        rep = dict(res['report']); rep.update(info); rep['target'] = tg.name
        rep['ms'] = round((time.perf_counter() - t0) * 1000, 1)
        ob["qp_lines_target"] = tg.name; ob["qp_lines_report"] = json.dumps(rep)
        for fn in ON_REBUILD:
            try: fn(ob)
            except Exception: pass
        return rep
    finally:
        _BUSY[0] = False


def create_lines(context, target, **kw):
    ob = bpy.data.objects.new(f"QP_Lines_{target.name}", bpy.data.meshes.new("QP_Lines"))
    (target.users_collection[0] if target.users_collection else context.scene.collection).objects.link(ob)
    ob["qp_lines"] = 1; ob["sp_generator"] = NM.ADDON_ID + " " + NM.VERSION
    q = lines_settings(ob)
    _QUIET[0] += 1
    try:
        q.target = target.name
        for k, v in kw.items(): setattr(q, k, v)
    finally:
        _QUIET[0] -= 1
    try:
        rep = rebuild_lines(context, ob)
    except Exception:
        me = ob.data; bpy.data.objects.remove(ob, do_unlink=True)
        if me.users == 0: bpy.data.meshes.remove(me)
        raise
    return ob, rep


def summary(rep):
    """short lines for the Sidebar / operator report"""
    c = rep.get('check', {}); out = []
    out.append(f"{rep.get('regions', 0)} regions, {rep.get('line_edges', 0)} line edges, {c.get('faces', 0)} faces, {c.get('pct_quad', 0)} % quads")
    wt = "watertight" if c.get('watertight') else f"{c.get('boundary_edges', 0)} open edges"
    out.append(("valid: " if rep.get('valid') else "! NOT valid: ") + (wt if rep.get('valid') else "; ".join(c.get('problems', []))))
    if rep.get('rings'): out.append(f"  {rep['rings']} ring(s) per region")
    ol = rep.get('outline') or {}
    if ol.get('shape', 'CAGE') != 'CAGE':
        out.append((f"  outline {ol['shape'].lower()}: {ol.get('moved', 0)} line vertices moved, up to {ol.get('max_move', 0) * 1000:.1f} mm"
                    + (f"; {ol['clamped']} did not arrive" if ol.get('clamped') else "")
                    + (f"; eased to {ol['eased_to'] * 100:.0f} % so that no face folds" if ol.get('eased_to') else "")) if ol.get('moved') else
                   f"! outline {ol['shape'].lower()}: no closed line loop to shape")
    if rep.get('auto_quads'): out.append(f"  {rep.get('src_nonquads')} triangles / n-gons: surface split into quads")
    if rep.get('clamped'): out.append(f"  profile narrowed at {rep['clamped']} corners (faces smaller than the profile)")
    if rep.get('repaired'): out.append(f"  {rep['repaired']} corners pulled back by the repair")
    if rep.get('dropped_regions'): out.append(f"! {rep['dropped_regions']} regions left out (no valid plate)")
    if rep.get('dropped_line_edges'): out.append(f"! {rep['dropped_line_edges']} line edges left out (no valid groove / slit there)")
    if rep.get('ignored_line_edges'): out.append(f"  {rep['ignored_line_edges']} loose line edges ignored")
    if rep.get('src_self_isect'): out.append(f"! the target cuts itself in {rep['src_self_isect']} places")
    return out


# ------------------------------------------------------------------------------------------------ operators
class MESH_OT_qp_lines_mark(bpy.types.Operator):
    """Panel lines on the cage: mark or clear the selected edges, or select the marked ones"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_lines_mark"
    bl_label = "Mark Panel Lines"
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(name="Action", items=[('MARK', "Mark", "the selected edges become panel lines"), ('CLEAR', "Clear", "the selected edges are no panel lines"),
                                               ('SELECT', "Select", "select all marked edges"), ('CLEAR_ALL', "Clear All", "remove every mark")], default='MARK')

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def execute(self, context):
        ob = context.edit_object; bm = bmesh.from_edit_mesh(ob.data)
        l = bm.edges.layers.int.get(ql.LINE_ATTR)
        if l is None:
            if self.action in ('SELECT', 'CLEAR', 'CLEAR_ALL'): self.report({'INFO'}, "no panel lines marked"); return {'CANCELLED'}
            l = bm.edges.layers.int.new(ql.LINE_ATTR)
        n = 0
        if self.action == 'SELECT':
            for e in bm.edges:
                if e[l]: e.select_set(True); n += 1
            bm.select_flush_mode()
        else:
            for e in bm.edges:
                if self.action == 'CLEAR_ALL' or e.select:
                    v = 1 if self.action == 'MARK' else 0
                    if e[l] != v: e[l] = v; n += 1
        bmesh.update_edit_mesh(ob.data)
        tot = sum(1 for e in bm.edges if e[l])
        self.report({'INFO'}, f"{n} edges {'selected' if self.action == 'SELECT' else 'changed'}; {tot} panel line edges on {ob.name}")
        return {'FINISHED'}


class MESH_OT_qp_lines_pick(bpy.types.Operator):
    """Pick the regions to build: the selected cage faces are stored (face attribute qp_line_pick); with
    'Picked Regions Only' a Panel Lines object builds just the regions that contain one of them"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_lines_pick"
    bl_label = "Pick Regions"
    bl_options = {'REGISTER', 'UNDO'}
    clear: BoolProperty(name="Clear", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def execute(self, context):
        ob = context.edit_object; bm = bmesh.from_edit_mesh(ob.data)
        l = bm.faces.layers.int.get(ql.PICK_ATTR) or bm.faces.layers.int.new(ql.PICK_ATTR); n = 0
        for f in bm.faces:
            f[l] = 0 if self.clear else int(f.select); n += f[l]
        bmesh.update_edit_mesh(ob.data)
        self.report({'INFO'}, f"{n} faces picked on {ob.name}")
        return {'FINISHED'}


class OBJECT_OT_qp_lines_add(bpy.types.Operator):
    """Build panels from the panel lines of the active mesh: Plates (one closed plate per region) or Skin (one surface
    with grooves). Works on the subdivided surface or on the plain mesh; live: edit the lines, the cage or the settings"""
    bl_idname = f"object.{NM.OP_PREFIX}_lines_add"
    bl_label = "Build Panel Lines"
    bl_options = {'REGISTER', 'UNDO'}
    mode: EnumProperty(name="Mode", items=[('PLATES', "Plates", ""), ('SKIN', "Skin", "")], default='PLATES')
    src_qp: BoolProperty(name="Marked Lines", default=True)
    src_seam: BoolProperty(name="Seams", default=False)
    src_sharp: BoolProperty(name="Sharp", default=False)
    src_crease: BoolProperty(name="Creases", default=False)
    src_material: BoolProperty(name="Material Borders", default=False)
    angle: FloatProperty(name="Face Angle", default=0.0, min=0.0, max=math.pi, subtype='ANGLE')
    level: IntProperty(name="Level", default=-1, min=-1, max=6)
    picked_only: BoolProperty(name="Selected Regions Only", default=False, description="Plates: only the regions under the selected faces (Edit Mode selection)")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'MESH' and context.mode in ('OBJECT', 'EDIT_MESH')

    def execute(self, context):
        tg = context.active_object
        if tg.get("qp_lines"):
            tg = bpy.data.objects.get(lines_settings(tg).target)
            if tg is None: self.report({'ERROR'}, "Panel Lines: target not found"); return {'CANCELLED'}
        if context.mode == 'EDIT_MESH':
            if self.picked_only:
                bm = bmesh.from_edit_mesh(tg.data); l = bm.faces.layers.int.get(ql.PICK_ATTR) or bm.faces.layers.int.new(ql.PICK_ATTR)
                for f in bm.faces: f[l] = int(f.select)
                bmesh.update_edit_mesh(tg.data)
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            ob, rep = create_lines(context, tg, mode=self.mode, src_qp=self.src_qp, src_seam=self.src_seam, src_sharp=self.src_sharp,
                                   src_crease=self.src_crease, src_material=self.src_material, angle=self.angle, level=self.level,
                                   picked_only=self.picked_only)
        except Exception as e:
            if not isinstance(e, ql.LinesError): diag.exc('lines')
            else: diag.log('ERROR', str(e), self.bl_idname, tg)
            self.report({'ERROR'}, f"Panel Lines: {_err(e)}"); return {'CANCELLED'}
        for o in context.selected_objects: o.select_set(False)
        ob.select_set(True); context.view_layer.objects.active = ob
        ln = summary(rep)
        self.report({'INFO'} if rep.get('valid') and not any(x.startswith("!") for x in ln) else {'WARNING'}, f"{ob.name}: " + " | ".join(ln[:3]))
        return {'FINISHED'}

    def draw(self, context):
        lay_ = self.layout; lay_.use_property_split = True; lay_.use_property_decorate = False
        lay_.prop(self, "mode"); lay_.prop(self, "level")
        c = lay_.column(heading="Lines from")
        for k in ("src_qp", "src_seam", "src_sharp", "src_crease", "src_material"): c.prop(self, k)
        lay_.prop(self, "angle"); lay_.prop(self, "picked_only")


class MESH_OT_qp_plate_selection(bpy.types.Operator):
    """Plate the selected faces: one closed plate (or a grooved skin) over exactly the selected region, whatever its
    shape - n-gon caps, poles, rings of faces. Its outline is the panel line; marked lines inside still divide it.
    Rings adds concentric bands for wheel covers, exhausts and hatches"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_plate_selection"
    bl_label = "Plate from Faces"
    bl_options = {'REGISTER', 'UNDO'}
    mode: EnumProperty(name="Mode", items=[('PLATES', "Plates", "closed plates over the selection"), ('SKIN', "Skin", "the whole surface as one skin, grooved along the selection outline")], default='PLATES')
    level: IntProperty(name="Level", default=-1, min=-1, max=6, description="-1: the modifier's viewport level")
    rings: IntProperty(name="Rings", default=0, min=0, max=12)
    ring_step: FloatProperty(name="Ring Step", default=0.0, min=-1.0, max=1.0, unit='LENGTH', precision=4)
    outline: EnumProperty(name="Outline", items=OUTLINE_ITEMS, default='CAGE')
    use_marked: BoolProperty(name="Marked Lines Too", default=True, description="marked panel lines inside the selection divide it")

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def execute(self, context):
        tg = context.edit_object; bm = bmesh.from_edit_mesh(tg.data)
        n = sum(1 for f in bm.faces if f.select)
        if n == 0: self.report({'ERROR'}, "Plate from Faces: select the faces to plate (Face Select mode)"); return {'CANCELLED'}
        if n == len(bm.faces) and not any(len(e.link_faces) == 1 for e in bm.edges) and self.mode == 'PLATES' and not self.use_marked:
            self.report({'ERROR'}, "Plate from Faces: the whole closed mesh is selected, so there is no outline; select a region"); return {'CANCELLED'}
        l = bm.faces.layers.int.get(ql.PICK_ATTR) or bm.faces.layers.int.new(ql.PICK_ATTR)
        for f in bm.faces: f[l] = int(f.select)
        bmesh.update_edit_mesh(tg.data); bpy.ops.object.mode_set(mode='OBJECT')
        try:
            ob, rep = create_lines(context, tg, mode=self.mode, src_qp=self.use_marked, src_pick=True, level=self.level, picked_only=True,
                                   rings=self.rings, ring_step=self.ring_step, outline=self.outline)
        except Exception as e:
            if not isinstance(e, ql.LinesError): diag.exc('lines')
            else: diag.log('ERROR', str(e), self.bl_idname, tg)
            self.report({'ERROR'}, f"Plate from Faces: {_err(e)}"); return {'CANCELLED'}
        for o in context.selected_objects: o.select_set(False)
        ob.select_set(True); context.view_layer.objects.active = ob
        ln = summary(rep)
        self.report({'INFO'} if rep.get('valid') and not any(x.startswith("!") for x in ln) else {'WARNING'}, f"{ob.name}: " + " | ".join(ln[:3]))
        return {'FINISHED'}


class MESH_OT_qp_round_cage(bpy.types.Operator):
    """Round Cage Loop: shape the cage itself so that the subdivided surface gets a truly round, oval, superelliptic or
    flat outline around the selected faces. Written to the shape key 'QP Round' (the Basis is not changed): its value
    blends between the blocking and the round shape, and everything built on the cage follows"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_round_cage"
    bl_label = "Round Cage Loop"
    bl_options = {'REGISTER', 'UNDO'}
    shape: EnumProperty(name="Shape", items=qcage.SHAPE_ITEMS, default='CIRCLE')
    exponent: FloatProperty(name="Exponent", default=4.0, min=1.2, max=20.0, description="Superellipse: 2 = ellipse, higher = boxier")
    even: BoolProperty(name="Even Spacing", default=True, description="spread the cage vertices at equal steps round the outline (needed for a true circle)")
    planar: BoolProperty(name="Planar", default=True, description="put the outline into its best plane (off: every vertex keeps its height, the outline is round seen along its axis)")
    flat_cap: BoolProperty(name="Flat Cap", default=False, description="also bring the cage vertices inside the outline into its plane")
    fit: BoolProperty(name="Fit the Subdivided Surface", default=True,
                      description="move the cage vertices until the subdivided surface (not the cage polygon) has the shape; off: the cage vertices themselves go onto the shape")
    neighbours: BoolProperty(name="Adjust Neighbours", default=True,
                             description="the cage vertices one edge outside the outline may move a little too; without them the surface between two outline vertices cannot be made round")
    hold: EnumProperty(name="Holding Loop", default='AUTO', items=[
        ('AUTO', "Where Needed", "inset the region once where its outline cannot be steered otherwise: n-gon caps, and regions with no cage vertex inside. This adds cage faces (not part of the shape key)"),
        ('ON', "Always", "always inset the selected faces once first"), ('OFF', "Never", "do not change the cage topology (an n-gon cap then stays about 10 % off the shape)")])
    hold_width: FloatProperty(name="Width", default=0.25, min=0.02, max=0.9, subtype='FACTOR', description="Holding Loop: inset as a fraction of the region size")

    @classmethod
    def poll(cls, context):
        ob = context.edit_object if context.mode == 'EDIT_MESH' else context.active_object
        return ob is not None and ob.type == 'MESH' and context.mode in ('EDIT_MESH', 'OBJECT')

    def execute(self, context):
        was_edit = context.mode == 'EDIT_MESH'
        cage = context.edit_object if was_edit else context.active_object
        if was_edit:
            bm = bmesh.from_edit_mesh(cage.data); ids = [f.index for f in bm.faces if f.select]
            bpy.ops.object.mode_set(mode='OBJECT')
        else:
            ids = [p.index for p in cage.data.polygons if p.select]
        try:
            if not ids: raise qcage.CageError("Round Cage Loop: select the faces whose outline should be shaped (Face Select mode)")
            reps, ids, added = qcage.round_with_hold(cage, ids, self.hold, self.hold_width, shape=self.shape, exponent=self.exponent, even=self.even, planar=self.planar,
                                                     flat_cap=self.flat_cap, fit=self.fit, neighbours=self.neighbours)
        except Exception as e:
            if was_edit: bpy.ops.object.mode_set(mode='EDIT')
            if not isinstance(e, qcage.CageError): diag.exc('round cage')
            self.report({'ERROR'}, _err(e)); return {'CANCELLED'}
        for p in cage.data.polygons: p.select = p.index in set(ids)
        if was_edit: bpy.ops.object.mode_set(mode='EDIT')
        txt = []
        for r in reps:
            if r.get('failed'): txt.append(f"! {r['cage_vertices']} cage vertices: {r['note']}"); continue
            if r['after']: txt.append(f"{r['cage_vertices']} cage vertices: outline {r['after']['off_pct']} % off the {r['shape'].lower()} (was {r['before']['off_pct']} %)")
            else: txt.append(f"{r['cage_vertices']} cage vertices moved onto the {r['shape'].lower()}")
        msg = f"{cage.name}, shape key '{qcage.KEY_NAME}': " + "; ".join(txt) + (f"; holding loop: {added} cage faces added" if added else "")
        notes = [r['note'] for r in reps if r.get('note') and not r.get('failed')]
        if notes: msg += " | " + notes[0]
        bad = any(r.get('failed') for r in reps)
        diag.log('WARNING' if bad or notes else 'INFO', msg, self.bl_idname, cage); self.report({'WARNING'} if bad or notes else {'INFO'}, msg)
        return {'FINISHED'}

    def draw(self, context):
        lay_ = self.layout; lay_.use_property_split = True; lay_.use_property_decorate = False
        lay_.prop(self, "shape")
        if self.shape == 'SUPERELLIPSE': lay_.prop(self, "exponent")
        c = lay_.column(align=True); c.prop(self, "even"); c.prop(self, "planar"); c.prop(self, "flat_cap"); c.prop(self, "fit"); s2 = c.row(); s2.enabled = self.fit; s2.prop(self, "neighbours")
        lay_.prop(self, "hold"); s_ = lay_.row(); s_.enabled = self.hold != 'OFF'; s_.prop(self, "hold_width")


def _round_key(ob):
    me = ob.data if ob is not None and ob.type == 'MESH' else None
    return me.shape_keys.key_blocks.get(qcage.KEY_NAME) if me is not None and me.shape_keys is not None else None


def target_of(ob):
    """the control object (cage) behind a generated object: Panel Lines result, panel, pattern, pipe, work surface, mirror twin, part"""
    seen = 0
    while ob is not None and seen < 8:
        seen += 1
        if ob.get("qp_lines"): return bpy.data.objects.get(lines_settings(ob).target)
        for k in ("qp_work_of", "qp_pipe_target"):
            if ob.get(k) and bpy.data.objects.get(ob[k]) is not None: return bpy.data.objects[ob[k]]
        if ob.get("qp_mirror_of") and bpy.data.objects.get(ob["qp_mirror_of"]) is not None: ob = bpy.data.objects[ob["qp_mirror_of"]]; continue
        q = getattr(ob, NM.PROP, None)
        if q is not None and (getattr(q, 'is_panel', False) or getattr(q, 'kind', '') in ('PATTERN', 'ITEM')) and q.wrap == 'OBJECT' and bpy.data.objects.get(q.wrap_object) is not None:
            return bpy.data.objects[q.wrap_object]
        ob = ob.parent
    return None


RETURN_KEY = "qp_edit_return"


class OBJECT_OT_qp_edit_target(bpy.types.Operator):
    """Edit the control cage: from a generated object (Panel Lines result, panel, pattern, pipe, work surface) go
    straight into Edit Mode on its target; used again in Edit Mode it leaves and selects the generated object.
    With 'Tab Edits the Cage' on, Tab does this on generated objects (elsewhere Tab works as usual)"""
    bl_idname = f"object.{NM.OP_PREFIX}_edit_target"
    bl_label = "Edit Target Cage"
    bl_options = {'REGISTER', 'UNDO'}
    from_key: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode in ('OBJECT', 'EDIT_MESH')

    def _applies(self, context):
        ob = context.active_object
        if ob is None: return None
        if context.mode == 'OBJECT':
            tg = target_of(ob)
            return ('go', tg) if tg is not None and tg.type == 'MESH' and tg.name in context.view_layer.objects else None
        back = bpy.data.objects.get(context.scene.get(RETURN_KEY, "") or "")
        return ('back', back) if back is not None and target_of(back) == ob and back.name in context.view_layer.objects else None

    def invoke(self, context, event):
        if self.from_key and (not getattr(context.window_manager, "qp_tab_target", False) or self._applies(context) is None): return {'PASS_THROUGH'}
        return self.execute(context)

    def execute(self, context):
        what = self._applies(context)
        if what is None:
            self.report({'INFO'}, "Edit Target Cage: the active object has no QuadPlate target"); return {'CANCELLED'}
        kind, other = what; ob = context.active_object
        if kind == 'go':
            context.scene[RETURN_KEY] = ob.name
            other.hide_set(False)
            for o in context.selected_objects: o.select_set(False)
            other.select_set(True); context.view_layer.objects.active = other
            bpy.ops.object.mode_set(mode='EDIT')
            self.report({'INFO'}, f"editing the cage '{other.name}' of '{ob.name}' (use again, or Tab, to go back)")
        else:
            bpy.ops.object.mode_set(mode='OBJECT')
            for o in context.selected_objects: o.select_set(False)
            other.select_set(True); context.view_layer.objects.active = other
            if RETURN_KEY in context.scene: del context.scene[RETURN_KEY]
            if other.get("qp_lines"):
                try: rebuild_lines(context, other)
                except Exception as e: other["qp_live_error"] = _err(e)
        return {'FINISHED'}


_KEYMAPS = []


def _sync_keymap(self=None, context=None):
    """the Tab keymap entries exist only while 'Tab Edits the Cage' is on, so a default install never touches Tab"""
    for km, kmi in _KEYMAPS:
        try: km.keymap_items.remove(kmi)
        except Exception: pass
    _KEYMAPS.clear()
    wm = bpy.context.window_manager
    if wm is None or not getattr(wm, "qp_tab_target", False): return
    kc = wm.keyconfigs.addon
    if kc is None: return
    for km_name in ("Object Mode", "Mesh"):
        km = kc.keymaps.new(name=km_name, space_type='EMPTY')
        kmi = km.keymap_items.new(OBJECT_OT_qp_edit_target.bl_idname, 'TAB', 'PRESS'); kmi.properties.from_key = True
        _KEYMAPS.append((km, kmi))


def register_extra():
    bpy.types.WindowManager.qp_tab_target = BoolProperty(
        name="Tab Edits the Cage", default=False, update=_sync_keymap,
        description="on a QuadPlate-generated object Tab opens its target cage in Edit Mode, and Tab there returns to the generated object. "
                    "Elsewhere Tab works as usual. Off by default; the setting lasts for this Blender session")


def unregister_extra():
    for km, kmi in _KEYMAPS:
        try: km.keymap_items.remove(kmi)
        except Exception: pass
    _KEYMAPS.clear()
    try: del bpy.types.WindowManager.qp_tab_target
    except Exception: pass


class OBJECT_OT_qp_lines_rebuild(bpy.types.Operator):
    """Rebuild the Panel Lines object from its target (after editing the lines or the cage)"""
    bl_idname = f"object.{NM.OP_PREFIX}_lines_rebuild"
    bl_label = "Rebuild Panel Lines"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and bool(ob.get("qp_lines")) and context.mode == 'OBJECT'

    def execute(self, context):
        ob = context.active_object
        try:
            rep = rebuild_lines(context, ob)
            if "qp_live_error" in ob: del ob["qp_live_error"]
        except Exception as e:
            ob["qp_live_error"] = _err(e); diag.log('ERROR', _err(e), self.bl_idname, ob)
            self.report({'ERROR'}, f"Panel Lines: {_err(e)}"); return {'CANCELLED'}
        ln = summary(rep)
        self.report({'INFO'} if rep.get('valid') else {'WARNING'}, f"{ob.name}: " + " | ".join(ln[:3]))
        return {'FINISHED'}


class OBJECT_OT_qp_check_mesh(bpy.types.Operator):
    """Validity check of the active mesh as shown (modifiers applied): quads, degenerate / folded / non-convex faces,
    manifold, winding, closed shells, self-intersections. Optionally selects the problem faces"""
    bl_idname = f"object.{NM.OP_PREFIX}_check_mesh"
    bl_label = "Check Mesh"
    bl_options = {'REGISTER', 'UNDO'}
    select_bad: BoolProperty(name="Select Problem Faces", default=True, description="select the failing faces (visible in Edit Mode; only without generating modifiers)")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'MESH' and context.mode == 'OBJECT'

    def execute(self, context):
        ob = context.active_object; dg = context.evaluated_depsgraph_get()
        r = ql.check_object(ob, dg)
        bad = r.pop('bad_faces', [])
        if self.select_bad and len(ob.data.polygons) == r['faces']:
            sel = np.zeros(len(ob.data.polygons), bool); sel[bad] = True
            ob.data.polygons.foreach_set('select', sel)
            ob.data.edges.foreach_set('select', np.zeros(len(ob.data.edges), bool)); ob.data.vertices.foreach_set('select', np.zeros(len(ob.data.vertices), bool))
            ob.data.update()
        ob["qp_check"] = json.dumps(r)
        msg = (f"{ob.name}: {r['faces']} faces, {r['pct_quad']} % quads, {r['shells']} shells ({r['closed_shells']} closed), "
               f"{r['boundary_edges']} open edges, min angle {r['min_angle_deg']} deg - " + ("valid" if r['valid'] else "NOT valid: " + "; ".join(r['problems'])))
        diag.log('INFO' if r['valid'] else 'WARNING', msg, self.bl_idname, ob)
        self.report({'INFO'} if r['valid'] else {'WARNING'}, msg)
        return {'FINISHED'}


class OBJECT_OT_qp_export_truth(bpy.types.Operator):
    """Write the active Panel Lines object as one entry of a test library with known answers: the result, the
    subdivided surface and the cage as .obj, the .blend, and a .json manifest with the truth (cage, level, lines,
    creases, seams, panels, parts, regions) in .npy files"""
    bl_idname = f"object.{NM.OP_PREFIX}_export_truth"
    bl_label = "Export Ground Truth"
    bl_options = {'REGISTER'}
    directory: StringProperty(name="Folder", subtype='DIR_PATH', default="")
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})
    model_id: StringProperty(name="Entry ID", default="", description="id of the entry and start of its file names (empty: the object name and seed)")
    family: EnumProperty(name="Family", default='hard_surface_panel', items=[(f, f.replace('_', ' ').capitalize(), "") for f in truth.FAMILIES])
    split: EnumProperty(name="Split", default='dev', items=[('dev', "Dev", "tune on it"), ('test', "Test", "report only"), ('stress', "Stress", "stress cases")])
    seed: IntProperty(name="Seed", default=0, min=0, description="the seed the model was generated with (recorded in the manifest)")
    licence: StringProperty(name="Licence", default="CC0-1.0")
    blend: BoolProperty(name="Write .blend", default=True, description="the target and the result with modifiers unapplied, in a .blend of their own")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and bool(ob.get("qp_lines")) and context.mode == 'OBJECT'

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}

    def execute(self, context):
        if not self.directory: self.report({'ERROR'}, "Export Ground Truth: choose a folder"); return {'CANCELLED'}
        try:
            path, e = truth.export_truth(context, context.active_object, self.directory, self.model_id, self.family, self.split,
                                         self.seed, self.licence, blend=self.blend)
        except (truth.TruthError, OSError) as ex:
            self.report({'ERROR'}, str(ex)); return {'CANCELLED'}
        c = e['checks']
        msg = f"Ground truth '{e['id']}' written to {os.path.dirname(path)}"
        if not c['valid']: msg += " - the result is NOT valid: " + "; ".join(c['problems'])[:120]
        diag.log('INFO' if c['valid'] else 'WARNING', msg, self.bl_idname, context.active_object)
        self.report({'INFO'} if c['valid'] else {'WARNING'}, msg)
        return {'FINISHED'}


# ------------------------------------------------------------------------------------------------ panel
class VIEW3D_PT_qp_lines(bpy.types.Panel):
    bl_label = "Panel Lines"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = NM.UI_CATEGORY
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay_ = self.layout; ob = context.active_object
        if context.mode == 'EDIT_MESH':
            c = lay_.column(align=True); r = c.row(align=True)
            r.operator(MESH_OT_qp_lines_mark.bl_idname, text="Mark Lines", icon='EDGESEL').action = 'MARK'
            r.operator(MESH_OT_qp_lines_mark.bl_idname, text="Clear").action = 'CLEAR'
            r = c.row(align=True)
            r.operator(MESH_OT_qp_lines_mark.bl_idname, text="Select Lines", icon='RESTRICT_SELECT_OFF').action = 'SELECT'
            r.operator(MESH_OT_qp_lines_mark.bl_idname, text="Clear All").action = 'CLEAR_ALL'
            r = c.row(align=True)
            r.operator(MESH_OT_qp_lines_pick.bl_idname, text="Pick Regions", icon='FACESEL').clear = False
            r.operator(MESH_OT_qp_lines_pick.bl_idname, text="Unpick").clear = True
            r = lay_.row(align=True); r.scale_y = 1.2
            r.operator(MESH_OT_qp_plate_selection.bl_idname, icon='FACESEL')
            r.operator(OBJECT_OT_qp_lines_add.bl_idname, text="Build Panel Lines", icon='MOD_WIREFRAME')
            lay_.operator(MESH_OT_qp_round_cage.bl_idname, icon='MESH_CIRCLE')
            kb = _round_key(context.edit_object)
            if kb is not None: lay_.prop(kb, "value", text="Round (shape key)", slider=True)
            back = bpy.data.objects.get(context.scene.get(RETURN_KEY, "") or "")
            if back is not None: lay_.operator(OBJECT_OT_qp_edit_target.bl_idname, text=f"Back to {back.name}", icon='LOOP_BACK')
            lay_.prop(context.window_manager, "qp_tab_target")
            lay_.label(text="Plate from Faces: any selection, also n-gon caps", icon='INFO')
            return
        r = lay_.row(align=True); r.scale_y = 1.3
        r.operator(OBJECT_OT_qp_lines_add.bl_idname, icon='MOD_WIREFRAME')
        lay_.operator(OBJECT_OT_qp_check_mesh.bl_idname, icon='CHECKMARK')
        if ob is not None and target_of(ob) is not None:
            r = lay_.row(align=True); r.operator(OBJECT_OT_qp_edit_target.bl_idname, text=f"Edit Cage: {target_of(ob).name}", icon='EDITMODE_HLT')
            r.prop(context.window_manager, "qp_tab_target", text="Tab")
        kb = _round_key(target_of(ob) if ob is not None and target_of(ob) is not None else ob)
        if kb is not None: lay_.prop(kb, "value", text="Cage Round (shape key)", slider=True)
        if ob is not None and ob.get("qp_check") and not ob.get("qp_lines"):
            try: ck = json.loads(ob["qp_check"])
            except Exception: ck = None
            if ck:
                w = lay_.column(align=True); w.scale_y = 0.8; w.alert = not ck.get('valid')
                w.label(text=f"{ob.name}: {ck.get('pct_quad')} % quads, {ck.get('boundary_edges')} open edges", icon='INFO')
                w.label(text="valid" if ck.get('valid') else "; ".join(ck.get('problems', []))[:80], icon='CHECKMARK' if ck.get('valid') else 'ERROR')
        if ob is None or not ob.get("qp_lines"): return
        q = lines_settings(ob)
        b = lay_.box(); b.label(text=f"Panel Lines: {ob.name}", icon='MOD_WIREFRAME')
        c = b.column(); c.use_property_split = True; c.use_property_decorate = False
        c.prop_search(q, "target", bpy.data, "objects", icon='MESH_DATA')
        c.prop(q, "mode"); r = c.row(align=True); r.prop(q, "level"); r.prop(q, "density")
        s = c.column(heading="Lines from", align=True)
        for k in ("src_qp", "src_pick", "src_seam", "src_sharp", "src_crease", "src_material"): s.prop(q, k)
        c.prop(q, "angle")
        r = c.row(align=True); r.prop(q, "rings"); r.prop(q, "ring_step")
        r = c.row(align=True); r.prop(q, "outline"); r.prop(q, "roundness", text="")
        g = c.column(align=True); g.prop(q, "gap")
        if q.mode == 'PLATES':
            g.prop(q, "height"); g.prop(q, "bevel"); g.prop(q, "bevel_segments"); g.prop(q, "sink"); g.prop(q, "support")
            c.prop(q, "closed"); c.prop(q, "picked_only")
        else:
            g.prop(q, "depth"); g.prop(q, "bevel"); g.prop(q, "lift"); g.prop(q, "support"); g.prop(q, "shell"); c.prop(q, "groove")
        c.prop(q, "on_invalid"); c.prop(q, "relax"); c.prop(q, "concave_clear"); c.prop(q, "smooth_angle")
        r = b.row(align=True)
        r.operator(OBJECT_OT_qp_lines_rebuild.bl_idname, icon='FILE_REFRESH')
        r.operator(OBJECT_OT_qp_export_truth.bl_idname, text="Ground Truth", icon='EXPORT')
        if ob.get("qp_live_error"):
            e = b.column(); e.alert = True; e.label(text=str(ob["qp_live_error"])[:90], icon='CANCEL')
        try: rep = json.loads(ob.get("qp_lines_report", "{}"))
        except Exception: rep = {}
        if rep:
            w = b.column(align=True); w.scale_y = 0.8
            for ln in summary(rep):
                rr = w.row(); rr.alert = ln.startswith("!"); rr.label(text=ln.lstrip("! ")[:90], icon='ERROR' if ln.startswith("!") else 'INFO')
            w.label(text=f"level {rep.get('level')}, {rep.get('ms', 0):.0f} ms", icon='SORTTIME')


classes = (QuadPlateLines, MESH_OT_qp_lines_mark, MESH_OT_qp_lines_pick, OBJECT_OT_qp_lines_add, MESH_OT_qp_plate_selection, MESH_OT_qp_round_cage, OBJECT_OT_qp_edit_target, OBJECT_OT_qp_lines_rebuild,
           OBJECT_OT_qp_check_mesh, OBJECT_OT_qp_export_truth, VIEW3D_PT_qp_lines)
