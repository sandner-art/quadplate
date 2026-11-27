# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Dan Sandner (https://github.com/sandner-art/quadplate)
"""QuadPlate (formerly Quad Panel Generator; public names in naming.py) - Blender extension UI around panel_core.

Add > Mesh > QuadPlate         operator with a full Adjust Last Operation (F9) panel
Edit Mode: Mesh > QuadPlate from Selection   (v0.2) Raised / Inset panel built on a 4-sided quad-grid face selection
View3D > Sidebar > QuadPlate   scene settings + 'Add' / 'From Selection' + 'Topology check'; v0.6 'Hull Workflow'; when a
                               generated panel is active: its stored settings (v0.4: Live Update rebuilds on every
                               change), 'Rebuild', bolt placement report
"""
import math, json, time, traceback
import numpy as np
from contextlib import contextmanager
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty,
                       PointerProperty)
from mathutils import Vector, Matrix
from . import panel_core as core
from . import panel_patch as patch
from . import naming as NM
from . import qp_surface as surf
from . import qp_layout as lay
from . import qp_types as qtypes
from . import qp_forms as qforms
from . import qp_pipes as qpipes
from . import qp_export as qexport
from . import qp_diag as diag
from . import qp_lines_ui as qlines
from . import qp_custom as qcustom

VERSION = NM.VERSION


def qp(x):
    """the add-on's settings PropertyGroup on an Object / Scene (attribute name kept in naming.PROP)"""
    return getattr(x, NM.PROP)


def qpp(x):
    """pattern settings on a controller object"""
    return getattr(x, NM.PROP_PATTERN)

# ------------------------------------------------------------------ enums
_PRESET_ITEMS = ([(k, k, "reference-sheet preset " + k) for k in core.PRESETS] +
                 [(k, k, "profile/outline preset " + k) for k in core.PRESETS_V2] +
                 [('CUSTOM', "Custom", "keep the current settings")])
_SHAPES = [('rect', "Rect", "rectangle with round/chamfer/sharp corners"), ('octagon', "Octagon", "chamfered octagon"),
           ('round', "Round", "round hatch (4k ring points)"), ('poly', "Convex Outline", "arbitrary convex polygon outline")]
_CORNER = [('round', "Round", ""), ('chamfer', "Chamfer", ""), ('sharp', "Sharp", "")]
_OUTLINES = [(k, k.replace('-', ' ').title(), "outline preset") for k in core.POLY_PRESETS] + \
            [('CUSTOM', "Custom Points", "x,y;x,y;... in metres (convex, any winding)")]
_PROF_MODE = [('STEPS', "Steps", "classic inset/extrude steps (steps, step width, depth, dir)"),
              ('PRESET', "Preset", "named bevel/step profile"), ('CUSTOM', "Custom", "d,z;d,z@r;... string"),
              ('CURVE', "Curve", "sample a curve object (x = inset, y = height)")]
_PROF_PRESETS = [(k, k, "") for k in ("chamfer45", "lip", "groove", "fillet", "stepped-slant", "compound")]
_EDGE = [('game', "Game", "Bevel (harden normals) + Weighted Normal modifiers"),
         ('subd', "SubD support loops", "real support loops for a SubD cage"),
         ('crease', "Crease", "edge creases on hard rings"), ('none', "None", "")]
_WRAP = [('NONE', "None (flat)", ""), ('CYLINDER', "Cylinder", "analytic: panel X around a cylinder (axis Y)"),
         ('SPHERE', "Sphere", "analytic azimuthal-equidistant map"),
         ('ELLIPSOID', "Ellipsoid", "generated ellipsoid target, ray projection"),
         ('OBJECT', "Surface (Object)", "place on a mesh object's evaluated surface (SubD kept live): projection, alignment, mirror, follow")]
_EXTRAS = ("keypad", "gauge", "vent", "label", "hub", "clamps", "braces")


# ------------------------------------------------------------------ v0.4 live update
_QUIET = [0]          # > 0 while settings are written programmatically (copy / preset): no live rebuilds
_BUSY = [False]       # a live rebuild is running (recursion guard)
_PENDING = set()      # panel names whose live rebuild waits for Object Mode


@contextmanager
def quiet():
    _QUIET[0] += 1
    try: yield
    finally: _QUIET[0] -= 1


def _live_update(self, context):
    """property update callback of the per-object settings: rebuild that panel right away."""
    if _QUIET[0] or _BUSY[0]: return
    ob = getattr(self, "id_data", None)
    if isinstance(ob, bpy.types.Object) and getattr(self, "kind", '') == 'PATTERN' and not self.is_panel:
        scn = context.scene if context and context.scene else bpy.context.scene
        if scn is not None and qp(scn).live_update: _run_pattern_live(ob)
        return
    if not isinstance(ob, bpy.types.Object) or not getattr(self, "is_panel", False): return
    if self.kind == 'ITEM': ob["qp_override"] = 1
    scn = context.scene if context and context.scene else bpy.context.scene
    if scn is None or not qp(scn).live_update: return
    if self.kind == 'STRIP': return
    if (context.mode if context else bpy.context.mode) != 'OBJECT':
        _PENDING.add(ob.name); ob["qp_live_pending"] = 1; return
    live_rebuild(context or bpy.context, ob)


def _vl_objs(context=None):
    """view-layer objects without stale (None) entries: right after objects are removed Blender can hand out None
    from view_layer.objects until the layer is synced"""
    vl = (context or bpy.context).view_layer
    try: vl.update()
    except Exception: pass
    return [o for o in vl.objects if o is not None]


def live_rebuild(context, ob):
    _BUSY[0] = True
    t0 = time.perf_counter()
    try:
        vl = bpy.context.view_layer
        act = vl.objects.active.name if vl.objects.active else None
        sel = {o.name for o in _vl_objs() if o.select_get()}
        ok, msg = rebuild_panel(bpy.context, ob, fast=True)
        if ok and qp(bpy.context.scene).stack_follow: cascade_from(bpy.context, [ob.name])
        vl = bpy.context.view_layer
        for o in _vl_objs():
            o.select_set(o.name in sel)
        if act and act in vl.objects: vl.objects.active = vl.objects[act]
        ob["qp_live_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if "qp_live_pending" in ob: del ob["qp_live_pending"]
        _PENDING.discard(ob.name)
        print(NM.LOG + f" live update {ob.name}: {'ok' if ok else 'FAILED'} in {ob['qp_live_ms']} ms" + ("" if ok else " - " + msg))
    finally:
        _BUSY[0] = False


def _pending_timer():
    if not _PENDING: return None
    ctx = bpy.context
    if ctx.mode != 'OBJECT': return 0.5
    for nm in list(_PENDING):
        ob = bpy.data.objects.get(nm); _PENDING.discard(nm)
        if ob is not None and qp(ob).is_panel:
            try:
                live_rebuild(ctx, ob)
                bpy.ops.ed.undo_push(message=f"{NM.UI_LABEL} live update")
            except Exception:
                diag.exc('live')
    return None


@bpy.app.handlers.persistent
def _depsgraph_post(scene, depsgraph):
    if _PENDING and bpy.context.mode == 'OBJECT' and not bpy.app.timers.is_registered(_pending_timer):
        bpy.app.timers.register(_pending_timer, first_interval=0.1)
    try: _follow_note(scene, depsgraph)
    except Exception: diag.exc('live')


def _preset_update(self, context):
    if self.preset != 'CUSTOM':
        with quiet():
            apply_preset(self, self.preset)
        _live_update(self, context)


def _props(op):
    """Property definitions shared by the operator (op=True: SKIP_SAVE so each run starts from its preset) and the
    scene settings group used by the sidebar."""
    o = {'SKIP_SAVE'} if op else set()
    u = {} if op else {'update': _live_update}         # v0.4: per-object settings rebuild live
    F = lambda **kw: FloatProperty(options=o, **{**u, **kw})
    I = lambda **kw: IntProperty(options=o, **{**u, **kw})
    Bo = lambda **kw: BoolProperty(options=o, **{**u, **kw})
    St = lambda **kw: StringProperty(options=o, **{**u, **kw})
    E = lambda **kw: EnumProperty(options=o, **{**u, **kw})
    d = dict(
        preset=E(name="Preset", items=_PRESET_ITEMS, default='A1' if op else 'CUSTOM', update=_preset_update,
                 description="load a preset (A1..D3 reference sheet, V1..V9 profile/outline variants); then tweak"),
        shape=E(name="Shape", items=_SHAPES, default='rect'),
        corner=E(name="Corner Style", items=_CORNER, default='round'),
        outline_preset=E(name="Outline", items=_OUTLINES, default='pentagon'),
        outline_points=St(name="Points", default="-0.5,-0.4;0.5,-0.4;0.45,0.4;-0.45,0.4",
                          description="convex polygon x,y;x,y;... in metres"),
        corners=St(name="Corners", default="", description="per corner: r0.08 | c0.05x2 | s, comma separated, or one value for all"),
        width=F(name="Width", default=1.0, min=0.05, max=50, unit='LENGTH'),
        height=F(name="Height", default=1.0, min=0.05, max=50, unit='LENGTH'),
        thickness=F(name="Thickness", default=0.06, min=0.001, max=5, unit='LENGTH'),
        auto_radius=Bo(name="Auto Radius", default=True, description="default corner radius for the shape"),
        radius=F(name="Corner Radius", default=0.1, min=0.0, max=10, unit='LENGTH'),
        corner_segments=I(name="Corner Segments", default=4, min=0, max=32),
        grid=F(name="Grid", default=0.1, min=0.01, max=2, unit='LENGTH', description="target quad size on straight sides"),
        profile_mode=E(name="Profile", items=_PROF_MODE, default='STEPS'),
        profile_preset=E(name="Profile Preset", items=_PROF_PRESETS, default='chamfer45'),
        profile_string=St(name="Profile Points", default="0,0.05;0.03,0.08;0.1,0.08;0.12,0.06",
                          description="d,z;d,z@r;...  d = inset, z = height, @r = fillet radius"),
        profile_curve=St(name="Profile Curve", default="", description="curve object: x = inset, y = height"),
        steps=I(name="Steps", default=2, min=0, max=12),
        step_width=F(name="Step Width", default=0.07, min=0.001, max=5, unit='LENGTH'),
        step_depth=F(name="Step Depth", default=0.025, min=0.0, max=5, unit='LENGTH'),
        step_dir=St(name="Step Dir", default="oi", description="o(ut)/i(n) per level, cycled, e.g. oii"),
        step_widths=St(name="Step Widths", default="", description="optional per-level widths, comma list (overrides Step Width)"),
        step_depths=St(name="Step Depths", default="", description="optional per-level depths, comma list"),
        step_divs=St(name="Step Divisions", default="", description="edge loops per step ledge: one number for all steps or a comma list "
                     "per step (1 = none, 3 = the ledge split into 3 equal bands)"),
        metric_offsets=Bo(name="Constant Offsets", default=False, description="keep every rim, margin, blend and step ledge at its "
                          "true width measured on the target surface (otherwise widths stretch with the conform on curved / "
                          "uneven targets)"),
        bolts=I(name="Bolts", default=0, min=0, max=64),
        pipes=I(name="Pipes", default=0, min=0, max=12),
        pipe_dir=E(name="Pipe Dir", items=[('h', "Horizontal", ""), ('v', "Vertical", "")], default='h'),
        hinge=Bo(name="Hinge", default=False),
        latches=I(name="Latches", default=0, min=0, max=12),
        ribs=I(name="Ribs", default=0, min=0, max=24),
        rib_mode=E(name="Rib Mode", items=[('top', "Top", ""), ('sides', "Sides", "")], default='top'),
        cables=I(name="Cables", default=0, min=0, max=12),
        edge=E(name="Edge", items=_EDGE, default='game'),
        support=F(name="Support", default=0.004, min=0.0005, max=0.1, unit='LENGTH', description="support loop / bevel width"),
        subd=I(name="SubD Level", default=0, min=0, max=4),
        seed=I(name="Seed", default=0, min=0),
        wrap=E(name="Wrap", items=_WRAP, default='NONE'),
        wrap_radius=F(name="Radius", default=1.0, unit='LENGTH', description="cylinder/sphere radius (negative = concave side)"),
        ellipsoid=FloatVectorProperty(name="Ellipsoid", default=(1.6, 1.1, 0.8), size=3, min=0.05, options=o, subtype='XYZ'),
        wrap_object=St(name="Target", default="", description="mesh to wrap onto; empty = the active object at first run"),
        wrap_axis=FloatVectorProperty(name="Axis", default=(1, 0, 0), size=3, options=o, subtype='XYZ',
                                      description="world direction the panel's X follows on the target"),
        wrap_grid=F(name="Wrap Grid", default=0.0, min=0.0, max=1.0, unit='LENGTH', description="0 = auto densify"),
        wrap_show=Bo(name="Show Cylinder/Sphere", default=True, description="add a context mesh for analytic wraps"),
        place_cursor=Bo(name="At 3D Cursor", default=True,
                        description="flat/analytic: place at the cursor; object wrap: anchor at the surface point nearest the cursor"),
        parent_parts=Bo(name="Parent Parts to Body", default=True),
        strip=St(name="Strip", default="", description="optional: comma list of presets laid along the target (ellipsoid/object wrap)"),
        strip_spacing=F(name="Strip Spacing", default=1.1, min=0.05, unit='LENGTH'),
        # v0.2: panel on selection
        sel_mode=E(name="Mode", items=[('RAISED', "Raised", "closed panel built on top of the selected faces"),
                                       ('INSET', "Inset", "panel cut into the surface, stitched to the selection's border loop")],
                   default='RAISED'),
        margin=F(name="Margin", default=0.03, min=0.0, max=10, unit='LENGTH',
                 description="gap between the selection border and the panel outline (Inset: the flat skirt, >= 5 mm)"),
        inset_depth=F(name="Inset Depth", default=0.03, min=0.0, max=5, unit='LENGTH', description="Inset: depth of the recess wall"),
        boundary_match=E(name="Match", items=[('AUTO', "Auto", "exact point match when the outline keeps its corners, else a transition strip"),
                                              ('EXACT', "Exact", "resample the outline to the border's point count (refuses if a corner would be cut)"),
                                              ('TRANSITION', "Transition", "keep the panel's own density, add a transition strip (adds poles)")],
                         default='AUTO'),
        follow=E(name="Follow", items=[('SMOOTH', "Smooth", "Phong-smoothed patch through the selected vertices (curved blockouts)"),
                                       ('FACES', "Faces", "exactly the selected faces (bilinear)")], default='SMOOTH'),
        patch_rotate=I(name="Rotate 90", default=0, min=0, max=3, description="rotate the panel on the patch in 90 degree steps"),
        back_sink=F(name="Back Sink", default=0.001, min=0.0, max=0.1, unit='LENGTH', description="Raised: sink the back face under the surface (avoids z-fighting)"),
        join_base=Bo(name="Join to Base", default=False,
                     description="bake into the base mesh (Inset: weld onto the border loop). Joined panels can no longer be rebuilt"),
        ignore_limits=Bo(name="Ignore Limits", default=False, description="build even if height/depth exceeds 0.5 x the local radius"),
        rigid_bolts=Bo(name="Rigid Bolts", default=True,
                       description="bolts keep their exact shape: placed on the surface normal + panel tangent and sunk flush (instead of bent)"),
        mark_flagged=Bo(name="Mark Flagged", default=True, description="colour flagged bolts red (object colour + object-linked material)"),
        tol_edge=F(name="Edge Clearance", default=0.004, min=0.0, max=1, unit='LENGTH', description="min distance bolt rim -> step edge"),
        tol_float=F(name="Float Tol", default=0.0005, min=0.0, max=1, unit='LENGTH', description="max gap under a bolt base"),
        tol_embed=F(name="Embed Tol", default=0.004, min=0.0, max=1, unit='LENGTH', description="max depth a bolt base may sink in"),
        # v0.3: transition strip
        margin_auto=Bo(name="Auto Margin", default=True,
                       description="Inset transition: widen the skirt (up to 20 % of the panel) when a deeper strip gives cleaner template quads"),
        strip_smooth=Bo(name="Smooth Strip", default=True, description="angle-optimise the transition strip's middle vertices"),
        # v0.3: top surface shaping (height field; topology unchanged)
        slant_mode=E(name="Slant", items=[('NONE', "None", "flat top"), ('ANGLE', "Angle", "tilt by an angle"),
                                          ('DROP', "Drop", "lower one side by a height difference")], default='NONE'),
        slant_angle=F(name="Slant Angle", default=5.0, min=-45.0, max=45.0, description="degrees; the low side drops by tan(angle) x panel extent"),
        slant_drop=F(name="Slant Drop", default=0.02, min=-2.0, max=2.0, unit='LENGTH', description="height difference high side -> low side"),
        slant_side=E(name="Low Side", items=[('X+', "+X", ""), ('X-', "-X", ""), ('Y+', "+Y", ""), ('Y-', "-Y", ""),
                                             ('CUSTOM', "Angle", "direction in degrees (0 = +X)")], default='X+'),
        slant_dir=F(name="Low Side Dir", default=0.0, min=-360.0, max=360.0, description="degrees in panel space, 0 = +X, 90 = +Y"),
        curve=E(name="Curve", items=[('NONE', "None", ""), ('BEND', "Bend", "cylindrical: circular arc across the axis"),
                                     ('DOME', "Dome", "spherical cap"), ('WAVE', "Wave / S", "sine across the axis; 2 waves = an S")],
                default='NONE'),
        curve_amount=F(name="Amount", default=0.03, min=-2.0, max=2.0, unit='LENGTH',
                       description="rise of the middle over the edges (negative = concave)"),
        curve_axis=E(name="Axis", items=[('X', "X", "bend axis along panel X (height varies with Y)"),
                                         ('Y', "Y", "bend axis along panel Y (height varies with X)")], default='X'),
        curve_waves=I(name="Waves", default=2, min=1, max=12, description="half-waves across the panel (1 = hump, 2 = S)"),
        # v0.4: blend to base (stitched selection panels), fade-out, character line
        blend=E(name="Blend to Base", items=[('G0', "G0 (sharp)", "position only: the classic wall (v0.3 behaviour)"),
                                             ('G1', "G1 (tangent)", "tangent-continuous blend: cubic Bezier profile, no crease at the base or the top"),
                                             ('G2', "G2 (curvature)", "curvature-continuous blend: quintic Bezier profile, zero curvature at both ends (smooth highlights)")],
                default='G0', description="how the panel's outer ring meets the base surface (Raised + G1/G2 is stitched into the border like an Inset)"),
        blend_width=F(name="Blend Width", default=0.06, min=0.004, max=2.0, unit='LENGTH', description="horizontal width of the blend from the outline to the panel top"),
        blend_tension=F(name="Tension", default=0.6, min=0.05, max=1.0, description="how far the blend keeps the base / top tangent (low = near chamfer, high = full S)"),
        blend_rings=I(name="Blend Rings", default=0, min=0, max=64, description="edge rings across the blend (0 = auto: 12 for G1, 16 for G2)"),
        char_line=Bo(name="Character Line", default=False, description="crisp highlight edge at the top of the blend (creased / sharp; the base side stays G1/G2)"),
        char_angle=F(name="Line Angle", default=20.0, min=2.0, max=60.0, description="degrees between the blend and the top at the character line"),
        fade=E(name="Fade", items=[('NONE', "None", ""), ('X+', "Out to +X", ""), ('X-', "Out to -X", ""), ('Y+', "Out to +Y", ""),
                                   ('Y-', "Out to -Y", ""), ('X', "Both X ends", ""), ('Y', "Both Y ends", "")],
               default='NONE', description="feature height tapers smoothly (quintic) along panel X/Y, like a swage line fading into a body panel (needs Blend G1/G2)"),
        fade_length=F(name="Fade Length", default=0.6, min=0.01, max=1.0, subtype='FACTOR', description="fraction of the panel extent over which the height fades"),
        fade_to=F(name="Fade To", default=0.0, min=0.0, max=1.0, subtype='FACTOR', description="remaining height fraction at the faded end"),
        shape_grid=F(name="Shape Grid", default=0.0, min=0.0, max=1.0, unit='LENGTH',
                     description="max quad size for the shaped top (0 = auto: 0.12 x curve radius, 1/8 wave)"),
        # v0.6: surface placement on a target object (Wrap = Surface / Object)
        surf_level=I(name="Eval Level", default=4, min=-1, max=6,
                     description="SubD level the target is evaluated at for wrapping (the modifier stays live, nothing is applied). "
                                 "-1 = the modifier's viewport level. 4 = recommended (0.8 mm max deviation from the limit surface on the test hull)"),
        surf_smooth=Bo(name="Smooth Facets", default=True, description="Phong-interpolate between evaluated vertices (halves the facet error)"),
        surf_limit=Bo(name="Limit Surface", default=True, description="evaluate with 'Use Limit Surface' (vertices on the SubD limit surface)"),
        uv_map=St(name="UV Map", default="", description="UV map for UV placement / alignment (empty = active render UV map)"),
        proj_mode=E(name="Projection", items=[('NORMAL', "Normal", "orthographic along the surface normal at the anchor (surface-closest frame)"),
                                              ('CLOSEST', "Closest Point", "each point goes to the nearest surface point"),
                                              ('AXIS', "Axis", "planar projection along a world axis"),
                                              ('VIEW', "View", "planar projection along the stored view direction"),
                                              ('DIRECTION', "Object Direction", "planar projection along an object's -Z (e.g. an Empty)"),
                                              ('CYLINDER', "Cylinder", "cylindrical: rays toward an axis (target local axis or an object's Z); arc length kept around the axis"),
                                              ('SPHERE', "Sphere", "spherical: rays toward a centre (object origin or target centre)")],
                    default='NORMAL'),
        proj_axis=E(name="Axis", items=[('X', "+X", ""), ('Y', "+Y", ""), ('Z', "+Z", ""), ('-X', "-X", ""), ('-Y', "-Y", ""), ('-Z', "-Z", "")],
                    default='-Z', description="ray direction (the sign is flipped automatically to hit the visible side)"),
        proj_vector=FloatVectorProperty(name="View Dir", default=(0, 0, -1), size=3, options=o, subtype='DIRECTION', **u),
        proj_object=St(name="Proj Object", default="", description="Empty/object: Direction = its -Z, Cylinder = its Z axis, Sphere = its origin"),
        proj_cyl_axis=E(name="Cyl Axis", items=[('X', "X", ""), ('Y', "Y", ""), ('Z', "Z", "")], default='Y',
                        description="Cylinder without object: the target's local axis through its origin"),
        align=E(name="Align", items=[('WORLD_X', "World X", ""), ('WORLD_Y', "World Y", ""), ('WORLD_Z', "World Z", ""),
                                     ('LOCAL_X', "Target X", ""), ('LOCAL_Y', "Target Y", ""), ('LOCAL_Z', "Target Z", ""),
                                     ('CAGE_S', "Cage Edge Flow", "along the SubD cage face's first edge direction (edge-loop flow)"),
                                     ('CAGE_T', "Cage Edge Flow 2", "across: the cage face's second direction"),
                                     ('UV_U', "UV U", ""), ('UV_V', "UV V", ""), ('CUSTOM', "Custom (Axis)", "the Axis vector below")],
                default='WORLD_Y', description="panel +X follows this direction (projected into the tangent plane)"),
        rotation=F(name="Rotation", default=0.0, min=-360, max=360, description="degrees about the surface normal"),
        slide_u=F(name="Slide X", default=0.0, min=-50, max=50, unit='LENGTH', description="move along the surface (panel X), surface distance"),
        slide_v=F(name="Slide Y", default=0.0, min=-50, max=50, unit='LENGTH', description="move along the surface (panel Y), surface distance"),
        panel_scale=F(name="Scale", default=1.0, min=0.05, max=20.0, description="scales width and height"),
        place_mode=E(name="Place", items=[('CURSOR', "3D Cursor", "anchor at the surface point nearest the 3D cursor (stored as a cage position)"),
                                          ('PARAM', "Cage Position", "cage face + s, t: follows cage edits"),
                                          ('UV', "UV", "UV coordinates on the target"),
                                          ('POINT', "Point", "nearest surface point to a world position")], default='CURSOR'),
        place_face=I(name="Cage Face", default=-1, min=-1),
        place_s=F(name="S", default=0.5, min=0.0, max=1.0), place_t=F(name="T", default=0.5, min=0.0, max=1.0),
        place_u=F(name="U", default=0.5), place_v=F(name="V", default=0.5),
        place_point=FloatVectorProperty(name="Point", default=(0, 0, 0), size=3, options=o, subtype='XYZ', unit='LENGTH', **u),
        mirror_x=Bo(name="X", default=False, description="live mirror twin across the target's local YZ plane"),
        mirror_y=Bo(name="Y", default=False, description="live mirror twin across the target's local XZ plane"),
        mirror_z=Bo(name="Z", default=False, description="live mirror twin across the target's local XY plane"),
        follow_target=Bo(name="Follow Target", default=True, description="rebuild when the target (cage) changes"),
        # v0.7: panel types, other side, strict axis
        panel_type=E(name="Type", items=qtypes.type_items(), default='PANEL',
                     description="Panel = closed rim; Open Panel = chosen sides without rim (strips that weld); Band = around an axis"),
        open_left=Bo(name="L", default=False, description="open -X side (no rim)"),
        open_right=Bo(name="R", default=False, description="open +X side (no rim)"),
        open_bottom=Bo(name="B", default=False, description="open -Y side (no rim)"),
        open_top=Bo(name="T", default=False, description="open +Y side (no rim)"),
        seg_count=I(name="Segments", default=1, min=1, max=128, description="panels chained along X (Gap 0: welded through open ends)"),
        seg_gap=F(name="Gap", default=0.0, min=0.0, max=10.0, unit='LENGTH', description="surface gap between segments (0 = one welded strip)"),
        band_angle=F(name="Angle", default=360.0, min=1.0, max=360.0, description="band: degrees around the axis (360 = closed ring with a welded seam)"),
        surf_side=E(name="Side", items=[('OUTSIDE', "Outside", "on the side the surface normal points to"),
                                        ('INSIDE', "Inside", "from the other side: normal reversed, rays from behind (the panel is mirrored so it reads correctly from that side)")],
                    default='OUTSIDE'),
        surf_offset=F(name="Offset", default=0.0, min=-2.0, max=2.0, unit='LENGTH', description="shift along the (side) normal; negative sinks the panel into the surface"),
        proj_strict=Bo(name="Strict Direction", default=False,
                       description="Axis: use the axis sign as given (-Z = from above, +Z = from below): the anchor moves to the first surface hit along the axis"),
        # v0.8: form types (qp_forms), exact chaining, mirror mode
        form_shape=E(name="Form", items=qforms.FORM_SHAPES, default='ELLIPSOID'),
        form_height=F(name="Form Height", default=0.08, min=0.001, max=10.0, unit='LENGTH', description="bump height along the surface normal"),
        form_exponent=F(name="Exponent", default=4.0, min=1.2, max=20.0, description="superellipse exponent (2 = ellipse, higher = boxier); also rounded-rect tubes / pods"),
        form_blend=E(name="Blend", items=[('G0', "G0", "no blend (the shape meets the surface at its natural angle)"),
                                          ('G1', "G1", "tangent-continuous blend into the surface"),
                                          ('G2', "G2", "curvature-continuous blend into the surface")], default='G2'),
        form_blend_width=F(name="Blend Width", default=0.35, min=0.02, max=1.0, subtype='FACTOR', description="fraction of the radius used by the blend"),
        form_closed=Bo(name="Closed", default=True, description="skirt + bottom cap below the surface: a watertight shell"),
        form_sink=F(name="Sink", default=0.004, min=0.0, max=1.0, unit='LENGTH', description="depth of the closing skirt below the surface"),
        form_edge_sink=F(name="Edge Sink", default=0.001, min=0.0, max=0.1, unit='LENGTH', precision=4,
                         description="v0.9: lower the blend rim by this much (ramped over the blend) so the form rises out of the surface along a clean intersection instead of lying on it (no z-fighting). 0 = old behaviour"),
        tube_shape=E(name="Section", items=[('ROUND', "Round / Oval", "ellipse (Width x Height)"), ('RRECT', "Rounded Rect", "superellipse (Exponent)")], default='ROUND'),
        tube_wall=F(name="Wall", default=0.012, min=0.001, max=1.0, unit='LENGTH'),
        tube_length=F(name="Length", default=0.12, min=0.005, max=20.0, unit='LENGTH', description="how far the tube stands out of the surface"),
        tube_flange=F(name="Foot Fillet", default=0.02, min=0.0, max=1.0, unit='LENGTH', description="radius of the filleted foot blending into the surface (0 = none)"),
        tube_sink=F(name="Sink", default=0.005, min=-1.0, max=1.0, unit='LENGTH', description="foot below the surface (closes the shell)"),
        tube_lip=E(name="Lip", items=[('ROLLED', "Rolled", "rounded (torus) lip"), ('FLAT', "Flat", "flat cut end")], default='ROLLED'),
        tube_lip_r=F(name="Lip Radius", default=0.01, min=0.0005, max=1.0, unit='LENGTH', description="rolled lip radius (>= half the wall)"),
        tube_depth=F(name="Inner Depth", default=0.06, min=0.0, max=20.0, unit='LENGTH'),
        tube_rings=I(name="Inner Rings", default=2, min=0, max=8, description="stepped rings of the inner disc"),
        tube_ring_h=F(name="Ring Step", default=0.006, min=0.0, max=1.0, unit='LENGTH'),
        tube_boss=F(name="Centre Boss", default=0.004, min=0.0, max=1.0, unit='LENGTH'),
        tube_tilt=F(name="Tilt", default=0.0, min=-80.0, max=80.0, description="degrees about the panel X (aim the tube)"),
        tube_align=E(name="Aim", items=[('NORMAL', "Surface Normal", "the tube stands on the surface normal (plus Tilt)"),
                                        ('AXIS', "World Axis", "aim the tube along a world direction (exhausts parallel to the body axis)")],
                     default='NORMAL'),
        tube_axis=FloatVectorProperty(name="Aim Axis", default=(0.0, -1.0, 0.0), size=3, subtype='XYZ', options=o, **u,
                                      description="world direction of the tube when Aim = World Axis (bent up to 80 deg)"),
        pod_shape=E(name="Pod Shape", items=[('OVAL', "Oval", ""), ('RRECT', "Rounded Rect", "superellipse (Exponent)")], default='OVAL'),
        pod_height=F(name="Cowl Height", default=0.05, min=0.005, max=5.0, unit='LENGTH'),
        pod_rim=F(name="Rim Radius", default=0.012, min=0.001, max=1.0, unit='LENGTH'),
        pod_wall=F(name="Rim Width", default=0.03, min=0.002, max=2.0, unit='LENGTH'),
        pod_depth=F(name="Well Depth", default=0.035, min=0.0, max=5.0, unit='LENGTH'),
        pod_inner=E(name="Inner", items=[('NONE', "None", ""), ('TUBE', "Tube", "a tube standing in the well"), ('DISC', "Lens", "a stepped lens disc on the floor")], default='TUBE'),
        pod_tube_len=F(name="Inner Tube", default=0.04, min=0.0, max=5.0, unit='LENGTH', description="how far the inner tube stands above the well floor"),
        # v0.12: custom mesh type (qp_custom)
        custom_source=St(name="Source", default="", description="Custom Mesh: the mesh object to place (modelled flat in its local XY, +Z = height, origin = anchor)"),
        custom_conform=E(name="Conform", items=qcustom.CONFORM_ITEMS, default='MIXED'),
        custom_rigid_from=E(name="Rigid From", items=qcustom.RIGID_FROM_ITEMS, default='AUTO'),
        custom_group=St(name="Rigid Group", default="qp_rigid", description="vertex group of the source: weight 1 = rigid, 0 = conforms, in between = blend"),
        custom_frame=E(name="Rigid Frame", items=qcustom.FRAME_ITEMS, default='ISLAND'),
        custom_fit=E(name="Fit", items=qcustom.FIT_ITEMS, default='TRUE'),
        custom_seat=E(name="Seat", items=qcustom.SEAT_ITEMS, default='SKIRT'),
        custom_sink=F(name="Sink", default=0.001, min=0.0, max=1.0, unit='LENGTH', precision=4, description="how far the base (and the skirt) goes below the surface"),
        custom_density=I(name="Density", default=0, min=0, max=4, description="split every face of the source into quads this many times, so it can follow the curvature (1 also turns triangles / n-gons into quads)"),
        chain_to=St(name="Chain To", default="", description="Open Panel: continue this open panel exactly (shared projection): its open end meets the other panel's open end"),
        mirror_mode=E(name="Mirror Mode", items=[('COPY', "Copy", "geometric copy (exact mirror image; floats or sinks on an asymmetric target)"),
                                                 ('REPROJECT', "Re-project", "build the twin on the target at the mirrored anchor (sits on an asymmetric target)")],
                      default='COPY'),
        subd_build=E(name="SubD Base", items=[('EVALUATED', "Evaluated Surface", "select on the cage, build on the subdivided work surface"),
                                              ('CAGE', "Cage", "build on the cage faces (v0.5 behaviour)")], default='EVALUATED'),
    )
    for k in _EXTRAS:
        d["ex_" + k] = Bo(name=k.title(), default=False)
    return d


_PARAM_KEYS = [k for k in _props(False) if k != 'preset']
_PATCH_KEYS = ["sel_mode", "margin", "inset_depth", "boundary_match", "follow", "patch_rotate", "back_sink", "ignore_limits",
               "rigid_bolts", "mark_flagged", "tol_edge", "tol_float", "tol_embed", "margin_auto", "strip_smooth"]


def copy_settings(src, dst):
    """preset first (its update callback rewrites everything), then every parameter. No live rebuilds."""
    with quiet():
        dst.preset = src.preset
        for k in _PARAM_KEYS: setattr(dst, k, getattr(src, k))


def patch_opts(t):
    return dict(mode=t.sel_mode, margin=t.margin, inset_depth=t.inset_depth, match=t.boundary_match, follow=t.follow,
                rotate=t.patch_rotate, back_sink=t.back_sink, ignore_limits=t.ignore_limits, rigid_bolts=t.rigid_bolts,
                mark_flagged=t.mark_flagged, tol_edge=t.tol_edge, tol_float=t.tol_float, tol_embed=t.tol_embed,
                margin_auto=t.margin_auto, strip_smooth=t.strip_smooth)


def bolt_tol(t):
    return dict(edge=t.tol_edge, float=t.tol_float, embed=t.tol_embed, mark=t.mark_flagged)


def apply_preset(t, name):
    """Write PanelParams defaults + preset into property holder t (operator or settings)."""
    with quiet():
        _apply_preset(t, name)


def _apply_preset(t, name):
    kw = dict(core.PRESETS.get(name, core.PRESETS_V2.get(name, {})))
    p = core.PanelParams(**kw)
    t.shape = 'poly' if p.outline else p.shape
    t.corner = p.corner
    if p.outline:
        if p.outline in core.POLY_PRESETS: t.outline_preset = p.outline
        else: t.outline_preset = 'CUSTOM'; t.outline_points = p.outline
    t.corners = p.corners or ""
    t.width, t.height, t.thickness = p.width, p.height, p.thickness
    t.auto_radius = p.radius is None
    if p.radius is not None: t.radius = p.radius
    t.corner_segments, t.grid = p.corner_segments, p.grid
    if not p.profile: t.profile_mode = 'STEPS'
    elif p.profile.startswith('curve:'): t.profile_mode = 'CURVE'; t.profile_curve = p.profile[6:]
    elif p.profile in [i[0] for i in _PROF_PRESETS]: t.profile_mode = 'PRESET'; t.profile_preset = p.profile
    else: t.profile_mode = 'CUSTOM'; t.profile_string = p.profile
    t.steps, t.step_width, t.step_depth, t.step_dir = p.steps, p.step_width, p.step_depth, p.step_dir
    t.step_widths = ",".join(f"{v:g}" for v in p.step_widths) if p.step_widths else ""
    t.step_depths = ",".join(f"{v:g}" for v in p.step_depths) if p.step_depths else ""
    t.bolts, t.pipes, t.pipe_dir, t.hinge, t.latches = p.bolts, p.pipes, p.pipe_dir, p.hinge, p.latches
    t.ribs, t.rib_mode, t.cables = p.ribs, p.rib_mode, p.cables
    ex = set(x for x in (p.extras or "").split(',') if x)
    for k in _EXTRAS: setattr(t, "ex_" + k, k in ex)
    t.edge, t.support, t.subd, t.seed = p.edge, p.support, p.subd, p.seed
    t.slant_mode, t.slant_angle, t.slant_drop, t.slant_side, t.slant_dir = p.slant_mode, p.slant_angle, p.slant_drop, p.slant_side, p.slant_dir
    t.curve, t.curve_amount, t.curve_axis, t.curve_waves, t.shape_grid = p.curve, p.curve_amount, p.curve_axis, p.curve_waves, p.shape_grid


def _floats(s, what):
    s = s.strip()
    if not s: return None
    try: return [float(x) for x in s.replace(';', ',').split(',') if x.strip()]
    except ValueError: raise ValueError(f"{what}: '{s}' is not a comma list of numbers")


def params_from_props(t):
    outline = None
    if t.shape == 'poly':
        outline = t.outline_preset if t.outline_preset != 'CUSTOM' else t.outline_points.strip()
        if not outline: raise ValueError("custom outline needs points x,y;x,y;...")
    profile = None
    if t.profile_mode == 'PRESET': profile = t.profile_preset
    elif t.profile_mode == 'CUSTOM':
        profile = t.profile_string.strip()
        if not profile: raise ValueError("custom profile needs d,z;d,z;... points")
    elif t.profile_mode == 'CURVE':
        ob = bpy.data.objects.get(t.profile_curve)
        if ob is None and t.profile_curve == 'SP_DemoProfile': ob = core.make_demo_profile_curve()
        if ob is None or ob.type != 'CURVE': raise ValueError(f"profile curve object '{t.profile_curve}' not found / not a curve")
        profile = "curve:" + t.profile_curve
    sw = _floats(t.step_widths, "Step Widths"); sd = _floats(t.step_depths, "Step Depths")
    dv = _floats(getattr(t, "step_divs", ""), "Step Divisions")
    if dv and (any(v < 1 or v > 32 or abs(v - round(v)) > 1e-9 for v in dv)): raise ValueError("Step Divisions must be whole numbers 1..32")
    if dv and len(dv) not in (1, t.steps): raise ValueError(f"Step Divisions has {len(dv)} values; give 1 or Steps = {t.steps}")
    if sw and len(sw) != t.steps: raise ValueError(f"Step Widths has {len(sw)} values but Steps = {t.steps}")
    if sd and len(sd) != t.steps: raise ValueError(f"Step Depths has {len(sd)} values but Steps = {t.steps}")
    if not t.step_dir or set(t.step_dir) - set('oi'): raise ValueError("Step Dir must be a pattern of o/i, e.g. oii")
    return core.PanelParams(
        shape=t.shape if t.shape != 'poly' else 'rect', corner=t.corner, width=t.width * getattr(t, 'panel_scale', 1.0),
        height=t.height * getattr(t, 'panel_scale', 1.0),
        thickness=t.thickness, radius=None if t.auto_radius else t.radius, corner_segments=t.corner_segments, grid=t.grid,
        steps=t.steps, step_width=t.step_width, step_depth=t.step_depth, step_dir=t.step_dir, step_widths=sw, step_depths=sd,
        bolts=t.bolts, pipes=t.pipes, pipe_dir=t.pipe_dir, hinge=t.hinge, latches=t.latches, ribs=t.ribs, rib_mode=t.rib_mode,
        cables=t.cables, extras=",".join(k for k in _EXTRAS if getattr(t, "ex_" + k)), edge=t.edge, support=t.support,
        subd=t.subd, seed=t.seed, outline=outline, corners=t.corners.strip() or None, profile=profile,
        slant_mode=t.slant_mode, slant_angle=t.slant_angle, slant_drop=t.slant_drop, slant_side=t.slant_side,
        slant_dir=t.slant_dir, curve=t.curve, curve_amount=t.curve_amount, curve_axis=t.curve_axis,
        curve_waves=t.curve_waves, shape_grid=t.shape_grid,
        metric_offsets=bool(getattr(t, "metric_offsets", False)), step_divs=[int(round(v)) for v in dv] if dv else None,
        blend=t.blend, blend_width=t.blend_width, blend_tension=t.blend_tension, blend_rings=t.blend_rings,
        fade=t.fade, fade_length=t.fade_length, fade_to=t.fade_to, char_line=t.char_line, char_angle=t.char_angle)


def is_stitched(t):
    """the panel replaces the selected faces and is stitched to their border (Inset, or Raised with a G1/G2 blend)"""
    return t.sel_mode == 'INSET' or t.blend != 'G0'


# ------------------------------------------------------------------ UI drawing (shared by redo panel and sidebar)
def draw_patch_settings(col, t):
    b = col.box(); b.label(text="Panel on Selection", icon='FACESEL')
    b.prop(t, "sel_mode", expand=True)
    r = b.column(align=True); r.prop(t, "margin")
    if t.sel_mode == 'INSET':
        r.prop(t, "inset_depth"); b.prop(t, "boundary_match"); r2 = b.row(); r2.prop(t, "margin_auto"); r2.prop(t, "strip_smooth")
    else: r.prop(t, "back_sink")
    b.prop(t, "follow"); b.prop(t, "patch_rotate"); b.prop(t, "ignore_limits")
    b = col.box(); b.label(text="Blend to Base", icon='MOD_SMOOTH')
    b.prop(t, "blend")
    if t.blend != 'G0':
        r = b.column(align=True); r.prop(t, "blend_width"); r.prop(t, "blend_tension"); r.prop(t, "blend_rings")
        b.prop(t, "char_line")
        if t.char_line: b.prop(t, "char_angle")
        b.prop(t, "fade")
        if t.fade != 'NONE':
            r = b.column(align=True); r.prop(t, "fade_length"); r.prop(t, "fade_to")
        if t.sel_mode == 'RAISED':
            w = b.column(); w.scale_y = 0.8; w.label(text="Raised + blend: stitched into the border (faces cut)", icon='INFO')


def draw_bolt_settings(col, t):
    b = col.box(); b.label(text="Bolts: placement", icon='SNAP_FACE')
    b.prop(t, "rigid_bolts"); b.prop(t, "mark_flagged")
    r = b.column(align=True); r.prop(t, "tol_edge"); r.prop(t, "tol_float"); r.prop(t, "tol_embed")


def draw_shape_settings(col, t, kind='ADD'):
    b = col.box(); b.label(text="Top Surface: Slant / Curve", icon='MOD_SMOOTH')
    b.prop(t, "slant_mode")
    if t.slant_mode != 'NONE':
        b.prop(t, "slant_angle" if t.slant_mode == 'ANGLE' else "slant_drop"); b.prop(t, "slant_side")
        if t.slant_side == 'CUSTOM': b.prop(t, "slant_dir")
    b.prop(t, "curve")
    if t.curve != 'NONE':
        r = b.column(align=True); r.prop(t, "curve_amount")
        if t.curve != 'DOME': r.prop(t, "curve_axis")
        if t.curve == 'WAVE': r.prop(t, "curve_waves")
    if t.slant_mode != 'NONE' or t.curve != 'NONE':
        b.prop(t, "shape_grid")
        if kind not in ('PATCH', 'BOTH'): b.prop(t, "ignore_limits")


def draw_settings(layout, t, kind='ADD'):
    col = layout.column(align=False)
    col.use_property_split = True; col.use_property_decorate = False
    if kind in ('PATCH', 'BOTH'): draw_patch_settings(col, t)
    col.prop(t, "preset")
    b = col.box(); b.label(text="Shape", icon='MESH_PLANE')
    b.prop(t, "shape")
    if t.shape == 'poly':
        b.prop(t, "outline_preset")
        if t.outline_preset == 'CUSTOM': b.prop(t, "outline_points")
        b.prop(t, "corners")
    elif t.shape == 'rect':
        b.prop(t, "corner")
    r = b.column(align=True); r.prop(t, "width"); r.prop(t, "height"); r.prop(t, "thickness")
    b.prop(t, "auto_radius")
    if not t.auto_radius: b.prop(t, "radius")
    r = b.column(align=True); r.prop(t, "corner_segments"); r.prop(t, "grid")
    b = col.box(); b.label(text="Profile / Steps", icon='MOD_BEVEL')
    b.prop(t, "profile_mode")
    if t.profile_mode == 'STEPS':
        r = b.column(align=True); r.prop(t, "steps"); r.prop(t, "step_width"); r.prop(t, "step_depth")
        b.prop(t, "step_dir"); b.prop(t, "step_widths"); b.prop(t, "step_depths"); b.prop(t, "step_divs")
    elif t.profile_mode == 'PRESET':
        b.prop(t, "profile_preset"); r = b.column(align=True); r.prop(t, "step_width"); r.prop(t, "step_depth")
    elif t.profile_mode == 'CUSTOM':
        b.prop(t, "profile_string")
    else:
        b.prop_search(t, "profile_curve", bpy.data, "objects", icon='CURVE_DATA')
    r = b.row(); r.use_property_split = False
    r.prop(t, "metric_offsets", text="Constant Offsets (true width)", toggle=True, icon='FIXED_SIZE')
    draw_shape_settings(col, t, kind)
    b = col.box(); b.label(text="Parts", icon='MODIFIER')
    r = b.column(align=True); r.prop(t, "bolts"); r.prop(t, "latches"); r.prop(t, "pipes")
    b.prop(t, "pipe_dir"); b.prop(t, "hinge")
    r = b.column(align=True); r.prop(t, "ribs"); r.prop(t, "cables"); b.prop(t, "rib_mode")
    g = b.column(heading="Extras", align=True)
    for k in _EXTRAS: g.prop(t, "ex_" + k)
    b = col.box(); b.label(text="Edges", icon='EDGESEL')
    b.prop(t, "edge"); b.prop(t, "support"); b.prop(t, "subd"); b.prop(t, "seed")
    draw_bolt_settings(col, t)
    if kind == 'PATCH': return
    b = col.box(); b.label(text="Wrap / Placement", icon='MOD_SIMPLEDEFORM')
    b.prop(t, "wrap")
    if t.wrap in ('CYLINDER', 'SPHERE'):
        b.prop(t, "wrap_radius"); b.prop(t, "wrap_show")
    elif t.wrap == 'ELLIPSOID':
        b.prop(t, "ellipsoid")
    elif t.wrap == 'OBJECT':
        draw_placement(b, t)
    if t.wrap == 'ELLIPSOID':
        b.prop(t, "wrap_axis")
    if t.wrap in ('ELLIPSOID', 'OBJECT'):
        b.prop(t, "strip"); b.prop(t, "strip_spacing")
    if t.wrap != 'NONE': b.prop(t, "wrap_grid")
    b.prop(t, "place_cursor"); b.prop(t, "parent_parts")


# ------------------------------------------------------------------ v0.6 surface placement
def _target_of(t):
    tg = bpy.data.objects.get(t.wrap_object)
    if tg is None or tg.type != 'MESH':
        raise ValueError(f"surface target '{t.wrap_object}' not found or not a mesh (pick one, or make a mesh active)")
    return tg


def surface_target(t, target=None):
    target = target or _target_of(t)
    return surf.get_target(target, t.surf_level, t.surf_limit, t.surf_smooth, t.uv_map), target


def resolve_placement(context, t, T, target):
    """anchor + frame (P, tri, N, t1) from the placement settings; CURSOR is converted to a cage position (PARAM)
    and written back, so rebuilds and cage edits keep the panel where it was put"""
    pm = t.place_mode
    if pm == 'CURSOR' or (pm == 'PARAM' and t.place_face < 0):
        pt = context.scene.cursor.location.copy() if getattr(t, 'place_cursor', True) else \
            Vector((T.center[0], T.center[1], T.hi[2] + T.diag))
        P, tri = T.nearest(pt)
        f, s_, tt = T.st_at(P, tri)
        with quiet():
            t.place_mode = 'PARAM'; t.place_face = f; t.place_s = s_; t.place_t = tt
    elif pm == 'PARAM':
        P, tri = T.point_from_st(t.place_face, t.place_s, t.place_t)
    elif pm == 'UV':
        P, tri = T.point_from_uv(t.place_u, t.place_v)
    else:
        P, tri = T.nearest(tuple(t.place_point))
    return surf.frame_at(T, P, tri, t.align, target, tuple(t.wrap_axis), t.rotation, (t.slide_u, t.slide_v))


def proj_kwargs(t, T, target, mode=None):
    import numpy as np
    m = mode or t.proj_mode; kw = {}
    if m == 'AXIS':
        a = t.proj_axis; v = np.eye(3)['XYZ'.index(a[-1])] * (-1.0 if a.startswith('-') else 1.0); kw['pdir'] = v
    elif m == 'VIEW':
        kw['pdir'] = np.array(tuple(t.proj_vector), float)
        if np.linalg.norm(kw['pdir']) < 1e-9: raise ValueError("View projection: capture a view direction first")
    elif m == 'DIRECTION':
        ob = bpy.data.objects.get(t.proj_object)
        if ob is None: raise ValueError("Object Direction projection needs an object (its -Z is the ray direction)")
        kw['pdir'] = -np.array(ob.matrix_world.to_3x3().col[2])
    elif m == 'CYLINDER':
        ob = bpy.data.objects.get(t.proj_object)
        if ob is not None: kw['axis_pt'] = np.array(ob.matrix_world.translation); kw['axis_dir'] = np.array(ob.matrix_world.to_3x3().col[2])
        else:
            mw = target.matrix_world; kw['axis_pt'] = np.array(mw.translation)
            kw['axis_dir'] = np.array(mw.to_3x3().col['XYZ'.index(t.proj_cyl_axis)])
    elif m == 'SPHERE':
        ob = bpy.data.objects.get(t.proj_object)
        kw['center'] = np.array(ob.matrix_world.translation) if ob is not None else T.center
    return kw


def make_surface_wrap(context, t, extent, grid):
    import numpy as np
    T, target = surface_target(t)
    stack_check(getattr(t, "id_data", None) if isinstance(getattr(t, "id_data", None), bpy.types.Object) else None, target)
    P, tri, N, t1 = resolve_placement(context, t, T, target)
    band = getattr(t, 'panel_type', 'PANEL') == 'BAND'
    mode = 'CYLINDER' if band else t.proj_mode
    kw = proj_kwargs(t, T, target, mode)
    strict = bool(t.proj_strict) and mode == 'AXIS'
    if strict:                    # v0.7: literal axis direction: anchor on the first surface hit along it
        d = np.asarray(kw['pdir'], float); d = d / np.linalg.norm(d)
        loc, nr, idx, dist = T.tree.ray_cast(Vector(P - d * 2 * T.diag), Vector(d))
        if loc is not None:
            P = np.array(loc); tri = idx; N = T.normal_at(P, tri)
            a = T.tangent(t1, N); t1 = a if a is not None else t1
    if getattr(t, 'panel_type', 'PANEL') == 'CUSTOM' and getattr(t, 'custom_fit', 'TRUE') == 'TRUE':      # the source's own size
        extent = max(extent, qcustom.source_extent(bpy.data.objects.get(getattr(t, 'custom_source', ""))))
    w = surf.SurfaceWrap(T, P, tri, t1, mode, grid=grid, extent=extent, side=-1 if t.surf_side == 'INSIDE' else 1,
                         offset=t.surf_offset, band=band, strict=strict, **kw)
    if band: w.guard = False      # a band is meant to go all the way round: the cylinder rays define it
    return w


def build_main(t, p, label, coll, wrap):
    """v0.7: the panel body for the settings' panel type (registry in qp_types)"""
    kw = dict(rigid_bolts=t.rigid_bolts, bolt_check=bolt_tol(t), shape_limits=dict(ignore=t.ignore_limits))
    typ = getattr(t, 'panel_type', 'PANEL')
    spec = qtypes.TYPES.get(typ)
    if spec and spec['build'] is not None:
        if not isinstance(wrap, surf.SurfaceWrap): raise ValueError(f"{spec['label']}: needs Wrap = Surface (Object)")
        chain = None
        if typ == 'OPEN' and getattr(t, 'chain_to', ''):
            wrap, p, chain = chain_setup(bpy.context, t, p)
        out = spec['build'](t, p, label, coll, wrap, kw)
        if chain: out[0]["qp_chain"] = json.dumps(chain)
        return out
    return core.build_panel(p, label, (0, 0, 0), coll=coll, wrap=wrap, **kw)


def build_surface_panel(context, t, name, coll, parent=True):
    """lean single-panel build on a surface target (patterns, mirrors); returns (body, parts, curves, wrap)"""
    from dataclasses import replace as _rp
    p = params_from_props(t)
    if p.blend != 'G0' or p.fade != 'NONE': p = _rp(p, blend='G0', fade='NONE', char_line=False)
    wrap = make_surface_wrap(context, t, max(p.width, p.height), t.wrap_grid or 0.05)
    body, parts, curves = build_main(t, p, name, coll, wrap)
    anchor = wrap.S0.copy()
    body.data.transform(Matrix.Translation(-anchor)); body.matrix_world = Matrix.Translation(anchor)
    if parent and t.parent_parts:          # matrix_world was just assigned, no depsgraph update needed (v0.6 perf)
        inv = body.matrix_world.inverted()
        for o in list(parts) + list(curves): o.parent = body; o.matrix_parent_inverse = inv
    body["qp_surface"] = json.dumps(dict(target=wrap.T.name, level=wrap.T.level_used, tris=int(len(wrap.T.tris)), mode=wrap.mode,
                                         misses=int(wrap.misses), smooth=bool(wrap.T.smooth),
                                         guard_rejected=int(getattr(wrap, "lattice_rejected", 0)), guard_nodes=int(getattr(wrap, "lattice_nodes", 0)),
                                         guard_fixed=int(getattr(wrap, "guard_fixed", 0)), guard_mode=getattr(wrap, "guard_mode", ""),
                                         guard_folds=int(getattr(wrap, "guard_folds", 0))))
    body["sp_generator"] = NM.ADDON_ID + " " + VERSION
    return body, parts, curves, wrap


# ------------------------------------------------------------------ generation
def generate(context, t, report):
    """Build into a new collection. Returns (collection, bodies) or raises; cleans up on error."""
    before_obj = set(bpy.data.objects); before_me = set(bpy.data.meshes); before_cu = set(bpy.data.curves)
    before_col = set(bpy.data.collections)
    scene = context.scene
    cursor = scene.cursor.location.copy() if t.place_cursor else Vector((0, 0, 0))
    label = "Strip" if t.strip.strip() else (t.preset if t.preset != "CUSTOM" else "Custom")
    coll = bpy.data.collections.new("QuadPanel_" + label); scene.collection.children.link(coll)
    try:
        p = params_from_props(t)
        if p.blend != 'G0' or p.fade != 'NONE':      # blends / fades need a base surface to stitch into
            from dataclasses import replace as _rp
            p = _rp(p, blend='G0', fade='NONE', char_line=False)
        g = t.wrap_grid or None
        wrap = None; offset = cursor; target = None
        if t.wrap == 'CYLINDER':
            if abs(t.wrap_radius) < 1e-3: raise ValueError("wrap radius must not be 0")
            wrap = core.CylinderWrap(t.wrap_radius, g)
        elif t.wrap == 'SPHERE':
            if abs(t.wrap_radius) < 1e-3: raise ValueError("wrap radius must not be 0")
            wrap = core.SphereWrap(t.wrap_radius, g)
        elif t.wrap in ('ELLIPSOID', 'OBJECT'):
            if t.wrap == 'ELLIPSOID':
                target = core.make_ellipsoid_target(*t.ellipsoid, name="QP_Ellipsoid", coll=coll)
                target.location = cursor; at = None
            context.view_layer.update()
            if t.wrap == 'OBJECT':
                wrap = make_surface_wrap(context, t, max(p.width, p.height), g or 0.05)      # v0.6: evaluated surface
            else:
                wrap = core.ProjectWrap(target, at=None, axis=tuple(t.wrap_axis), grid=g or 0.05)
            offset = Vector((0, 0, 0))           # projection already lands in world space
        results = []
        if t.strip.strip():
            if not hasattr(wrap, 'moved'): raise ValueError("Strip needs Ellipsoid or Object wrap")
            names = [s.strip() for s in t.strip.split(',') if s.strip()]
            for nm in names:
                if nm not in core.PRESETS and nm not in core.PRESETS_V2: raise ValueError(f"strip: unknown preset '{nm}'")
            for i, nm in enumerate(names):
                x = (i - (len(names) - 1) / 2) * t.strip_spacing
                w_i = wrap.moved(x, 0.0)
                pp = core.PanelParams(**dict(core.PRESETS.get(nm, core.PRESETS_V2.get(nm, {}))))
                results.append(core.build_panel(pp, f"{nm}s{i}", offset, coll=coll, wrap=w_i, rigid_bolts=t.rigid_bolts,
                                                bolt_check=bolt_tol(t)) + (w_i.S0.copy(),))
        else:
            if isinstance(wrap, surf.SurfaceWrap):
                results.append(tuple(build_main(t, p, label, coll, wrap)) + (wrap.S0.copy(),))
            elif t.panel_type == 'CUSTOM' and wrap is None:        # v0.12: a custom mesh without a surface is placed as modelled
                results.append(tuple(qcustom.build_custom(t, p, label, coll, qcustom.FlatWrap(tuple(offset)), {})) + (None,))
            else:
                if t.panel_type != 'PANEL': raise ValueError(f"{qtypes.TYPES[t.panel_type]['label']} needs Wrap = Surface (Object)")
                results.append(core.build_panel(p, label, offset, coll=coll, wrap=wrap, rigid_bolts=t.rigid_bolts,
                                                bolt_check=bolt_tol(t), shape_limits=dict(ignore=t.ignore_limits)) +
                               ((wrap.S0.copy(),) if hasattr(wrap, 'S0') else (None,)))
        if t.wrap in ('CYLINDER', 'SPHERE') and t.wrap_show:
            vis = core.make_wrap_visual(wrap, coll=coll, length=max(1.6, p.height * 1.6))
            if vis: vis.location = offset; vis.name = "QP_WrapVisual"
        context.view_layer.update()
        bodies = []
        for body, parts, curves, anchor in results:
            if anchor is not None:          # projected panels are baked in world space: put the body origin on the anchor
                body.data.transform(Matrix.Translation(-anchor)); body.matrix_world = Matrix.Translation(anchor)
        context.view_layer.update()
        for body, parts, curves, anchor in results:
            body["sp_generator"] = NM.ADDON_ID + " " + VERSION; body["sp_preset"] = label
            if isinstance(wrap, surf.SurfaceWrap):
                body["qp_surface"] = json.dumps(dict(target=wrap.T.name, level=wrap.T.level_used, tris=int(len(wrap.T.tris)), mode=wrap.mode,
                                                     misses=int(wrap.misses), smooth=bool(wrap.T.smooth),
                                         guard_rejected=int(getattr(wrap, "lattice_rejected", 0)), guard_nodes=int(getattr(wrap, "lattice_nodes", 0)),
                                         guard_fixed=int(getattr(wrap, "guard_fixed", 0)), guard_mode=getattr(wrap, "guard_mode", ""),
                                         guard_folds=int(getattr(wrap, "guard_folds", 0))))
            body["qp_cursor"] = list(cursor)
            qs = qp(body); copy_settings(t, qs)
            with quiet():
                qs.is_panel = True
                qs.kind = 'STRIP' if t.strip.strip() else 'ADD'
                qs.uid = body.name; qs.owner_name = body.name
            if t.parent_parts:
                inv = body.matrix_world.inverted()
                for o in list(parts) + list(curves):
                    o.parent = body; o.matrix_parent_inverse = inv
            bodies.append(body)
        for o in context.selected_objects: o.select_set(False)
        for b in bodies: b.select_set(True)
        context.view_layer.objects.active = bodies[-1]
        return coll, bodies
    except Exception:
        for o in set(bpy.data.objects) - before_obj: bpy.data.objects.remove(o, do_unlink=True)
        for m in set(bpy.data.meshes) - before_me:
            if m.users == 0: bpy.data.meshes.remove(m)
        for c in set(bpy.data.curves) - before_cu:
            if c.users == 0: bpy.data.curves.remove(c)
        for c in set(bpy.data.collections) - before_col: bpy.data.collections.remove(c)
        raise


def _err_text(e):
    return f"{type(e).__name__}: {e}"


def _rep(op, types, msg):
    """operator report + diagnostics log (v0.8)"""
    try: diag.log(diag.report_levels(types), msg, getattr(op, "bl_idname", ""), bpy.context.active_object)
    except Exception: pass
    return op.report(types, msg)


class MESH_OT_quad_panel_add(bpy.types.Operator):
    """Add a quad-clean parametric hard-surface panel (body + parts) in a new collection"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_add"
    bl_label = f"{NM.UI_LABEL}"
    bl_options = {'REGISTER', 'UNDO'}
    __annotations__ = dict(_props(True),
                           preset_applied=BoolProperty(options={'HIDDEN', 'SKIP_SAVE'}, default=False),
                           from_sidebar=BoolProperty(options={'HIDDEN', 'SKIP_SAVE'}, default=False))

    def _prepare(self, context):
        if self.preset_applied: return
        if self.from_sidebar:
            s = qp(context.scene)
            self.preset = s.preset
            for k in _PARAM_KEYS: setattr(self, k, getattr(s, k))
        elif self.preset != 'CUSTOM':
            explicit = {k for k in _PARAM_KEYS if self.properties.is_property_set(k)}
            keep = {k: getattr(self, k) for k in explicit}
            apply_preset(self, self.preset)
            for k, v in keep.items(): setattr(self, k, v)
        if self.wrap == 'OBJECT' and not self.wrap_object and context.active_object and context.active_object.type == 'MESH':
            self.wrap_object = context.active_object.name
        self.preset_applied = True

    def invoke(self, context, event):
        self._prepare(context)
        return self.execute(context)

    def execute(self, context):
        self._prepare(context)
        if context.mode != 'OBJECT':
            _rep(self, {'ERROR'}, f"{NM.UI_LABEL}: switch to Object Mode first"); return {'CANCELLED'}
        try:
            coll, bodies = generate(context, self, self.report)
        except (core.OutlineError, core.WrapError, ValueError) as e:
            _rep(self, {'ERROR'}, f"{NM.UI_LABEL}: " + str(e)); return {'CANCELLED'}
        except Exception as e:
            diag.exc('live'); _rep(self, {'ERROR'}, f"{NM.UI_LABEL} failed: " + _err_text(e)); return {'CANCELLED'}
        if self.wrap == 'OBJECT' and (self.mirror_x or self.mirror_y or self.mirror_z):
            for b in bodies:
                try: sync_mirrors(context, b)
                except Exception as e: diag.exc('live'); _rep(self, {'WARNING'}, f"{NM.UI_LABEL}: mirror failed: " + _err_text(e))
        _rep(self, {'INFO'}, f"{NM.UI_LABEL}: {', '.join(b.name for b in bodies)} in collection '{coll.name}'")
        return {'FINISHED'}

    def draw(self, context):
        draw_settings(self.layout, self)


def topo_line(ob, context):
    st = core.mesh_stats(ob.data)
    dg = context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); me = ev.to_mesh()
    try: se = core.mesh_stats(me)
    finally: ev.to_mesh_clear()
    f = lambda s: (f"{s['faces']} faces, quads {s['pct_quad']}%, tris {s['tri']}, ngons {s['ngon']}, "
                   f"poles v3 {s['v3']} / v5+ {s['v5plus']}, non-manifold {s['non_manifold']}, self-isect {s['self_isect']}")
    return st, se, f"{ob.name}: cage {f(st)} | evaluated {f(se)}"


class OBJECT_OT_quad_panel_topology(bpy.types.Operator):
    """Report quads %, tris, ngons, poles and non-manifold edges for the selected mesh objects (cage and evaluated)"""
    bl_idname = f"object.{NM.OP_PREFIX}_topology"
    bl_label = "Topology Check"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects) or (context.active_object and context.active_object.type == 'MESH')

    def execute(self, context):
        obs = [o for o in context.selected_objects if o.type == 'MESH'] or [context.active_object]
        lines = []; bad = False
        for ob in obs[:32]:
            st, se, line = topo_line(ob, context); lines.append(line); print(NM.LOG + "", line)
            ob["qp_topology"] = json.dumps(dict(cage=st, evaluated=se))
            bad |= st['tri'] + st['ngon'] + st['non_manifold'] > 0
        msg = lines[0] if len(lines) == 1 else f"{len(lines)} objects checked; see console / object prop qp_topology. " + lines[0]
        _rep(self, {'WARNING'} if bad else {'INFO'}, msg)
        return {'FINISHED'}



# ------------------------------------------------------------------ v0.2: panel on selection / rebuild
def panel_owner(ob):
    """the generated panel body for ob (ob itself, or the body a part is parented to)."""
    while ob is not None:
        if getattr(ob, NM.PROP, None) is not None and qp(ob).is_panel: return ob
        ob = ob.parent
    return None


def _inset_attrs(base):
    return sorted(set(qp(o).patch_attr for o in bpy.data.objects
                      if qp(o).is_panel and qp(o).kind == 'PATCH' and qp(o).base_object == base
                      and is_stitched(qp(o)) and qp(o).patch_attr))


def _cleanup_new(before):
    for o in set(bpy.data.objects) - before[0]: bpy.data.objects.remove(o, do_unlink=True)
    for m in set(bpy.data.meshes) - before[1]:
        if m.users == 0: bpy.data.meshes.remove(m)
    for c in set(bpy.data.curves) - before[2]:
        if c.users == 0: bpy.data.curves.remove(c)
    for c in set(bpy.data.collections) - before[3]: bpy.data.collections.remove(c)


def _snapshot():
    return set(bpy.data.objects), set(bpy.data.meshes), set(bpy.data.curves), set(bpy.data.collections)


def _summary(body):
    info = json.loads(body.get("qp_patch_info", "{}")); rep = json.loads(body.get("qp_bolt_report", "[]"))
    lines = []
    if info:
        lines.append(f"{info.get('mode', '').title()} on {info['grid'][0]}x{info['grid'][1]} faces, "
                     f"{info['size'][0]:.3f} x {info['size'][1]:.3f} m, match {info.get('match')}")
        if info.get("transition_poles"):
            lines.append(f"transition strip: {info['transition_templates']} templates, +{info['transition_poles']} poles"
                         + (f", worst corner {info['strip_score_after']:.0f} deg" if info.get('strip_score_after') is not None else ""))
        if info.get("suggest"): lines.append("tip: " + info["suggest"])
        if info.get("margin_requested") is not None: lines.append(f"margin {info['margin_requested']:.3f} -> {info.get('margin_used', 0):.3f} m (Auto Margin)")
        rc, rv = info.get("R_concave"), info.get("R_convex")
        lines.append("R convex " + (f"{rv:.3f}" if rv else "flat") + " / concave " + (f"{rc:.3f}" if rc else "flat") +
                     f", max inset {info.get('max_inset', 0):.3f}")
        for w in info.get("warnings", []): lines.append("! " + w)
    bl = info.get("blend") if info else None
    if bl:
        lines.append(f"blend {bl['continuity']} width {bl['width']:.3f} m, tension {bl['tension']:.2f}, {bl['rings']} rings"
                     + (f", character line {bl['char_angle']:.0f} deg" if bl.get('char_line') else ""))
    shp = json.loads(body.get("qp_shape", "{}"))
    if shp:
        lines.append(f"shaped top: drop {shp['drop']:.3f} m, curve {shp['curve'].lower()} {shp['amount']:+.3f} m"
                     + (f" (R {shp['R_curve']:.2f} m)" if shp.get('R_curve') else "") + f", grid {shp['grid']:.3f}")
        if not info:
            for w in shp.get("warnings", []): lines.append("! " + w)
    ty = json.loads(body.get("qp_type", "{}"))
    if ty:
        if ty['type'] == 'BAND':
            lines.append(f"band {ty['angle']:.0f} deg around the axis (r {ty['r0']:.3f} m), {ty['segments']} segment(s) {ty['seg_width']:.3f} m"
                         + (", seam welded" if ty.get('full') and not ty.get('gap') else "") + f", {ty['welded']} verts welded")
        elif ty['type'] == 'OPEN':
            lines.append(f"open panel: open sides {ty['open'] or '-'}, {ty['segments']} segment(s), {ty['welded']} verts welded")
        elif ty['type'] == 'TUBE':
            lines.append(f"tube {2 * ty['a']:.3f} x {2 * ty['b']:.3f} m, wall {ty['wall']:.3f}, length {ty['length']:.3f}, lip {ty['lip'].lower()}, {ty['inner_rings']} inner rings"
                         + (f", tilt {ty['tilt']:.0f} deg" if ty.get('tilt') else ""))
        elif ty['type'] == 'CUSTOM':
            ck = ty.get('check', {})
            lines.append(f"custom mesh '{ty['source']}' {ty['size'][0]:.3f} x {ty['size'][1]:.3f} m, {ty['conform'].lower()}: {ty['faces']} faces, {ck.get('pct_quad', 0)} % quads, "
                         + ("valid" if ty.get('valid') else "NOT valid"))
            if ty.get('islands'):
                lines.append(f"rigid: {ty['rigid_shells']} part(s) + {ty['blend_islands']} blended ({ty['rigid_from']})"
                             + (f", seat {str(ty['seat']).lower()}: gap {ty['max_gap'] * 1000:.1f} mm, embed {ty['max_embed'] * 1000:.1f} mm before seating"
                                + (f", {ty['skirt_quads']} skirt quads" if ty.get('skirt_quads') else "") + (f", {ty['base_dropped']} base verts dropped" if ty.get('base_dropped') else "")
                                if ty.get('seat') else ""))
            if ty.get('stretch'): lines.append(f"conforming edges: mean stretch {ty['stretch']['mean_pct']:.2f} %, max {ty['stretch']['max_pct']:.2f} %")
        for w_ in ty.get('warnings', []) if ty['type'] in ('TUBE', 'POD', 'FORM', 'CUSTOM') else []: lines.append("! " + w_)
        if ty['type'] == 'POD':
            lines.append(f"pod {2 * ty['a']:.3f} x {2 * ty['b']:.3f} m, cowl {ty['height']:.3f}, well floor {ty['floor']:.3f}, inner {str(ty.get('inner', '')).lower()}")
        elif ty['type'] == 'FORM':
            lines.append(f"form {ty['shape'].lower()}, height {ty['height']:.3f} m, blend {ty['blend']} ({ty['blend_width']:.2f}), {'closed' if ty.get('closed') else 'open'} shell")
    ch = json.loads(body.get("qp_chain", "{}"))
    if ch:
        lines.append(f"chained to {ch.get('parent')} (shared projection, +{ch.get('dx', 0):.3f} m)")
        for n_ in ch.get("notes", []): lines.append("! " + n_)
    sv = json.loads(body.get("qp_surface", "{}"))
    if sv.get("guard_mode") in ('front', 'ring', 'walk'):
        lines.append(f"projection guard: {sv.get('guard_rejected', 0)} of {sv.get('guard_nodes', 0)} lattice nodes continued on the surface ({sv['guard_mode']})")
    if rep:
        fl = [r for r in rep if r["flags"]]
        lines.append(f"bolts {len(rep)} ({'rigid' if rep[0]['rigid'] else 'conforming'}): {len(fl)} flagged")
        for r in fl[:8]: lines.append(f"  {r['name'].split('_')[-1]}: {', '.join(r['flags'])}")
    return lines


def _swap_into(old, new_body, new_parts, new_curves):
    """Rebuild: keep the OLD body object (name, parent, user modifiers, references), give it the new mesh, replace
    its generated parts. Part placement is kept relative to the body."""
    for o in [c for c in bpy.data.objects if c.parent is old and c.get("sp_role") in ("part", "pipe")]:
        d = o.data; bpy.data.objects.remove(o, do_unlink=True)
        if d is not None and d.users == 0:
            (bpy.data.meshes if isinstance(d, bpy.types.Mesh) else bpy.data.curves).remove(d)
    oldme = old.data; old.data = new_body.data
    if oldme.users == 0: bpy.data.meshes.remove(oldme)
    for md in [m for m in old.modifiers if m.name in ("Bevel", "WeightedNormal", "Subdivision")]: old.modifiers.remove(md)
    for md in new_body.modifiers:
        if md.name in ("Bevel", "WeightedNormal", "Subdivision"):
            nm = old.modifiers.new(md.name, md.type)
            for pr in md.bl_rna.properties:
                if not pr.is_readonly and pr.identifier not in ("name", "type"):
                    try: setattr(nm, pr.identifier, getattr(md, pr.identifier))
                    except Exception: pass
    for k in list(new_body.keys()):
        if k.startswith(("sp_", "qp_")): old[k] = new_body[k]
    if "qp_surface" in new_body:      # v0.6 surface panels: the mesh is local to the anchor, the anchor moves (slide, follow, UV...)
        old.matrix_world = new_body.matrix_world.copy()
    inv = new_body.matrix_world.inverted(); colls = old.users_collection
    for o in list(new_parts) + list(new_curves):
        rel = inv @ o.matrix_world
        for c in list(o.users_collection): c.objects.unlink(o)
        for c in colls: c.objects.link(o)
        o.parent = old; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_basis = rel
    bpy.data.objects.remove(new_body, do_unlink=True)


def build_patch_panel(context, base, faces, t, name, coll, anchor=None, hint=None):
    """shared by From Selection and Rebuild. Returns (body, parts, curves, info) attached to base.
    hint (live rebuilds): the last build's transition plan / corner mode / Auto Margin, reused when still valid."""
    p = params_from_props(t); o = patch_opts(t)
    if hint: o['_hint'] = hint
    if anchor and len(anchor) == 3 and anchor[2] == t.patch_rotate: o['anchor'] = anchor[:2]
    body, parts, curves, info = patch.build_from_patch(base, faces, p, o, name=name, coll=coll)
    patch.attach_to_base(base, body, parts, curves)
    return body, parts, curves, info


def create_patch_panel(context, base, faces, t, join=False, cells=None, coll=None, uid=None):
    """build + register a selection (PATCH) panel on base faces; shared by From Selection, mirror twins and stitched
    Fill patterns. Returns (body, parts, curves, info); join=True bakes it into the base instead."""
    uid = uid or f"{abs(hash((base.name, tuple(faces[:64]), len(faces), len(bpy.data.objects), time.time()))) % 0xFFFFFF:06x}"
    before = _snapshot()
    coll = coll or (base.users_collection[0] if base.users_collection else context.scene.collection)
    try:
        body, parts, curves, info = build_patch_panel(context, base, faces, t, f"QP_{base.name}_{uid}", coll)
    except Exception:
        _cleanup_new(before); raise
    body["sp_generator"] = NM.ADDON_ID + " " + VERSION
    if join:
        info["_joined"] = patch.join_into_base(context, base, body, parts, curves, is_stitched(t),
                                               info.get("ring0_count", 0), info["boundary_idx"], faces)
        return body, parts, curves, info
    attr = "qp_patch_" + uid
    patch.store_patch_attr(base.data, attr, faces)
    qs = qp(body); copy_settings(t, qs)
    with quiet():
        qs.is_panel = True; qs.kind = 'PATCH'; qs.base_object = base; qs.patch_attr = attr; qs.uid = uid
        qs.owner_name = body.name
        qs.patch_anchor = json.dumps(list(info["anchor"]) + [t.patch_rotate])
    body["qp_patch_faces"] = json.dumps(faces)
    if cells is not None: body["qp_cage_cells"] = json.dumps(cells)
    # v0.4: faces already used by another panel on this base -> warn (panels would overlap)
    fs = set(faces); clash = []
    for o in bpy.data.objects:
        q = qp(o)
        if o is not body and q.is_panel and q.kind == 'PATCH' and q.base_object == base and q.patch_attr and q.patch_attr != attr:
            if fs & set(patch.faces_from_attr(base.data, q.patch_attr)): clash.append(o.name)
    if clash:
        w = "selection overlaps panel(s) " + ", ".join(sorted(clash)) + " on the same base faces"
        inf = json.loads(body.get("qp_patch_info", "{}")); inf.setdefault("warnings", []).append(w)
        body["qp_patch_info"] = json.dumps(inf)
    patch.refresh_cut(base, _inset_attrs(base))
    return body, parts, curves, info


class MESH_OT_quad_panel_from_selection(bpy.types.Operator):
    """Build a quad panel on the selected faces (one connected 4-sided quad grid): Raised on top, or Inset stitched into the border loop"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_from_selection"
    bl_label = f"{NM.UI_LABEL} from Selection"
    bl_options = {'REGISTER', 'UNDO'}
    __annotations__ = dict(_props(True),
                           join_base=BoolProperty(name="Join to Base", default=False, options={'SKIP_SAVE'},
                                                  description="bake into the base mesh (no Rebuild afterwards)"),
                           preset_applied=BoolProperty(options={'HIDDEN', 'SKIP_SAVE'}, default=False),
                           from_sidebar=BoolProperty(options={'HIDDEN', 'SKIP_SAVE'}, default=False))

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    _prepare = None   # set below (same as MESH_OT_quad_panel_add._prepare)

    def invoke(self, context, event):
        self._prepare(context)
        return self.execute(context)

    def execute(self, context):
        self._prepare(context)
        base = context.edit_object
        bpy.ops.object.mode_set(mode='OBJECT')
        faces = [p_.index for p_ in base.data.polygons if p_.select]
        cells = None
        # v0.6: a SubD cage -> select on the cage, build on the evaluated work surface
        sm = surf.subsurf_mod(base)
        if self.subd_build == 'EVALUATED' and sm is not None and sm.show_viewport and not base.get("qp_work_of"):
            level = self.surf_level if self.surf_level >= 0 else sm.levels
            try:
                ws, created = lay.ensure_work_surface(base, max(1, level))
            except Exception as e:
                diag.exc('live'); _rep(self, {'ERROR'}, "work surface failed: " + _err_text(e)); return {'CANCELLED'}
            cells = [(f, 0.0, 1.0, 0.0, 1.0) for f in faces]
            faces = lay.faces_in_cells(ws.data, cells); base = ws
            if not faces:
                _rep(self, {'ERROR'}, "no work-surface faces under the selection"); return {'CANCELLED'}
        try:
            body, parts, curves, info = create_patch_panel(context, base, faces, self, join=self.join_base, cells=cells)
        except (patch.PatchError, core.OutlineError, core.WrapError, ValueError) as e:
            if cells is None: bpy.ops.object.mode_set(mode='EDIT')
            _rep(self, {'ERROR'}, f"{NM.UI_LABEL}: " + str(e)); print(NM.LOG + " refused:", e); return {'CANCELLED'}
        except Exception as e:
            diag.exc('live')
            if cells is None: bpy.ops.object.mode_set(mode='EDIT')
            _rep(self, {'ERROR'}, f"{NM.UI_LABEL} failed: " + _err_text(e)); return {'CANCELLED'}
        if self.join_base:
            n = info.get("_joined", 0)
            msg = f"{NM.UI_LABEL} joined into {base.name}" + (f" ({n} border verts welded)" if is_stitched(self) else "")
            for o in _vl_objs(context): o.select_set(False)
            base.select_set(True); context.view_layer.objects.active = base
            print(NM.LOG + "", msg); _rep(self, {'INFO'}, msg); return {'FINISHED'}
        twins = sync_patch_mirrors(context, body)
        for o in _vl_objs(context): o.select_set(False)
        body.select_set(True); context.view_layer.objects.active = body
        lines = _summary(body)
        if twins: lines.append(f"mirror twins: {', '.join(t_.name for t_ in twins)}")
        for ln in lines: print(NM.LOG + "", ln)
        _rep(self, {'WARNING'} if any(ln.startswith("!") or "flagged" in ln and not ln.split(": ")[-1].startswith("0") for ln in lines) else {'INFO'},
                    f"{NM.UI_LABEL}: " + " | ".join(lines[:3]))
        return {'FINISHED'}

    def draw(self, context):
        lay = self.layout; lay.prop(self, "join_base")
        draw_settings(lay, self, kind='PATCH')


class OBJECT_OT_quad_panel_rebuild(bpy.types.Operator):
    """Regenerate the active quad panel from its stored settings and the CURRENT base shape. Manual edits to the panel mesh are overwritten"""
    bl_idname = f"object.{NM.OP_PREFIX}_rebuild"
    bl_label = f"Rebuild {NM.UI_LABEL}"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return panel_owner(context.active_object) is not None

    def execute(self, context):
        old = panel_owner(context.active_object)
        if context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        ok, msg = rebuild_panel(context, old)
        if not ok:
            _rep(self, {'ERROR'}, msg); return {'CANCELLED'}
        for o in _vl_objs(context): o.select_set(False)
        old.select_set(True); context.view_layer.objects.active = old
        _rep(self, {'INFO'}, msg)
        return {'FINISHED'}


def duplicate_state(ob):
    """(kind, other) for a panel object that is a Shift+D / Alt+D copy of another panel:
    ('PATCH_COPY', original) = a copy of a selection panel that still points at the original's base faces,
    ('LINKED', [objects]) = mesh shared with other objects (linked duplicate), else (None, None)."""
    s = qp(ob)
    if s.owner_name and s.owner_name != ob.name:
        orig = bpy.data.objects.get(s.owner_name)
        if orig is not None and orig is not ob and qp(orig).is_panel and qp(orig).uid == s.uid:
            if s.kind == 'PATCH': return 'PATCH_COPY', orig
            return 'ADD_COPY', orig
    if ob.data is not None and ob.data.users > 1:
        return 'LINKED', [o for o in bpy.data.objects if o is not ob and o.data == ob.data]
    return None, None


def _make_own(ob):
    """an Add-menu copy becomes an independent panel (own uid); renamed originals just take their new name."""
    s = qp(ob)
    with quiet():
        if s.owner_name != ob.name:
            orig = bpy.data.objects.get(s.owner_name)
            if orig is not None and orig is not ob and qp(orig).uid == s.uid:
                s.uid = f"{ob.name}_{abs(hash((ob.name, time.time()))) % 0xFFFFFF:06x}"
            s.owner_name = ob.name


def rebuild_panel(context, old, fast=False):
    """Regenerate panel object old from its stored settings (+ current base). Returns (ok, message); on failure the
    previous mesh and parts are kept and the error is stored on old['qp_live_error']."""
    _GEN[0] += 1
    s = qp(old)
    st, other = duplicate_state(old)
    if st == 'PATCH_COPY':
        msg = (f"{old.name} is a copy of {other.name} on the same base faces: rebuilding it would stack a second panel there. "
               "Use 'Settings -> New Panels', select other faces and run Panel from Selection")
        old["qp_live_error"] = msg; diag.log('ERROR', msg, 'rebuild', old); return False, "Rebuild: " + msg
    if st == 'ADD_COPY' or (s.owner_name and s.owner_name != old.name) or not s.owner_name:
        _make_own(old)
    if s.kind == 'PATCH' and s.base_object is not None and s.base_object.mode == 'EDIT':
        return False, f"Rebuild: leave Edit Mode on {s.base_object.name} first"
    before = _snapshot()
    try:
        if s.kind == 'PATCH':
            base = s.base_object
            if base is None or base.type != 'MESH': raise ValueError("the base object is gone; cannot rebuild")
            faces = patch.faces_from_attr(base.data, s.patch_attr)
            if not faces and old.get("qp_cage_cells") and base.get("qp_work_of"):     # v0.6: work surface re-realised
                faces = lay.faces_in_cells(base.data, json.loads(old["qp_cage_cells"]))
                if faces: patch.store_patch_attr(base.data, s.patch_attr, faces)
            if not faces: raise ValueError(f"patch attribute '{s.patch_attr}' is missing or empty on {base.name}")
            tmp = bpy.data.collections.new("QP_rebuild_tmp"); context.scene.collection.children.link(tmp)
            anc = json.loads(s.patch_anchor) if s.patch_anchor else None
            hint = None
            if fast:
                pi = json.loads(old.get("qp_patch_info", "{}"))
                hint = {k: pi.get(k) for k in ("transition_plan", "corner_mode", "margin_used", "margin_requested", "suggest") if pi.get(k) is not None}
                if pi.get("margin_requested") is None and pi.get("margin_used") is not None: hint["margin_requested"] = pi["margin_used"]
            body, parts, curves, info = build_patch_panel(context, base, faces, s, old.name + "_new", tmp, anchor=anc, hint=hint)
            old["qp_patch_faces"] = json.dumps(faces)
            with quiet(): s.patch_anchor = json.dumps(list(info["anchor"]) + [s.patch_rotate])
        elif s.kind in ('ADD', 'ITEM'):
            cur = context.scene.cursor.location.copy()
            if "qp_cursor" in old: context.scene.cursor.location = Vector(old["qp_cursor"])
            try: tmp, bodies = generate(context, s, print)
            finally: context.scene.cursor.location = cur
            body = bodies[0]
            parts = [o for o in bpy.data.objects if o.parent is body and o.type == 'MESH']
            curves = [o for o in bpy.data.objects if o.parent is body and o.type == 'CURVE']
            for o in parts + curves:
                mw = o.matrix_world.copy(); o.parent = None; o.matrix_basis = mw
        else:
            raise ValueError("strip panels cannot be rebuilt (build the strip again)")
        context.view_layer.update()
        _swap_into(old, body, parts, curves)
        for o in list(tmp.objects): bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(tmp)
    except (patch.PatchError, core.OutlineError, core.WrapError, ValueError) as e:
        _cleanup_new(before); print(NM.LOG + " rebuild refused:", e)
        old["qp_live_error"] = str(e); diag.log('ERROR', str(e), 'rebuild', old); return False, "Rebuild: " + str(e)
    except Exception as e:
        _cleanup_new(before); diag.exc('live')
        old["qp_live_error"] = _err_text(e); diag.log('ERROR', _err_text(e), 'rebuild', old); return False, "Rebuild failed: " + _err_text(e)
    if "qp_live_error" in old: del old["qp_live_error"]
    if s.kind == 'PATCH':
        patch.refresh_cut(s.base_object, _inset_attrs(s.base_object))
    if not old.get("qp_mirror_of"):
        try:
            if s.kind == 'PATCH': sync_patch_mirrors(context, old)
            else: sync_mirrors(context, old)
        except Exception as e:
            diag.exc('live'); old["qp_mirror_warning"] = "mirror sync failed: " + _err_text(e)
    lines = _summary(old)
    for ln in lines: print(NM.LOG + " rebuild:", ln)
    return True, f"Rebuilt {old.name}" + (": " + lines[0] if lines else "")


class OBJECT_OT_quad_panel_select_patch(bpy.types.Operator):
    """Select the base faces this panel was built on (Edit Mode on the base)"""
    bl_idname = f"object.{NM.OP_PREFIX}_select_patch"
    bl_label = "Select Base Patch"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = panel_owner(context.active_object)
        return ob is not None and qp(ob).kind == 'PATCH' and qp(ob).base_object is not None

    def execute(self, context):
        s = qp(panel_owner(context.active_object)); base = s.base_object
        if context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        faces = set(patch.faces_from_attr(base.data, s.patch_attr))
        for p_ in base.data.polygons: p_.select = p_.index in faces
        for o in _vl_objs(context): o.select_set(False)
        base.select_set(True); context.view_layer.objects.active = base
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE')
        return {'FINISHED'}


class OBJECT_OT_quad_panel_refresh_cut(bpy.types.Operator):
    """Recompute the Inset cut of the active base (after deleting inset panels)"""
    bl_idname = f"object.{NM.OP_PREFIX}_refresh_cut"
    bl_label = "Refresh Inset Cut"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.type == 'MESH'

    def execute(self, context):
        ob = context.active_object; own = panel_owner(ob)
        base = qp(own).base_object if own and qp(own).kind == 'PATCH' else ob
        n = patch.refresh_cut(base, _inset_attrs(base)); _rep(self, {'INFO'}, f"{base.name}: {n} faces cut by inset panels")
        return {'FINISHED'}


class OBJECT_OT_quad_panel_to_scene(bpy.types.Operator):
    """Copy the active panel's settings into the sidebar settings used for new panels (Add / Panel from Selection)"""
    bl_idname = f"object.{NM.OP_PREFIX}_settings_to_scene"
    bl_label = "Use Panel Settings for New Panels"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return panel_owner(context.active_object) is not None

    def execute(self, context):
        own = panel_owner(context.active_object)
        copy_settings(qp(own), qp(context.scene))
        _rep(self, {'INFO'}, f"sidebar settings now follow {own.name}"); return {'FINISHED'}


# ------------------------------------------------------------------ v0.6: mirror twins
def _mirror_combos(s):
    import itertools
    axes = [a for a in 'XYZ' if getattr(s, 'mirror_' + a.lower())]
    out = []
    for r in range(1, len(axes) + 1): out += [''.join(c) for c in itertools.combinations(axes, r)]
    return out


def _remove_tree(ob):
    for o in [ob] + list(ob.children_recursive):
        d = o.data; bpy.data.objects.remove(o, do_unlink=True)
        if d is not None and getattr(d, "users", 1) == 0:
            (bpy.data.meshes if isinstance(d, bpy.types.Mesh) else bpy.data.curves).remove(d)


def mirror_ref(s):
    if s.wrap == 'OBJECT': return bpy.data.objects.get(s.wrap_object)
    return None


def sync_mirrors(context, body):
    """geometric live mirror twins of a surface/Add panel across the target's local planes (rebuilt with the panel)"""
    s = qp(body)
    for o in [o for o in bpy.data.objects if o.get("qp_mirror_of") == body.name]: _remove_tree(o)
    combos = _mirror_combos(s)
    if "qp_mirror_warning" in body: del body["qp_mirror_warning"]
    if not combos: return []
    ref = mirror_ref(s); twins = []; warn = []
    if getattr(s, 'mirror_mode', 'COPY') == 'REPROJECT' and ref is not None and s.wrap == 'OBJECT':
        return sync_mirrors_reproject(context, body, s, ref, combos)
    for c in combos:
        if ref is not None: M = surf.mirror_matrix(ref, c)
        else:
            M = Matrix.Identity(4)
            for a in c: M['XYZ'.index(a)]['XYZ'.index(a)] = -1
        tw = lay.mirror_mesh_copy(body, M, f"{body.name}_mir{c}")
        o_ = M @ body.matrix_world.translation
        tw.data.transform(Matrix.Translation(-o_)); tw.matrix_world = Matrix.Translation(o_)
        for col in body.users_collection: col.objects.link(tw)
        tw["qp_mirror_of"] = body.name; tw["qp_mirror_axes"] = c; tw["sp_role"] = "mirror"
        inv = tw.matrix_world.inverted()
        for ch in [o for o in body.children_recursive if o.type == 'MESH']:
            ct = lay.mirror_mesh_copy(ch, M, f"{ch.name}_mir{c}")
            for col in ch.users_collection: col.objects.link(ct)
            ct.parent = tw; ct.matrix_parent_inverse = inv; ct["sp_role"] = "part"
        twins.append(tw)
        if ref is not None:
            try:
                T, _ = surface_target(s, ref); dev = surf.symmetry_deviation(T, c, ref)
                if dev > 1e-3: warn.append(f"target not symmetric across {c} ({dev * 1000:.1f} mm): the twin may float or sink")
            except Exception: pass
    if warn: body["qp_mirror_warning"] = "; ".join(warn); diag.log('WARNING', "; ".join(warn), 'mirror', body)
    return twins


_MIRROR_SKIP = {"mirror_x", "mirror_y", "mirror_z"}


def sync_patch_mirrors(context, body):
    """selection panels: the twin is a real stitched panel on the mirrored faces of the same base (live-linked:
    settings copied and rebuilt with the source)"""
    s = qp(body); base = s.base_object
    combos = _mirror_combos(s)
    have = {o.get("qp_mirror_axes"): o for o in bpy.data.objects if o.get("qp_mirror_of") == body.name}
    twins = []; warn = []
    for c in combos:
        tw = have.pop(c, None)
        if tw is None:
            faces = json.loads(body.get("qp_patch_faces", "[]"))
            mf = lay.mirrored_faces(base, faces, c) if base is not None else None
            if not mf:
                warn.append(f"no mirrored faces across {c} on {base.name if base else '?'}"); continue
            if set(mf) & set(faces):
                warn.append(f"mirror {c} overlaps the panel itself (selection crosses the mirror plane)"); continue
            ns = settings_ns(s)
            for k in _MIRROR_SKIP: setattr(ns, k, False)
            tw, _p, _c, _i = create_patch_panel(context, base, mf, ns, coll=body.users_collection[0] if body.users_collection else None)
            tw["qp_mirror_of"] = body.name; tw["qp_mirror_axes"] = c
            if body.get("qp_cage_cells"):
                cf = lay.face_cells(base.data)[0]; tw["qp_cage_cells"] = json.dumps(sorted({(int(cf[i]), 0.0, 1.0, 0.0, 1.0) for i in mf}))
        else:
            q = qp(tw); keep = {k: getattr(q, k) for k in ("patch_attr", "uid", "owner_name", "patch_anchor")}
            copy_settings(s, q)
            with quiet():
                for k in _MIRROR_SKIP: setattr(q, k, False)
                for k, v in keep.items(): setattr(q, k, v)
                q.is_panel = True; q.kind = 'PATCH'; q.base_object = base
            ok, msg = rebuild_panel(context, tw, fast=True)
            if not ok: warn.append(msg)
        twins.append(tw)
    for c, o in have.items():                     # axis switched off: remove its twin
        b_ = qp(o).base_object; _remove_tree(o)
        if b_ is not None: patch.refresh_cut(b_, _inset_attrs(b_))
    if warn: body["qp_mirror_warning"] = "; ".join(warn)
    elif "qp_mirror_warning" in body: del body["qp_mirror_warning"]
    return twins


# ------------------------------------------------------------------ v0.6: patterns
def _val(v):
    return tuple(v) if hasattr(v, '__len__') and not isinstance(v, str) else v


def settings_ns(t):
    from types import SimpleNamespace
    d = {k: _val(getattr(t, k)) for k in _PARAM_KEYS}; d['preset'] = t.preset
    return SimpleNamespace(**d)


def _sig(ns, extra):
    import hashlib
    return hashlib.blake2b(repr((sorted(vars(ns).items()), extra)).encode(), digest_size=10).hexdigest()


def pattern_items(ctrl):
    return sorted([o for o in bpy.data.objects if o.get("qp_pattern") == ctrl.name], key=lambda o: o.get("qp_index", 0))


def regenerate_pattern(context, ctrl, force=False):
    """(re)build a pattern's instances; unchanged instances (same settings + same target geometry) are kept"""
    import numpy as np
    _GEN[0] += 1
    t0 = time.perf_counter()
    pat = qpp(ctrl); tm = qp(ctrl)
    T, target = surface_target(tm)
    frame = resolve_placement(context, tm, T, target)
    p = params_from_props(tm)
    pls = lay.pattern_placements(T, frame, pat, (p.width, p.height), target, tm.align, tm.rotation, tuple(tm.wrap_axis))
    if len(pls) > 2000: raise ValueError(f"pattern: {len(pls)} instances (max 2000)")
    items = {o.get("qp_key", o.get("qp_index", -1)): o for o in pattern_items(ctrl)}
    coll = ctrl.users_collection[0] if ctrl.users_collection else context.scene.collection
    stitched = pat.kind == 'FILL' and pat.fill_mode == 'STITCHED'
    ws = None
    if stitched:
        sm = surf.subsurf_mod(target)
        lev = tm.surf_level if tm.surf_level >= 0 else (sm.levels if sm else 0)
        ws, _ = lay.ensure_work_surface(target, max(1, lev)) if sm is not None else (target, False)
    built = kept = 0; errors = []
    new_items = []
    tmp = bpy.data.collections.new("QP_pattern_tmp"); context.scene.collection.children.link(tmp)
    try:
        for k, d in enumerate(pls):
            ns = settings_ns(tm)
            if d.get('preset'):
                w_, h_ = ns.width, ns.height
                with quiet(): _apply_preset(ns, d['preset'])
                ns.preset = d['preset']; ns.width, ns.height = w_, h_
            f, s_, tt = T.st_at(d['P'], d['tri'])
            N = T.normal_at(d['P'], d['tri'])
            a = surf.align_vector(T, tm.align, d['P'], d['tri'], N, target, tuple(tm.wrap_axis))
            ns.wrap = 'OBJECT'; ns.wrap_object = target.name; ns.place_mode = 'PARAM'; ns.place_face = f; ns.place_s = s_; ns.place_t = tt
            ns.slide_u = ns.slide_v = 0.0; ns.rotation = round(lay.signed_angle(a, d['t1'], N), 6)
            ns.panel_scale = tm.panel_scale * d.get('scale', 1.0)
            if 'w' in d: ns.width = d['w'] / ns.panel_scale; ns.height = d['h'] / ns.panel_scale
            key = d.get('key', k)
            ob = items.pop(key, None)
            sig = _sig(ns, (T.sig, stitched, d.get('cell')))
            if ob is not None and (ob.get("qp_override") or (not force and ob.get("qp_sig") == sig)):
                ob["qp_index"] = k; kept += 1; new_items.append(ob); continue
            try:
                if stitched:
                    if ob is not None: _remove_tree(ob); ob = None
                    cells = [d['cell']]; faces = lay.faces_in_cells(ws.data, cells)
                    ns.patch_rotate = 0
                    body, parts, curves, info = create_patch_panel(context, ws, faces, ns, cells=cells, coll=coll)
                    ob = body
                else:
                    body, parts, curves, wrap = build_surface_panel(context, ns, f"{ctrl.name}_{k:03d}", tmp,
                                                                     parent=not (ob is not None and qp(ob).kind == 'ITEM'))
                    if ob is not None and qp(ob).kind == 'ITEM':
                        _swap_into(ob, body, parts, curves)
                        copy_settings(ns, qp(ob))
                    else:
                        if ob is not None: _remove_tree(ob)
                        for o in [body] + list(body.children_recursive):
                            for c_ in list(o.users_collection): c_.objects.unlink(o)
                            coll.objects.link(o)
                        ob = body; copy_settings(ns, qp(ob))
                with quiet():
                    q = qp(ob); q.is_panel = True; q.kind = 'PATCH' if stitched else 'ITEM'
                    if not stitched: q.uid = ob.name; q.owner_name = ob.name
                ob["qp_pattern"] = ctrl.name; ob["qp_index"] = k; ob["qp_key"] = key; ob["qp_sig"] = sig
                if not stitched: sync_mirrors(context, ob)
                else: sync_patch_mirrors(context, ob)
                built += 1; new_items.append(ob)
            except (patch.PatchError, core.OutlineError, core.WrapError, ValueError) as e:
                errors.append(f"#{k}: {e}"); diag.log('WARNING', f"instance #{k}: {e}", 'pattern', ctrl)
    finally:
        for o in list(tmp.objects): bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(tmp)
    for k, o in items.items():
        for tw in [x for x in bpy.data.objects if x.get("qp_mirror_of") == o.name]: _remove_tree(tw)
        b_ = qp(o).base_object if qp(o).kind == 'PATCH' else None
        _remove_tree(o)
        if b_ is not None: patch.refresh_cut(b_, _inset_attrs(b_))
    rep = dict(instances=len(pls), built=built, kept=kept, errors=errors[:20], ms=0.0, overlaps=[])
    if pat.check_overlaps and new_items and not stitched:
        twins = [x for x in bpy.data.objects if x.get("qp_mirror_of") in {o.name for o in new_items}]
        pairs = lay.find_overlaps(new_items + twins, pad=0.0)
        rep["overlaps"] = pairs[:50]
        bad = {n for pr in pairs for n in pr}
        for o in new_items + twins:
            if o.name in bad: o["qp_overlap"] = 1; o.color = (1.0, 0.15, 0.1, 1)
            elif "qp_overlap" in o: del o["qp_overlap"]; o.color = (1, 1, 1, 1)
    rep["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    ctrl["qp_pattern_report"] = json.dumps(rep)
    ctrl.matrix_world = Matrix.Translation(Vector(frame[0]))
    print(NM.LOG, f"pattern {ctrl.name}: {len(pls)} instances, built {built}, kept {kept}, {len(rep['overlaps'])} overlaps, {rep['ms']} ms"
          + (f", errors {errors[:3]}" if errors else ""))
    return rep


def _pat_update(self, context):
    if _QUIET[0] or _BUSY[0]: return
    ob = self.id_data
    scn = context.scene if context and context.scene else bpy.context.scene
    if not self.is_pattern or scn is None or not qp(scn).live_update: return
    _run_pattern_live(ob)


def _run_pattern_live(ob):
    _BUSY[0] = True
    try:
        regenerate_pattern(bpy.context, ob)
        if "qp_live_error" in ob: del ob["qp_live_error"]
        if qp(bpy.context.scene).stack_follow: cascade_from(bpy.context, [ob.name] + [o.name for o in pattern_items(ob)])
    except Exception as e:
        diag.exc('live'); ob["qp_live_error"] = _err_text(e)
    finally:
        _BUSY[0] = False


def _pprops():
    u = {'update': _pat_update}
    return dict(
        is_pattern=BoolProperty(name="Is Pattern", default=False),
        kind=EnumProperty(name="Pattern", items=[('LINEAR', "Linear", "a row along a surface direction or world axis"),
                                                 ('GRID', "Grid", "rows x columns on the surface"),
                                                 ('RADIAL', "Radial", "around an axis (target local axis or an object's Z)"),
                                                 ('CURVE', "Along Curve", "along a curve / edge-loop curve"),
                                                 ('FILL', "Fill Selection", "one panel per cage face, or N x M per face"),
                                                 ('TRIANGLE', "Triangle", "rows of 1, 2, 3 ... (Count = rows): tailpipe / vent clusters"),
                                                 ('HEX', "Hex", "hexagonal (staggered) grid: Count x Rows"),
                                                 ('RING', "Ring", "Count around the anchor on the surface (+ optional centre)"),
                                                 ('POINTS', "Points", "custom x,y offsets in the anchor frame, or the vertices / children of an object")],
                          default='LINEAR', **u),
        count=IntProperty(name="Count", default=4, min=1, max=500, **u),
        count_v=IntProperty(name="Rows", default=3, min=1, max=200, **u),
        pitch_mode=EnumProperty(name="Spacing", items=[('GAP', "Gap", "panel size + gap (surface distance)"), ('PITCH', "Pitch", "centre-to-centre surface distance")],
                                default='GAP', **u),
        gap_u=FloatProperty(name="Gap X", default=0.05, min=-5, max=50, unit='LENGTH', **u),
        gap_v=FloatProperty(name="Gap Y", default=0.05, min=-5, max=50, unit='LENGTH', **u),
        pitch_u=FloatProperty(name="Pitch X", default=0.5, min=0.001, max=50, unit='LENGTH', **u),
        pitch_v=FloatProperty(name="Pitch Y", default=0.5, min=0.001, max=50, unit='LENGTH', **u),
        direction=EnumProperty(name="Direction", items=[('PANEL_X', "Panel X", "along the panel's X on the surface"), ('PANEL_Y', "Panel Y", ""),
                                                        ('WORLD_X', "World X", "along world X projected on the surface"), ('WORLD_Y', "World Y", ""),
                                                        ('WORLD_Z', "World Z", "")], default='PANEL_X', **u),
        centered=BoolProperty(name="Centered", default=True, description="instances centred on the anchor (else start at it)", **u),
        offset_u=FloatProperty(name="Offset X", default=0.0, min=-50, max=50, unit='LENGTH', **u),
        offset_v=FloatProperty(name="Offset Y", default=0.0, min=-50, max=50, unit='LENGTH', **u),
        radial_axis=EnumProperty(name="Axis", items=[('X', "Target X", ""), ('Y', "Target Y", ""), ('Z', "Target Z", "")], default='Y', **u),
        radial_object=StringProperty(name="Axis Object", default="", description="optional: rotate about this object's Z axis", **u),
        radial_angle=FloatProperty(name="Angle", default=360.0, min=1.0, max=360.0, description="total angle (360 = full circle)", **u),
        curve_object=StringProperty(name="Curve", default="", **u),
        curve_fit=BoolProperty(name="Fit to Curve", default=True, description="spread Count evenly over the curve (else Spacing)", **u),
        fill_faces=StringProperty(name="Faces", default="", description="cage face indices (JSON)", **u),
        fill_n=IntProperty(name="Per Face X", default=1, min=1, max=32, **u),
        fill_m=IntProperty(name="Per Face Y", default=1, min=1, max=32, **u),
        fill_mode=EnumProperty(name="Fill Mode", items=[('PLACED', "Placed", "raised panels placed on the surface (separate solids)"),
                                                        ('STITCHED', "Stitched", "selection panels stitched into the SubD work surface: merge-ready skin")],
                               default='PLACED', **u),
        vary_presets=StringProperty(name="Vary Presets", default="", description="comma list, e.g. A1,B2 (size stays)", **u),
        vary_mode=EnumProperty(name="Vary", items=[('CYCLE', "Cycle", ""), ('RANDOM', "Random", "")], default='CYCLE', **u),
        vary_seed=IntProperty(name="Seed", default=0, min=0, **u),
        size_jitter=FloatProperty(name="Size Jitter", default=0.0, min=0.0, max=0.9, subtype='FACTOR', **u),
        rot_jitter=FloatProperty(name="Rot Jitter", default=0.0, min=0.0, max=180.0, description="degrees", **u),
        check_overlaps=BoolProperty(name="Check Overlaps", default=True, **u),
        ring_radius=FloatProperty(name="Radius", default=0.2, min=0.0, max=50, unit='LENGTH', description="ring: surface distance from the anchor", **u),
        ring_start=FloatProperty(name="Start Angle", default=90.0, min=-360, max=360, description="ring: angle of the first item (degrees, panel frame)", **u),
        ring_center=BoolProperty(name="Centre Item", default=False, description="ring: one more item on the anchor", **u),
        points_text=StringProperty(name="Points", default="-0.15,0; 0.15,0; 0,0.2", description="x,y; x,y ... surface offsets in metres in the anchor frame", **u),
        points_object=StringProperty(name="Points Object", default="", description="optional: use this mesh's vertices (or this empty's children) as positions", **u),
    )


class QuadPanelPattern(bpy.types.PropertyGroup):
    __annotations__ = _pprops()


def create_pattern(context, template, target, kind='LINEAR', faces=None, **kw):
    """new pattern controller (Empty) with template settings; returns (ctrl, report)"""
    ctrl = bpy.data.objects.new(f"QP_Pattern_{kind.title()}", None); ctrl.empty_display_type = 'ARROWS'
    ctrl.empty_display_size = 0.15
    coll = bpy.data.collections.new(ctrl.name); context.scene.collection.children.link(coll); coll.objects.link(ctrl)
    q = qp(ctrl); copy_settings(template, q)
    with quiet():
        q.is_panel = False; q.kind = 'PATTERN'; q.wrap = 'OBJECT'; q.wrap_object = target.name
        P = qpp(ctrl); P.is_pattern = True; P.kind = kind
        if faces is not None: P.fill_faces = json.dumps(list(faces))
        for k, v in kw.items(): setattr(P, k, v)
    _BUSY[0] = True
    try: rep = regenerate_pattern(context, ctrl)
    finally: _BUSY[0] = False
    return ctrl, rep


# ------------------------------------------------------------------ v0.6: follow the target (cage edits)
_DIRTY = set()
_FOLLOW_STATS = dict(runs=0, last_ms=0.0, last=[])


_GEN = [0]
_FT_CACHE = {}


def followed_targets():
    key = (len(bpy.data.objects), _GEN[0])
    if _FT_CACHE.get("key") == key: return _FT_CACHE["names"]
    names = _followed_targets()
    for o in bpy.data.objects:
        if o.get("qp_pipe"):
            for k in ("qp_pipe_curve", "qp_pipe_target"):
                if o.get(k): names.add(o[k])
        if o.get("qp_lines") and o.get("qp_lines_target"): names.add(o["qp_lines_target"])      # v0.12 panel lines
    _FT_CACHE["key"] = key; _FT_CACHE["names"] = names
    return names


def _followed_targets():
    names = set()
    for o in bpy.data.objects:
        q = getattr(o, NM.PROP, None)
        if q is None: continue
        if q.wrap == 'OBJECT' and q.wrap_object and q.follow_target and ((q.is_panel and q.kind in ('ADD', 'ITEM')) or q.kind == 'PATTERN'):
            names.add(q.wrap_object)
        if o.get("qp_work_of"): names.add(o["qp_work_of"])
        if q.panel_type == 'CUSTOM' and q.custom_source and q.follow_target and ((q.is_panel and q.kind in ('ADD', 'ITEM')) or q.kind == 'PATTERN'):
            names.add(q.custom_source)        # v0.12: editing the source of a Custom Mesh rebuilds its panels
    return names


def follow_flush(context=None, names=None):
    """rebuild everything that depends on the dirty targets (work surface, surface panels, patterns, mirrors)"""
    context = context or bpy.context
    names = set(names) if names is not None else set(_DIRTY)
    _DIRTY.difference_update(names)
    if not names: return {}
    t0 = time.perf_counter(); out = dict(targets=sorted(names), rebuilt=[], patterns=[], work_surfaces=[], errors=[])
    _BUSY[0] = True
    try:
        for nm in names:
            tg = bpy.data.objects.get(nm)
            if tg is None: continue
            surf.invalidate(nm)
            ws = lay.work_surface_of(tg)
            if ws is not None:
                same, ms = lay.update_work_surface(ws, tg); out["work_surfaces"].append((ws.name, same, round(ms, 1)))
                for o in [o for o in bpy.data.objects if qp(o).is_panel and qp(o).kind == 'PATCH' and qp(o).base_object == ws
                          and not o.get("qp_mirror_of")]:
                    ok, msg = rebuild_panel(context, o, fast=True)
                    (out["rebuilt"] if ok else out["errors"]).append(o.name if ok else msg)
            for onm in [o.name for o in bpy.data.objects]:
                o = bpy.data.objects.get(onm)      # pattern regeneration removes / replaces objects while we iterate
                if o is None: continue
                q = qp(o)
                is_src = q.panel_type == 'CUSTOM' and q.custom_source == nm and q.follow_target      # v0.12 custom mesh source
                if q.kind == 'PATTERN' and (q.wrap_object == nm or is_src) and q.follow_target:
                    try: regenerate_pattern(context, o); out["patterns"].append(o.name)
                    except Exception as e: out["errors"].append(f"{o.name}: {_err_text(e)}")
                elif q.is_panel and q.kind == 'ADD' and ((q.wrap == 'OBJECT' and q.wrap_object == nm) or is_src) and q.follow_target:
                    ok, msg = rebuild_panel(context, o, fast=True)
                    (out["rebuilt"] if ok else out["errors"]).append(o.name if ok else msg)
                elif q.is_panel and q.kind == 'ITEM' and q.wrap_object == nm and o.get("qp_override") and q.follow_target:
                    ok, msg = rebuild_panel(context, o, fast=True)
                    (out["rebuilt"] if ok else out["errors"]).append(o.name if ok else msg)
        for o in [o for o in bpy.data.objects if o.get("qp_pipe") and (o.get("qp_pipe_curve") in names or o.get("qp_pipe_target") in names)]:
            try: rebuild_pipe(context, o); out.setdefault("pipes", []).append(o.name)
            except Exception as e: out["errors"].append(f"{o.name}: {_err_text(e)}"); diag.log('ERROR', _err_text(e), 'pipe', o)
        for o in [o for o in bpy.data.objects if o.get("qp_lines") and o.get("qp_lines_target") in names]:      # v0.12
            try: qlines.rebuild_lines(context, o); out.setdefault("lines", []).append(o.name)
            except Exception as e: out["errors"].append(f"{o.name}: {_err_text(e)}"); diag.log('ERROR', _err_text(e), 'lines', o)
        if qp(context.scene).stack_follow:
            seeds = list(out["rebuilt"]) + [i.name for pn in out["patterns"] if bpy.data.objects.get(pn) for i in pattern_items(bpy.data.objects[pn])]
            seeds = [x for x in seeds if isinstance(x, str) and x in bpy.data.objects]
            if seeds: out["stack"] = cascade_from(context, seeds, seen=set(names))
    finally:
        _BUSY[0] = False
    for e in out["errors"]: diag.log('ERROR', e, 'follow')
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _FOLLOW_STATS["runs"] += 1; _FOLLOW_STATS["last_ms"] = out["ms"]; _FOLLOW_STATS["last"] = out
    print(NM.LOG, "follow:", json.dumps(out)[:400])
    return out


def _follow_timer():
    if not _DIRTY: return None
    ctx = bpy.context; scn = qp(ctx.scene)
    if ctx.mode != 'OBJECT' and not scn.follow_in_edit: return 0.5
    try:
        follow_flush(ctx)
        bpy.ops.ed.undo_push(message=f"{NM.UI_LABEL} follow target")
    except Exception:
        diag.exc('live')
    return None


def _follow_note(scene, depsgraph):
    if _BUSY[0] or _QUIET[0]: return
    scn = qp(scene)
    if not scn.follow_live: return
    upd = set()
    for u in depsgraph.updates:
        idd = u.id
        if isinstance(idd, bpy.types.Object) and (u.is_updated_geometry or u.is_updated_transform):
            upd.add(getattr(idd, "original", idd).name)
    if not upd: return
    hit = upd & followed_targets()
    if not hit: return
    _DIRTY.update(hit)
    if bpy.app.timers.is_registered(_follow_timer): bpy.app.timers.unregister(_follow_timer)
    bpy.app.timers.register(_follow_timer, first_interval=scn.follow_throttle)


class QuadPanelSettings(bpy.types.PropertyGroup):
    __annotations__ = dict(_props(False),
                           is_panel=BoolProperty(name="Is Panel", default=False),
                           kind=EnumProperty(name="Kind", items=[('ADD', "Add", ""), ('PATCH', "Selection", ""), ('STRIP', "Strip", ""),
                                                                 ('ITEM', "Pattern Item", ""), ('PATTERN', "Pattern", "")], default='ADD'),
                           follow_live=BoolProperty(name="Follow Targets", default=True,
                                                    description="scene: rebuild panels when their target / cage changes (throttled)"),
                           follow_in_edit=BoolProperty(name="Follow in Edit Mode", default=False,
                                                       description="scene: also rebuild while the cage is in Edit Mode (else on leaving it)"),
                           follow_throttle=FloatProperty(name="Throttle", default=0.25, min=0.02, max=5.0, unit='TIME_ABSOLUTE',
                                                         description="scene: wait this long after the last cage change before rebuilding"),
                           base_object=PointerProperty(name="Base", type=bpy.types.Object),
                           patch_attr=StringProperty(name="Patch Attribute", default=""),
                           uid=StringProperty(name="UID", default=""),
                           owner_name=StringProperty(name="Owner", default="", description="object name at build (detects Shift+D / Alt+D copies)"),
                           live_update=BoolProperty(name="Live Update", default=True,
                                                    description="rebuild the active panel immediately whenever one of its settings changes (scene-wide switch)"),
                           items_all=BoolProperty(name="Show All", default=False, description="scene: list every surface item (else the first 12)"),
                           stack_follow=BoolProperty(name="Stacked Follow", default=True,
                                                     description="scene: when a panel is rebuilt, rebuild the panels, patterns and pipes placed on it (in dependency order)"),
                           patch_anchor=StringProperty(name="Patch Anchor", default="",
                                                       description="corner vertex indices + rotation used at build (keeps Rebuild orientation stable)"))


# ------------------------------------------------------------------ v0.6 operators
def hull_target(context):
    ob = context.active_object
    if ob is None: return None
    if ob.get("qp_hull_of"): return bpy.data.objects.get(ob["qp_hull_of"])
    if ob.get("qp_work_of"): return bpy.data.objects.get(ob["qp_work_of"])
    if ob.get("qp_mirror_of"): ob = bpy.data.objects.get(ob["qp_mirror_of"]) or ob
    own = panel_owner(ob)
    if own is not None:
        q = qp(own)
        if q.kind == 'PATCH' and q.base_object is not None:
            b = q.base_object; return bpy.data.objects.get(b["qp_work_of"]) if b.get("qp_work_of") else b
        if q.wrap == 'OBJECT': return bpy.data.objects.get(q.wrap_object)
    if qp(ob).kind == 'PATTERN': return bpy.data.objects.get(qp(ob).wrap_object)
    return ob if ob.type == 'MESH' else None


def hull_members(target):
    ws = lay.work_surface_of(target)
    bases = {target.name} | ({ws.name} if ws else set())
    stitched, shells = [], []
    for o in bpy.data.objects:
        q = qp(o)
        if not q.is_panel: continue
        if q.kind == 'PATCH' and q.base_object is not None and q.base_object.name in bases:
            (stitched if is_stitched(q) else shells).append(o)
        elif q.kind in ('ADD', 'ITEM') and q.wrap == 'OBJECT' and q.wrap_object == target.name:
            shells.append(o)
    names = {o.name for o in shells}
    shells += [o for o in bpy.data.objects if o.get("qp_mirror_of") in names and o.get("sp_role") == "mirror"]
    return ws, stitched, shells


class OBJECT_OT_qp_merge_hull(bpy.types.Operator):
    """Merge the target's panels into one generated hull object (non-destructive: panels stay live; run again to update).
    Stitched (selection / Fill-Stitched) panels are welded into the skin; placed raised panels are added as separate shells"""
    bl_idname = f"object.{NM.OP_PREFIX}_merge_hull"
    bl_label = "Merge to Hull"
    bl_options = {'REGISTER', 'UNDO'}
    level: IntProperty(name="Base Level", default=4, min=0, max=6, description="SubD level of the base when there is no work surface")
    subd_levels: IntProperty(name="SubD on Result", default=1, min=0, max=4)
    include_parts: BoolProperty(name="Include Parts", default=True, description="bolts and other parts as shells")
    check: BoolProperty(name="Overlap Check", default=True)

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and hull_target(context) is not None

    def execute(self, context):
        tg = hull_target(context)
        ws, stitched, shells = hull_members(tg)
        base = ws if ws is not None else (tg if (stitched and surf.subsurf_mod(tg) is None) else None)
        if stitched and ws is None and surf.subsurf_mod(tg) is not None:
            base = tg
        try:
            res, rep = lay.merge_to_hull(context, tg, stitched, shells, base=base, level=self.level, subd_levels=self.subd_levels,
                                         include_parts=self.include_parts)
        except Exception as e:
            diag.exc('live'); _rep(self, {'ERROR'}, "Merge to Hull failed: " + _err_text(e)); return {'CANCELLED'}
        st = core.mesh_stats(res.data, True)
        rep["stats"] = {k: st[k] for k in ("faces", "pct_quad", "tri", "ngon", "v3", "v5plus", "non_manifold", "boundary", "self_isect")}
        if st["faces"] >= 20000: rep["stats"]["self_isect"] = None      # mesh_stats skips the self-intersection scan above 20k faces
        if self.check:
            rep["overlaps"] = lay.find_overlaps(shells + stitched)[:50]
        res["qp_merge_report"] = json.dumps(rep)
        for o in _vl_objs(context): o.select_set(False)
        res.select_set(True); context.view_layer.objects.active = res
        msg = (f"{res.name}: {rep['stitched']} stitched (welded {rep['welded_verts']}+{rep['welded_panel_panel']} verts), {rep['shells']} shells, "
               f"{st['faces']} faces, quads {st['pct_quad']}%, non-manifold {st['non_manifold']}, self-isect {st['self_isect']}"
               + (f", {len(rep['overlaps'])} overlapping pairs" if rep.get('overlaps') else ""))
        print(NM.LOG, msg); _rep(self, {'WARNING'} if rep.get('overlaps') or st['ngon'] or st['tri'] else {'INFO'}, msg)
        return {'FINISHED'}


class OBJECT_OT_qp_work_surface(bpy.types.Operator):
    """SubD target: create / update / remove the work surface (the cage evaluated at a level, used to stitch selection panels)"""
    bl_idname = f"object.{NM.OP_PREFIX}_work_surface"
    bl_label = "Work Surface"
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(items=[('CREATE', "Create / Update", ""), ('REMOVE', "Remove", "")], default='CREATE')
    level: IntProperty(name="Level", default=4, min=1, max=6)

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and hull_target(context) is not None

    def execute(self, context):
        tg = hull_target(context)
        if self.action == 'REMOVE':
            ws = lay.work_surface_of(tg)
            if ws is None: _rep(self, {'INFO'}, "no work surface"); return {'CANCELLED'}
            users = [o.name for o in bpy.data.objects if qp(o).is_panel and qp(o).kind == 'PATCH' and qp(o).base_object == ws]
            if users: _rep(self, {'ERROR'}, f"{len(users)} panels are stitched into {ws.name}; delete them first"); return {'CANCELLED'}
            _remove_tree(ws)
            tg.display_type = tg.get("qp_prev_display", 'TEXTURED'); tg.hide_render = False
            if "qp_prev_display" in tg: del tg["qp_prev_display"]
            return {'FINISHED'}
        if surf.subsurf_mod(tg) is None: _rep(self, {'ERROR'}, f"{tg.name} has no Subdivision Surface modifier"); return {'CANCELLED'}
        ws, created = lay.ensure_work_surface(tg, self.level)
        if not created: lay.update_work_surface(ws, tg, self.level)
        _rep(self, {'INFO'}, f"{ws.name}: level {self.level}, {len(ws.data.polygons)} faces, {ws.get('qp_realise_ms')} ms")
        return {'FINISHED'}


class OBJECT_OT_qp_overlaps(bpy.types.Operator):
    """Check the target's panels (and mirrors) for overlaps; overlapping ones are coloured red"""
    bl_idname = f"object.{NM.OP_PREFIX}_overlaps"
    bl_label = "Check Overlaps"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return hull_target(context) is not None

    def execute(self, context):
        tg = hull_target(context); ws, st, sh = hull_members(tg)
        pairs = lay.find_overlaps(st + sh); bad = {n for p_ in pairs for n in p_}
        for o in st + sh:
            if o.name in bad: o["qp_overlap"] = 1; o.color = (1.0, 0.15, 0.1, 1)
            elif "qp_overlap" in o: del o["qp_overlap"]; o.color = (1, 1, 1, 1)
        tg["qp_overlaps"] = json.dumps(pairs[:100])
        _rep(self, {'WARNING'} if pairs else {'INFO'}, f"{len(pairs)} overlapping pairs" + (": " + ", ".join(f"{a}/{b}" for a, b in pairs[:4]) if pairs else ""))
        return {'FINISHED'}


def _template_for(context):
    own = panel_owner(context.active_object) if context.active_object else None
    if own is not None and qp(own).wrap == 'OBJECT': return qp(own), bpy.data.objects.get(qp(own).wrap_object), own
    ob = context.active_object
    if ob is not None and qp(ob).kind == 'PATTERN': return qp(ob), bpy.data.objects.get(qp(ob).wrap_object), None
    return qp(context.scene), (ob if ob is not None and ob.type == 'MESH' else None), None


class OBJECT_OT_qp_pattern_add(bpy.types.Operator):
    """Make a pattern from the active surface panel (its settings are the template) or from the sidebar settings on the active mesh"""
    bl_idname = f"object.{NM.OP_PREFIX}_pattern_add"
    bl_label = "Add Pattern"
    bl_options = {'REGISTER', 'UNDO'}
    kind: EnumProperty(name="Pattern", items=[('LINEAR', "Linear", ""), ('GRID', "Grid", ""), ('RADIAL', "Radial", ""), ('CURVE', "Along Curve", "")], default='LINEAR')
    count: IntProperty(name="Count", default=5, min=1, max=500)
    count_v: IntProperty(name="Rows", default=3, min=1, max=200)
    gap: FloatProperty(name="Gap", default=0.05, min=-5, max=50, unit='LENGTH')
    curve_object: StringProperty(name="Curve", default="")
    replace_source: BoolProperty(name="Replace Source Panel", default=True, description="delete the source panel (instance 0 takes its place)")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and context.active_object is not None

    def execute(self, context):
        tm, target, src = _template_for(context)
        if target is None: _rep(self, {'ERROR'}, "select a surface panel, or a mesh to place on"); return {'CANCELLED'}
        ns = settings_ns(tm)
        ns.wrap = 'OBJECT'; ns.wrap_object = target.name
        if src is None and ns.place_mode == 'CURSOR': pass
        try:
            ctrl, rep = create_pattern(context, ns, target, self.kind, count=self.count, count_v=self.count_v, gap_u=self.gap, gap_v=self.gap,
                                       curve_object=self.curve_object)
        except Exception as e:
            diag.exc('live'); _rep(self, {'ERROR'}, "pattern failed: " + _err_text(e)); return {'CANCELLED'}
        if src is not None and self.replace_source:
            for tw in [x for x in bpy.data.objects if x.get("qp_mirror_of") == src.name]: _remove_tree(tw)
            _remove_tree(src)
        for o in _vl_objs(context): o.select_set(False)
        ctrl.select_set(True); context.view_layer.objects.active = ctrl
        _rep(self, {'WARNING'} if rep['overlaps'] or rep['errors'] else {'INFO'},
                    f"{ctrl.name}: {rep['instances']} panels in {rep['ms']:.0f} ms" + (f", {len(rep['overlaps'])} overlaps" if rep['overlaps'] else ""))
        return {'FINISHED'}


class MESH_OT_qp_fill_selection(bpy.types.Operator):
    """Fill the selected cage faces with panels: one per face or N x M per face (Placed raised panels, or Stitched into the SubD work surface)"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_fill_selection"
    bl_label = "Fill Selection with Panels"
    bl_options = {'REGISTER', 'UNDO'}
    fill_n: IntProperty(name="Per Face X", default=1, min=1, max=32)
    fill_m: IntProperty(name="Per Face Y", default=1, min=1, max=32)
    gap: FloatProperty(name="Gap", default=0.04, min=0.0, max=5, unit='LENGTH')
    fill_mode: EnumProperty(name="Mode", items=[('PLACED', "Placed", ""), ('STITCHED', "Stitched", "")], default='PLACED')

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def execute(self, context):
        tg = context.edit_object
        bpy.ops.object.mode_set(mode='OBJECT')
        faces = [p_.index for p_ in tg.data.polygons if p_.select]
        if not faces: _rep(self, {'ERROR'}, "select cage faces"); return {'CANCELLED'}
        ns = settings_ns(qp(context.scene)); ns.wrap = 'OBJECT'; ns.wrap_object = tg.name; ns.align = 'CAGE_S'
        ns.place_mode = 'PARAM'; ns.place_face = faces[0]; ns.place_s = ns.place_t = 0.5
        try:
            ctrl, rep = create_pattern(context, ns, tg, 'FILL', faces=faces, fill_n=self.fill_n, fill_m=self.fill_m,
                                       gap_u=self.gap, gap_v=self.gap, fill_mode=self.fill_mode)
        except Exception as e:
            diag.exc('live'); _rep(self, {'ERROR'}, "fill failed: " + _err_text(e)); return {'CANCELLED'}
        for o in _vl_objs(context): o.select_set(False)
        ctrl.select_set(True); context.view_layer.objects.active = ctrl
        _rep(self, {'WARNING'} if rep['overlaps'] or rep['errors'] else {'INFO'}, f"{ctrl.name}: {rep['instances']} panels in {rep['ms']:.0f} ms")
        return {'FINISHED'}


class OBJECT_OT_qp_pattern_regen(bpy.types.Operator):
    """Rebuild every instance of the active pattern (also overridden ones are reset)"""
    bl_idname = f"object.{NM.OP_PREFIX}_pattern_regen"
    bl_label = "Rebuild Pattern"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and (qp(ob).kind == 'PATTERN' or ob.get("qp_pattern"))

    def execute(self, context):
        ob = context.active_object
        ctrl = ob if qp(ob).kind == 'PATTERN' else bpy.data.objects.get(ob["qp_pattern"])
        for o in pattern_items(ctrl):
            if "qp_override" in o: del o["qp_override"]
        try: rep = regenerate_pattern(context, ctrl, force=True)
        except Exception as e: _rep(self, {'ERROR'}, _err_text(e)); return {'CANCELLED'}
        _rep(self, {'INFO'}, f"{ctrl.name}: {rep['instances']} panels, {rep['ms']:.0f} ms"); return {'FINISHED'}


class OBJECT_OT_qp_make_independent(bpy.types.Operator):
    """Detach the active pattern instance: it becomes a normal surface panel with its own live settings"""
    bl_idname = f"object.{NM.OP_PREFIX}_make_independent"
    bl_label = "Make Independent"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        own = panel_owner(context.active_object) if context.active_object else None
        return own is not None and own.get("qp_pattern")

    def execute(self, context):
        own = panel_owner(context.active_object)
        for k in ("qp_pattern", "qp_index", "qp_key", "qp_sig", "qp_override"):
            if k in own: del own[k]
        with quiet():
            if qp(own).kind == 'ITEM': qp(own).kind = 'ADD'
        _rep(self, {'INFO'}, f"{own.name} is now an independent panel"); return {'FINISHED'}


class VIEW3D_OT_qp_capture_view(bpy.types.Operator):
    """Store the current view direction in the active panel / pattern and switch its projection to View"""
    bl_idname = f"view3d.{NM.OP_PREFIX}_capture_view"
    bl_label = "Capture View Direction"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.region_data is not None

    def execute(self, context):
        ob = context.active_object; own = panel_owner(ob) if ob else None
        t = qp(own) if own is not None else (qp(ob) if ob is not None and qp(ob).kind == 'PATTERN' else qp(context.scene))
        d = context.region_data.view_rotation @ Vector((0, 0, -1))
        with quiet(): t.proj_vector = d
        t.proj_mode = 'VIEW'            # one live rebuild
        _rep(self, {'INFO'}, f"view direction {tuple(round(x, 3) for x in d)}"); return {'FINISHED'}


class VIEW3D_OT_qp_pick_surface(bpy.types.Operator):
    """Click / drag on the target to place the active surface panel (or pattern anchor); Esc / right click cancels"""
    bl_idname = f"view3d.{NM.OP_PREFIX}_pick_surface"
    bl_label = "Place on Surface"
    bl_options = {'REGISTER', 'UNDO', 'BLOCKING'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        if ob is None or context.area is None or context.area.type != 'VIEW_3D': return False
        own = panel_owner(ob)
        return (own is not None and qp(own).wrap == 'OBJECT') or qp(ob).kind == 'PATTERN'

    def _holder(self, context):
        ob = context.active_object; own = panel_owner(ob)
        return (own, qp(own)) if own is not None else (ob, qp(ob))

    def _place(self, context, event, final=False):
        from bpy_extras import view3d_utils
        ob, t = self._holder(context)
        T, target = surface_target(t)
        co = (event.mouse_region_x, event.mouse_region_y)
        o = view3d_utils.region_2d_to_origin_3d(context.region, context.region_data, co)
        d = view3d_utils.region_2d_to_vector_3d(context.region, context.region_data, co)
        loc, nrm, idx, dist = T.tree.ray_cast(o, d)
        if loc is None: return False
        f, s_, tt = T.st_at(loc, idx)
        now = time.perf_counter()
        if not final and now - self._last < 0.06: return True
        self._last = now
        with quiet():
            t.place_mode = 'PARAM'; t.place_face = f; t.place_s = s_; t.place_t = tt; t.slide_u = 0.0; t.slide_v = 0.0
        if t.kind == 'PATTERN':
            if final: _run_pattern_live(ob)
        else:
            live_rebuild(context, ob)
        context.area.header_text_set(f"{NM.UI_LABEL}: face {f}  s {s_:.3f}  t {tt:.3f}  ({ob.get('qp_live_ms', 0):.0f} ms)  LMB drag / Esc")
        return True

    def invoke(self, context, event):
        ob, t = self._holder(context)
        self._backup = (t.place_mode, t.place_face, t.place_s, t.place_t, t.slide_u, t.slide_v)
        self._drag = False; self._last = 0.0
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set(f"{NM.UI_LABEL}: click / drag on the surface, Esc to cancel")
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type in {'RIGHTMOUSE', 'ESC'}:
            ob, t = self._holder(context)
            with quiet():
                t.place_mode, t.place_face, t.place_s, t.place_t, t.slide_u, t.slide_v = self._backup
            if t.kind == 'PATTERN': _run_pattern_live(ob)
            else: live_rebuild(context, ob)
            context.area.header_text_set(None); return {'CANCELLED'}
        if event.type == 'LEFTMOUSE':
            if event.value == 'PRESS':
                self._drag = True; self._place(context, event); return {'RUNNING_MODAL'}
            if event.value == 'RELEASE':
                self._place(context, event, final=True); context.area.header_text_set(None); return {'FINISHED'}
        if event.type == 'MOUSEMOVE' and self._drag:
            self._place(context, event); return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'} if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} else {'RUNNING_MODAL'}



# ------------------------------------------------------------------ v0.7: editing existing panels / patterns on the surface
def edit_holder(ob):
    """(holder, kind) for the active object: the panel body, a pattern controller, or (for a pattern instance) None"""
    if ob is None: return None, None
    if qp(ob).kind == 'PATTERN': return ob, 'PATTERN'
    own = panel_owner(ob)
    if own is not None and qp(own).wrap == 'OBJECT': return own, 'PANEL'
    return None, None


def refresh_holder(context, holder):
    if qp(holder).kind == 'PATTERN': _run_pattern_live(holder)
    else: live_rebuild(context, holder)


def surface_nudge(context, holder, du=0.0, dv=0.0, drot=0.0, smul=1.0, rebuild=True):
    """move / rotate / scale an existing surface panel or pattern ON the surface. du, dv: surface metres along the
    panel's own (rotated) X / Y; drot: degrees about the normal; smul: scale factor. Live-rebuilds the holder only
    (other panels and patterns are untouched)."""
    t = qp(holder); a = math.radians(t.rotation)
    su = du * math.cos(a) - dv * math.sin(a); sv = du * math.sin(a) + dv * math.cos(a)
    with quiet():
        t.slide_u = t.slide_u + su; t.slide_v = t.slide_v + sv
        t.rotation = ((t.rotation + drot + 180.0) % 360.0) - 180.0
        t.panel_scale = min(20.0, max(0.05, t.panel_scale * smul))
    if rebuild: refresh_holder(context, holder)


def holder_frame(context, holder):
    t = qp(holder); T, target = surface_target(t)
    return resolve_placement(context, t, T, target)


class VIEW3D_OT_qp_surface_transform(bpy.types.Operator):
    """Slide / rotate / scale the active surface panel or pattern ON the surface with the mouse (G / R / S switch,
    X / Y lock the slide axis, Ctrl snaps, LMB / Enter confirms, Esc / RMB cancels)"""
    bl_idname = f"view3d.{NM.OP_PREFIX}_surface_transform"
    bl_label = "Surface Transform"
    bl_options = {'REGISTER', 'UNDO', 'BLOCKING'}
    mode: EnumProperty(name="Mode", items=[('SLIDE', "Slide", ""), ('ROTATE', "Rotate", ""), ('SCALE', "Scale", "")], default='SLIDE')

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D' and edit_holder(context.active_object)[0] is not None

    def _vals(self, t): return (t.slide_u, t.slide_v, t.rotation, t.panel_scale)

    def _set(self, t, v):
        with quiet(): t.slide_u, t.slide_v, t.rotation, t.panel_scale = v

    def invoke(self, context, event):
        self.h, _ = edit_holder(context.active_object); t = qp(self.h)
        self._backup = self._vals(t); self._base = self._backup; self._last = 0.0; self._lock = None
        self._m0 = (event.mouse_region_x, event.mouse_region_y)
        P, tri, N, t1 = holder_frame(context, self.h)
        import numpy as np
        self._P = Vector(P); self._t1 = Vector(t1); self._t2 = Vector(np.cross(N, t1))
        context.window_manager.modal_handler_add(self); self._header(context)
        return {'RUNNING_MODAL'}

    def _header(self, context, extra=""):
        t = qp(self.h)
        context.area.header_text_set(f"{NM.UI_LABEL} {self.mode.title()}: slide {t.slide_u:+.3f} / {t.slide_v:+.3f} m, rot {t.rotation:+.1f}, "
                                     f"scale {t.panel_scale:.3f}{' lock ' + self._lock if self._lock else ''}  G/R/S, X/Y, Ctrl snap, LMB ok, Esc {extra}")

    def _apply(self, context, event, final=False):
        from bpy_extras import view3d_utils
        t = qp(self.h); su, sv, rot, sc = self._base
        mx, my = event.mouse_region_x - self._m0[0], event.mouse_region_y - self._m0[1]
        if self.mode == 'SLIDE':
            a = view3d_utils.region_2d_to_location_3d(context.region, context.region_data, self._m0, self._P)
            b = view3d_utils.region_2d_to_location_3d(context.region, context.region_data, (event.mouse_region_x, event.mouse_region_y), self._P)
            dW = b - a; du, dv = dW.dot(self._t1), dW.dot(self._t2)
            if self._lock == 'X': dv = 0.0
            elif self._lock == 'Y': du = 0.0
            if event.ctrl: du = round(du / 0.05) * 0.05; dv = round(dv / 0.05) * 0.05
            a_ = math.radians(rot)
            v = (su + du * math.cos(a_) - dv * math.sin(a_), sv + du * math.sin(a_) + dv * math.cos(a_), rot, sc)
        elif self.mode == 'ROTATE':
            d = mx * 0.5
            if event.ctrl: d = round(d / 15.0) * 15.0
            v = (su, sv, ((rot + d + 180.0) % 360.0) - 180.0, sc)
        else:
            f = max(0.05, 1.0 + mx / 300.0)
            if event.ctrl: f = round(f * 10) / 10
            v = (su, sv, rot, min(20.0, max(0.05, sc * f)))
        now = time.perf_counter()
        if not final and now - self._last < 0.06: return
        self._last = now; self._set(t, v); refresh_holder(context, self.h); self._header(context)

    def modal(self, context, event):
        t = qp(self.h)
        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            self._set(t, self._backup); refresh_holder(context, self.h); context.area.header_text_set(None); return {'CANCELLED'}
        if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self._apply(context, event, final=True); context.area.header_text_set(None); return {'FINISHED'}
        if event.value == 'PRESS' and event.type in {'G', 'R', 'S'}:
            self._base = self._vals(t); self._m0 = (event.mouse_region_x, event.mouse_region_y)
            self.mode = {'G': 'SLIDE', 'R': 'ROTATE', 'S': 'SCALE'}[event.type]; self._header(context); return {'RUNNING_MODAL'}
        if event.value == 'PRESS' and event.type in {'X', 'Y'}:
            self._lock = None if self._lock == event.type else event.type; self._header(context); return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE':
            self._apply(context, event); return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'} if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} else {'RUNNING_MODAL'}


class OBJECT_OT_qp_nudge(bpy.types.Operator):
    """Step the active surface panel / pattern along its own X / Y, rotate or scale it (sidebar buttons, undoable)"""
    bl_idname = f"object.{NM.OP_PREFIX}_nudge"
    bl_label = "Nudge on Surface"
    bl_options = {'REGISTER', 'UNDO'}
    du: FloatProperty(name="X", default=0.0, unit='LENGTH')
    dv: FloatProperty(name="Y", default=0.0, unit='LENGTH')
    drot: FloatProperty(name="Rotate", default=0.0)
    smul: FloatProperty(name="Scale", default=1.0, min=0.05, max=20)

    @classmethod
    def poll(cls, context):
        return edit_holder(context.active_object)[0] is not None

    def execute(self, context):
        h, _ = edit_holder(context.active_object)
        surface_nudge(context, h, self.du, self.dv, self.drot, self.smul); return {'FINISHED'}


def surface_items(target_name):
    """patterns and independent surface panels placed on one target"""
    pats, pans = [], []
    for o in bpy.data.objects:
        q = getattr(o, NM.PROP, None)
        if q is None or q.wrap != 'OBJECT' or q.wrap_object != target_name: continue
        if q.kind == 'PATTERN': pats.append(o)
        elif q.is_panel and q.kind in ('ADD', 'ITEM') and not o.get("qp_pattern") and not o.get("qp_mirror_of"): pans.append(o)
    return sorted(pats, key=lambda o: o.name), sorted(pans, key=lambda o: o.name)


class OBJECT_OT_qp_select_item(bpy.types.Operator):
    """Select this panel / pattern controller (to edit it in the sidebar)"""
    bl_idname = f"object.{NM.OP_PREFIX}_select_item"
    bl_label = "Select Item"
    bl_options = {'REGISTER', 'UNDO'}
    name: StringProperty()

    def execute(self, context):
        ob = bpy.data.objects.get(self.name)
        if ob is None: _rep(self, {'WARNING'}, f"{self.name} not found"); return {'CANCELLED'}
        if ob.name not in context.view_layer.objects: _rep(self, {'WARNING'}, f"{ob.name} is not in the view layer"); return {'CANCELLED'}
        for o in context.selected_objects: o.select_set(False)
        ob.hide_set(False); ob.select_set(True); context.view_layer.objects.active = ob
        return {'FINISHED'}


class OBJECT_OT_qp_select_pattern(bpy.types.Operator):
    """Select the pattern controller of the active pattern instance (edit the whole pattern)"""
    bl_idname = f"object.{NM.OP_PREFIX}_select_pattern"
    bl_label = "Edit Pattern"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        own = panel_owner(context.active_object) if context.active_object else None
        return own is not None and own.get("qp_pattern") and own["qp_pattern"] in bpy.data.objects

    def execute(self, context):
        own = panel_owner(context.active_object)
        return bpy.ops.object.__getattr__(f"{NM.OP_PREFIX}_select_item")(name=own["qp_pattern"])


def _boundary_loops_world(o):
    """ordered boundary loops of a panel body: lists of (vertex index, world position)"""
    import bmesh as _bm
    bm = _bm.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table()
    mw = o.matrix_world; adj = {}
    for e in bm.edges:
        if e.is_boundary:
            a, b = e.verts[0].index, e.verts[1].index; adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    co = {i: mw @ bm.verts[i].co for i in adj}; bm.free()
    loops = []; seen = set()
    for s0 in adj:
        if s0 in seen or len(adj[s0]) != 2: continue
        lp = [s0]; seen.add(s0); prev, cur = None, s0
        while True:
            nx = [x for x in adj[cur] if x != prev and (x not in seen or (x == s0 and len(lp) > 2))]
            if not nx or nx[0] == s0: break
            prev, cur = cur, nx[0]; lp.append(cur); seen.add(cur)
        loops.append([(i, co[i]) for i in lp])
    return loops


def weld_open(context, objs, tol=0.05, join=False):
    """weld the open ends of separate open panels: boundary loops of different panels with the same vertex count
    (= the same cross-section) whose centres are closer than tol are matched vertex by vertex (best cyclic shift and
    direction) and snapped to their midpoints; join=True also builds one welded mesh object (QP_Joined, the live
    panels are hidden, not deleted). Returns a report dict."""
    import bmesh as _bm
    L = [(k, lp) for k, o in enumerate(objs) for lp in _boundary_loops_world(o)]
    pairs = []; used = set(); gaps = []
    for x in range(len(L)):
        if x in used: continue
        ka, la = L[x]; ca = sum((p for _, p in la), Vector()) / len(la); best = None
        for y in range(len(L)):
            kb, lb = L[y]
            if y in used or kb == ka or len(lb) != len(la): continue
            cb = sum((p for _, p in lb), Vector()) / len(lb)
            if (ca - cb).length > tol: continue
            n = len(la)
            for rev in (False, True):
                lb_ = lb[::-1] if rev else lb
                for sh in range(n):
                    dmax = max((la[i][1] - lb_[(i + sh) % n][1]).length for i in range(n))
                    if best is None or dmax < best[0]: best = (dmax, y, rev, sh)
        if best is None or best[0] > tol: continue
        dmax, y, rev, sh = best; used.add(x); used.add(y)
        lb_ = L[y][1][::-1] if rev else L[y][1]; n = len(la)
        for i in range(n):
            pairs.append(((ka, la[i][0], la[i][1]), (L[y][0], lb_[(i + sh) % n][0], lb_[(i + sh) % n][1])))
            gaps.append((la[i][1] - lb_[(i + sh) % n][1]).length)
    for (ka, ia, pa), (kb, ib, pb) in pairs:
        mid = (pa + pb) * 0.5
        for k, i in ((ka, ia), (kb, ib)):
            o = objs[k]; o.data.vertices[i].co = o.matrix_world.inverted() @ mid
    for o in objs: o.data.update()
    rep = dict(objects=len(objs), pairs=len(pairs), max_gap_mm=round(max(gaps) * 1000, 3) if gaps else 0.0,
               mean_gap_mm=round(sum(gaps) / len(gaps) * 1000, 3) if gaps else 0.0)
    if join:
        bm = _bm.new()
        for o in objs:
            me = o.data.copy(); me.transform(o.matrix_world); bm.from_mesh(me); bpy.data.meshes.remove(me)
        nb0 = sum(1 for e in bm.edges if e.is_boundary)
        _bm.ops.remove_doubles(bm, verts=[v for v in bm.verts if v.is_boundary], dist=1e-5)
        nb1 = sum(1 for e in bm.edges if e.is_boundary)
        me = bpy.data.meshes.new("QP_Joined"); bm.to_mesh(me); bm.free()
        for mt in objs[0].data.materials: me.materials.append(mt)
        j = bpy.data.objects.new("QP_Joined", me)
        (objs[0].users_collection[0] if objs[0].users_collection else context.scene.collection).objects.link(j)
        for m_ in objs[0].modifiers:
            if m_.type == 'BEVEL':
                b_ = j.modifiers.new("Bevel", 'BEVEL'); b_.limit_method = 'WEIGHT'; b_.width = m_.width; b_.segments = m_.segments; b_.harden_normals = True
            elif m_.type == 'WEIGHTED_NORMAL':
                w_ = j.modifiers.new("WeightedNormal", 'WEIGHTED_NORMAL'); w_.keep_sharp = True
        for o in objs:
            for x in [o] + list(o.children_recursive): x.hide_set(True); x.hide_render = True
        j["qp_joined_from"] = json.dumps([o.name for o in objs])
        rep.update(joined=j.name, boundary_edges_before=nb0, boundary_edges_after=nb1)
    return rep


class OBJECT_OT_qp_weld_open(bpy.types.Operator):
    """Weld the open ends of the selected (open) panels: matching cross-section vertices are snapped together;
    Join also makes one welded mesh (QP_Joined; the live panels are hidden, not deleted)"""
    bl_idname = f"object.{NM.OP_PREFIX}_weld_open"
    bl_label = "Weld Open Ends"
    bl_options = {'REGISTER', 'UNDO'}
    tolerance: FloatProperty(name="Tolerance", default=0.05, min=0.00001, max=0.5, unit='LENGTH',
                             description="max distance between matching open-end vertices")
    join: BoolProperty(name="Join", default=True)

    @classmethod
    def poll(cls, context):
        return len([o for o in context.selected_objects if panel_owner(o) is o]) >= 2

    def execute(self, context):
        objs = [o for o in context.selected_objects if panel_owner(o) is o]
        rep = weld_open(context, objs, self.tolerance, self.join)
        context.scene[f"{NM.OP_PREFIX}_weld_report"] = json.dumps(rep)
        _rep(self, {'INFO'}, f"welded {rep['pairs']} vertex pairs (max gap {rep['max_gap_mm']} mm)"
                    + (f", joined into {rep['joined']}: open edges {rep['boundary_edges_before']} -> {rep['boundary_edges_after']}" if self.join else ""))
        return {'FINISHED'}


class MESH_OT_qp_curve_from_loop(bpy.types.Operator):
    """Make a curve on the evaluated (SubD) surface from the selected cage edge loop, for 'Along Curve' patterns"""
    bl_idname = f"mesh.{NM.OP_PREFIX}_curve_from_loop"
    bl_label = "Curve from Edge Loop"
    bl_options = {'REGISTER', 'UNDO'}
    samples: IntProperty(name="Samples per Edge", default=8, min=1, max=64)
    level: IntProperty(name="Eval Level", default=4, min=0, max=6)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def execute(self, context):
        import numpy as np
        tg = context.edit_object; bpy.ops.object.mode_set(mode='OBJECT'); me = tg.data
        edges = [e for e in me.edges if e.select]
        if not edges: _rep(self, {'ERROR'}, "select an edge loop"); return {'CANCELLED'}
        adj = {}
        for e in edges:
            a, b = e.vertices; adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
        start = next((v for v, l in adj.items() if len(l) == 1), edges[0].vertices[0]); chain = [start]; prev = None
        while True:
            nx = [v for v in adj[chain[-1]] if v != prev and v not in chain]
            if not nx: break
            prev = chain[-1]; chain.append(nx[0])
        cyclic = len(chain) > 2 and chain[0] in adj.get(chain[-1], [])
        T = surf.get_target(tg, self.level, True, True)
        # corner -> (face, corner st) lookup
        cmap = {}
        for p_ in me.polygons:
            vs = list(p_.vertices)
            if len(vs) == 4:
                for k, v in enumerate(vs): cmap.setdefault(v, []).append((p_.index, k, vs))
        quad = [(0, 0), (1, 0), (1, 1), (0, 1)]
        pts = []
        seq = chain + ([chain[0]] if cyclic else [])
        for a, b in zip(seq[:-1], seq[1:]):
            hit = None
            for (f, k, vs) in cmap.get(a, []):
                n_ = len(vs)
                if vs[(k + 1) % n_] == b: hit = (f, quad[k], quad[(k + 1) % 4]); break
                if vs[(k - 1) % n_] == b: hit = (f, quad[k], quad[(k - 1) % 4]); break
            if hit is None: continue
            f, sa, sb = hit
            for i in range(self.samples):
                u = i / self.samples
                P, tri = T.point_from_st(f, sa[0] + (sb[0] - sa[0]) * u, sa[1] + (sb[1] - sa[1]) * u)
                pts.append(T.project_point(P, tri))
        if not pts: _rep(self, {'ERROR'}, "the loop must run along quad cage edges"); return {'CANCELLED'}
        if not cyclic:
            f, sa, sb = hit; P, tri = T.point_from_st(f, *sb); pts.append(T.project_point(P, tri))
        cu = bpy.data.curves.new(f"QP_Loop_{tg.name}", 'CURVE'); cu.dimensions = '3D'
        sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
        for pt, q in zip(sp.points, pts): pt.co = (q[0], q[1], q[2], 1)
        sp.use_cyclic_u = cyclic
        ob = bpy.data.objects.new(cu.name, cu)
        for c in tg.users_collection: c.objects.link(ob)
        _rep(self, {'INFO'}, f"{ob.name}: {len(pts)} points on the level-{self.level} surface" + (" (cyclic)" if cyclic else ""))
        return {'FINISHED'}


class OBJECT_OT_qp_follow_now(bpy.types.Operator):
    """Rebuild everything that follows the active target now (work surface, panels, patterns, mirrors)"""
    bl_idname = f"object.{NM.OP_PREFIX}_follow_now"
    bl_label = "Update from Target"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and hull_target(context) is not None

    def execute(self, context):
        tg = hull_target(context); out = follow_flush(context, {tg.name})
        _rep(self, {'WARNING'} if out.get("errors") else {'INFO'},
                    f"{len(out.get('rebuilt', []))} panels, {len(out.get('patterns', []))} patterns rebuilt in {out.get('ms', 0):.0f} ms")
        return {'FINISHED'}


def draw_pattern_settings(lay_, ctrl):
    P = qpp(ctrl); col = lay_.column(); col.use_property_split = True; col.use_property_decorate = False
    b = col.box(); b.label(text=f"Pattern: {ctrl.name}", icon='MOD_ARRAY')
    b.prop(P, "kind")
    if P.kind in ('LINEAR', 'GRID'):
        r = b.column(align=True); r.prop(P, "count", text="Count X" if P.kind == 'GRID' else "Count")
        if P.kind == 'GRID': r.prop(P, "count_v")
        b.prop(P, "direction"); b.prop(P, "pitch_mode")
        r = b.column(align=True)
        if P.pitch_mode == 'GAP':
            r.prop(P, "gap_u")
            if P.kind == 'GRID': r.prop(P, "gap_v")
        else:
            r.prop(P, "pitch_u")
            if P.kind == 'GRID': r.prop(P, "pitch_v")
        r = b.column(align=True); r.prop(P, "offset_u")
        if P.kind == 'GRID': r.prop(P, "offset_v")
        b.prop(P, "centered")
    elif P.kind == 'RADIAL':
        b.prop(P, "count"); b.prop(P, "radial_axis"); b.prop_search(P, "radial_object", bpy.data, "objects"); b.prop(P, "radial_angle"); b.prop(P, "centered")
    elif P.kind == 'CURVE':
        b.prop_search(P, "curve_object", bpy.data, "objects", icon='CURVE_DATA'); b.prop(P, "count"); b.prop(P, "curve_fit")
        if not P.curve_fit: b.prop(P, "pitch_mode"); b.prop(P, "gap_u" if P.pitch_mode == 'GAP' else "pitch_u")
        b.prop(P, "offset_u")
    elif P.kind in ('TRIANGLE', 'HEX'):
        r = b.column(align=True); r.prop(P, "count", text="Rows" if P.kind == 'TRIANGLE' else "Count X")
        if P.kind == 'HEX': r.prop(P, "count_v")
        b.prop(P, "pitch_mode"); r = b.column(align=True)
        r.prop(P, "gap_u" if P.pitch_mode == 'GAP' else "pitch_u")
        if P.pitch_mode == 'PITCH': r.prop(P, "pitch_v", text="Row Pitch")
        r = b.column(align=True); r.prop(P, "offset_u"); r.prop(P, "offset_v"); b.prop(P, "centered")
    elif P.kind == 'RING':
        b.prop(P, "count"); b.prop(P, "ring_radius"); b.prop(P, "ring_start"); b.prop(P, "ring_center")
    elif P.kind == 'POINTS':
        b.prop(P, "points_text"); b.prop_search(P, "points_object", bpy.data, "objects")
        r = b.column(align=True); r.prop(P, "offset_u"); r.prop(P, "offset_v")
    else:
        b.label(text=f"{len(json.loads(P.fill_faces or '[]'))} cage faces")
        r = b.column(align=True); r.prop(P, "fill_n"); r.prop(P, "fill_m"); r.prop(P, "gap_u", text="Gap"); b.prop(P, "fill_mode")
    v = col.box(); v.label(text="Variation", icon='MOD_NOISE')
    v.prop(P, "vary_presets"); v.prop(P, "vary_mode"); v.prop(P, "vary_seed"); v.prop(P, "size_jitter"); v.prop(P, "rot_jitter")
    col.prop(P, "check_overlaps")
    rep = json.loads(ctrl.get("qp_pattern_report", "{}"))
    if rep:
        w = col.column(align=True); w.scale_y = 0.8
        w.label(text=f"{rep.get('instances')} panels: built {rep.get('built')}, kept {rep.get('kept')}, {rep.get('ms', 0):.0f} ms", icon='INFO')
        if rep.get("overlaps"): w.alert = True; w.label(text=f"{len(rep['overlaps'])} overlapping pairs (red)", icon='ERROR')
        for e in rep.get("errors", [])[:4]: w.label(text=e[:70], icon='CANCEL')
    if ctrl.get("qp_live_error"):
        e = col.column(); e.alert = True; e.label(text=str(ctrl["qp_live_error"])[:80], icon='CANCEL')
    col.operator(OBJECT_OT_qp_pattern_regen.bl_idname, icon='FILE_REFRESH')


def draw_placement(b, t):
    """v0.6 placement / projection block for Wrap = Surface (Object)"""
    b.prop_search(t, "wrap_object", bpy.data, "objects", icon='MESH_DATA', text="Target")
    r = b.row(align=True); r.prop(t, "surf_level"); r.prop(t, "surf_smooth", toggle=True, text="Smooth")
    tb = b.box(); tb.prop(t, "panel_type")
    if t.panel_type in ('OPEN', 'BAND'):
        r = tb.row(align=True); r.label(text="Open Sides")
        for k in ("open_left", "open_right", "open_bottom", "open_top"): r.prop(t, k, toggle=True)
        r = tb.row(align=True); r.prop(t, "seg_count"); r.prop(t, "seg_gap")
        if t.panel_type == 'BAND':
            tb.prop(t, "band_angle")
            tb.prop_search(t, "proj_object", bpy.data, "objects", icon='EMPTY_DATA', text="Axis Object")
            if not t.proj_object: tb.prop(t, "proj_cyl_axis", text="Axis")
            tb.label(text="Width = angle x anchor radius (Height = band width)", icon='INFO')
    if t.panel_type == 'OPEN':
        tb.prop_search(t, "chain_to", bpy.data, "objects", icon='LINKED')
    elif t.panel_type == 'FORM':
        tb.prop(t, "form_shape"); r = tb.row(align=True); r.prop(t, "form_height"); r.prop(t, "form_exponent")
        r = tb.row(align=True); r.prop(t, "form_blend", expand=True); tb.prop(t, "form_blend_width")
        tb.prop(t, "form_closed", toggle=True)
        r = tb.row(align=True); r.prop(t, "form_sink"); r.prop(t, "form_edge_sink")
        tb.label(text="Footprint = Width x Height", icon='INFO')
    elif t.panel_type == 'TUBE':
        tb.prop(t, "tube_shape"); c = tb.column(align=True)
        for k in ("tube_length", "tube_wall", "tube_flange", "tube_sink", "tube_depth"): c.prop(t, k)
        c.prop(t, "tube_align")
        c.prop(t, "tube_axis") if t.tube_align == 'AXIS' else c.prop(t, "tube_tilt")
        r = tb.row(align=True); r.prop(t, "tube_lip", expand=True); tb.prop(t, "tube_lip_r")
        r = tb.row(align=True); r.prop(t, "tube_rings"); r.prop(t, "tube_ring_h"); tb.prop(t, "tube_boss")
        if t.tube_shape == 'RRECT': tb.prop(t, "form_exponent")
    elif t.panel_type == 'CUSTOM':
        tb.prop_search(t, "custom_source", bpy.data, "objects", icon='MESH_DATA')
        tb.prop(t, "custom_conform"); tb.prop(t, "custom_fit")
        if t.custom_conform == 'MIXED':
            tb.prop(t, "custom_rigid_from")
            if t.custom_rigid_from != 'LOOSE': tb.prop(t, "custom_group")
            tb.prop(t, "custom_frame")
        if t.custom_conform != 'CONFORM': tb.prop(t, "custom_seat")
        r = tb.row(align=True); r.prop(t, "custom_sink"); r.prop(t, "custom_density")
        tb.label(text="Source: flat in XY, +Z up, origin = anchor" if t.custom_fit == 'TRUE' else "Footprint = Width x Height", icon='INFO')
    elif t.panel_type == 'POD':
        tb.prop(t, "pod_shape"); c = tb.column(align=True)
        for k in ("pod_height", "pod_rim", "pod_wall", "pod_depth", "tube_flange"): c.prop(t, k)
        tb.prop(t, "pod_inner")
        if t.pod_inner == 'TUBE': tb.prop(t, "pod_tube_len")
        if t.pod_shape == 'RRECT': tb.prop(t, "form_exponent")
    r = b.row(align=True); r.prop(t, "surf_side", expand=True)
    b.prop(t, "surf_offset")
    b.prop(t, "proj_mode")
    if t.proj_mode == 'AXIS': b.prop(t, "proj_axis"); b.prop(t, "proj_strict")
    elif t.proj_mode == 'VIEW':
        b.prop(t, "proj_vector"); b.operator(VIEW3D_OT_qp_capture_view.bl_idname, icon='VIEW_CAMERA')
    elif t.proj_mode in ('DIRECTION', 'CYLINDER', 'SPHERE'):
        b.prop_search(t, "proj_object", bpy.data, "objects", icon='EMPTY_DATA')
        if t.proj_mode == 'CYLINDER' and not t.proj_object: b.prop(t, "proj_cyl_axis")
    b.prop(t, "place_mode")
    if t.place_mode == 'PARAM':
        r = b.row(align=True); r.prop(t, "place_face", text="Face"); r.prop(t, "place_s"); r.prop(t, "place_t")
    elif t.place_mode == 'UV':
        r = b.row(align=True); r.prop(t, "place_u"); r.prop(t, "place_v"); b.prop(t, "uv_map")
    elif t.place_mode == 'POINT': b.prop(t, "place_point")
    b.prop(t, "align")
    if t.align == 'CUSTOM': b.prop(t, "wrap_axis")
    r = b.column(align=True); r.prop(t, "slide_u"); r.prop(t, "slide_v"); r.prop(t, "rotation"); r.prop(t, "panel_scale")
    if t.kind in ('ADD', 'ITEM', 'PATTERN'):
        e = b.row(align=True); e.label(text="On surface")
        for m_, ic in (('SLIDE', 'ORIENTATION_NORMAL'), ('ROTATE', 'DRIVER_ROTATIONAL_DIFFERENCE'), ('SCALE', 'FULLSCREEN_ENTER')):
            op = e.operator(VIEW3D_OT_qp_surface_transform.bl_idname, text="", icon=ic); op.mode = m_
        e.operator(VIEW3D_OT_qp_pick_surface.bl_idname, text="", icon='RESTRICT_SELECT_OFF')
    r = b.row(align=True); r.label(text="Mirror"); r.prop(t, "mirror_x", toggle=True); r.prop(t, "mirror_y", toggle=True); r.prop(t, "mirror_z", toggle=True)
    if t.mirror_x or t.mirror_y or t.mirror_z: b.prop(t, "mirror_mode")
    b.prop(t, "follow_target")


class VIEW3D_PT_qp_hull(bpy.types.Panel):
    bl_label = "Hull Workflow"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = NM.UI_CATEGORY

    def draw(self, context):
        lay_ = self.layout; scs = qp(context.scene)
        ob = context.active_object
        if context.mode == 'EDIT_MESH':
            c = lay_.column(align=True)
            c.operator(MESH_OT_qp_fill_selection.bl_idname, icon='MESH_GRID')
            c.operator(MESH_OT_qp_curve_from_loop.bl_idname, icon='CURVE_DATA')
            c.prop(scs, "subd_build")
            return
        tg = hull_target(context)
        if ob is not None and qp(ob).kind == 'PATTERN':
            draw_pattern_settings(lay_, ob)
        b = lay_.box(); b.label(text=f"Target: {tg.name if tg else '-'}", icon='MESH_DATA')
        if tg is not None:
            sm = surf.subsurf_mod(tg); ws = lay.work_surface_of(tg)
            if sm is not None: b.label(text=f"SubD cage: viewport {sm.levels} / render {sm.render_levels}, {len(tg.data.polygons)} cage faces")
            r = b.row(align=True)
            op = r.operator(OBJECT_OT_qp_work_surface.bl_idname, text="Work Surface" if ws is None else f"Update ({ws.get('qp_level')})", icon='MOD_SUBSURF')
            op.action = 'CREATE'
            if ws is not None:
                op = r.operator(OBJECT_OT_qp_work_surface.bl_idname, text="", icon='X'); op.action = 'REMOVE'
            c = b.column(align=True)
            c.operator(OBJECT_OT_qp_pattern_add.bl_idname, icon='MOD_ARRAY')
            c.operator(VIEW3D_OT_qp_pick_surface.bl_idname, icon='RESTRICT_SELECT_OFF')
            c.operator(OBJECT_OT_qp_overlaps.bl_idname, icon='MOD_BOOLEAN')
            c.operator(OBJECT_OT_qp_merge_hull.bl_idname, icon='AUTOMERGE_ON')
            c.operator(OBJECT_OT_qp_follow_now.bl_idname, icon='FILE_REFRESH')
            rep = json.loads(bpy.data.objects[tg.name + "_Hull"].get("qp_merge_report", "{}")) if (tg.name + "_Hull") in bpy.data.objects else {}
            if rep.get("stats"):
                w = b.column(align=True); w.scale_y = 0.8; st_ = rep["stats"]
                w.label(text=f"hull: {st_['faces']} faces, quads {st_['pct_quad']}%, non-manifold {st_['non_manifold']}", icon='INFO')
        f = lay_.box(); f.label(text="Follow", icon='LINKED')
        r = f.row(align=True); r.prop(scs, "follow_live", toggle=True); r.prop(scs, "follow_in_edit", toggle=True)
        f.prop(scs, "follow_throttle")
        if _FOLLOW_STATS["runs"]:
            f.label(text=f"last follow update {_FOLLOW_STATS['last_ms']:.0f} ms", icon='SORTTIME')
        if ob is not None and ob.get("qp_mirror_of"):
            lay_.label(text=f"Mirror twin of {ob['qp_mirror_of']} ({ob.get('qp_mirror_axes')})", icon='MOD_MIRROR')
        own = panel_owner(ob) if ob is not None else None
        if own is not None and own.get("qp_pattern"):
            r = lay_.row(); r.label(text=f"Instance {own.get('qp_index')} of {own['qp_pattern']}" + (" (edited)" if own.get("qp_override") else ""), icon='MOD_ARRAY')
            r.operator(OBJECT_OT_qp_select_pattern.bl_idname, text="", icon='MOD_ARRAY')
            r.operator(OBJECT_OT_qp_make_independent.bl_idname, text="", icon='UNLINKED')
        if tg is not None:
            pats, pans = surface_items(tg.name)
            if pats or pans:
                bi = lay_.box(); bi.label(text=f"Surface Items: {len(pats)} patterns, {len(pans)} panels", icon='OUTLINER')
                act = context.active_object.name if context.active_object else ""
                lim = 400 if scs.items_all else 12
                if len(pats + pans) > 12: bi.prop(scs, "items_all", text=f"Show all {len(pats + pans)}" if not scs.items_all else "Show all", toggle=True)
                for o in (pats + pans)[:lim]:
                    r = bi.row(align=True)
                    q_ = qp(o); n_ = len(pattern_items(o)) if q_.kind == 'PATTERN' else 0
                    lab = o.name + (f"  ({n_})" if q_.kind == 'PATTERN' else "") + (f"  [{q_.panel_type.title()}]" if q_.panel_type != 'PANEL' else "")
                    op = r.operator(OBJECT_OT_qp_select_item.bl_idname, text=lab, icon='MOD_ARRAY' if q_.kind == 'PATTERN' else 'MESH_PLANE',
                                    depress=(o.name == act)); op.name = o.name
                if len(pats + pans) > lim: bi.label(text=f"... {len(pats + pans) - lim} more")
        if len([o for o in context.selected_objects if panel_owner(o) is o]) >= 2:
            lay_.operator(OBJECT_OT_qp_weld_open.bl_idname, icon='AUTOMERGE_ON')
        if own is not None and own.get("qp_mirror_warning"):
            w = lay_.column(); w.alert = True; w.label(text=str(own["qp_mirror_warning"])[:80], icon='ERROR')


class VIEW3D_PT_quad_panel(bpy.types.Panel):
    bl_label = NM.UI_LABEL
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = NM.UI_CATEGORY

    def draw(self, context):
        lay = self.layout
        r = lay.row(align=True); r.scale_y = 1.4
        if context.mode == 'EDIT_MESH':
            op = r.operator(MESH_OT_quad_panel_from_selection.bl_idname, text="Panel from Selection", icon='FACESEL')
            op.from_sidebar = True
        else:
            op = r.operator(MESH_OT_quad_panel_add.bl_idname, text=f"Add {NM.UI_LABEL}", icon='ADD'); op.from_sidebar = True
        lay.operator(OBJECT_OT_quad_panel_topology.bl_idname, text="Topology check", icon='VIEWZOOM')
        own = panel_owner(context.active_object) if context.mode == 'OBJECT' else None
        if own is not None:
            s = qp(own)
            b = lay.box(); b.label(text=f"Active panel: {own.name}", icon='MOD_BUILD')
            if s.kind == 'PATCH':
                b.label(text=f"{s.sel_mode.title()} on {s.base_object.name if s.base_object else '(base missing)'}", icon='FACESEL')
            scs = qp(context.scene)
            rr = b.row(align=True); rr.scale_y = 1.3
            rr.prop(scs, "live_update", text="Live Update", toggle=True, icon='REC' if scs.live_update else 'PAUSE')
            rr.operator(OBJECT_OT_quad_panel_rebuild.bl_idname, text="Rebuild", icon='FILE_REFRESH')
            rr = b.row(align=True)
            if s.kind == 'PATCH': rr.operator(OBJECT_OT_quad_panel_select_patch.bl_idname, text="Select Patch", icon='RESTRICT_SELECT_OFF')
            rr.operator(OBJECT_OT_quad_panel_to_scene.bl_idname, text="Settings -> New Panels", icon='COPYDOWN')
            st_, other_ = duplicate_state(own)
            w = b.column(align=True); w.scale_y = 0.8
            if st_ == 'PATCH_COPY':
                w.alert = True
                w.label(text=f"Copy of {other_.name} on the same base faces:", icon='ERROR')
                w.label(text="  rebuild disabled (it would stack a 2nd panel there)")
            elif st_ == 'ADD_COPY':
                w.label(text=f"Copy of {other_.name}: independent on its first rebuild", icon='DUPLICATE')
            elif st_ == 'LINKED':
                w.label(text=f"Mesh shared with {len(other_)} object(s) (Alt+D):", icon='LINKED')
                w.label(text="  a rebuild gives this panel its own mesh")
            if own.get("qp_live_error"):
                e = b.column(align=True); e.alert = True; e.scale_y = 0.8
                e.label(text="Last rebuild failed (previous mesh kept):", icon='CANCEL')
                txt = str(own["qp_live_error"])
                for k in range(0, min(len(txt), 240), 60): e.label(text="  " + txt[k:k + 60])
            if own.get("qp_live_pending"):
                w.label(text="Live update waits for Object Mode", icon='TIME')
            if scs.live_update and "qp_live_ms" in own:
                w.label(text=f"last live rebuild {own['qp_live_ms']:.0f} ms", icon='SORTTIME')
            w.label(text="Rebuilds overwrite manual edits to the panel mesh", icon='ERROR')
            rep_ = b.column(align=True); rep_.scale_y = 0.8
            for ln in _summary(own):
                rep_.label(text=ln, icon='ERROR' if ln.startswith("!") or ln.startswith("  ") else 'INFO')
            lay.label(text="Panel settings (live):" if qp(context.scene).live_update else "Panel settings (edit, then Rebuild):")
            draw_settings(lay, s, kind='PATCH' if s.kind == 'PATCH' else 'ADD')
        elif context.mode == 'OBJECT' and context.active_object is not None and qp(context.active_object).kind == 'PATTERN':
            lay.prop(qp(context.scene), "live_update", text="Live Update", toggle=True)
            lay.label(text="Pattern template (all instances, live):", icon='MOD_ARRAY')
            draw_settings(lay, qp(context.active_object), kind='ADD')
        else:
            draw_settings(lay, qp(context.scene), kind='BOTH' if context.mode == 'EDIT_MESH' else 'ADD')


def menu_func(self, context):
    self.layout.operator(MESH_OT_quad_panel_add.bl_idname, text=NM.UI_LABEL, icon='MESH_GRID')


def menu_edit_func(self, context):
    self.layout.separator()
    self.layout.operator(MESH_OT_quad_panel_from_selection.bl_idname, text=NM.UI_LABEL + " from Selection", icon='MESH_GRID')
    self.layout.operator(MESH_OT_qp_fill_selection.bl_idname, icon='MOD_ARRAY')
    self.layout.operator(qlines.MESH_OT_qp_lines_mark.bl_idname, text="Mark Panel Lines", icon='EDGESEL').action = 'MARK'
    self.layout.operator(qlines.OBJECT_OT_qp_lines_add.bl_idname, icon='MOD_WIREFRAME')
    self.layout.operator(qlines.MESH_OT_qp_plate_selection.bl_idname, icon='FACESEL')
    self.layout.operator(qlines.MESH_OT_qp_round_cage.bl_idname, icon='MESH_CIRCLE')


MESH_OT_quad_panel_from_selection._prepare = MESH_OT_quad_panel_add._prepare
qlines.ON_REBUILD.append(lambda ob: _GEN.__setitem__(0, _GEN[0] + 1))      # the followed-targets cache

# ================================================================== v0.8: stacking, chaining, mirror re-project
def _qp_or_none(o):
    return qp(o) if (o is not None and getattr(o, NM.PROP, None) is not None) else None


def stack_parent_name(o):
    """the object o is built on (its surface target / chain parent / pipe target), or None"""
    if o is None: return None
    if o.get("qp_pipe"): return o.get("qp_pipe_target")
    q = _qp_or_none(o)
    if q is None: return None
    if q.kind == 'PATTERN' or (q.is_panel and q.kind in ('ADD', 'ITEM') and q.wrap == 'OBJECT'): return q.wrap_object or None
    return None


def stack_level(o, limit=64):
    n = 0; seen = set()
    while o is not None and n < limit:
        own = panel_owner(o) or o
        if own.name in seen: return -1
        seen.add(own.name); nm = stack_parent_name(own)
        if own.get("qp_pattern"): nm = nm or stack_parent_name(bpy.data.objects.get(own["qp_pattern"]))   # pattern items
        if not nm: break
        o = bpy.data.objects.get(nm); n += 1
    return n


def stack_check(self_ob, target):
    """refuse a target that is (directly or through other panels / patterns / chains) built on self_ob"""
    if self_ob is None or target is None: return
    if target == self_ob or panel_owner(target) == self_ob:
        raise ValueError(f"stacking: {self_ob.name} cannot be placed on itself")
    cur = target; seen = set(); depth = 0
    while cur is not None and depth < 64:
        own = panel_owner(cur) or cur
        if own.name in seen: raise ValueError(f"stacking cycle through {own.name}")
        seen.add(own.name)
        nm = stack_parent_name(own)
        if own.get("qp_pattern"): nm = nm or stack_parent_name(bpy.data.objects.get(own["qp_pattern"]))
        if not nm: return
        if nm == self_ob.name: raise ValueError(f"stacking cycle: {target.name} is already built (directly or indirectly) on {self_ob.name}")
        cur = bpy.data.objects.get(nm); depth += 1
    if depth >= 64: raise ValueError("stacking: more than 64 levels")


def dependents_of(name):
    out = []
    for o in bpy.data.objects:
        if o.get("qp_pipe"):
            if o.get("qp_pipe_target") == name or o.get("qp_pipe_curve") == name: out.append(o)
            continue
        q = _qp_or_none(o)
        if q is None or o.get("qp_mirror_of"): continue
        if q.kind == 'PATTERN' and q.wrap_object == name and q.follow_target: out.append(o)
        elif q.is_panel and q.kind == 'ADD' and q.wrap == 'OBJECT' and q.follow_target and (q.wrap_object == name or (q.panel_type == 'OPEN' and q.chain_to == name)):
            out.append(o)
        elif q.is_panel and q.kind == 'ITEM' and o.get("qp_override") and q.wrap_object == name and q.follow_target: out.append(o)
    return out


def cascade_from(context, names, seen=None, max_items=5000):
    """rebuild everything built on the given objects, level by level (breadth first); seen = cycle / duplicate guard"""
    t0 = time.perf_counter(); seen = set(seen or ()) | set(names); queue = list(names)
    out = dict(rebuilt=[], patterns=[], pipes=[], errors=[], levels=0)
    was = _BUSY[0]; _BUSY[0] = True
    try:
        level = 0
        while queue and len(out["rebuilt"]) + len(out["patterns"]) < max_items:
            nxt = []
            for nm in queue:
                surf.invalidate(nm)
                for d in dependents_of(nm):
                    if d.name in seen: continue
                    seen.add(d.name)
                    try:
                        if d.get("qp_pipe"):
                            rebuild_pipe(context, d); out["pipes"].append(d.name); nxt.append(d.name)
                        elif qp(d).kind == 'PATTERN':
                            regenerate_pattern(context, d); out["patterns"].append(d.name)
                            nxt += [d.name] + [i.name for i in pattern_items(d)]
                        else:
                            ok, msg = rebuild_panel(context, d, fast=True)
                            if ok: out["rebuilt"].append(d.name); nxt.append(d.name)
                            else: out["errors"].append(msg)
                    except Exception as e:
                        out["errors"].append(f"{d.name}: {_err_text(e)}"); diag.log('ERROR', _err_text(e), 'stack', d)
            queue = nxt; level += 1 if nxt else 0
        out["levels"] = level
    finally:
        _BUSY[0] = was
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _FOLLOW_STATS["last_stack"] = dict(out, rebuilt=len(out["rebuilt"]), patterns=len(out["patterns"]), pipes=len(out["pipes"]))
    if out["rebuilt"] or out["patterns"] or out["pipes"]:
        print(NM.LOG, f"stack: {len(out['rebuilt'])} panels, {len(out['patterns'])} patterns, {len(out['pipes'])} pipes, {out['levels']} levels, {out['ms']} ms")
    return out


def _chain_root(context, t, depth=0, seen=None):
    """(root wrap, x of t's strip centre in the root frame, parent params) for an Open Panel chained to another"""
    seen = seen or set()
    par = bpy.data.objects.get(t.chain_to)
    par = panel_owner(par) if par is not None else None
    if par is None: raise ValueError(f"Chain To: '{t.chain_to}' is not a QuadPlate panel")
    qs = qp(par)
    if qs.panel_type != 'OPEN': raise ValueError(f"Chain To: {par.name} is not an Open Panel")
    me = getattr(t, "id_data", None)
    if (isinstance(me, bpy.types.Object) and par == me) or par.name in seen or depth > 32:
        raise ValueError(f"Chain To: cycle through {par.name}")
    seen.add(par.name)
    pp = params_from_props(qs)
    wp = max(1, qs.seg_count) * pp.width + (max(1, qs.seg_count) - 1) * qs.seg_gap
    if qs.chain_to:
        root, xp, _, _ = _chain_root(context, qs, depth + 1, seen)
    else:
        root = make_surface_wrap(context, qs, max(wp, pp.height), qs.wrap_grid or 0.05); xp = 0.0
    return root, xp, wp, pp


def chain_setup(context, t, p):
    """v0.8 exact chaining: the panel is built in its chain parent's projection, shifted along X so that its left
    open end lands on exactly the same surface points as the parent's right end"""
    from dataclasses import replace as _rp
    root, xp, wp, pp = _chain_root(context, t)
    n = max(1, int(getattr(t, 'seg_count', 1))); w = n * p.width + (n - 1) * float(getattr(t, 'seg_gap', 0.0))
    dx = xp + wp / 2 + w / 2
    if not getattr(t, 'open_left', False):
        with quiet(): t.open_left = True
    note = []
    if abs(p.height - pp.height) > 1e-9 or abs(p.grid - pp.grid) > 1e-9: note.append("height / grid taken from the chain parent")
    if getattr(p, 'metric_offsets', False): note.append("Constant Offsets off for chained panels")
    p = _rp(p, height=pp.height, grid=pp.grid, metric_offsets=False)
    par = panel_owner(bpy.data.objects.get(t.chain_to))
    if not qp(par).open_right: note.append(f"{par.name} has no open right side: the ends meet but do not weld")
    return qtypes.ShiftWrap(root, dx), p, dict(parent=par.name, dx=round(dx, 6), notes=note)


def sync_mirrors_reproject(context, body, s, ref, combos):
    """mirror twins rebuilt ON the target at the mirrored anchor (asymmetric targets: the twin sits on the surface)"""
    twins = []; warn = []
    T, _ = surface_target(s, ref)
    P, tri, N, t1 = resolve_placement(context, s, T, ref)
    coll = body.users_collection[0] if body.users_collection else context.scene.collection
    for c in combos:
        Mx = surf.mirror_matrix(ref, c); M3 = Mx.to_3x3()
        Pm = np.array(Mx @ Vector(P)); t1m = np.array(M3 @ Vector(t1))
        Pn, trn = T.nearest(Pm); Nn = T.normal_at(Pn, trn)
        ns = settings_ns(s)
        ns.mirror_x = ns.mirror_y = ns.mirror_z = False; ns.mirror_mode = 'COPY'
        ns.wrap = 'OBJECT'; ns.wrap_object = ref.name
        f_, s_, tt = T.st_at(Pn, trn); ns.place_mode = 'PARAM'; ns.place_face = f_; ns.place_s = s_; ns.place_t = tt
        ns.slide_u = ns.slide_v = 0.0
        a = surf.align_vector(T, s.align, Pn, trn, Nn, ref, tuple(s.wrap_axis))
        tm = T.tangent(t1m, Nn)
        ns.rotation = round(lay.signed_angle(a, tm if tm is not None else a, Nn), 6)
        ns.tube_tilt = -float(getattr(s, 'tube_tilt', 0.0)); ns.chain_to = ""
        if hasattr(s, 'tube_axis'): ns.tube_axis = tuple(M3 @ Vector(tuple(s.tube_axis)))     # aim axis mirrored too
        tw, parts, curves, _w = build_surface_panel(context, ns, f"{body.name}_mir{c}", coll)
        tw["qp_mirror_of"] = body.name; tw["qp_mirror_axes"] = c; tw["sp_role"] = "mirror"; tw["qp_mirror_mode"] = "REPROJECT"
        d = float(np.linalg.norm(np.asarray(Pn) - Pm))
        if d > 1e-3: warn.append(f"{c}: target asymmetric by {d * 1000:.1f} mm at the anchor (twin re-projected onto the surface)")
        twins.append(tw)
    if warn: body["qp_mirror_warning"] = "; ".join(warn); diag.log('INFO', "; ".join(warn), 'mirror', body)
    return twins


# ================================================================== v0.8: pipes / ribs
def _pipe_update(self, context):
    if _QUIET[0] or _BUSY[0]: return
    ob = self.id_data
    if not ob.get("qp_pipe"): return
    try:
        _BUSY[0] = True; rebuild_pipe(context, ob)
        if "qp_live_error" in ob: del ob["qp_live_error"]
    except Exception as e:
        ob["qp_live_error"] = _err_text(e); diag.log('ERROR', _err_text(e), 'pipe', ob)
    finally:
        _BUSY[0] = False


def _pipe_props():
    u = {'update': _pipe_update}
    return dict(
        curve=StringProperty(name="Curve", default="", description="curve (or edge mesh) the pipe follows", **u),
        target=StringProperty(name="Surface", default="", description="surface the pipe hugs (empty: follow the curve as drawn)", **u),
        section=EnumProperty(name="Section", items=[('PIPE', "Pipe / Cable", "round"), ('RIB', "Rib", "rounded rectangle standing on the surface")], default='PIPE', **u),
        radius=FloatProperty(name="Radius", default=0.02, min=0.001, max=5.0, unit='LENGTH', **u),
        rib_w=FloatProperty(name="Rib Width", default=0.03, min=0.002, max=5.0, unit='LENGTH', **u),
        rib_h=FloatProperty(name="Rib Height", default=0.04, min=0.002, max=5.0, unit='LENGTH', **u),
        offset=FloatProperty(name="Offset", default=0.01, min=-1.0, max=10.0, unit='LENGTH', description="gap between the surface and the pipe", **u),
        sink=FloatProperty(name="Sink", default=0.003, min=0.0, max=1.0, unit='LENGTH', description="rib: base below the surface", **u),
        follow=EnumProperty(name="Follow", items=[('SURFACE', "Surface", "project the curve onto the surface"), ('CURVE', "Curve", "use the curve as drawn")], default='SURFACE', **u),
        step=FloatProperty(name="Step", default=0.03, min=0.002, max=5.0, unit='LENGTH', description="sample spacing along the path", **u),
        sides=IntProperty(name="Sides", default=12, min=8, max=64, step=4, description="ring points (rounded to a multiple of 4)", **u),
        clamp_every=FloatProperty(name="Clamp Spacing", default=0.0, min=0.0, max=50.0, unit='LENGTH', description="0 = no clamps", **u),
        clamp_len=FloatProperty(name="Clamp Length", default=0.03, min=0.002, max=2.0, unit='LENGTH', **u),
        clamp_th=FloatProperty(name="Clamp Thickness", default=0.006, min=0.001, max=1.0, unit='LENGTH', **u),
        feet=BoolProperty(name="Feet", default=True, description="saddle foot from each clamp down to the surface", **u),
        junctions=BoolProperty(name="Junctions", default=True, description="a ball fitting where 3 or more paths meet", **u),
        junction_scale=FloatProperty(name="Junction Size", default=1.35, min=1.05, max=4.0, **u),
        surf_level=IntProperty(name="Level", default=3, min=-1, max=6, description="SubD level of the surface to hug (-1: modifier)", **u),
        # v0.10: landing ends, railings, mirror
        mode=EnumProperty(name="Mode", items=[('PIPE', "Pipe", "one sweep along the curve"),
                                              ('RAILING', "Railing", "top rail at a height over the surface, mid rails and posts landing on the surface")], default='PIPE', **u),
        ends=EnumProperty(name="Ends", items=[('CAP', "Cap", "flat quad caps"), ('LAND_BOTH', "Land Both", "both free ends bend down to the surface"),
                                              ('LAND_START', "Land Start", ""), ('LAND_END', "Land End", "")], default='CAP', **u),
        foot=EnumProperty(name="Foot", items=[('NONE', "None", "the end goes straight into the surface"), ('FLANGE', "Flange", "round flange with a fillet"),
                                              ('PLATE', "Base Plate", "square base plate with a fillet")], default='FLANGE', **u),
        foot_size=FloatProperty(name="Foot Size", default=0.045, min=0.002, max=5.0, unit='LENGTH', description="flange radius / half width of the base plate", **u),
        foot_th=FloatProperty(name="Foot Thickness", default=0.006, min=0.0005, max=1.0, unit='LENGTH', **u),
        land_reach=FloatProperty(name="Landing Reach", default=0.0, min=0.0, max=10.0, unit='LENGTH', description="how far the end runs on while it bends down (0 = auto)", **u),
        land_sink=FloatProperty(name="Landing Sink", default=0.003, min=0.0, max=1.0, unit='LENGTH', description="how deep the end / foot goes below the surface (Union stitches it in)", **u),
        rail_height=FloatProperty(name="Rail Height", default=0.25, min=0.01, max=50.0, unit='LENGTH', description="height of the top rail centre over the surface", **u),
        rail_up=EnumProperty(name="Posts Up", items=[('WORLD', "Vertical", "posts stand vertical (world Z), rails at the height above the surface point below"),
                                                    ('NORMAL', "Surface Normal", "posts and rail height follow the surface normal")], default='WORLD', **u),
        rail_ends=EnumProperty(name="Rail Ends", items=[('POST', "End Posts", "rails end on a post"), ('LAND', "Land", "rails bend down to the surface")], default='POST', **u),
        mid_rails=IntProperty(name="Mid Rails", default=1, min=0, max=8, **u),
        mid_radius=FloatProperty(name="Mid Rail Radius", default=0.012, min=0.001, max=5.0, unit='LENGTH', **u),
        post_mode=EnumProperty(name="Posts", items=[('SPACING', "Spacing", ""), ('COUNT', "Count", "")], default='SPACING', **u),
        post_spacing=FloatProperty(name="Post Spacing", default=0.4, min=0.01, max=50.0, unit='LENGTH', **u),
        post_count=IntProperty(name="Post Count", default=5, min=0, max=500, **u),
        post_radius=FloatProperty(name="Post Radius", default=0.016, min=0.001, max=5.0, unit='LENGTH', **u),
        mirror=EnumProperty(name="Mirror", items=[('NONE', "None", ""), ('X', "X", "also build the paths mirrored across the surface object's X plane"),
                                                  ('Y', "Y", "also build the paths mirrored across the surface object's Y plane")], default='NONE', **u),
    )


class QuadPlatePipe(bpy.types.PropertyGroup):
    __annotations__ = _pipe_props()


def pipe_settings(ob):
    return getattr(ob, NM.PROP + "_pipe")


def rebuild_pipe(context, ob):
    _GEN[0] += 1
    q = pipe_settings(ob)
    cob = bpy.data.objects.get(q.curve)
    if cob is None: raise ValueError(f"pipe: curve '{q.curve}' not found")
    tg = bpy.data.objects.get(q.target) if q.target else None
    if tg is not None and (tg == ob): raise ValueError("pipe: the pipe cannot hug itself")
    T = surf.get_target(tg, q.surf_level, False, True) if tg is not None else None
    k = max(2, int(round(q.sides / 4)))
    o = dict(section=q.section, radius=q.radius, rib_w=q.rib_w, rib_h=q.rib_h, offset=q.offset, sink=q.sink, follow=q.follow,
             step=q.step, k=k, clamp_every=q.clamp_every, clamp_len=q.clamp_len, clamp_th=q.clamp_th, feet=q.feet,
             junctions=q.junctions, junction_scale=q.junction_scale, up=(0.0, 0.0, 1.0),
             mode=q.mode, ends=q.ends, foot=q.foot, foot_size=q.foot_size, foot_th=q.foot_th, land_reach=q.land_reach, land_sink=q.land_sink,
             rail_height=q.rail_height, rail_up=q.rail_up, rail_ends=q.rail_ends, mid_rails=q.mid_rails, mid_radius=q.mid_radius, post_mode=q.post_mode,
             post_spacing=q.post_spacing, post_count=q.post_count, post_radius=q.post_radius, mirror_plane=None)
    if q.mirror in ('X', 'Y'):
        ref = tg if tg is not None else cob
        ax = Vector((1.0, 0.0, 0.0)) if q.mirror == 'X' else Vector((0.0, 1.0, 0.0))
        mw = ref.matrix_world; o["mirror_plane"] = (tuple(mw.translation), tuple((mw.to_3x3() @ ax).normalized()))
    old = ob.data
    me, info = qpipes.build_pipe(ob.name, cob, T, o)
    ob.data = me; ob.matrix_world = Matrix.Identity(4)
    if old is not None and old.users == 0: bpy.data.meshes.remove(old)
    ob["qp_pipe_curve"] = cob.name; ob["qp_pipe_target"] = tg.name if tg else ""
    ob["qp_pipe_info"] = json.dumps(info)
    return info


def create_pipe(context, curve_ob, target_ob, **kw):
    ob = bpy.data.objects.new(f"QP_Pipe_{curve_ob.name}", bpy.data.meshes.new("QP_Pipe"))
    (curve_ob.users_collection[0] if curve_ob.users_collection else context.scene.collection).objects.link(ob)
    ob["qp_pipe"] = 1; ob["sp_generator"] = NM.ADDON_ID + " " + VERSION
    q = pipe_settings(ob)
    with quiet():
        q.curve = curve_ob.name; q.target = target_ob.name if target_ob else ""
        for k, v in kw.items(): setattr(q, k, v)
    stack_check(ob, target_ob)
    info = rebuild_pipe(context, ob)
    return ob, info


class OBJECT_OT_qp_pipe_add(bpy.types.Operator):
    """Sweep a pipe, cable or rib along the active curve (or edge mesh), hugging the surface target (the other
    selected mesh, or the Target set in the sidebar). Live: edit the curve or the settings"""
    bl_idname = f"object.{NM.OP_PREFIX}_pipe_add"
    bl_label = "Add Pipe / Rib"
    bl_options = {'REGISTER', 'UNDO'}
    section: EnumProperty(name="Section", items=[('PIPE', "Pipe / Cable", ""), ('RIB', "Rib", "")], default='PIPE')
    radius: FloatProperty(name="Radius", default=0.02, min=0.001, max=5.0, unit='LENGTH')
    offset: FloatProperty(name="Offset", default=0.01, min=-1.0, max=10.0, unit='LENGTH')
    clamp_every: FloatProperty(name="Clamp Spacing", default=0.0, min=0.0, max=50.0, unit='LENGTH')
    mode: EnumProperty(name="Mode", items=[('PIPE', "Pipe", ""), ('RAILING', "Railing", "")], default='PIPE')
    ends: EnumProperty(name="Ends", items=[('CAP', "Cap", ""), ('LAND_BOTH', "Land Both", ""), ('LAND_START', "Land Start", ""), ('LAND_END', "Land End", "")], default='CAP')

    def execute(self, context):
        cob = context.active_object
        if cob is None or cob.type not in ('CURVE', 'MESH'):
            _rep(self, {'ERROR'}, "Add Pipe: make a curve (or an edge mesh) active"); return {'CANCELLED'}
        tg = next((o for o in context.selected_objects if o != cob and o.type == 'MESH'), None)
        if tg is None:
            nm = qp(context.scene).wrap_object; tg = bpy.data.objects.get(nm) if nm else None
        try:
            ob, info = create_pipe(context, cob, tg, section=self.section, radius=self.radius, offset=self.offset, clamp_every=self.clamp_every,
                                   mode=self.mode, ends=self.ends)
        except Exception as e:
            _rep(self, {'ERROR'}, f"Add Pipe: {_err_text(e)}"); return {'CANCELLED'}
        for o in context.selected_objects: o.select_set(False)
        ob.select_set(True); context.view_layer.objects.active = ob
        extra = f"{info.get('rails', 0)} rails, {info.get('posts', 0)} posts" if info.get('mode') == 'RAILING' else f"{info['clamps']} clamps, {info.get('landed_ends', 0)} landed ends"
        _rep(self, {'INFO'}, f"{ob.name}: {info['paths']} paths, {info['length']:.2f} m, {extra}, {info['faces']} faces, {info['ms']:.0f} ms")
        return {'FINISHED'}


# ================================================================== v0.8: finalize / export prep
class OBJECT_OT_qp_finalize(bpy.types.Operator):
    """Bake the selected hull / panels / pipes into game-ready meshes: weld, clean, watertight report, UVs from plate
    borders, plate-ID colours, normals, LODs, optional FBX / GLB export with a re-import check (sources untouched)"""
    bl_idname = f"object.{NM.OP_PREFIX}_finalize"
    bl_label = "Finalize / Export Prep"
    bl_options = {'REGISTER', 'UNDO'}
    name: StringProperty(name="Name", default="Asset")
    prefix: StringProperty(name="Prefix", default="SM_")
    mode: EnumProperty(name="Meshes", items=[('JOIN', "One Mesh", "join everything"), ('SEPARATE', "Per Object", "one mesh per source object")], default='JOIN')
    include_parts: BoolProperty(name="Include Parts", default=True)
    weld: FloatProperty(name="Weld", default=0.0001, min=0.0, max=0.1, unit='LENGTH', description="merge distance inside each source")
    remove_interior: BoolProperty(name="Remove Interior Faces", default=True)
    fill_holes: BoolProperty(name="Fill Holes", default=True)
    triangulate: BoolProperty(name="Triangulate", default=False)
    uv: BoolProperty(name="UVs", default=True)
    uv_angle: FloatProperty(name="Seam Angle", default=60.0, min=1.0, max=180.0)
    uv_margin: FloatProperty(name="Island Margin", default=0.005, min=0.0, max=0.1, precision=3)
    uv_split: EnumProperty(name="Split Big Islands", items=[('NONE', "None", "keep big islands whole"),
                           ('X', "X Plane", "cut islands holding over 20% of the area at their centre across X (mirror halves of a symmetric body)"),
                           ('Y', "Y Plane", "cut big islands across Y (front / back)"), ('Z', "Z Plane", "cut big islands across Z (top / bottom)"),
                           ('AUTO', "Auto", "cut paths where they are least visible (undersides, creases), plus cuts from stretched areas to the island border"),
                           ('AUTO_X', "Auto + X Plane", "Auto, after cutting big islands at their X symmetry plane")], default='NONE')
    uv_repair: BoolProperty(name="Fix Overlaps", default=True, description="islands that still overlap themselves (rolled lips) get a seam ring at their silhouette and are unwrapped again")
    uv_method: EnumProperty(name="Unwrap", items=[('ANGLE_BASED', "Angle Based", "best quality, slower on big islands"), ('CONFORMAL', "Conformal", "faster")], default='ANGLE_BASED')
    tex_size: IntProperty(name="Texture Size", default=2048, min=64, max=16384)
    texel_density: FloatProperty(name="Texel Density", default=0.0, min=0.0, max=100000.0, description="px per metre (0 = fill the UV square)")
    plate_colors: BoolProperty(name="Plate ID Colours", default=True)
    materials: EnumProperty(name="Materials", items=[('KEEP', "Keep", "source materials"), ('KIND', "Per Kind", "one material per element kind (plate, part, tube, form, pipe, hull)")], default='KEEP')
    normals: EnumProperty(name="Normals", items=[('WEIGHTED', "Weighted", "smooth + sharp by angle + Weighted Normal (applied)"), ('SMOOTH', "Smooth + Sharp", ""), ('FLAT', "Flat", "")], default='WEIGHTED')
    sharp_angle: FloatProperty(name="Sharp Angle", default=40.0, min=1.0, max=180.0)
    lods: StringProperty(name="LOD Ratios", default="", description="e.g. 0.5,0.25 (empty = no LODs)")
    export: EnumProperty(name="Export", items=[('NONE', "None", ""), ('FBX', "FBX", ""), ('GLB', "glTF Binary", ""), ('BOTH', "FBX + GLB", "")], default='NONE')
    directory: StringProperty(name="Folder", default="//export/", subtype='DIR_PATH')
    verify: BoolProperty(name="Re-import Check", default=True)
    union: BoolProperty(name="Union Elements", default=False, description="stitch tubes, pods, forms, panels, parts and clamps into the surface they stand on: one watertight quad-dominant skin")
    union_margin: FloatProperty(name="Junction Margin", default=1.0, min=0.3, max=4.0, description="width of the stitched junction row, in skin edge lengths")
    union_fillet: FloatProperty(name="Junction Fillet", default=0.0, min=0.0, max=1.0, subtype='FACTOR', description="split the junction row and push its middle ring out as a small fillet (0 = flat row)")
    union_fallback: BoolProperty(name="Boolean Fallback", default=True, description="elements the stitcher cannot handle are joined with Blender's exact boolean (reported)")
    union_stack_order: EnumProperty(name="Stack Order", items=[('TOP_DOWN', "Children First", "stitch stacked elements into their parent first, then the parent (with them) into the surface"),
                                                             ('BOTTOM_UP', "Base First", "0.9 order: the lowest level first")], default='TOP_DOWN')

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def execute(self, context):
        objs = [o for o in context.selected_objects if o.type in ('MESH',)]
        try:
            lods = [float(x) for x in self.lods.split(',') if x.strip()]
        except ValueError:
            _rep(self, {'ERROR'}, "LOD Ratios: use numbers like 0.5,0.25"); return {'CANCELLED'}
        opts = {k: getattr(self, k) for k in ("name", "prefix", "mode", "include_parts", "weld", "remove_interior", "fill_holes", "triangulate", "uv",
                                              "uv_angle", "uv_margin", "uv_split", "uv_repair", "uv_method", "tex_size", "texel_density", "plate_colors", "materials", "normals",
                                              "sharp_angle", "export", "verify", "union", "union_margin", "union_fillet", "union_fallback", "union_stack_order")}
        opts["lods"] = lods; opts["filepath"] = self.directory; opts["level_fn"] = union_level
        try:
            outs, rep = qexport.finalize(context, objs, NM.PROP, opts)
        except Exception as e:
            diag.exc('finalize'); _rep(self, {'ERROR'}, f"Finalize: {_err_text(e)}"); return {'CANCELLED'}
        m = rep["meshes"][0]; f = m["final"]
        msg = (f"{len(outs)} mesh(es): {f['faces']} faces, {f['shells']} shells ({f['closed_shells']} closed), "
               f"{'watertight' if m['watertight'] else str(f['boundary_edges']) + ' open edges'}; {rep['ms']:.0f} ms")
        if rep.get("reimport"): msg += "; re-import " + ", ".join(f"{r['file']} {'ok' if r.get('tris_match') and r.get('extent_match') else 'MISMATCH'}" for r in rep["reimport"])
        _rep(self, {'INFO'} if m['watertight'] else {'WARNING'}, msg)
        return {'FINISHED'}


# ================================================================== v0.8: diagnostics
def report_text(context):
    return diag.build_report(context, NM.ADDON_NAME + " " + VERSION, NM.PROP, _PARAM_KEYS + ["kind", "is_panel"],
                             ["qp_type", "qp_surface", "qp_chain", "qp_live_error", "qp_mirror_warning", "qp_pattern_report",
                              "qp_pipe_info", "qp_export_report", "qp_live_ms", "sp_generator"])


def _report_to_text(context):
    t = bpy.data.texts.get("QuadPlate_Report.md") or bpy.data.texts.new("QuadPlate_Report.md")
    _check_legacy(); txt = report_text(context); t.clear(); t.write(txt)
    return t, txt


def union_level(o):
    """stacking order for Union: level of the element (parts of a panel come right after their panel)"""
    own = panel_owner(o) or o
    lv = max(stack_level(own), 1)
    return lv + (0.5 if (o.get("sp_role") == "part" or own is not o) else 0.0)


class OBJECT_OT_qp_union(bpy.types.Operator):
    """Union the selected surface and QuadPlate elements into ONE new watertight, quad-dominant mesh: element shells
    are stitched into the surface they stand on (sources untouched; report in the Text 'QuadPlate_Export_Report.json')"""
    bl_idname = f"object.{NM.OP_PREFIX}_union"
    bl_label = "Union Elements"
    bl_options = {'REGISTER', 'UNDO'}
    margin: FloatProperty(name="Junction Margin", default=1.0, min=0.3, max=4.0, description="width of the junction row, in skin edge lengths")
    fillet: FloatProperty(name="Junction Fillet", default=0.0, min=0.0, max=1.0, subtype='FACTOR')
    fallback: BoolProperty(name="Boolean Fallback", default=True)
    stack_order: EnumProperty(name="Stack Order", items=[('TOP_DOWN', "Children First", "stitch stacked elements into their parent first"),
                                                        ('BOTTOM_UP', "Base First", "0.9 order: the lowest level first")], default='TOP_DOWN')
    name: StringProperty(name="Name", default="Union")

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=360)

    def execute(self, context):
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        opts = dict(name=self.name, prefix="", mode='JOIN', include_parts=True, weld=0.0001, remove_interior=True, fill_holes=True,
                    triangulate=False, uv=False, plate_colors=True, materials='KEEP', normals='SMOOTH', sharp_angle=40.0,
                    export='NONE', verify=False, lods=[], union=True, union_margin=self.margin, union_fillet=self.fillet,
                    union_fallback=self.fallback, union_stack_order=self.stack_order, level_fn=union_level)
        try:
            outs, rep = qexport.finalize(context, objs, NM.PROP, opts)
        except Exception as e:
            diag.exc('union'); _rep(self, {'ERROR'}, f"Union: {_err_text(e)}"); return {'CANCELLED'}
        m = rep["meshes"][0]; u = m.get("union", {}); qq = m.get("union_quality", {})
        msg = (f"{outs[0].name}: {u.get('stitched', 0)} shells stitched ({u.get('junctions', 0)} junctions), {u.get('separate', 0)} separate, "
               f"{len(u.get('failed', []))} failed; {qq.get('pct_quad', 0)} % quads, {qq.get('tris', 0)} tris, "
               f"{'watertight' if m['watertight'] else str(m['final']['boundary_edges']) + ' open edges'}, {qq.get('self_isect', '-')} self-isect; {rep['ms']:.0f} ms")
        _rep(self, {'INFO'} if m['watertight'] and not u.get('failed') else {'WARNING'}, msg)
        for f in u.get("failed", []): diag.log('WARNING', f"union: {f['name']}: {f['why']}", 'union')
        return {'FINISHED'}


class OBJECT_OT_qp_copy_report(bpy.types.Operator):
    """Copy a diagnostic report (environment, recent errors and warnings, the active object's QuadPlate settings) to
    the clipboard and into the Text 'QuadPlate_Report.md', ready to paste into a GitHub issue"""
    bl_idname = f"object.{NM.OP_PREFIX}_copy_report"
    bl_label = "Copy Report"

    def execute(self, context):
        t, txt = _report_to_text(context)
        context.window_manager.clipboard = txt
        c = diag.counts()
        self.report({'INFO'}, f"report copied ({c['errors']} errors, {c['warnings']} warnings, {len(txt)} chars; also in Text '{t.name}')")
        return {'FINISHED'}


class OBJECT_OT_qp_save_report(bpy.types.Operator):
    """Save the diagnostic report as a text file"""
    bl_idname = f"object.{NM.OP_PREFIX}_save_report"
    bl_label = "Save Report"
    filepath: StringProperty(subtype='FILE_PATH', default="quadplate_report.md")
    filter_glob: StringProperty(default="*.md;*.txt", options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}

    def execute(self, context):
        t, txt = _report_to_text(context)
        with open(bpy.path.abspath(self.filepath), "w", encoding="utf-8") as fh: fh.write(txt)
        self.report({'INFO'}, f"report saved: {self.filepath}"); return {'FINISHED'}


class OBJECT_OT_qp_show_report(bpy.types.Operator):
    """Write the diagnostic report into the Text 'QuadPlate_Report.md' (open it in a Text Editor)"""
    bl_idname = f"object.{NM.OP_PREFIX}_show_report"
    bl_label = "Report to Text"

    def execute(self, context):
        t, txt = _report_to_text(context)
        for area in context.screen.areas if context.screen else []:
            if area.type == 'TEXT_EDITOR': area.spaces.active.text = t; break
        self.report({'INFO'}, f"report written to Text '{t.name}'"); return {'FINISHED'}


class OBJECT_OT_qp_clear_log(bpy.types.Operator):
    """Clear the QuadPlate diagnostics log"""
    bl_idname = f"object.{NM.OP_PREFIX}_clear_log"
    bl_label = "Clear Log"

    def execute(self, context):
        diag.LOG.clear(); return {'FINISHED'}


_LEGACY = [None]


class VIEW3D_PT_qp_tools(bpy.types.Panel):
    bl_label = "Pipes, Export & Diagnostics"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = NM.UI_CATEGORY
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay_ = self.layout; ob = context.active_object
        _check_legacy()
        if _LEGACY[0]:
            w = lay_.column(); w.alert = True
            w.label(text=f"Old add-on '{_LEGACY[0]}' is enabled:", icon='ERROR'); w.label(text="disable / uninstall it (both use the same settings)")
        b = lay_.box(); b.label(text="Pipes / Ribs", icon='CURVE_BEZCURVE')
        b.operator(OBJECT_OT_qp_pipe_add.bl_idname, icon='MOD_CURVE')
        if ob is not None and ob.get("qp_pipe"):
            q = pipe_settings(ob); c = b.column(); c.use_property_split = True; c.use_property_decorate = False
            c.prop_search(q, "curve", bpy.data, "objects"); c.prop_search(q, "target", bpy.data, "objects")
            c.prop(q, "mode"); c.prop(q, "section") if q.mode == 'PIPE' else None
            if q.mode == 'RAILING':
                c.prop(q, "radius", text="Top Rail Radius")
                for k in ("rail_height", "rail_up", "rail_ends", "mid_rails"): c.prop(q, k)
                if q.mid_rails: c.prop(q, "mid_radius")
                c.prop(q, "post_mode"); c.prop(q, "post_spacing" if q.post_mode == 'SPACING' else "post_count"); c.prop(q, "post_radius")
            elif q.section == 'PIPE': c.prop(q, "radius")
            else: c.prop(q, "rib_w"); c.prop(q, "rib_h"); c.prop(q, "sink")
            if q.mode == 'PIPE' and q.section == 'PIPE': c.prop(q, "ends")
            if q.mode == 'RAILING' or (q.section == 'PIPE' and q.ends != 'CAP'):
                c.prop(q, "foot")
                if q.foot != 'NONE': c.prop(q, "foot_size"); c.prop(q, "foot_th")
                c.prop(q, "land_reach"); c.prop(q, "land_sink")
            for k in (("offset",) if q.mode == 'PIPE' else ()) + ("follow", "step", "sides", "surf_level", "mirror"): c.prop(q, k)
            if q.mode == 'PIPE':
                c.prop(q, "clamp_every")
                if q.clamp_every > 0: c.prop(q, "clamp_len"); c.prop(q, "clamp_th"); c.prop(q, "feet")
                c.prop(q, "junctions")
                if q.junctions: c.prop(q, "junction_scale")
            inf = json.loads(ob.get("qp_pipe_info", "{}"))
            if inf and inf.get('mode') == 'RAILING': c.label(text=f"{inf.get('paths')} paths, {inf.get('length', 0):.2f} m, {inf.get('rails')} rails, {inf.get('posts')} posts, {inf.get('feet', 0)} feet, {inf.get('ms', 0):.0f} ms", icon='INFO')
            elif inf: c.label(text=f"{inf.get('paths')} paths, {inf.get('length', 0):.2f} m, {inf.get('clamps')} clamps, {inf.get('junctions')} junctions, {inf.get('landed_ends', 0)} landed ends, {inf.get('ms', 0):.0f} ms", icon='INFO')
            for w_ in inf.get('warnings', [])[:2]: c.label(text=w_[:80], icon='ERROR')
            if ob.get("qp_live_error"): e = c.column(); e.alert = True; e.label(text=str(ob["qp_live_error"])[:80], icon='CANCEL')
        e = lay_.box(); e.label(text="Game Asset", icon='EXPORT')
        e.operator(OBJECT_OT_qp_finalize.bl_idname, icon='CHECKMARK'); e.operator(OBJECT_OT_qp_union.bl_idname, icon='MOD_BOOLEAN')
        if ob is not None and ob.get("qp_export_report"):
            r = json.loads(ob["qp_export_report"]); e.label(text=f"watertight: {r.get('watertight')}  ({r.get('ms', 0):.0f} ms)", icon='INFO')
        st = lay_.box(); st.label(text="Stacking", icon='SNAP_FACE')
        st.prop(qp(context.scene), "stack_follow")
        if ob is not None and (panel_owner(ob) or ob.get("qp_pipe")):
            o_ = panel_owner(ob) or ob; lv = stack_level(o_)
            st.label(text=f"{o_.name}: stack level {lv}, {len(dependents_of(o_.name))} built on it", icon='OUTLINER_OB_GROUP_INSTANCE')
        d = lay_.box(); c = diag.counts(); d.label(text=f"Diagnostics: {c['errors']} errors, {c['warnings']} warnings", icon='CONSOLE')
        lp = diag.last_problem()
        if lp: w = d.column(); w.alert = lp["level"] == 'ERROR'; w.label(text=(lp['obj'] + ": " if lp['obj'] else "") + lp['msg'][:70])
        r = d.row(align=True); r.operator(OBJECT_OT_qp_copy_report.bl_idname, icon='COPYDOWN'); r.operator(OBJECT_OT_qp_save_report.bl_idname, text="", icon='FILE_TICK')
        r.operator(OBJECT_OT_qp_show_report.bl_idname, text="", icon='TEXT'); r.operator(OBJECT_OT_qp_clear_log.bl_idname, text="", icon='TRASH')


def _check_legacy():
    """the 0.1-0.5 add-on (quad_panel_generator) registers the same per-object settings: warn whenever it is enabled,
    whichever of the two was enabled first (checked at register, when the sidebar draws and in every report)"""
    try:
        mods = [a.module for a in bpy.context.preferences.addons]
    except Exception:
        return _LEGACY[0]
    found = next((m for m in mods if m.split('.')[-1] == "quad_panel_generator"), None)
    if found != _LEGACY[0]:
        _LEGACY[0] = found
        if found: diag.log('WARNING', f"old add-on '{found}' is enabled: it registers the same per-object settings; disable or uninstall it", 'register')
    return found


classes = (QuadPanelPattern, QuadPanelSettings, MESH_OT_quad_panel_add,
           OBJECT_OT_qp_merge_hull, OBJECT_OT_qp_work_surface, OBJECT_OT_qp_overlaps, OBJECT_OT_qp_pattern_add,
           MESH_OT_qp_fill_selection, OBJECT_OT_qp_pattern_regen, OBJECT_OT_qp_make_independent, VIEW3D_OT_qp_capture_view,
           VIEW3D_OT_qp_pick_surface, VIEW3D_OT_qp_surface_transform, OBJECT_OT_qp_nudge, OBJECT_OT_qp_select_item,
           OBJECT_OT_qp_select_pattern, OBJECT_OT_qp_weld_open, MESH_OT_qp_curve_from_loop, OBJECT_OT_qp_follow_now, VIEW3D_PT_qp_hull, MESH_OT_quad_panel_from_selection, OBJECT_OT_quad_panel_rebuild,
           OBJECT_OT_quad_panel_select_patch, OBJECT_OT_quad_panel_refresh_cut, OBJECT_OT_quad_panel_topology,
           OBJECT_OT_quad_panel_to_scene,
           VIEW3D_PT_quad_panel, QuadPlatePipe, OBJECT_OT_qp_pipe_add, OBJECT_OT_qp_finalize, OBJECT_OT_qp_union, OBJECT_OT_qp_copy_report,
           OBJECT_OT_qp_save_report, OBJECT_OT_qp_show_report, OBJECT_OT_qp_clear_log) + qlines.classes + (VIEW3D_PT_qp_tools,)


def register():
    for c in classes: bpy.utils.register_class(c)
    setattr(bpy.types.Scene, NM.PROP, PointerProperty(type=QuadPanelSettings))
    setattr(bpy.types.Object, NM.PROP, PointerProperty(type=QuadPanelSettings))
    setattr(bpy.types.Object, NM.PROP_PATTERN, PointerProperty(type=QuadPanelPattern))
    setattr(bpy.types.Object, NM.PROP + "_pipe", PointerProperty(type=QuadPlatePipe))
    setattr(bpy.types.Object, NM.PROP + "_lines", PointerProperty(type=qlines.QuadPlateLines))
    qlines.register_extra()
    _check_legacy()
    bpy.types.VIEW3D_MT_mesh_add.append(menu_func)
    bpy.types.VIEW3D_MT_edit_mesh.append(menu_edit_func)
    if _depsgraph_post not in bpy.app.handlers.depsgraph_update_post: bpy.app.handlers.depsgraph_update_post.append(_depsgraph_post)


def unregister():
    # tolerant: another add-on (the old quad_panel_generator) may have replaced or removed the shared settings
    if _depsgraph_post in bpy.app.handlers.depsgraph_update_post: bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_post)
    for menu, fn in ((bpy.types.VIEW3D_MT_edit_mesh, menu_edit_func), (bpy.types.VIEW3D_MT_mesh_add, menu_func)):
        try: menu.remove(fn)
        except Exception: pass
    qlines.unregister_extra()
    for owner, attr in ((bpy.types.Object, NM.PROP + "_lines"), (bpy.types.Object, NM.PROP + "_pipe"), (bpy.types.Object, NM.PROP_PATTERN), (bpy.types.Object, NM.PROP), (bpy.types.Scene, NM.PROP)):
        try: delattr(owner, attr)
        except Exception: pass
    for c in reversed(classes):
        try: bpy.utils.unregister_class(c)
        except Exception: pass
