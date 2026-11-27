# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.7 panel types.

A small registry of panel types. Every type turns the panel settings into one or more flat panels that are wrapped
onto the target with the same SurfaceWrap as a standard panel:

  PANEL - the standard closed panel (rim on all four sides).
  OPEN  - a rectangle whose selected sides are OPEN: no rim / wall there, the plate simply ends in its cross-section
          (back + profile columns + top). Two open ends with the same height, profile, corner radius and grid have
          identical cross-sections, so panels can be chained into strips (Segments) and welded into one quad mesh:
          a geometric alternative to trim sheets.
  BAND  - an OPEN strip laid exactly around an axis (cylindrical projection with the panel X running around the axis):
          360 deg = closed ring with a welded seam (tyre / band), less = partial shell with closed or open ends,
          Segments + Gap = tread blocks.

New types: register_type(key, label, description, build) where build(t, p, name, coll, wrap, kw) returns
(body, parts, curves) in world space (see build_open / build_band)."""
import math, json
import bpy, bmesh
import numpy as np
from mathutils import Vector
from . import panel_core as core

TYPES = {}


def register_type(key, label, description, build=None):
    TYPES[key] = dict(label=label, description=description, build=build)


def type_items(self=None, context=None):
    return [(k, v['label'], v['description']) for k, v in TYPES.items()]


SIDES = ('B', 'R', 'T', 'L')        # loop order (counter-clockwise), B = panel -Y, R = +X, T = +Y, L = -X


def _rot(j, s, t):
    if j == 0: return s, t
    if j == 1: return -t, s
    if j == 2: return -s, -t
    return t, -s


def _lin(a, b, n):
    return [a + (b - a) * i / n for i in range(n + 1)] if n > 0 else [a]


class OpenLayout:
    """Point layout of the open-panel rings. Every profile level is one loop of 2m + 2n points (B, R, T, L sides, the
    same count for every level and every combination of open sides): closed sides are inset by the profile distance d
    and meet in corner arcs (radius r - d, like the closed outline); open sides stay on the panel border."""
    def __init__(self, W, H, r, cs, grid, open_sides, round_corners=True, rmin=None, chamfer=False):
        self.hw, self.hh = W / 2, H / 2
        self.open = set(open_sides); self.chamfer = bool(chamfer)
        self.c = (cs + (cs % 2)) if (round_corners and r > 1e-6 and cs > 0) else 0
        self.r = r if self.c else 0.0
        self.rmin = rmin if rmin is not None else (min(0.01, 0.25 * r) if r > 0 else 0.0)
        a_len = [W, H, W, H]
        self.ms = [max(1, int(round((a_len[j] - 2 * self.r) / grid))) for j in range(4)]
        self.m = self.ms[0] + self.c; self.n = self.ms[1] + self.c
        self.L = [self.m, self.n, self.m, self.n]
        self.start = [0, self.m, self.m + self.n, 2 * self.m + self.n]
        self.N = 2 * self.m + 2 * self.n

    def closed(self, j): return SIDES[j] not in self.open

    def side_points(self, j, d):
        """L[j] + 1 canonical-rotated points of side j at inset d (the open-border line for an open side)"""
        a = self.hw if j % 2 == 0 else self.hh; b = self.hh if j % 2 == 0 else self.hw
        prv, nxt = (j - 1) % 4, (j + 1) % 4
        c2 = self.c // 2; r = self.r
        rho = max(r - d, self.rmin) if self.c else 0.0
        cl = self.closed(j)
        t_line = -b + d if cl else -b
        pts = []
        if cl and self.c and self.chamfer:
            # v0.9 chamfered corners: the inset chamfer line is parallel to the outer one (x + y moved by d*sqrt2),
            # so the rim keeps its width across the chamfer; each half corner is a straight run to the chamfer middle
            e = max(r + d * (math.sqrt(2) - 1), d + self.rmin)
            if self.closed(prv):
                E1, E2 = (-a + d, -b + e), (-a + e, -b + d); M = ((E1[0] + E2[0]) / 2, (E1[1] + E2[1]) / 2)
                pts += [(M[0] + (E2[0] - M[0]) * i / c2, M[1] + (E2[1] - M[1]) * i / c2) for i in range(c2 + 1)]
                s0 = -a + e
            else:
                pts += [(x_, t_line) for x_ in _lin(-a, -a + r, c2)]; s0 = -a + r
            s1 = (a - e) if self.closed(nxt) else (a - r)
            pts += [(x_, t_line) for x_ in _lin(s0, s1, self.ms[j])[1:]]
            if self.closed(nxt):
                E2b, E1b = (a - e, -b + d), (a - d, -b + e); M = ((E1b[0] + E2b[0]) / 2, (E1b[1] + E2b[1]) / 2)
                pts += [(E2b[0] + (M[0] - E2b[0]) * i / c2, E2b[1] + (M[1] - E2b[1]) * i / c2) for i in range(1, c2 + 1)]
            else:
                pts += [(x_, t_line) for x_ in _lin(a - r, a, c2)[1:]]
        elif cl:
            # start half
            if self.c:
                if self.closed(prv):
                    cx, cy = -a + d + rho, -b + d + rho
                    for i in range(c2 + 1):
                        ph = math.radians(225 + 45 * i / c2) if c2 else math.radians(270)
                        pts.append((cx + rho * math.cos(ph), cy + rho * math.sin(ph)))
                    s0 = -a + d + rho
                else:
                    for s in _lin(-a, -a + r, c2): pts.append((s, t_line))
                    s0 = -a + r
            else:
                s0 = -a + (d if self.closed(prv) else 0.0); pts.append((s0, t_line))
            if self.c:
                s1 = (a - d - rho) if self.closed(nxt) else (a - r)
            else:
                s1 = a - (d if self.closed(nxt) else 0.0)
            pts += [(s, t_line) for s in _lin(s0, s1, self.ms[j])[1:]]
            if self.c:
                if self.closed(nxt):
                    cx, cy = a - d - rho, -b + d + rho
                    for i in range(1, c2 + 1):
                        ph = math.radians(-90 + 45 * i / c2)
                        pts.append((cx + rho * math.cos(ph), cy + rho * math.sin(ph)))
                else:
                    pts += [(s, t_line) for s in _lin(a - r, a, c2)[1:]]
        else:
            sa = -a + (d if self.closed(prv) else 0.0); sb = a - (d if self.closed(nxt) else 0.0)
            if self.c:
                ra = (-a + d + rho) if self.closed(prv) else (-a + r)
                rb = (a - d - rho) if self.closed(nxt) else (a - r)
                if self.chamfer:
                    e = max(r + d * (math.sqrt(2) - 1), d + self.rmin)
                    ra = (-a + e) if self.closed(prv) else (-a + r); rb = (a - e) if self.closed(nxt) else (a - r)
                pts = _lin(sa, ra, c2) + _lin(ra, rb, self.ms[j])[1:] + _lin(rb, sb, c2)[1:]
            else:
                pts = _lin(sa, sb, self.ms[j])
            pts = [(s, t_line) for s in pts]
        assert len(pts) == self.L[j] + 1, (j, len(pts), self.L[j])
        return [_rot(j, s, t) for s, t in pts]

    def loop(self, d):
        out = []
        for j in range(4): out += self.side_points(j, d)[:-1]
        return out

    def used(self):
        """loop indices that carry walls (closed sides, both ends included)"""
        u = set()
        for j in range(4):
            if self.closed(j):
                for i in range(self.L[j] + 1): u.add((self.start[j] + i) % self.N)
        return u


def build_open_solid(W, H, r, cs, grid, prof, open_sides, round_corners=True, plate_base=0, groove_walls=True, chamfer=False):
    """bmesh of an open panel (flat, panel space): back sheet + profile walls on the closed sides + top cap; the open
    sides are boundary loops (back edge + profile columns + top edge). Returns (bm, finfo, rings)."""
    dmax = max(q[0] for q in prof)
    closed = [s for s in SIDES if s not in open_sides]
    if ('L' in closed and 'R' in closed and 2 * dmax >= W * 0.98) or ('B' in closed and 'T' in closed and 2 * dmax >= H * 0.98) \
            or (dmax >= 0.98 * min(W, H) and closed):
        raise core.OutlineError(f"open panel {W:.3f}x{H:.3f}: the profile ({dmax:.3f} m inset) does not fit")
    if round_corners and r > 0:
        r = min(r, 0.45 * min(W, H))
    lay = OpenLayout(W, H, r, cs, grid, open_sides, round_corners, chamfer=chamfer)
    bm = bmesh.new(); K = len(prof); N = lay.N
    used = lay.used()
    V = [dict() for _ in range(K)]
    for k, q in enumerate(prof):
        need = range(N) if k in (0, K - 1) else sorted(used)
        lp = lay.loop(q[0])
        for i in need: V[k][i] = bm.verts.new((lp[i][0], lp[i][1], q[1]))
    finfo = {}
    for f in core._cap(bm, [V[0][i] for i in range(N)], lay.m, lay.n, prof[0][1], up=False):
        finfo[f] = (plate_base, False, True)
    for j in range(4):
        if not lay.closed(j): continue
        idx = [(lay.start[j] + i) % N for i in range(lay.L[j] + 1)]
        for k in range(K - 1):
            d0, z0 = prof[k][0], prof[k][1]; d1, z1, kind, lvl = prof[k + 1][:4]
            is_wall = abs(d1 - d0) < 1e-9 or abs(z1 - z0) > abs(d1 - d0)
            outer = d0 < 1e-9 and d1 < 1e-9 or (is_wall and min(d0, d1) <= 1e-6)
            for i in range(len(idx) - 1):
                f = bm.faces.new([V[k][idx[i]], V[k][idx[i + 1]], V[k + 1][idx[i + 1]], V[k + 1][idx[i]]])
                finfo[f] = (plate_base + lvl, bool((is_wall and not outer and groove_walls) or (len(prof[k + 1]) > 4 and prof[k + 1][4])),
                            bool(outer or kind == 'back'))
    for f in core._cap(bm, [V[K - 1][i] for i in range(N)], lay.m, lay.n, prof[-1][1], up=True):
        finfo[f] = (plate_base + prof[-1][3], False, False)
    bm.normal_update()
    rings = [[V[k][i] for i in sorted(used)] for k in range(K)]
    return bm, finfo, rings, lay


def open_body_builder(open_sides, round_corners=True):
    def builder(name, ol, prof, p, mats, rng, coll):
        prof_b = core.add_support(prof, p.support) if p.edge == 'subd' else prof
        r = p.radius if p.radius is not None else 0.1 * min(p.width, p.height)
        bm, finfo, rings, lay = build_open_solid(p.width, p.height, r, p.corner_segments, p.grid, prof_b, open_sides,
                                                 round_corners and p.corner != 'sharp', chamfer=(p.corner == 'chamfer'))
        hard_idx = core._hard_ring_indices(prof_b) if p.edge != 'subd' else []
        ob = core.bm_to_object(name, bm, finfo, [rings[k] for k in hard_idx], p.edge, mats, rng, coll)
        ob["qp_open_sides"] = "".join(s for s in SIDES if s in open_sides)
        return ob, prof
    return builder


# --------------------------------------------------------------------------------------------- wraps
class ShiftWrap:
    """the same mapping with the flat panel shifted by (dx, dy): segments of one strip share one projection, so their
    common open ends land on exactly the same surface points"""
    def __init__(self, w, dx, dy=0.0):
        self.w = w; self.dx = float(dx); self.dy = float(dy)

    def __getattr__(self, k):
        return getattr(self.w, k)

    def map_many(self, P, return_normals=False):
        P = np.array(P, np.float64, copy=True).reshape(-1, 3); P[:, 0] += self.dx; P[:, 1] += self.dy
        return self.w.map_many(P, return_normals)

    def __call__(self, v):
        return Vector(self.map_many(np.array([[v[0], v[1], v[2]]]))[0])

    def surface(self, x, y):
        return self.w.surface(x + self.dx, y + self.dy)


# --------------------------------------------------------------------------------------------- strips / bands
def _merge(bodies, weld):
    """join segment bodies into the first one; weld coincident open-end vertices. Returns (body, welded_count)"""
    b0 = bodies[0]
    if len(bodies) == 1 and not weld: return b0, 0
    bm = bmesh.new()
    for b in bodies: bm.from_mesh(b.data)
    n0 = len(bm.verts); welded = 0
    if weld:
        bv = [v for v in bm.verts if v.is_boundary]
        bmesh.ops.remove_doubles(bm, verts=bv, dist=weld)
        welded = n0 - len(bm.verts)
    bm.to_mesh(b0.data); bm.free(); b0.data.update()
    for b in bodies[1:]:
        me = b.data; bpy.data.objects.remove(b, do_unlink=True)
        if me.users == 0: bpy.data.meshes.remove(me)
    return b0, welded


def open_sides_of(t):
    return {s for s, k in (('L', 'open_left'), ('R', 'open_right'), ('B', 'open_bottom'), ('T', 'open_top')) if getattr(t, k, False)}


def _segments(t, p, wrap, total, n, gap, user_open, full):
    """(dx, width, open sides) per segment along panel X"""
    W = (total - (n * gap if full else (n - 1) * gap)) / n
    if W <= 0.02: raise ValueError(f"segments: {n} x gap {gap:.3f} m leave no room (segment width {W:.3f} m)")
    out = []
    x0 = -total / 2 + (gap / 2 if full else 0.0)
    for i in range(n):
        o = set(user_open)
        if gap <= 1e-9:
            if i > 0 or full: o.add('L')
            if i < n - 1 or full: o.add('R')
            if not full:            # the strip's outer ends keep the user's choice
                if i == 0 and 'L' not in user_open: o.discard('L')
                if i == n - 1 and 'R' not in user_open: o.discard('R')
        out.append((x0 + W / 2 + i * (W + gap), W, o))
    return out


def _build_segments(t, p, name, coll, wrap, kw, segs, weld_dist, prebuild=None):
    from dataclasses import replace
    bodies, parts, curves = [], [], []
    if prebuild: prebuild()
    for i, (dx, W, o) in enumerate(segs):
        pp = replace(p, width=W)
        b = open_body_builder(o, True) if o else None
        bo, pa, cu = core.build_panel(pp, f"{name}s{i}" if len(segs) > 1 else name, (0, 0, 0), coll=coll,
                                      wrap=ShiftWrap(wrap, dx) if dx else wrap, body_builder=b, **kw)
        bodies.append(bo); parts += list(pa); curves += list(cu)
    info = json.loads(bodies[0].get("qp_wrap_stats", "{}")) if bodies[0].get("qp_wrap_stats") else None
    body, welded = _merge(bodies, weld_dist)
    if len(segs) > 1 or any(o for _, _, o in segs):
        body.name = name + "_body"
    return body, parts, curves, welded


def _metric_wrap(p, wrap, total_w, y_only=False):
    """one metric re-parameterisation for the whole strip (so the segments' open ends still coincide)"""
    if not getattr(p, 'metric_offsets', False) or getattr(wrap, 'metric', False): return wrap, p
    from dataclasses import replace
    prof = core.make_profile(p.thickness, p.steps, p.step_width, p.step_depth, p.step_dir, p.step_widths, p.step_depths,
                             p.step_divs) if not p.profile else core.build_profile_from_spec(p.profile, p.thickness, p.step_width, p.step_depth, p.profile_blend)
    D = max(q[0] for q in prof) + (p.support if p.edge == 'subd' else 0.0) + 0.002
    return core.MetricWrap(wrap, total_w, p.height, D, y_only=y_only), p


def build_open(t, p, name, coll, wrap, kw):
    user_open = open_sides_of(t)
    n = max(1, int(getattr(t, 'seg_count', 1))); gap = max(0.0, float(getattr(t, 'seg_gap', 0.0)))
    total = n * p.width + (n - 1) * gap
    mw, p = _metric_wrap(p, wrap, total)
    if hasattr(wrap, '_ensure_lattice') and getattr(wrap, 'guard', True):        # one guard lattice for the whole strip
        hx, hy = total / 2 + 0.05, p.height / 2 + 0.05
        prebuild = lambda: wrap._ensure_lattice(np.array([hx, -hx, hx, -hx]), np.array([hy, hy, -hy, -hy]))
    else:
        prebuild = None
    segs = []
    x0 = -total / 2
    for i in range(n):
        o = set(user_open)
        if gap <= 1e-9:
            if i > 0: o.add('L')
            if i < n - 1: o.add('R')
        segs.append((x0 + p.width / 2 + i * (p.width + gap), p.width, o))
    body, parts, curves, welded = _build_segments(t, p, name, coll, mw, kw, segs, max(1e-5, 1e-3 * p.grid), prebuild)
    body["qp_type"] = json.dumps(dict(type='OPEN', open="".join(s for s in SIDES if s in user_open), segments=n, gap=gap,
                                      seg_width=round(p.width, 5), total=round(total, 5), welded=welded,
                                      per_segment=["".join(s for s in SIDES if s in o) for _, _, o in segs]))
    return body, parts, curves


def build_band(t, p, name, coll, wrap, kw):
    if getattr(wrap, 'mode', '') != 'CYLINDER' or not getattr(wrap, 'band', False):
        raise ValueError("band: needs the cylindrical band projection")
    ang = max(1.0, min(360.0, float(getattr(t, 'band_angle', 360.0)))); full = ang >= 359.999
    r0 = float(wrap.r0); total = wrap.arc_length(ang) if hasattr(wrap, 'arc_length') else r0 * math.radians(ang)
    n = max(1, int(getattr(t, 'seg_count', 1))); gap = max(0.0, float(getattr(t, 'seg_gap', 0.0)))
    user_open = open_sides_of(t) & {'B', 'T'} | (open_sides_of(t) & {'L', 'R'} if not full else set())
    segs = _segments(t, p, wrap, total, n, gap, user_open, full)
    if full and gap <= 1e-9:
        segs = [(dx, W, o | {'L', 'R'}) for dx, W, o in segs]
    metric_note = None
    if full and getattr(p, 'metric_offsets', False):
        # v0.9: a closed ring has no L / R sides - offset only across the band (B / T); x stays exact so the seam closes
        metric_note = "Constant Offsets on a closed 360 deg band: B / T sides only"
    mw, p = _metric_wrap(p, wrap, total, y_only=full)
    weld = max(1e-5, 1e-3 * p.grid)
    body, parts, curves, welded = _build_segments(t, p, name, coll, mw, kw, segs, weld)
    body["qp_type"] = json.dumps(dict(type='BAND', angle=ang, full=full, r0=round(r0, 5), perimeter=getattr(wrap, 'perimeter', None),
                                      note=metric_note, segments=n, gap=gap,
                                      seg_width=round(segs[0][1], 5), total=round(total, 5), welded=welded,
                                      per_segment=["".join(s for s in SIDES if s in o) for _, _, o in segs]))
    return body, parts, curves


register_type('PANEL', "Panel", "standard closed panel (rim on every side)")
register_type('OPEN', "Open Panel", "selected sides open (no rim): chain / weld panels with the same cross-section into strips", build_open)
register_type('BAND', "Band / Shell", "a strip laid around an axis: 360 = welded ring (tyre / band), less = partial shell; segments + gap = tread blocks", build_band)

from . import qp_forms as _qf          # v0.8: Tube / Exhaust, Pod / Housing, Form Panel
_qf.register_all(register_type)

from . import qp_custom as _qc         # v0.12: Custom Mesh
_qc.register_all(register_type)
