# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.8 form types: smooth / turned elements built as quad rings around a footprint curve.

  TUBE  - exhaust / tailpipe / thruster: round or oval tube standing on the surface, filleted foot that blends into
          the surface, wall thickness, rolled or flat lip, inner depth and a stepped inner disc (concentric rings +
          centre boss). The foot conforms to the surface; the tube itself is straight (rigid) along the anchor normal,
          optionally tilted about the panel X.
  POD   - oval or rounded-rectangle housing: filleted foot, cowl wall, rolled rim, a recessed well with a floor and an
          optional inner element (tube or stepped lens). The whole pod follows the surface (heights along the normal).
  FORM  - smooth bump ("form panel"): ellipsoid, superellipse, blister, teardrop (NACA 00xx footprint) or fairing
          (spindle), with a G1 or G2 blend to the surface. Closed shell (skirt + bottom cap), can be the target of
          other panels (stacking).

Every element is ONE quad mesh: rings of N = 4k points (equal arc length per quarter, corners on the diagonals) joined
by quads; a cap is a k x k Coons grid filling the last ring, so there are no triangles or poles."""
import math, json
import bpy, bmesh
import numpy as np
from mathutils import Vector

# ----------------------------------------------------------------------------------------------- footprint curves
def _dense_superellipse(a, b, n, M=2048):
    t = np.linspace(-math.pi, math.pi, M, endpoint=False)
    c, s = np.cos(t), np.sin(t); e = 2.0 / max(n, 0.5)
    return np.c_[a * np.sign(c) * np.abs(c) ** e, b * np.sign(s) * np.abs(s) ** e]


def _naca_half(x, t=1.0):
    x = np.clip(x, 0.0, 1.0)
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)


def _dense_profile_body(L, W, kind, M=2048):
    """closed outline of a streamlined footprint along X (length L, max width W), as a dense CCW polyline"""
    u = (1 - np.cos(np.linspace(0, math.pi, M // 2))) / 2            # cosine spacing: dense at nose / tail
    if kind == 'TEARDROP':
        yt = _naca_half(u); yt = yt / yt.max() * W / 2
    else:                                                          # spindle: both ends pointed
        yt = (4 * u * (1 - u)) ** 0.75 * W / 2
    x = (u - 0.5) * L
    up = np.c_[x, yt]; lo = np.c_[x[::-1], -yt[::-1]]
    P = np.r_[lo[:-1], up[:-1]]                                    # CCW: lower from tail to nose ... upper nose to tail
    return P[::-1] if _area(P) < 0 else P


def _area(P):
    x, y = P[:, 0], P[:, 1]; return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def resample_quarters(D, k, center=(0.0, 0.0)):
    """N = 4k points on the closed dense polyline D: the 4 corner points lie on the diagonals seen from center, each
    quarter is split by equal arc length. Returns P (N,2) CCW starting at the -135 deg corner, and outward normals."""
    C = np.asarray(center, float); Q = D - C
    ang = np.arctan2(Q[:, 1], Q[:, 0])
    corners = []
    for a in (-0.75 * math.pi, -0.25 * math.pi, 0.25 * math.pi, 0.75 * math.pi):
        corners.append(int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - a)))))))
    if _area(D) < 0: D = D[::-1]; return resample_quarters(D, k, center)
    M = len(D); out = []
    for q in range(4):
        i0, i1 = corners[q], corners[(q + 1) % 4]
        idx = np.arange(i0, i1 + (M if i1 <= i0 else 0) + 1) % M
        seg = D[idx]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
        s = np.linspace(0, L[-1], k + 1)[:-1]
        out.append(np.c_[np.interp(s, L, seg[:, 0]), np.interp(s, L, seg[:, 1])])
    P = np.vstack(out)
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    Nn = np.c_[T[:, 1], -T[:, 0]]                                  # CCW curve: outward = tangent rotated -90 deg
    return P, Nn


def min_curvature_radius(P):
    a = np.roll(P, 1, 0); b = P; c = np.roll(P, -1, 0)
    ab = np.linalg.norm(b - a, axis=1); bc = np.linalg.norm(c - b, axis=1); ca = np.linalg.norm(a - c, axis=1)
    cr = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    R = ab * bc * ca / np.maximum(2 * cr, 1e-15)
    return float(R.min())


def offset_ring(P, Nn, d, rho_min, center=(0.0, 0.0)):
    """constant-distance offset (d > 0 outward). Deep inward offsets switch to scaling toward the centre so the ring
    never folds."""
    lim = -0.5 * rho_min
    if d >= lim: return P + Nn * d
    B = P + Nn * lim; C = np.asarray(center, float)
    rm = float(np.mean(np.linalg.norm(B - C, axis=1)))
    f = max(0.02, 1.0 - (lim - d) / max(rm, 1e-9))
    return C + (B - C) * f


def coons_disc(R, k):
    """k x k quad grid filling ring R (N = 4k, order as resample_quarters). Returns grid (k+1, k+1, dim) whose
    boundary IS R (shared indices given by disc_index)."""
    N = len(R); assert N == 4 * k
    G = np.zeros((k + 1, k + 1, R.shape[1]))
    for i in range(k + 1):
        G[i, 0] = R[i]; G[i, k] = R[(3 * k - i) % N]
    for j in range(k + 1):
        G[0, j] = R[(4 * k - j) % N]; G[k, j] = R[k + j]
    for i in range(1, k):
        u = i / k
        for j in range(1, k):
            v = j / k
            G[i, j] = ((1 - v) * G[i, 0] + v * G[i, k] + (1 - u) * G[0, j] + u * G[k, j]
                       - ((1 - u) * (1 - v) * G[0, 0] + u * (1 - v) * G[k, 0] + (1 - u) * v * G[0, k] + u * v * G[k, k]))
    return G


def disc_index(i, j, k):
    """ring index of a boundary grid node (or None for interior)"""
    N = 4 * k
    if j == 0: return i
    if i == k: return k + j
    if j == k: return (3 * k - i) % N
    if i == 0: return (4 * k - j) % N
    return None


# ----------------------------------------------------------------------------------------------- mesh assembly
class RingMesh:
    """local points (x, y, z, c): c = conform weight (1 = mapped onto the surface with z along its normal,
    0 = rigid frame at the anchor). rings: list of (N,4) arrays; caps at the first / last ring."""
    def __init__(self):
        self.V = []; self.F = []; self.tags = []; self.world_caps = []

    def add_v(self, p):
        self.V.append(p); return len(self.V) - 1

    def rings_shell(self, rings, cap_start=True, cap_end=True, k=None, cap_fn_start=None, cap_fn_end=None, tag=0, world_cap_start=False):
        ids = [[self.add_v(p) for p in r] for r in rings]
        N = len(rings[0])
        for a, b in zip(ids[:-1], ids[1:]):
            for j in range(N):
                self.F.append((a[j], a[(j + 1) % N], b[(j + 1) % N], b[j])); self.tags.append(tag)
        k = k or N // 4
        if world_cap_start and len(rings) > 1:
            # the hidden skirt ring is re-made in world space as a straight drop of the foot ring (see to_object)
            self.skirts = getattr(self, 'skirts', []) + [(ids[0], ids[1], float(rings[1][0][2] - rings[0][0][2]))]
        if cap_start:
            gi = self._cap(rings[0], ids[0], k, cap_fn_start, tag)
            if world_cap_start: self.world_caps.append((gi, k))
        if cap_end: self._cap(rings[-1], ids[-1], k, cap_fn_end, tag)
        return ids

    def _cap(self, ring, rid, k, fn, tag):
        G = coons_disc(np.asarray(ring)[:, :2], k)
        gi = {}
        for i in range(k + 1):
            for j in range(k + 1):
                r = disc_index(i, j, k)
                if r is not None: gi[i, j] = rid[r]
                else:
                    x, y = G[i, j]
                    z, c = fn(x, y) if fn else (float(np.mean(np.asarray(ring)[:, 2])), float(np.mean(np.asarray(ring)[:, 3])))
                    gi[i, j] = self.add_v((x, y, z, c))
        for i in range(k):
            for j in range(k):
                self.F.append((gi[i, j], gi[i + 1, j], gi[i + 1, j + 1], gi[i, j + 1])); self.tags.append(tag)
        return gi


def bend(V, tilt_deg, z0, zr):
    """constant-curvature bend of the rigid part about the panel X: straight below z0, an arc of length zr turning
    by tilt_deg, straight again above (like a bent tailpipe). Conforming points (c = 1) do not move."""
    if not tilt_deg: return V
    V = np.array(V, np.float64, copy=True)
    th = math.radians(tilt_deg); Rb = zr / abs(th); sg = 1.0 if th > 0 else -1.0
    y = V[:, 1] * sg; h = V[:, 2] - z0; r = Rb + y
    phi = np.clip(h, 0.0, zr) / Rb; extra = np.maximum(h - zr, 0.0)
    yn = -Rb + r * np.cos(phi) - extra * np.sin(phi); hn = r * np.sin(phi) + extra * np.cos(phi)
    m = (h > 0) & (V[:, 3] < 0.5)
    V[m, 1] = (yn * sg)[m]; V[m, 2] = (z0 + hn)[m]
    return V


def footprint_warnings(wrap, a, b, exp, limit_deg=35.0, D=None):
    """the foot of a rigid element (tube, pod) must sit on a smooth patch of its target: compare the true face normals
    under the footprint outline with the anchor normal (85th percentile, so a sample that lands on a tiny crease face
    does not trigger it)"""
    try:
        D = _dense_superellipse(a, b, exp, 64) if D is None else np.asarray(D)[::max(1, len(D) // 64)]
        n0 = np.asarray(getattr(wrap, 'N0v', wrap.n), float)
        W = wrap.map_many(np.c_[D, np.full(len(D), 0.0)]); ang = []
        for p in W:
            loc, nn, _i, _d = wrap.T.tree.find_nearest(Vector(p))
            if nn is not None: ang.append(math.degrees(math.acos(min(1.0, abs(float(np.dot(np.asarray(nn, float), n0)))))))
        if ang:
            q = float(np.percentile(ang, 85))
            if q > limit_deg:
                return [f"footprint crosses a sharp feature of the target (surface turns {q:.0f} deg under the foot): make it smaller or move it onto a smoother area"]
    except Exception:
        pass
    return []


def map_points(V, wrap, tilt_deg=0.0, lift_rigid=False):
    """local (x, y, z, c) -> world: c * surface map + (1 - c) * rigid anchor frame.
    lift_rigid: if the surface under the conforming foot rises above the anchor plane (a concave or stepped parent),
    raise the rigid part by that rise so the foot cannot climb through the rigid wall / floor."""
    V = np.asarray(V, np.float64)
    M = wrap.map_many(V[:, :3]) if len(V) else np.zeros((0, 3))
    S0 = np.asarray(wrap.S0n if hasattr(wrap, 'S0n') else wrap.S0, float) + np.asarray(wrap.n) * getattr(wrap, 'offset', 0.0)
    t1, t2, n = np.asarray(wrap.t1), np.asarray(wrap.t2), np.asarray(wrap.n)
    R = S0 + V[:, 0:1] * t1 + V[:, 1:2] * t2 + V[:, 2:3] * n
    c = V[:, 3:4]
    if lift_rigid and len(V):
        foot = V[:, 3] > 0.5
        if foot.any():
            h = (M[foot] - (S0 + V[foot, 0:1] * t1 + V[foot, 1:2] * t2)) @ n - V[foot, 2]
            rise = float(max(0.0, h.max()))
            if rise > 0: R = R + n * rise
    return c * M + (1 - c) * R


def to_object(name, rm, wrap, coll, tilt=0.0, mat_names=("QP_Form",), sharp_deg=40.0, bend_z0=0.0, bend_len=0.1, lift_rigid=False):
    V = bend(rm.V, tilt, bend_z0, bend_len) if tilt else rm.V
    W = map_points(V, wrap, lift_rigid=lift_rigid)
    nW = np.asarray(wrap.n, float)
    for i0, i1, dz in getattr(rm, 'skirts', []):
        # the skirt below the foot: a straight drop along the anchor normal (never folds, unlike a deep offset along
        # the varying normals of a small or thin parent)
        if dz > 0:
            for a_, b_ in zip(i0, i1): W[a_] = W[b_] - nW * dz
    for gi, k in getattr(rm, 'world_caps', []):
        # hidden bottom cap: span the mapped boundary ring directly (a Coons film in world space) instead of mapping
        # its interior through a deep negative offset, which folds on small-radius parents (steps, fillets, thin plates)
        B = np.array([W[gi[i, 0]] for i in range(k + 1)]); Tt = np.array([W[gi[i, k]] for i in range(k + 1)])
        Lf = np.array([W[gi[0, j]] for j in range(k + 1)]); Rt = np.array([W[gi[k, j]] for j in range(k + 1)])
        for i in range(1, k):
            u = i / k
            for j in range(1, k):
                v = j / k
                W[gi[i, j]] = ((1 - v) * B[i] + v * Tt[i] + (1 - u) * Lf[j] + u * Rt[j]
                               - ((1 - u) * (1 - v) * B[0] + u * (1 - v) * B[k] + (1 - u) * v * Tt[0] + u * v * Tt[k]))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in W], [], [tuple(f) for f in rm.F])
    me.validate(clean_customdata=False)
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    for f in bm.faces: f.smooth = True
    lim = math.cos(math.radians(sharp_deg))
    sharp = [e.index for e in bm.edges if len(e.link_faces) == 2 and e.link_faces[0].normal.dot(e.link_faces[1].normal) < lim]
    bm.to_mesh(me); bm.free()
    if sharp:
        at = me.attributes.get("sharp_edge") or me.attributes.new("sharp_edge", 'BOOLEAN', 'EDGE')
        vals = [False] * len(me.edges)
        for i in sharp: vals[i] = True
        at.data.foreach_set("value", vals)
    for mn in mat_names:
        m = bpy.data.materials.get(mn) or bpy.data.materials.new(mn); me.materials.append(m)
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    ob["sp_role"] = "body"
    return ob


def _k_for(perim, grid, kmin=3, kmax=48):
    return int(np.clip(round(perim / max(grid, 1e-4) / 4), kmin, kmax))


def _perim(P):
    return float(np.sum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)))


def _fillet(r, n, c_from=1.0, c_to=0.0, d0=0.0, z0=0.0, outward=True):
    """quarter-round foot: from (d0 + r, z0) on the surface up to (d0, z0 + r) on the wall; conform blends c_from -> c_to"""
    pts = []
    for i in range(n + 1):
        t = i / n * math.pi / 2
        s = (1 - math.cos(math.pi * i / n)) / 2
        pts.append((d0 + r - r * math.sin(t), z0 + r - r * math.cos(t), c_from + (c_to - c_from) * s))
    return pts


def _dedupe(prof, eps=1e-6):
    out = [prof[0]]
    for p in prof[1:]:
        if abs(p[0] - out[-1][0]) > eps or abs(p[1] - out[-1][1]) > eps: out.append(p)
    return out


# ----------------------------------------------------------------------------------------------- TUBE
def tube_profile(o):
    """(d, z, c) list from the outer flange edge to the centre of the inner disc; d relative to the outer wall curve.
    o['skirt'] False: start directly with the foot fillet (an inner element that continues a floor)"""
    th = max(o['wall'], 0.001); L = max(o['length'], 0.005); fw = max(o['flange'], 0.0); sink = o['sink']
    rl = max(o['lip_r'], th / 2) if o['lip'] == 'ROLLED' else 0.0
    prof = []
    sk = max(0.002, min(0.5 * th, 0.004)) if o.get('skirt', True) else 0.0
    if fw > 1e-5:
        prof += ([(fw, -sink - sk, 1.0)] if sk else []) + [(fw, -sink, 1.0)] + [(d, z - sink, c) for d, z, c in _fillet(fw, 6)[1:]]
    else:
        prof += ([(0.0, -sink - sk, 1.0)] if sk else []) + [(0.0, -sink, 1.0)]
    zc = L - rl if rl else L
    zw0 = prof[-1][1]
    nwall = max(1, int(math.ceil((zc - zw0) / max(o['grid'], 0.005))))
    for i in range(1, nwall + 1): prof.append((0.0, zw0 + (zc - zw0) * i / nwall, 0.0))
    if o['lip'] == 'ROLLED':
        dc = -th / 2
        if rl > th / 2 + 1e-5: prof.append((dc + rl, zc, 0.0))
        for i in range(1, 9):
            a = math.pi * i / 8; prof.append((dc + rl * math.cos(a), zc + rl * math.sin(a), 0.0))
        if rl > th / 2 + 1e-5: prof.append((-th, zc, 0.0))
    else:
        prof += [(-th * 0.5, L, 0.0), (-th, L, 0.0)]
    zin = max(L - o['depth'], zw0 + 0.002)
    ztop = prof[-1][1]
    ninn = max(1, int(math.ceil((ztop - zin) / max(o['grid'], 0.005))))
    for i in range(1, ninn + 1): prof.append((-th, ztop - (ztop - zin) * i / ninn, 0.0))
    # stepped disc: concentric rings inward, each step up by ring_h
    nr = int(o['rings']); rin = o['r_inner']
    if nr > 0:
        w = rin * 0.7 / (nr + 1); z = zin
        for i in range(nr):
            d = -th - w * (i + 1)
            prof.append((d, z, 0.0)); z += o['ring_h'] * (1 if i % 2 == 0 else 0.6); prof.append((d, z, 0.0))
    return _dedupe(prof)


def build_tube_rings(a, b, exp, o, k, center=(0.0, 0.0), z_base=0.0, conform_base=None):
    D = _dense_superellipse(a, b, exp)
    P, Nn = resample_quarters(D, k, center)
    rho = min_curvature_radius(P)
    prof = tube_profile(o)
    rings = []
    for d, z, c in prof:
        R2 = offset_ring(P, Nn, d, rho, center)
        cc = c if conform_base is None else (conform_base if c > 0.5 else 0.0)
        rings.append(np.c_[R2, np.full(len(R2), z + z_base), np.full(len(R2), cc)])
    zdot = rings[-1][0, 2]
    boss = o['boss_h']
    def cap_end(x, y):
        r = math.hypot(x / max(a, 1e-9), y / max(b, 1e-9))
        return zdot + boss * max(0.0, 1 - (r / 0.18) ** 2) if boss else zdot, 0.0
    def cap_start(x, y): return rings[0][0, 2], rings[0][0, 3]
    return rings, prof, cap_start, cap_end


def tube_opts(t, p):
    W, H = p.width, p.height
    return dict(wall=float(getattr(t, 'tube_wall', 0.012)), length=float(getattr(t, 'tube_length', 0.12)),
                flange=float(getattr(t, 'tube_flange', 0.02)), sink=float(getattr(t, 'tube_sink', 0.005)),
                lip=getattr(t, 'tube_lip', 'ROLLED'), lip_r=float(getattr(t, 'tube_lip_r', 0.01)),
                depth=float(getattr(t, 'tube_depth', 0.06)), rings=int(getattr(t, 'tube_rings', 2)),
                ring_h=float(getattr(t, 'tube_ring_h', 0.006)), boss_h=float(getattr(t, 'tube_boss', 0.004)),
                grid=float(p.grid), r_inner=min(W, H) / 2 - float(getattr(t, 'tube_wall', 0.012)))


def _self_overlaps(ob):
    """face pairs of ob's mesh that cut each other (not sharing a vertex)"""
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new(); bm.from_mesh(ob.data); bm.faces.ensure_lookup_table()
    t_ = BVHTree.FromBMesh(bm)
    n = sum(1 for a_, b_ in t_.overlap(t_) if a_ < b_ and not (set(bm.faces[a_].verts) & set(bm.faces[b_].verts)))
    bm.free(); return n


def build_tube(t, p, name, coll, wrap, kw):
    # v0.10: the hidden skirt below the sunk foot can fold into the foot fillet on small or stepped parents (stacked
    # tubes on stepped panels); then the tube is rebuilt without the skirt (bottom cap at the sunk foot ring)
    ob = None
    for skirt in (True, False):
        if ob is not None:
            me_ = ob.data; bpy.data.objects.remove(ob, do_unlink=True)
            if me_.users == 0: bpy.data.meshes.remove(me_)
        ob, a_, b_ = _build_tube(t, p, name, coll, wrap, kw, skirt)
        if not skirt or _self_overlaps(ob) == 0: break
    return ob, a_, b_


def _build_tube(t, p, name, coll, wrap, kw, skirt=True):
    o = tube_opts(t, p); o['skirt'] = skirt
    a, b = p.width / 2, p.height / 2
    if o['r_inner'] <= 0.004: raise ValueError(f"tube: wall {o['wall']:.3f} m leaves no bore (diameter {2 * min(a, b):.3f} m)")
    exp = float(getattr(t, 'form_exponent', 2.0)) if getattr(t, 'tube_shape', 'ROUND') == 'RRECT' else 2.0
    k = _k_for(math.pi * (a + b), p.grid, 4, 32)
    rings, prof, cs, ce = build_tube_rings(a, b, exp, o, k)
    rm = RingMesh(); rm.rings_shell(rings, True, True, k, cs, ce, world_cap_start=True)
    tilt = float(getattr(t, 'tube_tilt', 0.0)); rot = 0.0
    if getattr(t, 'tube_align', 'NORMAL') == 'AXIS':
        # aim the tube along a world direction (e.g. exhausts parallel to the vehicle axis, whatever the surface slope):
        # bend angle = angle between that direction and the surface normal, bend plane turned towards it
        d = np.asarray(getattr(t, 'tube_axis', (0.0, -1.0, 0.0)), float); d = d / max(np.linalg.norm(d), 1e-12)
        dx, dy, dz = float(d @ np.asarray(wrap.t1)), float(d @ np.asarray(wrap.t2)), float(d @ np.asarray(wrap.n))
        tilt = min(80.0, math.degrees(math.atan2(math.hypot(dx, dy), dz)))
        rot = math.atan2(dy, dx) + math.pi / 2 if math.hypot(dx, dy) > 1e-9 else 0.0     # bend() leans towards -Y
    z0 = o['flange'] - o['sink']
    zr = max(0.35 * o['length'], 1.6 * max(a, b) * abs(math.radians(tilt)))
    if rot:
        V = np.asarray(rm.V, float).copy(); c_, s_ = math.cos(-rot), math.sin(-rot)
        V[:, :2] = V[:, :2] @ np.array([[c_, s_], [-s_, c_]])
        V = bend(V, tilt, z0, zr); c_, s_ = math.cos(rot), math.sin(rot)
        V[:, :2] = V[:, :2] @ np.array([[c_, s_], [-s_, c_]])
        rm.V = [tuple(v) for v in V]; tilt_obj = 0.0
    else:
        tilt_obj = tilt
    ob = to_object(name + "_body", rm, wrap, coll, tilt=tilt_obj, mat_names=("QP_Tube",), bend_z0=z0, bend_len=zr, lift_rigid=True)
    warn = footprint_warnings(wrap, a + o['flange'], b + o['flange'], exp)
    ob["qp_type"] = json.dumps(dict(type='TUBE', a=a, b=b, exponent=exp, k=k, rings=len(rings), wall=o['wall'], length=o['length'],
                                    lip=o['lip'], inner_rings=o['rings'], tilt=round(tilt, 2), skirt=skirt, align=getattr(t, 'tube_align', 'NORMAL'), warnings=warn))
    return ob, [], []


# ----------------------------------------------------------------------------------------------- POD
def build_pod(t, p, name, coll, wrap, kw):
    a, b = p.width / 2, p.height / 2
    exp = 2.0 if getattr(t, 'pod_shape', 'OVAL') == 'OVAL' else max(2.0, float(getattr(t, 'form_exponent', 4.0)))
    Hc = float(getattr(t, 'pod_height', 0.05)); rim = max(float(getattr(t, 'pod_rim', 0.012)), 0.002)
    wall = max(float(getattr(t, 'pod_wall', 0.025)), 2 * rim * 0.8); depth = float(getattr(t, 'pod_depth', 0.035))
    fw = float(getattr(t, 'tube_flange', 0.02)); g = p.grid
    k = _k_for(math.pi * (a + b), g, 4, 40)
    D = _dense_superellipse(a, b, exp); P, Nn = resample_quarters(D, k); rho = min_curvature_radius(P)
    prof = ([(fw, -0.008, 1.0), (fw, -0.004, 1.0)] + [(d, z - 0.004, 1.0) for d, z, _ in _fillet(fw, 6)[1:]]) if fw > 1e-5 else [(0.0, -0.008, 1.0), (0.0, -0.004, 1.0)]
    zr = Hc - rim; z0 = prof[-1][1]
    for i in range(1, 4): prof.append((0.0, z0 + (zr - z0) * i / 3, 1.0))
    dc = -rim
    for i in range(1, 9):
        ang = math.pi * i / 8; prof.append((dc + rim * math.cos(ang), zr + rim * math.sin(ang), 1.0))
    floor = max(Hc - depth, 0.004)
    prof.append((-2 * rim, zr - (zr - floor) * 0.5, 1.0))
    # soft inner fillet into the floor
    r2 = min(0.5 * (zr - floor), 0.5 * wall)
    for i in range(1, 5):
        ang = math.pi / 2 * i / 4; prof.append((-2 * rim - r2 * (1 - math.cos(ang)), floor + r2 * (1 - math.sin(ang)), 1.0))
    prof.append((min(-wall, prof[-1][0] - max(0.5 * g, 0.006)), floor, 1.0))
    prof = _dedupe(prof)
    rings = [np.c_[offset_ring(P, Nn, d, rho), np.full(4 * k, z), np.full(4 * k, c)] for d, z, c in prof]
    parts_info = dict(inner=getattr(t, 'pod_inner', 'TUBE'))
    inner = getattr(t, 'pod_inner', 'TUBE'); ce = None
    if inner != 'NONE':
        # the inner element continues the floor: same ring count, one watertight shell (no intersecting parts)
        last = rings[-1][:, :2]; rad = np.linalg.norm(last, axis=1)
        ai = max(float(np.min(np.abs(last[:, 0][np.abs(last[:, 1]) < 0.3 * b]))) if np.any(np.abs(last[:, 1]) < 0.3 * b) else a, 0.01) * 0.8
        bi = max(float(np.min(np.abs(last[:, 1][np.abs(last[:, 0]) < 0.3 * a]))) if np.any(np.abs(last[:, 0]) < 0.3 * a) else b, 0.01) * 0.8
        o = tube_opts(t, p); o.update(flange=min(0.008, 0.3 * min(ai, bi)), sink=0.0, skirt=False)
        if inner == 'DISC':
            o.update(length=0.012, wall=min(ai, bi) * 0.18, lip='FLAT', depth=0.006, rings=3, ring_h=0.004)
        else:
            o.update(length=float(getattr(t, 'pod_tube_len', 0.04)) + (Hc - depth) * 0)
        o['r_inner'] = min(ai, bi) - o['wall']
        if o['r_inner'] > 0.003:
            rings_i, _, cs, ce = build_tube_rings(ai, bi, 2.0, o, k, z_base=floor, conform_base=1.0)
            rings += rings_i
        else:
            parts_info['inner'] = 'NONE (no room)'
    rm = RingMesh(); rm.rings_shell(rings, True, True, k, None, ce, world_cap_start=True)
    ob = to_object(name + "_body", rm, wrap, coll, mat_names=("QP_Pod",))
    ob["qp_type"] = json.dumps(dict(type='POD', a=a, b=b, exponent=exp, k=k, rings=len(rings), height=Hc, depth=depth,
                                    floor=floor, rim=rim, warnings=footprint_warnings(wrap, a + fw, b + fw, exp), **parts_info))
    return ob, [], []


# ----------------------------------------------------------------------------------------------- FORM (smooth bumps)
FORM_SHAPES = [('ELLIPSOID', "Ellipsoid", "half ellipsoid on an elliptical footprint"),
               ('SUPERELLIPSE', "Superellipse", "boxy footprint and shoulders (Exponent: 2 = ellipse, 4-8 = rounded box)"),
               ('BLISTER', "Blister", "soft cosine bump (low, wide)"),
               ('TEARDROP', "Teardrop", "streamlined: NACA 00xx thickness footprint, blunt nose at -X"),
               ('FAIRING', "Fairing", "spindle: pointed at both ends along X")]


def _smoothstep(s, order):
    s = np.clip(s, 0.0, 1.0)
    if order == 'G2': return s * s * s * (s * (s * 6 - 15) + 10)
    if order == 'G1': return s * s * (3 - 2 * s)
    return np.ones_like(s)


def form_height(rho, shape, H, n, blend, bw):
    rho = np.clip(rho, 0.0, 1.0)
    if shape == 'SUPERELLIPSE': f = (1 - rho ** n) ** (1.0 / n)
    elif shape == 'BLISTER': f = 0.5 * (1 + np.cos(math.pi * rho))
    else: f = np.sqrt(np.maximum(1 - rho * rho, 0.0))
    B = _smoothstep((1 - rho) / max(bw, 1e-3), blend) if blend != 'G0' else 1.0
    return H * f * B


def build_form(t, p, name, coll, wrap, kw):
    shape = getattr(t, 'form_shape', 'ELLIPSOID'); H = float(getattr(t, 'form_height', 0.08))
    n = max(1.2, float(getattr(t, 'form_exponent', 4.0))); blend = getattr(t, 'form_blend', 'G2')
    bw = float(getattr(t, 'form_blend_width', 0.35)); g = p.grid
    a, b = p.width / 2, p.height / 2
    if shape in ('TEARDROP', 'FAIRING'):
        D = _dense_profile_body(p.width, p.height, shape); cx = (-0.2 if shape == 'TEARDROP' else 0.0) * p.width
    else:
        D = _dense_superellipse(a, b, n if shape == 'SUPERELLIPSE' else 2.0); cx = 0.0
    C = np.array([cx, 0.0])
    k = _k_for(_perim(D) * 0.6, g, 4, 40)
    P, Nn = resample_quarters(D, k, C)
    rmax = float(np.max(np.linalg.norm(P - C, axis=1)))
    m = int(np.clip(math.ceil(rmax / g), 4, 40))
    rho_c = 0.3
    tt = np.linspace(0, 1, m + 1)
    rhos = 1.0 - (1.0 - rho_c) * (0.5 * tt + 0.5 * (1 - np.cos(tt * math.pi / 2)))     # denser at the blend edge
    sink = float(getattr(t, 'form_sink', 0.004))
    closed = bool(getattr(t, 'form_closed', True))
    # v0.9 edge sink: the blend rings would otherwise lie (almost) ON the surface and z-fight with it; lowering them by a
    # ramp that is 0 where the blend starts and edge_sink at the rim makes the form emerge from below the surface along
    # one clean intersection curve (no coplanar overlap)
    es = float(getattr(t, 'form_edge_sink', 0.001))
    def zr(r):
        z = float(form_height(np.array([r]), shape, H, n, blend, bw)[0])
        if es > 0 and blend != 'G0': z -= es * float(np.clip((r - (1.0 - bw)) / max(bw, 1e-3), 0.0, 1.0))
        return z
    if es > 0 and blend != 'G0': sink = max(sink, 1.5 * es)
    rings = []
    if closed:
        rings.append(np.c_[P, np.full(4 * k, -sink), np.ones(4 * k)])
    for r in rhos:
        Q = C + (P - C) * r
        rings.append(np.c_[Q, np.full(4 * k, zr(r)), np.ones(4 * k)])
    Pc = P - C; R_of = lambda x, y: _ring_radius(Pc, x - cx, y)
    def cap_end(x, y):
        rr = math.hypot(x - cx, y) / max(R_of(x, y), 1e-9)
        return zr(min(rr, 1.0)), 1.0
    def cap_start(x, y): return -sink, 1.0
    rm = RingMesh(); rm.rings_shell(rings, closed, True, k, cap_start, cap_end)
    ob = to_object(name + "_body", rm, wrap, coll, mat_names=("QP_Form",), sharp_deg=60.0)
    warn = footprint_warnings(wrap, a, b, 2.0, 60.0, D=P)
    if warn: warn = [warn[0].replace("make it smaller or move it onto a smoother area", "the rim follows that turn; a smaller footprint or a smoother spot keeps the blend clean")]
    ob["qp_type"] = json.dumps(dict(type='FORM', shape=shape, height=H, exponent=n, blend=blend, blend_width=bw, k=k, edge_sink=es,
                                    rings=len(rings), closed=closed, warnings=warn))
    return ob, [], []


def _ring_radius(Pc, x, y):
    ang = math.atan2(y, x); A = np.arctan2(Pc[:, 1], Pc[:, 0]); R = np.linalg.norm(Pc, axis=1)
    o = np.argsort(A); A, R = A[o], R[o]
    A = np.r_[A[-1] - 2 * math.pi, A, A[0] + 2 * math.pi]; R = np.r_[R[-1], R, R[0]]
    return float(np.interp(ang, A, R))


def register_all(register_type):
    register_type('TUBE', "Tube / Exhaust", "round, oval or rounded-rect tube: filleted foot, wall, rolled lip, stepped inner disc", build_tube)
    register_type('POD', "Pod / Housing", "oval or rounded-rect housing with rolled rim, recessed well and an inner tube or lens", build_pod)
    register_type('FORM', "Form Panel", "smooth bump (ellipsoid, superellipse, blister, teardrop, fairing) with a G1/G2 blend", build_form)
