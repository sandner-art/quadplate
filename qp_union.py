# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.9 Union: stitch element shells (tubes, pods, forms, panels, parts, pipe clamps, stacked elements) into the
surface they stand on, giving one watertight skin with quad-dominant topology.

Per element shell, in stacking order (level 1 first, then what stands on it):
1. classify the shell's vertices against the current skin (signed distance to the nearest skin face); faces that dip
   below the skin (skirts, sunk feet, bottom caps) or lie flush on it facing inwards (panel backs) are removed - only
   whole quads, nothing is cut, so the element keeps its own rings;
2. every boundary loop L that is left (one per junction) gets a hole in the skin under its footprint: skin faces whose
   centre projects inside L grown by a margin (about one skin edge) along L's best-fit plane, notches removed;
3. the hole border H is snapped onto that offset curve and re-projected to the skin (one ring of skin around it is
   relaxed), so the junction is a smooth curve instead of a staircase;
4. H and L are bridged by one row of faces chosen by dynamic programming (quads wherever both loops advance; the
   |len(H) - len(L)| steps that cannot be quads become triangles - the minimum for a single row); optionally the row is
   split in two and the middle ring pushed out as a small fillet;
5. bridge faces take the element's plate ID / kind / material, so the junction stays a plate border (UV seam).
Shells that do not touch the skin stay separate closed shells; shells that cannot be stitched (no single loop, empty
hole, ...) are reported so the caller can fall back to Blender's exact boolean for them."""
import math, time
import os
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


# ------------------------------------------------------------------------------------------------ helpers
def shells_of(faces):
    order = list(faces); faces = set(order); seen = set(); out = []
    for f0 in order:
        if f0 in seen: continue
        st = [f0]; seen.add(f0); comp = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g in faces and g not in seen: seen.add(g); st.append(g); comp.append(g)
        out.append(comp)
    return out


def boundary_loops(faces):
    """ordered boundary vertex loops of a face set (edges used by exactly one face of the set)"""
    fs = set(faces); be = {}
    for f in sorted(fs, key=lambda f: f.index):
        for l in f.loops:
            e = l.edge
            n = sum(1 for g in e.link_faces if g in fs)
            if n == 1: be[l.vert] = l.link_loop_next.vert          # oriented along the face winding
    loops = []; used = set()
    for v0 in list(be):
        if v0 in used: continue
        lp = [v0]; used.add(v0); v = be[v0]; ok = True
        while v is not v0:
            if v in used or v not in be: ok = False; break
            lp.append(v); used.add(v); v = be[v]
        if ok and len(lp) >= 3: loops.append(lp)
    return loops


def plane_of(pts, up_hint):
    P = np.array(pts); c = P.mean(0); U, S, Vt = np.linalg.svd(P - c); n = Vt[2]
    if np.dot(n, up_hint) < 0: n = -n
    u = Vt[0]; v = np.cross(n, u)
    return c, n, u, v


def _poly_dist(q, poly):
    """signed distance of 2D points q (N,2) to closed polygon poly (M,2): negative inside"""
    a = poly; b = np.roll(poly, -1, 0); ab = b - a; L2 = np.maximum((ab ** 2).sum(1), 1e-18)
    t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None], 0, 1)
    d = np.sqrt((((a[None] + t[..., None] * ab[None]) - q[:, None, :]) ** 2).sum(2)).min(1)
    # even-odd inside test
    x, y = q[:, 0][:, None], q[:, 1][:, None]
    xa, ya, xb, yb = a[:, 0][None], a[:, 1][None], b[:, 0][None], b[:, 1][None]
    cond = ((ya > y) != (yb > y)) & (x < (xb - xa) * (y - ya) / np.where(np.abs(yb - ya) < 1e-18, 1e-18, yb - ya) + xa)
    inside = (cond.sum(1) % 2) == 1
    return np.where(inside, -d, d)


def _nearest_on_poly(q, poly):
    a = poly; b = np.roll(poly, -1, 0); ab = b - a; L2 = np.maximum((ab ** 2).sum(1), 1e-18)
    t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None], 0, 1)
    P = a[None] + t[..., None] * ab[None]; d = ((P - q[:, None, :]) ** 2).sum(2); i = d.argmin(1)
    return P[np.arange(len(q)), i], ab[i] / np.sqrt(L2[i])[:, None]


def _bvh(faces):
    vs = {}; V = []; F = []
    for f in faces:
        ids = []
        for v in f.verts:
            if v not in vs: vs[v] = len(V); V.append(v.co.copy())
            ids.append(vs[v])
        F.append(ids)
    return BVHTree.FromPolygons(V, F, all_triangles=False), list(faces)


# ------------------------------------------------------------------------------------------------ bridge
def bridge_dp(H, L, transitions=True):
    """one row between closed loops H (n) and L (k), ordered the same way round. Moves (cost = new rung lengths):
    both advance -> quad; only one advances -> triangle; 3 H edges : 1 L edge (or 1 : 3) -> the classic 3:1 quad
    transition (4 quads, 2 new inner vertices), so a density change of 2 costs no triangle.
    Returns (cost, ops) with ops ("q", a0, a1, b1, b0) / ("t", ...) / ("h31", a0, a1, a2, a3, b0, b1) / ("l13", a0, a1, b0..b3)."""
    n, k = len(H), len(L)
    PH = np.array([v.co for v in H]); PL = np.array([v.co for v in L])
    j0 = int(np.argmin(((PL - PH[0]) ** 2).sum(1)))
    L = L[j0:] + L[:j0]; PL = np.roll(PL, -j0, 0)
    INF = 1e30; C = np.full((n + 1, k + 1), INF); B = np.zeros((n + 1, k + 1), dtype=np.int8); C[0, 0] = 0.0
    D = np.sqrt(((PH[:, None, :] - PL[None, :, :]) ** 2).sum(2))
    def d(i, j): return float(D[i % n, j % k])
    for i in range(n + 1):
        for j in range(k + 1):
            c = C[i, j]
            if c >= INF: continue
            if i < n and j < k:
                w = c + 0.85 * d(i + 1, j + 1)
                if w < C[i + 1, j + 1]: C[i + 1, j + 1] = w; B[i + 1, j + 1] = 1
            if i < n:
                w = c + 2.2 * d(i + 1, j)
                if w < C[i + 1, j]: C[i + 1, j] = w; B[i + 1, j] = 2
            if j < k:
                w = c + 2.2 * d(i, j + 1)
                if w < C[i, j + 1]: C[i, j + 1] = w; B[i, j + 1] = 3
            if transitions:
                if i + 3 <= n and j < k:
                    w = c + 2.9 * d(i + 3, j + 1)
                    if w < C[i + 3, j + 1]: C[i + 3, j + 1] = w; B[i + 3, j + 1] = 4
                if i < n and j + 3 <= k:
                    w = c + 2.9 * d(i + 1, j + 3)
                    if w < C[i + 1, j + 3]: C[i + 1, j + 3] = w; B[i + 1, j + 3] = 5
    ops = []; i, j = n, k
    while i > 0 or j > 0:
        mv = B[i, j]
        if mv == 1: ops.append(("q", H[(i - 1) % n], H[i % n], L[j % k], L[(j - 1) % k])); i -= 1; j -= 1
        elif mv == 2: ops.append(("t", H[(i - 1) % n], H[i % n], L[j % k])); i -= 1
        elif mv == 3: ops.append(("t", H[i % n], L[j % k], L[(j - 1) % k])); j -= 1
        elif mv == 4: ops.append(("h31",) + tuple(H[(i - 3 + t) % n] for t in range(4)) + (L[(j - 1) % k], L[j % k])); i -= 3; j -= 1
        else: ops.append(("l13", H[(i - 1) % n], H[i % n]) + tuple(L[(j - 3 + t) % k] for t in range(4))); i -= 1; j -= 3
    return float(C[n, k]), ops[::-1]


def _resample_closed(P, m):
    """m points evenly spaced by arc length along the closed polyline P (starting at P[0])"""
    Q = np.vstack([P, P[:1]]); seg = np.linalg.norm(np.diff(Q, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    tot = cum[-1]; out = []
    for t in np.arange(m) * tot / m:
        i = min(int(np.searchsorted(cum, t, side="right")) - 1, len(seg) - 1)
        f = (t - cum[i]) / max(seg[i], 1e-18); out.append(Q[i] * (1 - f) + Q[i + 1] * f)
    return np.array(out)


_TRANS = True


def bridge_rows(bm, H, L):
    """bridge loops H and L: one row when the densities are within 3:1 (3:1 transitions keep it all quads when
    len(H) - len(L) is even), else two rows through an intermediate ring of about sqrt(n*k) vertices.
    Returns (faces, inner_verts)."""
    c1, o1 = bridge_dp(H, L, _TRANS); c2, o2 = bridge_dp(H[::-1], L, _TRANS)
    if c2 < c1: H = H[::-1]; o1 = o2
    n, k = len(H), len(L)
    if max(n, k) <= 3 * min(n, k) or not _TRANS: return build_bridge(bm, o1), []
    km = int(round(math.sqrt(n * k)))
    if (n - km) % 2: km += 1
    PH = np.array([v.co for v in H]); PL = np.array([v.co for v in L])
    R = _resample_closed(PH, km); M = []
    for p in R:
        best = None
        for j in range(k):
            a_, b_ = PL[j], PL[(j + 1) % k]; ab = b_ - a_
            t = np.clip(np.dot(p - a_, ab) / max(np.dot(ab, ab), 1e-18), 0, 1); q = a_ + t * ab; dq = float(((p - q) ** 2).sum())
            if best is None or dq < best[0]: best = (dq, q)
        M.append(bm.verts.new(Vector((p + best[1]) * 0.5)))
    _, oa = bridge_dp(H, M); _, ob = bridge_dp(M, L)
    return build_bridge(bm, oa) + build_bridge(bm, ob), M


def build_bridge(bm, ops):
    """make the faces of a bridge_dp row; returns the new faces"""
    out = []
    def face(vs):
        if len(set(vs)) < len(vs): return
        try: out.append(bm.faces.new(vs))
        except ValueError: pass
    for op in ops:
        t = op[0]
        if t in ("q", "t"): face(op[1:])
        elif t == "h31":
            a0, a1, a2, a3, b0, b1 = op[1:]
            m1 = bm.verts.new((a1.co + b0.co.lerp(b1.co, 1 / 3)) * 0.5); m2 = bm.verts.new((a2.co + b0.co.lerp(b1.co, 2 / 3)) * 0.5)
            face((a0, a1, m1, b0)); face((a1, a2, m2, m1)); face((a2, a3, b1, m2)); face((m1, m2, b1, b0))
        else:
            a0, a1, b0, b1, b2, b3 = op[1:]
            m1 = bm.verts.new((a0.co.lerp(a1.co, 1 / 3) + b1.co) * 0.5); m2 = bm.verts.new((a0.co.lerp(a1.co, 2 / 3) + b2.co) * 0.5)
            face((a0, m1, b1, b0)); face((m1, m2, b2, b1)); face((m2, a1, b3, b2)); face((a0, a1, m2, m1))
    return out


# ------------------------------------------------------------------------------------------------ main
def union_bmesh(bm, elements, opts=None, rep=None):
    """bm: all shells in world space with face int layers _PLATE_ID (source index) and _KIND.
    elements: list of dict(pid, level, name) - sources to stitch (everything else is base skin).
    Returns a report dict."""
    opts = opts or {}; rep = rep if rep is not None else {}
    t0 = time.perf_counter()
    eps = opts.get("eps", 0.0004); margin_f = opts.get("margin", 1.0); fillet = opts.get("fillet", 0.0)
    if os.environ.get("QP_FOLD_DEBUG"):
        _pl = bm.faces.layers.int.get("_PLATE_ID"); _t, _fl = _bvh(list(bm.faces))
        _pairs = [(a, b) for a, b in _t.overlap(_t) if a < b and not (set(_fl[a].verts) & set(_fl[b].verts))]
        print("UB_START", len(_pairs), [(_fl[a][_pl], _fl[b][_pl], tuple(round(c, 3) for c in _fl[a].calc_center_median())) for a, b in _pairs if _fl[a][_pl] == _fl[b][_pl]][:6])
    pid_l = bm.faces.layers.int.get("_PLATE_ID"); kind_l = bm.faces.layers.int.get("_KIND")
    bm.faces.ensure_lookup_table()
    el_pids = {e["pid"] for e in elements}
    # stitched selection panels are already welded into their surface: any shell mixing several sources is skin
    mixed = set()
    for sh in shells_of([f for f in bm.faces]):
        p = {f[pid_l] for f in sh}
        if len(p) > 1: mixed |= p
    # v0.10 stack order (top_down): children are stitched into their parent first, then the parent (with everything
    # standing on it, one closed shell) into what it stands on - a parent that has to go through the boolean takes its
    # stitched children along as ONE operand instead of pulling them into the boolean one by one
    top_down = bool(opts.get("top_down", True))
    order = sorted([e for e in elements if e["pid"] not in mixed], key=lambda e: ((-1 if top_down else 1) * e.get("level", 1), e["pid"]))
    lvl = {e["pid"]: e.get("level", 1) for e in order}; names = {e["pid"]: e.get("name", str(e["pid"])) for e in elements}
    # pre-pass: elements of the same stacking level that intersect each other (overlapping pattern items, crossing tube
    # grids, a cable through a part) are not "standing on" each other - the whole cluster goes to the boolean fallback
    # together, so the boolean sees them exactly like Blender's own union would
    clash = _same_level_clashes(bm, order, pid_l)
    # v0.10: an element whose own shells cut each other (railing posts through rails, a junction ball over pipe ends)
    # is first unioned with itself by the exact boolean - only its own shells, so the base keeps its quads - and then
    # stitched into its surface like any other single shell
    self_u = []
    if opts.get("self_union", True):
        for p_ in sorted(p_ for p_, oth in clash.items() if oth == {p_} and p_ not in opts.get("force", ())):
            r_ = _self_stitch(bm, p_, pid_l, eps, float(os.environ.get("QP_SS_MF", margin_f))) if opts.get("self_stitch", True) else dict(ok=False, why="off")
            if not r_.get("ok"):
                why_s = r_.get("why", ""); r_ = _self_union(bm, p_, pid_l); r_["method"] = "boolean"; r_["stitch_failed"] = why_s
            self_u.append(dict(name=names.get(p_, str(p_)), **r_))
            if r_.get("ok"):
                del clash[p_]
        for p_, oth in sorted(clash.items()):
            if p_ in oth and oth != {p_}:
                self_u.append(dict(name=names.get(p_, str(p_)), ok=False, why="also intersects " + ", ".join(sorted(names.get(x, str(x)) for x in oth if x != p_))))
        pid_l = bm.faces.layers.int.get("_PLATE_ID"); kind_l = bm.faces.layers.int.get("_KIND")
    for p_ in opts.get("force", ()):                             # caller: these go through the boolean
        if p_ in lvl: clash.setdefault(p_, set()).add(p_)
    clash_ms = round((time.perf_counter() - t0) * 1000, 1)
    # an element whose junction runs over the junction of another one of the same level is found only while stitching:
    # then both join the boolean cluster and the stitch restarts from the untouched mesh (at most 3 rounds)
    snap = None; hist = []; narrow = set()
    for rnd in range(4):
        stats = dict(elements=len(order), shells=0, stitched=0, junctions=0, separate=0, buried=0, failed=[], bridge_quads=0,
                     bridge_tris=0, removed_element_faces=0, removed_skin_faces=0, skipped_mixed=sorted(mixed & el_pids),
                     clash_ms=clash_ms, rounds=rnd + 1, self_union=self_u)
        for p_, other in sorted(clash.items()):
            oth = sorted(o for o in other if o != p_)
            why = ("forced to the boolean (its own shells cut each other, its junction row folded, or the boolean met its junction)" if p_ in other else "") + \
                  ("; " if p_ in other and oth else "") + ("intersects element(s) of the same level: " + ", ".join(names[o] for o in oth) if oth else "")
            stats["failed"].append(dict(name=names[p_], why=why))
        todo = [e for e in order if e["pid"] not in clash]
        pending = {e["pid"] for e in todo}
        if rnd == 0 and len(todo) > 1:
            import bpy
            snap = bpy.data.meshes.new("_qp_union_snap"); bm.to_mesh(snap)
        bridge = []; bridge_by = {}; new_clash = {}; retry_narrow = set()
        for e in todo:
            pid = e["pid"]; pending.discard(pid)
            efaces = [f for f in bm.faces if f[pid_l] == pid]
            shs = shells_of(efaces)
            if top_down: shs = _grow_shells(shs, pid, pid_l, lvl)
            for sh in shs:
                stats["shells"] += 1
                try:
                    r = _stitch_shell(bm, sh, pid, pending, pid_l, kind_l, eps, margin_f * (0.5 if pid in narrow else 1.0), fillet, lvl, names,
                                      relax=pid not in narrow, top_down=top_down)
                except Exception as ex:                          # keep going: report and let the caller fall back
                    r = dict(status="failed", why=f"{type(ex).__name__}: {ex}")
                st = r["status"]; stats.setdefault("st_log", {}).setdefault(e.get("name", str(pid)), []).append(st + ("*" if r.get("folds") else "") + (":" + r.get("why", "")[:90] if st == "failed" else ""))
                if st == "stitched" and r.get("folds"):
                    stats.setdefault("folded", []).append(e.get("name", str(pid)))
                    if pid not in narrow: retry_narrow.add(pid)      # next round: half margin, no relax
                    else: new_clash.setdefault(pid, set()).add(pid)  # still folds -> boolean cluster
                if st == "stitched":
                    stats["stitched"] += 1; stats["junctions"] += r["junctions"]; stats["bridge_quads"] += r["quads"]
                    stats["bridge_tris"] += r["tris"]; bridge += r.get("bridge", []); bridge_by.setdefault(pid, []).extend(r.get("bridge", [])); stats.setdefault("loop_sizes", []).extend(r.get("loops", []))
                    stats["removed_element_faces"] += r["removed_e"]; stats["removed_skin_faces"] += r["removed_s"]
                elif st == "separate": stats["separate"] += 1
                elif st == "buried": stats["buried"] += 1
                else:
                    stats["failed"].append(dict(name=e.get("name", str(pid)), why=r.get("why", ""), **({"sizes": r["sizes"]} if "sizes" in r else {})))
                    for q in r.get("clash", []):
                        new_clash.setdefault(pid, set()).add(q); new_clash.setdefault(q, set()).add(pid)
        # failed (boolean) elements must not touch what was stitched of other elements (junction rows reach out by the
        # margin): the boolean would meet a stitched junction edge-on and leave non-manifold edges
        if snap is not None and rnd < 3:
            fail_p = set(clash) | set(new_clash)
            ff = [f for f in bm.faces if f[pid_l] in fail_p]
            if opts.get("touch_rows_only", True):
                # v0.11: only the junction ROWS of stitched elements (and one ring around them) count - a failed child
                # standing on a stitched parent touches the parent's faces by design and no longer drags the parent
                # (and with it all its other children) into the boolean
                # rows of elements that go to the boolean themselves (a folded child) are dropped with them
                # (experimental, env QP_TOUCH_OWNER: charge a touch of a row's ring to the row's element instead of the
                # parent whose faces form the ring - measured worse on the stack scene, off by default)
                owner = {}
                for q_, bl_ in bridge_by.items():
                    if q_ in fail_p: continue
                    for f in bl_:
                        if f.is_valid: owner[f] = q_
                for f, q_ in list(owner.items()):
                    for v in f.verts:
                        for g in v.link_faces: owner.setdefault(g, q_)
                frow = {f for q_, bl_ in bridge_by.items() if q_ in fail_p for f in bl_ if f.is_valid}
                rows = set(owner) - frow
                if frow:   # a folded child's own stitched row sits on its parent by construction: not a touch
                    fv = {v for f in frow for v in f.verts}
                    ff = [f for f in ff if f not in frow and not (set(f.verts) & fv)]
                    rows = {f for f in rows if not (set(f.verts) & fv)}
                sf = [f for f in rows if f[pid_l] in lvl and f[pid_l] not in fail_p and (owner[f] not in fail_p or not os.environ.get("QP_TOUCH_OWNER"))]
            else:
                sf = [f for f in bm.faces if f[pid_l] in lvl and f[pid_l] not in fail_p]
            if top_down and ff and sf:
                # stitched children of a failed parent go into the boolean WITH it (same connected shell): not a touch
                cid = _components(bm)
                fcomp = {cid[f] for f in ff}
                sf = [f for f in sf if cid[f] not in fcomp]
            own_ = owner if (opts.get("touch_rows_only", True) and os.environ.get("QP_TOUCH_OWNER")) else {}
            if ff and sf:
                ta, fa = _bvh(ff); tb, fb = _bvh(sf)
                for x, y in ta.overlap(tb):
                    if set(fa[x].verts) & set(fb[y].verts): continue
                    q1, q2 = fa[x][pid_l], own_.get(fb[y], fb[y][pid_l])
                    new_clash.setdefault(q2, set()).add(q1); new_clash.setdefault(q1, set()).add(q2)
                # touching counts too (a boolean meeting a stitched face edge-on leaves non-manifold edges)
                tol = max(4 * eps, 0.001)
                for f in ff:
                    for v in f.verts:
                        co, nr, idx, dist = tb.find_nearest(v.co, tol)
                        if idx is None: continue
                        q1, q2 = f[pid_l], own_.get(fb[idx], fb[idx][pid_l])
                        if q2 not in new_clash.get(q1, ()):
                            new_clash.setdefault(q2, set()).add(q1); new_clash.setdefault(q1, set()).add(q2)
        if (not new_clash and not retry_narrow) or snap is None or rnd == 3: break
        narrow |= retry_narrow
        hist.append(dict(round=rnd + 1, stitched=stats["stitched"], folded=stats.get("folded", []),
                         moved_to_boolean={names.get(k_, str(k_)): sorted(names.get(x, str(x)) for x in v_) for k_, v_ in new_clash.items()},
                         retry_narrow=sorted(names.get(x, str(x)) for x in retry_narrow),
                         status=stats.get("st_log")))
        for k_, v_ in new_clash.items(): clash.setdefault(k_, set()).update(v_)
        bm.clear(); bm.from_mesh(snap)
        pid_l = bm.faces.layers.int.get("_PLATE_ID"); kind_l = bm.faces.layers.int.get("_KIND")
    if snap is not None:
        import bpy
        bpy.data.meshes.remove(snap)
    if os.environ.get("QP_FOLD_DEBUG"): print("UB_END_PRE", quality(bm, isect=True).get("self_isect"))
    cleanup_loose(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if os.environ.get("QP_FOLD_DEBUG"): print("UB_END", quality(bm, isect=True).get("self_isect"))
    bf = [f for f in bridge if f.is_valid]
    angs = [math.degrees(min(l.calc_angle() for l in f.loops)) for f in bf]
    stats["bridge_faces"] = len(bf)
    stats["bridge_min_angle_deg"] = round(min(angs), 2) if angs else None
    stats["bridge_slivers"] = sum(1 for a in angs if a < 10.0)
    stats["ms"] = round((time.perf_counter() - t0) * 1000, 1); stats["history"] = hist
    rep["union"] = stats
    return stats


def _self_stitch(bm, pid, pid_l, eps=0.0004, margin_f=1.0):
    """v0.11: join the shells of ONE element that cut each other (railing posts into the rails, mid rails through the
    posts) with quad junction rows instead of the boolean. Works on a copy of the element; the element's faces in bm
    are replaced only when every junction stitched, the result is closed and nothing cuts anything else."""
    import bpy, time as _t
    t0 = _t.perf_counter()
    pid_l = bm.faces.layers.int.get("_PLATE_ID")
    efaces = [f for f in bm.faces if f[pid_l] == pid]
    shs0 = shells_of(efaces)
    if len(shs0) < 2: return dict(ok=False, why="single shell")
    made = []
    try:
        bm.faces.index_update(); fl = {f.index for f in efaces}
        tmp = bpy.data.meshes.new("_qp_ss_all"); bm.to_mesh(tmp); made.append(tmp)
        tb = bmesh.new(); tb.from_mesh(tmp); tb.faces.ensure_lookup_table()
        bmesh.ops.delete(tb, geom=[f for f in tb.faces if f.index not in fl], context='FACES')
        bmesh.ops.recalc_face_normals(tb, faces=tb.faces)
        tb.faces.layers.int.new("_SS")              # (before any face list: a new layer invalidates face refs)
        tpl = tb.faces.layers.int.get("_PLATE_ID"); tkl = tb.faces.layers.int.get("_KIND")
        shs = shells_of(list(tb.faces))
        for sh in shs:
            ss = set(sh)
            if any(sum(1 for g in e.link_faces if g in ss) != 2 for f in sh for e in f.edges):
                tb.free(); return dict(ok=False, why="open shell")
        trees = [_bvh(sh) for sh in shs]
        def hits(i, j):
            ta, fa = trees[i]; tb_, fb = trees[j]
            return any(not (set(fa[x].verts) & set(fb[y].verts)) for x, y in ta.overlap(tb_))
        nbr = {i: {j for j in range(len(shs)) if j != i and hits(i, j)} for i in range(len(shs))}
        def _thick(sh_):
            xs = [v.co for f in sh_ for v in f.verts]
            return min(max(p[i] for p in xs) - min(p[i] for p in xs) for i in range(3))
        inside_max = 0.75 * max(_thick(sh_) for sh_ in shs)        # nothing is deeper inside a tube / post than this
        sh_c = [sum((v.co for f in sh_ for v in f.verts), Vector()) / max(1, sum(len(f.verts) for f in sh_)) for sh_ in shs]
        log = []; junc = 0; quads = 0; tris = 0; joined_all = set(); hubs = 0; failed = []
        ssl = tb.faces.layers.int.get("_SS")
        for i, sh_ in enumerate(shs):
            for f in sh_: f[ssl] = i
        todo = [i for i in range(len(shs)) if nbr[i]]
        joined = set(); tag = None
        dbg = os.environ.get("QP_SS_DEBUG")
        while todo:
            # next: a shell that touches what is joined already (smallest first: posts before mid rails); none -> a new
            # hub (a mirrored railing is a second group of shells)
            nxt = min((i for i in todo if nbr[i] & joined), key=lambda i: len(shs[i]), default=None)
            if nxt is None:
                joined_all |= joined
                # hub: the biggest shell (the top rail)
                hub = max(todo, key=lambda i: (len(shs[i]), len(nbr[i] - joined_all)))
                todo.remove(hub); joined = {hub}; hubs += 1; tag = -(hub + 1)
                for f in tb.faces:
                    if f[ssl] == hub: f[ssl] = tag
                continue
            todo.remove(nxt)
            # every junction is tried on a copy: a shell that does not stitch cleanly is left as it is (it goes through
            # the boolean at the end) and the others still stitch
            tc = tb.copy(); sc_ = tc.faces.layers.int.get("_SS")
            sh = [f for f in tc.faces if f[sc_] == nxt]; core = [f for f in tc.faces if f[sc_] == tag]
            r = _stitch_shell(tc, sh, pid, set(), tc.faces.layers.int.get("_PLATE_ID"), tc.faces.layers.int.get("_KIND"), eps, margin_f, 0.0, {}, {},
                              relax=True, skin_faces=core, inside_max=inside_max)
            st = r.get("status")
            log.append((nxt, len(sh), st, r.get("folds"), r.get("loops"), r.get("why", "")[:80]) + ((tuple(round(x, 3) for x in sh_c[nxt]),) if dbg else ()))
            if st != "stitched" or r.get("folds"):
                if dbg:
                    dm = bpy.data.meshes.new("_qp_ss_debug"); tc.to_mesh(dm); do = bpy.data.objects.new("_qp_ss_debug", dm); bpy.context.scene.collection.objects.link(do)
                tc.free(); failed.append(nxt)
                continue
            tb.free(); tb = tc; ssl = sc_
            junc += r["junctions"]; quads += r["quads"]; tris += r["tris"]; joined.add(nxt)
            # the joined part = every face connected to the hub now (bridge rows included)
            f0 = next(f for f in tb.faces if f[ssl] == tag)
            for f in _connected(f0): f[ssl] = tag
        joined_all |= joined
        if dbg: print("SSLOG", log)
        if len(joined_all) <= hubs:
            tb.free(); return dict(ok=False, why="no junction stitched: " + "; ".join(f"shell {x[0]} {x[2]}{' folds' if x[3] else ''} {x[5]}" for x in log)[:160])
        cleanup_loose(tb)
        q = quality(tb, isect=not failed)
        if q["boundary_edges"] or q["nonmanifold_edges"] or q.get("self_isect"):
            tb.free(); return dict(ok=False, why=f"self stitch left {q['boundary_edges']} open / {q['nonmanifold_edges']} non-manifold edges, {q.get('self_isect')} self-intersections")
        tb.faces.layers.int.remove(tb.faces.layers.int.get("_SS"))      # bm must not get a new layer (stale refs)
        res = bpy.data.meshes.new("_qp_ss_res"); tb.to_mesh(res); made.append(res); tb.free()
        bmesh.ops.delete(bm, geom=efaces, context='FACES')
        lv = [v for v in bm.verts if not v.link_faces]
        if lv: bmesh.ops.delete(bm, geom=lv, context='VERTS')
        old_f = set(bm.faces); bm.from_mesh(res)
        bm.faces.ensure_lookup_table(); pl = bm.faces.layers.int.get("_PLATE_ID"); n_new = 0
        for f in bm.faces:
            if f not in old_f: f[pl] = pid; n_new += 1
        out = dict(ok=True, method="stitch", shells=len(shs), joined=len(joined_all), groups=hubs, junctions=junc, quads=quads, tris=tris, faces=n_new,
                   pct_quad=q["pct_quad"])
        if failed:
            # the shells that did not stitch join the (stitched) rest by the exact boolean - only at their own junctions
            rb = _self_union(bm, pid, pid_l)
            if not rb.get("ok"): return dict(ok=False, why="partial stitch, boolean of the rest failed: " + rb.get("why", ""), restored=False)
            out.update(method="stitch+boolean", boolean_shells=len(failed), faces=rb["faces"],
                       stitch_failed="; ".join(f"shell {x[0]} {x[2]}{' folds' if x[3] else ''}" for x in log if x[0] in failed)[:160])
        out["ms"] = round((_t.perf_counter() - t0) * 1000, 1)
        return out
    except Exception as ex:
        import traceback; traceback.print_exc()
        return dict(ok=False, why=f"{type(ex).__name__}: {ex}")
    finally:
        for me in made:
            try:
                if me.users == 0: bpy.data.meshes.remove(me)
            except ReferenceError: pass


_PAR_DIRS = tuple(Vector(d).normalized() for d in ((0.5773, 0.5874, 0.5674), (-0.7071, 0.1037, 0.7), (0.2131, -0.95, -0.2413), (0.31, 0.27, -0.91), (-0.83, -0.41, 0.13)))


def _inside_parity(tree, co, dirs=_PAR_DIRS):
    """majority of ray-parity tests: is co inside the closed surface in tree"""
    ins = 0
    for d in dirs:
        o = co.copy(); n = 0
        for _ in range(64):
            h = tree.ray_cast(o, d)
            if h[0] is None: break
            n += 1; o = h[0] + d * 1e-6
        ins += n % 2
    return ins * 2 > len(dirs)


def _connected(f0):
    seen = {f0}; st = [f0]
    while st:
        f = st.pop()
        for e in f.edges:
            for g in e.link_faces:
                if g not in seen: seen.add(g); st.append(g)
    return seen


def _self_union(bm, pid, pid_l):
    """union the shells of ONE element with each other (exact boolean, collection operand) in place on bm"""
    import bpy, time as _t
    t0 = _t.perf_counter()
    pid_l = bm.faces.layers.int.get("_PLATE_ID")                 # (layer handles go stale after bm.from_mesh)
    efaces = [f for f in bm.faces if f[pid_l] == pid]
    shs = sorted(shells_of(efaces), key=len, reverse=True)
    if len(shs) < 2:
        return dict(ok=False, why="single shell")
    for sh in shs:                                               # every operand must be closed
        if any(sum(1 for g in e.link_faces if g in set(sh)) != 2 for f in sh for e in f.edges):
            return dict(ok=False, why="open shell")
    made = []; objs = []
    try:
        def to_ob(faces, name):
            b = bmesh.new()
            fl = {f.index for f in faces}
            tmp = bpy.data.meshes.new("_qp_su_all"); bm.to_mesh(tmp); made.append(tmp)
            b.from_mesh(tmp); b.faces.ensure_lookup_table()
            bmesh.ops.delete(b, geom=[f for f in b.faces if f.index not in fl], context='FACES')
            me = bpy.data.meshes.new(name); b.to_mesh(me); b.free(); made.append(me)
            ob = bpy.data.objects.new(name, me); objs.append(ob); return ob
        bm.faces.index_update()
        base = to_ob(shs[0], "_qp_su_base"); bpy.context.scene.collection.objects.link(base)
        coll = bpy.data.collections.new("_qp_su_ops"); bpy.context.scene.collection.children.link(coll)
        for i, sh in enumerate(shs[1:]): coll.objects.link(to_ob(sh, f"_qp_su_op{i}"))
        m = base.modifiers.new("U", 'BOOLEAN'); m.operation = 'UNION'; m.solver = 'EXACT'; m.operand_type = 'COLLECTION'; m.collection = coll
        dg = bpy.context.evaluated_depsgraph_get(); dg.update()
        res = bpy.data.meshes.new_from_object(base.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg); made.append(res)
        b2 = bmesh.new(); b2.from_mesh(res)
        nm = sum(1 for e in b2.edges if len(e.link_faces) != 2)
        if nm or not b2.faces:
            b2.free(); return dict(ok=False, why=f"boolean left {nm} open / non-manifold edges")
        b2.free()
        # replace the element's faces in bm by the boolean result (same plate id / kind via the face layers)
        bmesh.ops.delete(bm, geom=efaces, context='FACES')
        lv = [v for v in bm.verts if not v.link_faces]
        if lv: bmesh.ops.delete(bm, geom=lv, context='VERTS')
        old_f = set(bm.faces); bm.from_mesh(res)                 # appends (new faces may reuse freed slots)
        bm.faces.ensure_lookup_table(); pl = bm.faces.layers.int.get("_PLATE_ID"); n_new = 0
        for f in bm.faces:
            if f not in old_f: f[pl] = pid; n_new += 1
        out = dict(ok=True, shells=len(shs), faces=n_new, ms=round((_t.perf_counter() - t0) * 1000, 1))
        bpy.data.collections.remove(coll)
        return out
    except Exception as ex:
        return dict(ok=False, why=f"{type(ex).__name__}: {ex}")
    finally:
        for o in objs:
            try: bpy.data.objects.remove(o, do_unlink=True)
            except ReferenceError: pass
        for c in [c for c in bpy.data.collections if c.name.startswith("_qp_su_ops")]: bpy.data.collections.remove(c)
        for me in made:
            try:
                if me.users == 0: bpy.data.meshes.remove(me)
            except ReferenceError: pass


def _same_level_clashes(bm, order, pid_l):
    by = {}
    for f in bm.faces:
        by.setdefault(f[pid_l], []).append(f)
    info = {}
    for e in order:
        fs = by.get(e["pid"], [])
        if not fs: continue
        P = np.array([v.co for f in fs for v in f.verts]); info[e["pid"]] = (e.get("level", 1), P.min(0), P.max(0), fs)
    out = {}; keys = sorted(info)
    # shells of ONE element that cut each other (pipe junction balls around the pipe ends, clamps) -> boolean too
    for p_ in keys:
        shs = shells_of(info[p_][3])
        if len(shs) < 2 or len(shs) > 64: continue
        tt = [_bvh(sh) for sh in shs]
        hit = False
        for i in range(len(shs)):
            for j in range(i + 1, len(shs)):
                ta, fa = tt[i]; tb, fb = tt[j]
                if ta.overlap(tb): hit = True; break
            if hit: break
        if hit: out.setdefault(p_, set()).add(p_)
    trees = {}
    def tree(p):
        if p not in trees: trees[p] = _bvh(info[p][3])
        return trees[p]
    for i, a in enumerate(keys):
        la, lo_a, hi_a, _ = info[a]
        for b in keys[i + 1:]:
            lb, lo_b, hi_b, _ = info[b]
            if abs(la - lb) > 1e-6: continue
            if np.any(lo_a > hi_b) or np.any(lo_b > hi_a): continue
            ta, fa = tree(a); tb, fb = tree(b)
            if any(not (set(fa[x].verts) & set(fb[y].verts)) for x, y in ta.overlap(tb)):
                out.setdefault(a, set()).add(b); out.setdefault(b, set()).add(a)
    return out


def _grow_shells(shs, pid, pid_l, lvl):
    """top-down order: an element's shell plus everything already stitched onto it (faces of higher levels connected
    to it), as one closed shell"""
    my = lvl.get(pid, 1); out = []; seen = set()
    for sh in shs:
        if sh[0] in seen: continue
        comp = list(sh); cs = set(sh); st = list(sh)
        while st:
            f = st.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g in cs: continue
                    p_ = g[pid_l]
                    if p_ == pid or (p_ in lvl and lvl[p_] > my): cs.add(g); comp.append(g); st.append(g)
        seen |= cs; out.append(comp)
    return out


def _components(bm):
    cid = {}; k = 0
    for f0 in bm.faces:
        if f0 in cid: continue
        st = [f0]; cid[f0] = k
        while st:
            f = st.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g not in cid: cid[g] = k; st.append(g)
        k += 1
    return cid


def _stitch_shell(bm, shell, pid, pending, pid_l, kind_l, eps, margin_f, fillet, lvl=None, names=None, relax=True, top_down=False, skin_faces=None, inside_max=None):
    """transactional: everything is planned on the untouched mesh; the mesh is only edited when every junction of the
    shell has a valid hole, so a failed shell stays closed and can go to the boolean fallback."""
    bm.faces.index_update()                                     # deterministic orders below (sorted by index)
    shell_set = set(shell)
    sv = {v for f in shell for v in f.verts}
    SP = np.array([v.co for v in sv]); lo = Vector(SP.min(0)); hi = Vector(SP.max(0))
    diag = (hi - lo).length; pad = max(diag * 0.75, 0.02)
    def near(f):
        c = f.calc_center_median()
        return all(lo[i] - pad <= c[i] <= hi[i] + pad for i in range(3))
    if skin_faces is not None:       # v0.11 self stitch: the skin is given (the element's own already-joined shells)
        skin = [f for f in skin_faces if f.is_valid and f not in shell_set and near(f)]
    elif top_down:      # what an element stands on: the base, elements of a LOWER level (processed or not) and processed ones of its own level
        my_ = (lvl or {}).get(pid, 1)
        skin = [f for f in bm.faces if f not in shell_set and f[pid_l] != pid and (f[pid_l] not in lvl or lvl[f[pid_l]] < my_ or (lvl[f[pid_l]] == my_ and f[pid_l] not in pending)) and near(f)]
    else:
        skin = [f for f in bm.faces if f not in shell_set and f[pid_l] != pid and f[pid_l] not in pending and near(f)]
    if not skin: return dict(status="separate")
    tree, sfaces = _bvh(skin)
    # 1. classify
    sd = {}
    for v in sv:
        co, nrm, idx, dist = tree.find_nearest(v.co)
        sd[v] = 1e9 if co is None else (v.co - co).dot(nrm)
        # v0.11 self stitch: the skin (rail + posts already joined) is not convex, and the nearest-point sign is wrong at
        # its creases (a post foot rim, a joint) -> confirm "inside" with ray parity
        if skin_faces is not None and sd[v] < -eps and ((inside_max and (v.co - co).length > inside_max) or not _inside_parity(tree, v.co)): sd[v] = -sd[v]
    flush_in = set()
    # v0.11: an element that really cuts into the skin may lie with its back NEARLY flush on a coarse curved skin
    # (a pattern panel on a form: the back follows the smooth form, the form mesh is faceted) -> back faces facing the
    # skin within a small band count as flush too, else they cut the skin facets they float over
    tol_f = eps
    if skin_faces is None and min(sd.values()) < eps and not os.environ.get("QP_NO_FLUSHBAND"):
        el0 = [e.calc_length() for f in skin[:2000] for e in f.edges]
        if el0: tol_f = max(eps, min(0.08 * float(np.median(el0)), 0.004))
    if os.environ.get("QP_CUT_DEBUG"): print("TOLF", tol_f, min(sd.values()), len(shell))
    for f in shell:
        vals = [sd[v] for v in f.verts]
        if max(abs(x) for x in vals) < tol_f:
            co, nrm, idx, dist = tree.find_nearest(f.calc_center_median())
            # (v0.11: really ON the skin - a far face in the plane of a skin face is not flush)
            if co is not None and f.normal.dot(nrm) < (-0.5 if tol_f <= eps else -0.9) and dist < 4 * tol_f + 1e-6: flush_in.add(f)
    if min(sd.values()) >= -eps and not flush_in: return dict(status="separate")
    if max(sd.values()) < eps: return dict(status="buried")
    drop = [f for f in shell if f in flush_in or min(sd[v] for v in f.verts) < -eps]
    dset = set(drop)
    if skin_faces is not None and os.environ.get("QP_SS_DEBUG"):
        low = [f for f in drop if f.calc_center_median().z < 0.1]
        if low:
            v = low[0].verts[0]; co, nrm, idx, dist = tree.find_nearest(v.co)
            print("SSDROP-LOW", len(low), tuple(round(x, 3) for x in v.co), "near", tuple(round(x, 3) for x in co), round(dist, 4), "sd", sd[v], "par", _inside_parity(tree, v.co), "imax", inside_max, "flush", len(flush_in))
    kept = [f for f in shell if f not in dset]
    if not kept or not drop: return dict(status="separate")
    if tol_f > eps and os.environ.get("QP_ISLAND_DROP"):
        # (experimental, off: left open edges in the stack test) a small island of the element's back that floats just above a coarse curved skin (inside the dropped
        # back) is dropped too - else it leaves a second footprint loop over one hole
        kset = set(kept); comps_k = []; seen_k = set()
        for f0 in kept:
            if f0 in seen_k: continue
            st = [f0]; seen_k.add(f0); cl = []
            while st:
                f = st.pop(); cl.append(f)
                for e in f.edges:
                    for g in e.link_faces:
                        if g in kset and g not in seen_k: seen_k.add(g); st.append(g)
            comps_k.append(cl)
        if len(comps_k) > 1:
            comps_k.sort(key=len, reverse=True)
            for cl in comps_k[1:]:
                ok_ = True
                for f in cl:
                    co, nr, idx, dist = tree.find_nearest(f.calc_center_median())
                    if co is None or f.normal.dot(nr) > -0.5 or dist > 4 * tol_f: ok_ = False; break
                if ok_:
                    drop += cl; dset |= set(cl)
            kept = [f for f in shell if f not in dset]
    loops = boundary_loops(kept)
    if not loops: return dict(status="failed", why="no boundary loop after removing the buried part")
    nb_all = sum(1 for f in kept for e in f.edges if sum(1 for g in e.link_faces if g in shell_set and g not in dset) == 1)
    if nb_all != sum(len(l) for l in loops): return dict(status="failed", why="footprint border is not a set of simple loops")
    el = [e.calc_length() for f in skin[:4000] for e in f.edges]
    h = float(np.median(el)) if el else diag * 0.1
    m = margin_f * h
    sidx = {f: i for i, f in enumerate(sfaces)}
    # 2. chain of skin faces under every footprint loop (dense samples projected to the skin)
    chain = set()
    for L in loops:
        P = [v.co for v in L]
        for i in range(len(P)):
            a_, b_ = P[i], P[(i + 1) % len(P)]
            ns = max(1, int((b_ - a_).length / (h * 0.25)) + 1)
            for k in range(ns):
                co, nr, idx, dist = tree.find_nearest(a_.lerp(b_, k / ns))
                if idx is not None: chain.add(sfaces[idx])
    # stacking rule: an element may only stand on the base or on elements of a LOWER level; crossing an element of the
    # same or a higher level (overlapping pattern items, crossing tube grids) is not a stacking junction -> fallback
    lvl = lvl or {}; names = names or {}; my = lvl.get(pid, 1)
    clash = [] if skin_faces is not None else sorted({f[pid_l] for f in chain if f[pid_l] in lvl and lvl[f[pid_l]] >= my})
    if clash: return dict(status="failed", why="crosses element(s) of the same level: " + ", ".join(names.get(x, str(x)) for x in clash), clash=clash)
    # 3. components of the skin minus the chain; inside = the ones inside the element solid
    rest = [f for f in skin if f not in chain]
    rset = set(rest); comp = {}; comps = []
    for f0 in rest:
        if f0 in comp: continue
        ci = len(comps); st = [f0]; comp[f0] = ci; cl = [f0]
        while st:
            f = st.pop()
            for e in f.edges:
                for g in e.link_faces:
                    if g in rset and g not in comp: comp[g] = ci; st.append(g); cl.append(g)
        comps.append(cl)
    skin_set = set(skin)
    touches_out = [any(g not in skin_set and g not in shell_set for f in cl for e in f.edges for g in e.link_faces) for cl in comps]
    # union rule: a skin region goes iff it lies inside the element solid (sign against the closed shell); skin lying
    # flush under a dropped face (panel backs) counts as inside too
    etree, efaces = _bvh(shell)
    def inside(f):
        p = f.calc_center_median(); co, nr, idx, dist = etree.find_nearest(p)
        if co is None: return False
        if dist < 2 * eps: return efaces[idx] in dset
        return (p - co).dot(nr) < 0
    drop_area = sum(f.calc_area() for f in drop); chain_area = sum(f.calc_area() for f in chain)
    hole = set(chain)
    for ci, cl in enumerate(comps):
        if touches_out[ci]: continue
        smp = cl if len(cl) <= 25 else [cl[int(i * len(cl) / 25)] for i in range(25)]
        if 2 * sum(1 for f in smp if inside(f)) <= len(smp): continue
        a_ = sum(f.calc_area() for f in cl)
        if a_ > 3.0 * drop_area + chain_area: continue              # the chain leaked: this is the outside
        hole |= set(cl)
    # 4. remove notches, then the hole must have exactly one border per footprint loop
    for _ in range(4):
        add = set()
        for f in hole:
            for e in f.edges:
                for g in e.link_faces:
                    if g in hole or g not in skin_set: continue
                    if sum(1 for e2 in g.edges if any(x in hole for x in e2.link_faces if x is not g)) >= 2: add.add(g)
        if not add: break
        hole |= add
    hb = boundary_loops(list(hole))
    if len(hb) != len(loops): return dict(status="failed", why=f"hole has {len(hb)} borders for {len(loops)} footprint loops", sizes=([len(l) for l in loops], [len(l) for l in hb]))
    # pair every hole border with its footprint loop (nearest centroid)
    pairs = []; used = set()
    def ldist(Hl, L):
        A = np.array([v.co for v in Hl]); Bp = np.array([v.co for v in L])
        return float(np.sqrt(((A[:, None, :] - Bp[None]) ** 2).sum(2)).min(1).mean())
    cost = sorted((ldist(hb[j], L), i, j) for i, L in enumerate(loops) for j in range(len(hb)))
    got = {}
    for c_, i, j in cost:
        if i in got or j in used: continue
        got[i] = j; used.add(j)
    pairs = [(loops[i], hb[got[i]]) for i in range(len(loops))]
    bvs = {v for lp in hb for v in lp}
    if any(v in sv for v in bvs): return dict(status="failed", why="hole border touches the element")
    # what stays of the element must not cut through what stays of the skin
    keep_skin = [f for f in skin if f not in hole]
    if keep_skin:
        kt, kf = _bvh(kept); st_, sf_ = _bvh(keep_skin); hit = set()
        for a_, b_ in kt.overlap(st_):
            if set(kf[a_].verts) & set(sf_[b_].verts): continue
            hit.add(sf_[b_][pid_l])
            if os.environ.get("QP_CUT_DEBUG"): print("CUTDBG", tuple(round(x, 4) for x in kf[a_].calc_center_median()), tuple(round(x, 4) for x in sf_[b_].calc_center_median()), kf[a_] in shell_set, [round(sd[v] * 1000, 2) for v in kf[a_].verts], round(kf[a_].normal.dot(sf_[b_].normal), 2), round(h * 1000, 1))
        if hit: return dict(status="failed", why="element cuts through " + ", ".join(names.get(x, "the surface" if x not in lvl else str(x)) for x in sorted(hit)))
    # ---- commit
    res = dict(status="stitched", junctions=0, quads=0, tris=0, removed_e=len(drop), removed_s=len(hole), bridge=[], loops=[])
    bmesh.ops.delete(bm, geom=drop, context='FACES_ONLY')
    bmesh.ops.delete(bm, geom=list(hole), context='FACES_ONLY')
    orphan = [v for v in bm.verts if v.is_valid and not v.link_faces]
    if orphan: bmesh.ops.delete(bm, geom=orphan, context='VERTS')
    # v0.11: the relax ring of one hole must not move the border / bridge of another (two feet close together)
    fixed_all = {v for L_, H_ in pairs for v in list(L_) + list(H_)}
    for L, H in pairs:
        L = [v for v in L if v.is_valid]; H = [v for v in H if v.is_valid]
        PL = np.array([v.co for v in L])
        others = fixed_all - set(H) - set(L) if len(pairs) > 1 else set()
        # 5. snap H to the footprint grown by m along the skin, then relax one ring of skin
        for v in H:
            if others and any(x in others for f in v.link_faces for x in f.verts): continue   # next to another hole: stay
            p = np.array(v.co); i = int(np.argmin(((PL - p) ** 2).sum(1)))
            best = None
            for j in (i - 1, i):
                a_, b_ = PL[j % len(PL)], PL[(j + 1) % len(PL)]; ab = b_ - a_
                t = np.clip(np.dot(p - a_, ab) / max(np.dot(ab, ab), 1e-18), 0, 1); q = a_ + t * ab
                dq = np.linalg.norm(p - q)
                if best is None or dq < best[0]: best = (dq, q)
            dq, q = best
            co, nr, idx, dist = tree.find_nearest(Vector(q))
            if co is None or dq < 1e-9: continue
            dirv = Vector(p - q); dirv -= nr * dirv.dot(nr)
            if dirv.length < 1e-9: continue
            co2, nr2, idx2, dist2 = tree.find_nearest(Vector(q) + dirv.normalized() * m)
            if co2 is not None: v.co = co2
        Hs = set(H); ring = {x for v in H for f in v.link_faces for x in f.verts if x not in Hs and x not in fixed_all}
        # (nor a vertex on the junction row of an element stitched before: it is linked to faces outside the skin)
        ring = {x for x in ring if all(g in skin_set for g in x.link_faces)}
        for _ in range(3 if relax else 0):
            new = {}
            for v in ring:
                nb = [e.other_vert(v).co for e in v.link_edges]
                if nb: new[v] = sum(nb, Vector()) / len(nb)
            for v, p in new.items():
                co, nr, idx, dist = tree.find_nearest(p)
                if co is not None: v.co = co
        # 6. bridge: try both directions of H, keep the cheaper row
        ref = next((f for f in L[0].link_faces), None)
        newf, _mid = bridge_rows(bm, H, L)
        res["loops"].append((len(H), len(L)))
        for nf in newf:
            if ref is not None:
                nf[pid_l] = ref[pid_l]
                if kind_l is not None: nf[kind_l] = ref[kind_l]
                nf.material_index = ref.material_index; nf.smooth = ref.smooth
        if fillet > 0: newf = _fillet_row(bm, newf, set(H), set(L), fillet, pid_l, kind_l) or newf
        res["bridge"] += [f for f in newf if f.is_valid]; res.setdefault("_per", []).append([f for f in newf if f.is_valid])
        res["quads"] += sum(1 for f in newf if f.is_valid and len(f.verts) == 4)
        res["tris"] += sum(1 for f in newf if f.is_valid and len(f.verts) == 3)
        res["junctions"] += 1
    # 7. validate: a junction row must not fold (tilted elements can lean over their own footprint)
    res["folds"] = _folds([f for f in res["bridge"] if f.is_valid])
    ov0 = set() if (res["folds"] or os.environ.get("QP_NO_UNTANGLE")) else _near_overlap_faces([f for f in res["bridge"] if f.is_valid])
    if (res["folds"] or ov0) and not os.environ.get("QP_NO_UNTANGLE"):
        # v0.11: untangle - a hole-border vertex snapped past its neighbours (a corner of a footprint that runs nearly
        # tangent into the skin) folds the row; move such vertices to the middle of their border neighbours, on the skin
        hb_next = {}
        for L_, H_ in pairs:
            H_ = [v for v in H_ if v.is_valid]
            for i_, v in enumerate(H_): hb_next[v] = (H_[i_ - 1], H_[(i_ + 1) % len(H_)])
        bfl = lambda: [f for f in res["bridge"] if f.is_valid]
        orig = {}; f_start = res["folds"]; o_start = len(ov0) if ov0 else len(_near_overlap_faces(bfl()))
        best = (f_start, o_start); best_co = {}
        for _it in range(4):
            bad = _fold_faces(bfl()) | _near_overlap_faces(bfl())
            if not bad: break
            mv = {v for f in bad for v in f.verts if v in hb_next}
            if not mv:      # a skin face of the ring: its border vertex is one edge away
                mv = {w for f in bad for v in f.verts for e in v.link_edges for w in (e.other_vert(v),) if w in hb_next}
            if not mv: break
            for v in mv:
                orig.setdefault(v, v.co.copy())
                a_, b_ = hb_next[v]; p_ = (a_.co + b_.co) * 0.5
                co, nr, idx, dist = tree.find_nearest(p_)
                if co is not None: v.co = co
            sc_ = (_folds(bfl()), len(_near_overlap_faces(bfl())))
            if sc_ < best: best = sc_; best_co = {v: v.co.copy() for v in orig}
            if sc_ == (0, 0): break
        # keep the best state seen (or the original border if nothing got better)
        for v, co in orig.items(): v.co = best_co.get(v, co)
        if best < (f_start, o_start): res["untangled"] = len(best_co)
        res["folds"] = _folds(bfl())
    if os.environ.get("QP_FOLD_DEBUG"):
        ov_ = _near_overlap_faces([f for f in res["bridge"] if f.is_valid])
        _Hs = {v for L_, H_ in pairs for v in H_ if v.is_valid}; _Ls = {v for L_, H_ in pairs for v in L_ if v.is_valid}; _bs = set(res["bridge"])
        for f in list(ov_)[:6]:
            print("OVF", len(f.verts), "bridge" if f in _bs else ("skin" if f[pid_l] != pid else "elem"), ["H" if v in _Hs else ("L" if v in _Ls else "o") for v in f.verts], tuple(round(c, 4) for c in f.calc_center_median()))
        print("NEAROV", len(ov_), [tuple(round(c, 3) for c in f.calc_center_median()) for f in list(ov_)[:4]], "bridge", len(res["bridge"]), "untangled", res.get("untangled"))
    if res["folds"] and ((skin_faces is not None and os.environ.get("QP_SS_DEBUG")) or os.environ.get("QP_FOLD_DEBUG")):
        for bi, bf in enumerate(res.get("_per", [])):
            bf = [f for f in bf if f.is_valid]; nf_ = _folds(bf)
            if nf_ and bf: print("SSFOLD", bi, nf_, tuple(round(x, 3) for x in sum((f.calc_center_median() for f in bf), Vector()) / len(bf)))
    res.pop("_per", None)
    return res




def _fold_faces(faces):
    """the faces (of the given ones) on an edge whose two faces fold back onto each other"""
    out = set(); fset = set(faces)
    for f in faces: f.normal_update()
    for f in faces:
        for l in f.loops:
            e = l.edge
            if len(e.link_faces) != 2: continue
            g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
            g.normal_update()
            lg = next((x for x in g.loops if x.edge is e), None)
            same = lg is not None and lg.vert is l.vert
            if f.normal.dot(g.normal) * (-1.0 if same else 1.0) < -0.9:
                out.add(f)
                if g in fset: out.add(g)
    return out


def _folds(faces):
    """edges of / around the given faces whose two faces fold onto each other (winding-aware: works before the
    final normal recalculation)"""
    n = 0; seen = set(); fset = set(faces)
    for f in faces: f.normal_update()
    for f in faces:
        for l in f.loops:
            e = l.edge
            if e in seen or len(e.link_faces) != 2: continue
            seen.add(e)
            g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
            g.normal_update()
            lg = next((x for x in g.loops if x.edge is e), None)
            same = lg is not None and lg.vert is l.vert                # same direction -> inconsistent winding
            d = f.normal.dot(g.normal) * (-1.0 if same else 1.0)
            if d < -0.9 and g not in fset:
                # bridge against an element/skin face: a thin concave crease (bridge running out under an overhang,
                # e.g. a lying tube sunk into the skin) is valid - flag only when the bridge folds back inside
                p0 = e.verts[0].co; gn = g.normal * (-1.0 if same else 1.0)
                if gn.dot(f.calc_center_median() - p0) > 0 and f.normal.dot(g.calc_center_median() - p0) > 0:
                    continue
            if d < -0.9:                                              # folded back (dihedral < ~25 deg)
                n += 1
                if os.environ.get("QP_FOLD_DEBUG"): print("FOLDE dihedral", tuple(round(x, 3) for x in (e.verts[0].co + e.verts[1].co) / 2), len(f.verts), len(g.verts), g in fset)
    # bridge faces cutting through faces around them (two rings) - sharing a vertex does not count
    if faces:
        near = set(faces)
        for _ in range(2):
            near |= {g for f in list(near) for v in f.verts for g in v.link_faces}
        rest = [f for f in near if f not in set(faces)]
        if rest:
            ta, fa = _bvh(faces); tb, fb = _bvh(rest)
            for x, y in ta.overlap(tb):
                if not (set(fa[x].verts) & set(fb[y].verts)):
                    n += 1
                    if os.environ.get("QP_FOLD_DEBUG"): print("FOLDE cut", tuple(round(c, 3) for c in fa[x].calc_center_median()), tuple(round(c, 3) for c in fb[y].calc_center_median()))
            ta2 = ta
            for x, y in ta2.overlap(ta2):
                if x < y and not (set(fa[x].verts) & set(fa[y].verts)):
                    n += 1
            # v0.11: the relaxed skin ring around the row must not cut itself either (a pinched hole-border vertex)
            for x, y in tb.overlap(tb):
                if x < y and not (set(fb[x].verts) & set(fb[y].verts)):
                    n += 1
                    if os.environ.get("QP_FOLD_DEBUG"): print("FOLDE ring", tuple(round(c, 3) for c in fb[x].calc_center_median()))
    return n


def _near_overlap_faces(faces):
    """faces of the row and its two rings that cut a non-adjacent face of that set"""
    near = set(faces)
    for _ in range(2):
        near |= {g for f in list(near) for v in f.verts for g in v.link_faces}
    near = list(near); out = set()
    # both diagonals of every quad (a twisted quad cuts its neighbour in one triangulation only)
    vs = {}; V = []; F = []; owner = []
    for f in near:
        ids = []
        for v in f.verts:
            if v not in vs: vs[v] = len(V); V.append(v.co.copy())
            ids.append(vs[v])
        if len(ids) == 4: tris = [(ids[0], ids[1], ids[2]), (ids[0], ids[2], ids[3]), (ids[0], ids[1], ids[3]), (ids[1], ids[2], ids[3])]
        else: tris = [(ids[0], ids[i], ids[i + 1]) for i in range(1, len(ids) - 1)]
        for t_ in tris: F.append(t_); owner.append(f)
    t = BVHTree.FromPolygons(V, F)
    for x, y in t.overlap(t):
        a, b = owner[x], owner[y]
        if a is not b and not (set(a.verts) & set(b.verts)): out.add(a); out.add(b)
    return out


def _fillet_row(bm, faces, Hs, Ls, amount, pid_l, kind_l):
    """split the bridge row in two along its rungs and push the middle ring out (a soft concave fillet)"""
    rungs = {e for f in faces if f.is_valid for e in f.edges if (e.verts[0] in Hs) != (e.verts[1] in Hs)}
    if not rungs: return None
    res = bmesh.ops.subdivide_edges(bm, edges=list(rungs), cuts=1, use_grid_fill=False)
    mids = [v for v in res["geom_inner"] if isinstance(v, bmesh.types.BMVert)]
    bm.normal_update()
    for v in mids:
        nb = [e.other_vert(v) for e in v.link_edges]
        a = next((x for x in nb if x in Hs), None); b = next((x for x in nb if x in Ls), None)
        if a is None or b is None: continue
        na = a.normal; nb_ = b.normal; dirv = (na + nb_)
        if dirv.length < 1e-6: continue
        v.co = (a.co + b.co) * 0.5 + dirv.normalized() * amount * (a.co - b.co).length * 0.35
    return list({f for v in mids for f in v.link_faces} | {f for f in faces if f.is_valid})


def cleanup_loose(bm):
    le = [e for e in bm.edges if not e.link_faces]
    if le: bmesh.ops.delete(bm, geom=le, context='EDGES')
    lv = [v for v in bm.verts if not v.link_faces]
    if lv: bmesh.ops.delete(bm, geom=lv, context='VERTS')


def quality(bm, sliver_deg=10.0, isect=True):
    """quad %, tris, ngons, min corner angle, slivers (a corner below sliver_deg), manifold, self-intersections"""
    bm.faces.ensure_lookup_table(); nf = len(bm.faces)
    q = sum(1 for f in bm.faces if len(f.verts) == 4); t = sum(1 for f in bm.faces if len(f.verts) == 3)
    mins = []
    for f in bm.faces:
        ls = f.loops; m = 180.0
        for l in ls:
            a = l.calc_angle()
            if a == a: m = min(m, math.degrees(a))
        mins.append(m)
    mins = np.array(mins) if mins else np.zeros(1)
    out = dict(faces=nf, pct_quad=round(100.0 * q / max(nf, 1), 2), tris=t, ngons=nf - q - t,
               min_angle_deg=round(float(mins.min()), 2), p1_angle_deg=round(float(np.percentile(mins, 1)), 2),
               slivers=int((mins < sliver_deg).sum()),
               boundary_edges=sum(1 for e in bm.edges if len(e.link_faces) == 1),
               nonmanifold_edges=sum(1 for e in bm.edges if len(e.link_faces) > 2),
               wire_edges=sum(1 for e in bm.edges if not e.link_faces))
    if isect:
        tree = BVHTree.FromBMesh(bm); n = 0
        for a, b in tree.overlap(tree):
            if a >= b: continue
            fa, fb = bm.faces[a], bm.faces[b]
            if set(fa.verts) & set(fb.verts): continue
            n += 1
        out["self_isect"] = n
    return out
