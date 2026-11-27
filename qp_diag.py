# SPDX-License-Identifier: GPL-3.0-or-later
"""v0.8 diagnostics: every warning / error QuadPlate reports is kept in a small in-memory log, and a report with the
environment, the active object's QuadPlate settings and the recent log can be copied (clipboard), shown in a Text
data-block or saved, ready to paste into a bug report."""
import time, json, platform, sys, traceback, collections
import bpy

LOG = collections.deque(maxlen=300)
_COUNTS = collections.Counter()


def log(level, msg, source="", obj=None, tb=None):
    level = level.upper()
    e = dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), level=level, source=source, msg=str(msg).strip(),
             obj=obj.name if hasattr(obj, "name") else (obj or ""), tb=tb or "")
    if LOG and LOG[-1]["msg"] == e["msg"] and LOG[-1]["level"] == level and LOG[-1]["obj"] == e["obj"]:
        LOG[-1]["repeat"] = LOG[-1].get("repeat", 1) + 1; LOG[-1]["t"] = e["t"]
    else:
        LOG.append(e)
    _COUNTS[level] += 1
    return e


def exc(source="", obj=None):
    """log the exception being handled (and print it like traceback.print_exc)"""
    tb = traceback.format_exc(); print(tb, file=sys.stderr)
    last = [ln for ln in tb.strip().splitlines() if ln.strip()][-1:] or ["unknown error"]
    return log('ERROR', last[0], source, obj, tb=tb[-2500:])


def report_levels(types):
    t = set(types)
    if 'ERROR' in t or 'ERROR_INVALID_INPUT' in t: return 'ERROR'
    if 'WARNING' in t: return 'WARNING'
    return 'INFO'


def counts():
    return dict(errors=sum(1 for e in LOG if e["level"] == 'ERROR'), warnings=sum(1 for e in LOG if e["level"] == 'WARNING'), total=len(LOG))


def last_problem():
    for e in reversed(LOG):
        if e["level"] in ('ERROR', 'WARNING'): return e
    return None


def _obj_state(ob, prop, keys, json_keys):
    d = dict(name=ob.name, type=ob.type)
    q = getattr(ob, prop, None)
    if q is not None:
        vals = {}
        for k in keys:
            try:
                v = getattr(q, k)
                vals[k] = v if isinstance(v, (int, float, str, bool)) else (list(v) if hasattr(v, "__len__") else str(v))
            except Exception: pass
        d["settings"] = vals
    for k in json_keys:
        if k in ob.keys():
            try: d[k] = json.loads(ob[k]) if isinstance(ob[k], str) and ob[k][:1] in "{[" else ob[k]
            except Exception: d[k] = str(ob[k])
    return d


def build_report(context, addon_version, prop, keys, json_keys, n_log=40, include_settings=True):
    ob = context.active_object
    env = dict(blender=bpy.app.version_string, build_hash=bpy.app.build_hash.decode() if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash),
               addon=addon_version, os=platform.platform(), python=sys.version.split()[0],
               background=bpy.app.background, objects=len(bpy.data.objects), mode=context.mode)
    lines = ["### QuadPlate diagnostic report", "", "**Environment**", "", "```", *[f"{k}: {v}" for k, v in env.items()], "```", ""]
    probs = []
    for o in bpy.data.objects:
        for k in ("qp_live_error", "qp_mirror_warning"):
            if o.get(k): probs.append(f"{o.name}: {k[3:]}: {o[k]}")
        if o.get("qp_pattern_report"):
            try:
                r = json.loads(o["qp_pattern_report"])
                for e in r.get("errors", [])[:5]: probs.append(f"{o.name}: pattern: {e}")
            except Exception: pass
    lines += ["**Current problems in the file**", "", "```", *(probs[:40] or ["none"]), "```", ""]
    lines += [f"**Recent log** (last {n_log} of {len(LOG)})", "", "```"]
    for e in list(LOG)[-n_log:]:
        rep = f" (x{e['repeat']})" if e.get("repeat") else ""
        lines.append(f"{e['t']} {e['level']:<7} {e['source'] or '-'} {('[' + e['obj'] + '] ') if e['obj'] else ''}{e['msg']}{rep}")
        if e.get("tb"): lines += ["    " + ln for ln in e["tb"].strip().splitlines()[-8:]]
    lines += ["```", ""]
    if include_settings and ob is not None:
        lines += [f"**Active object: {ob.name}**", "", "```json", json.dumps(_obj_state(ob, prop, keys, json_keys), indent=1, default=str)[:12000], "```", ""]
    return "\n".join(lines)
