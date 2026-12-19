"""
3D objects that float on the camera screen: ask for any object, get a rotatable low-poly model with labelled parts and facts.

An object is a SPEC: a name, short facts, and up to 60 parts built from simple shapes (sphere, box, cylinder, cone, torus, disc),
each with a position, size, colour and an optional label. A few are built in (cube, pyramid, torus, solar system, atom, DNA);
for anything else an AI writes the spec (see make_spec). Models are approximate low-poly sketches, not scans.
Rendering is software only (numpy + Qt painter): no GPU or extra library.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

SHAPES = ("sphere", "box", "cylinder", "cone", "torus", "disc")
MAX_PARTS, MAX_FACES = 80, 3600
ANIMS = ("spin", "orbit", "pulse", "bob", "swing")


@dataclass
class Part:
    shape: str
    pos: tuple
    size: tuple
    color: str
    label: str = ""
    rot: tuple = (0.0, 0.0, 0.0)        # degrees about x, y, z (so a cylinder can lie on its side, a wheel can face sideways)
    anim: dict | None = None            # {"kind": spin|orbit|pulse|bob|swing, "axis": x|y|z, "speed": deg/s (Hz for pulse/bob/swing), "amp": ..., "pivot": [x,y,z]}


@dataclass
class Scene:
    name: str
    facts: list[str] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    built: tuple | None = None          # a ready-to-draw mesh (downloaded models); parts-based scenes are built on demand
    source: str = "built-in"
    credit: str = ""


def _num(v, lo, hi, default):
    try:
        x = float(v)
        return default if math.isnan(x) or math.isinf(x) else min(hi, max(lo, x))
    except (TypeError, ValueError):
        return default


def _anim(a):
    """Validate an animation request from an untrusted spec; None if it is not usable."""
    if not isinstance(a, dict) or a.get("kind") not in ANIMS:
        return None
    k, axis = a["kind"], str(a.get("axis", "y")).lower()
    axis = axis if axis in ("x", "y", "z") else "y"
    deg = k in ("spin", "orbit")
    out = {"kind": k, "axis": axis, "speed": _num(a.get("speed"), -720 if deg else 0.05, 720 if deg else 3.0, 45.0 if deg else 0.5),
           "amp": _num(a.get("amp"), 0.0, {"pulse": 0.5, "bob": 1.5, "swing": 90.0}.get(k, 0.0), {"pulse": 0.08, "bob": 0.1, "swing": 30.0}.get(k, 0.0))}
    if isinstance(a.get("pivot"), (list, tuple)) and len(a["pivot"]) == 3:
        out["pivot"] = [_num(v, -3, 3, 0.0) for v in a["pivot"]]
    return out


def parse_spec(data) -> Scene:
    """Validate and clamp an untrusted spec (dict or JSON text). Never raises on odd values; raises ValueError if there is nothing to draw."""
    if isinstance(data, str):
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", data.strip(), flags=re.S)
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b < a:
            raise ValueError("the model did not return a 3D spec")
        data = json.loads(t[a:b + 1], strict=False)
    if not isinstance(data, dict):
        raise ValueError("spec must be an object")
    parts = []
    for p in (data.get("parts") or [])[:MAX_PARTS]:
        if not isinstance(p, dict) or p.get("shape") not in SHAPES:
            continue
        pos = [(_num(v, -3, 3, 0.0)) for v in (list(p.get("pos") or [0, 0, 0]) + [0, 0, 0])[:3]]
        sz = [(_num(v, 0.02, 3, 0.3)) for v in (list(p.get("size") or [0.3]) + [None, None])[:3]]
        sz = [sz[0], sz[1] if p.get("size") and len(p["size"]) > 1 else sz[0], sz[2] if p.get("size") and len(p["size"]) > 2 else sz[0]]
        col = str(p.get("color", "#888888"))
        rot = tuple(_num(v, -360, 360, 0.0) for v in (list(p.get("rot") or [0, 0, 0]) + [0, 0, 0])[:3])
        part = Part(p["shape"], tuple(pos), tuple(sz), col if re.fullmatch(r"#[0-9a-fA-F]{6}", col) else "#888888", str(p.get("label", ""))[:40], rot, _anim(p.get("anim")))
        parts.append(part)
        mir = str(p.get("mirror", "")).lower()
        if mir in ("x", "y", "z") and len(parts) < MAX_PARTS:                       # "mirror": "x" -> the same part reflected (left/right wheels, wings, legs)
            i = "xyz".index(mir); m = list(pos); m[i] = -m[i]
            parts.append(Part(part.shape, tuple(m), part.size, part.color, "", part.rot, part.anim))
    if not parts:
        raise ValueError("the spec had no drawable parts")
    parts = parts[:MAX_PARTS]
    facts = [str(f)[:160] for f in (data.get("facts") or [])[:8] if str(f).strip()]
    return Scene(str(data.get("name", "object"))[:40], facts, parts)


# ── meshes ──────────────────────────────────────────────────────────────────
def _sphere(sx, sy, sz, lat=8, lon=12):
    v = [(0, sy, 0)] + [(sx * math.sin(math.pi * i / lat) * math.cos(2 * math.pi * j / lon), sy * math.cos(math.pi * i / lat),
                         sz * math.sin(math.pi * i / lat) * math.sin(2 * math.pi * j / lon)) for i in range(1, lat) for j in range(lon)] + [(0, -sy, 0)]
    f = [(0, 1 + j, 1 + (j + 1) % lon) for j in range(lon)]
    for i in range(lat - 2):
        for j in range(lon):
            a, b = 1 + i * lon + j, 1 + i * lon + (j + 1) % lon
            f += [(a, a + lon, b), (b, a + lon, b + lon)]
    last = len(v) - 1
    f += [(last, 1 + (lat - 2) * lon + (j + 1) % lon, 1 + (lat - 2) * lon + j) for j in range(lon)]
    return np.array(v, float), np.array(f)


def _box(sx, sy, sz):
    v = np.array([(x * sx, y * sy, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v, np.array(f)


def _cyl(r, h, rz, top_r=None, seg=14):
    top_r = r if top_r is None else top_r
    v = [(r * math.cos(2 * math.pi * k / seg), -h, rz * math.sin(2 * math.pi * k / seg)) for k in range(seg)] + \
        [(top_r * math.cos(2 * math.pi * k / seg), h, (rz * top_r / max(r, 1e-6)) * math.sin(2 * math.pi * k / seg)) for k in range(seg)] + [(0, -h, 0), (0, h, 0)]
    f = []
    for k in range(seg):
        n = (k + 1) % seg
        f += [(k, n, seg + k), (n, seg + n, seg + k), (2 * seg, n, k), (2 * seg + 1, seg + k, seg + n)]
    return np.array(v, float), np.array(f)


def _torus(R, r, rz, nu=14, nv=8):
    v = [((R + r * math.cos(2 * math.pi * j / nv)) * math.cos(2 * math.pi * i / nu), r * math.sin(2 * math.pi * j / nv),
          (R + r * math.cos(2 * math.pi * j / nv)) * math.sin(2 * math.pi * i / nu) * (rz / max(R, 1e-6))) for i in range(nu) for j in range(nv)]
    f = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = i * nv + j, i * nv + (j + 1) % nv, ((i + 1) % nu) * nv + j, ((i + 1) % nu) * nv + (j + 1) % nv
            f += [(a, c, b), (b, c, d)]
    return np.array(v, float), np.array(f)


def _rotm(rot):
    rx, ry, rz = (math.radians(v) for v in rot)
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]]); Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mesh(p: Part, detail: float = 1.0):
    v, f = _mesh(p, detail)
    return (v @ _rotm(p.rot).T if any(p.rot) else v), f


def _mesh(p: Part, detail: float = 1.0):
    sx, sy, sz = p.size
    if p.shape == "sphere":
        return _sphere(sx, sy, sz, max(4, int(8 * detail)), max(6, int(12 * detail)))
    if p.shape == "box":
        return _box(sx, sy, sz)
    if p.shape == "cylinder":
        return _cyl(sx, sy, sz if sz != sx else sx, seg=max(8, int(14 * detail)))
    if p.shape == "disc":
        return _cyl(sx, max(sy, 0.02) * 0.5, sx, seg=max(8, int(18 * detail)))
    if p.shape == "cone":
        return _cyl(sx, sy, sx, top_r=0.001, seg=max(8, int(14 * detail)))
    return _torus(sx, sy, sx, max(8, int(14 * detail)), max(5, int(8 * detail)))


class Built(NamedTuple):
    """A ready-to-draw scene. The first five fields are the classic tuple, so `V, F, C, centres, names = built[:5]` still works."""
    V: np.ndarray
    F: np.ndarray
    C: np.ndarray
    centres: np.ndarray
    labels: list
    ranges: list = []                   # (first vertex, last vertex) of each part
    parts: list = []


def build(scene: Scene):
    """-> Built. Detail drops automatically for big scenes so frames stay fast."""
    detail = 1.0
    while True:
        V, F, C, offs, ranges = [], [], [], 0, []
        for p in scene.parts:
            v, f = mesh(p, detail)
            V.append(v + np.array(p.pos)); F.append(f + offs); ranges.append((offs, offs + len(v))); offs += len(v)
            rgb = tuple(int(p.color[i:i + 2], 16) for i in (1, 3, 5))
            C.append(np.tile(rgb, (len(f), 1)))
        if sum(len(f) for f in F) <= MAX_FACES or detail < 0.5:
            break
        detail *= 0.7
    return Built(np.vstack(V), np.vstack(F), np.vstack(C).astype(float), np.array([p.pos for p in scene.parts], float), [p.label for p in scene.parts], ranges, list(scene.parts))


def _axis_rot(axis: str, deg: float):
    return _rotm({"x": (deg, 0, 0), "y": (0, deg, 0), "z": (0, 0, deg)}[axis])


def _move(pts: np.ndarray, centre: np.ndarray, a: dict, t: float) -> np.ndarray:
    """Where `pts` (a part's vertices, or its centre) are at time t for animation `a`."""
    k, ax, sp = a["kind"], a["axis"], a["speed"]
    piv = np.array(a["pivot"], float) if a.get("pivot") else (np.zeros(3) if k == "orbit" else centre)
    if k in ("spin", "orbit"):
        return (pts - piv) @ _axis_rot(ax, sp * t).T + piv
    if k == "swing":
        return (pts - piv) @ _axis_rot(ax, a["amp"] * math.sin(2 * math.pi * sp * t)).T + piv
    if k == "pulse":
        return (pts - centre) * (1 + a["amp"] * math.sin(2 * math.pi * sp * t)) + centre
    d = np.zeros(3); d["xyz".index(ax)] = a["amp"] * math.sin(2 * math.pi * sp * t)
    return pts + d                                                   # bob


def animate(b, t: float):
    """(vertices, part centres) at time t. Only parts with an animation are recomputed, so a mostly-static model costs nothing extra."""
    if len(b) < 7 or not any(p.anim for p in b[6]):                 # a plain 5-tuple (downloaded models) has nothing to animate
        return b[0], b[3]
    V, cen = b.V.copy(), b.centres.copy()
    for i, p in enumerate(b.parts):
        if p.anim:
            lo, hi = b.ranges[i]; c0 = b.centres[i]
            V[lo:hi] = _move(b.V[lo:hi], c0, p.anim, t); cen[i] = _move(c0[None], c0, p.anim, t)[0]
    return V, cen


def project(V: np.ndarray, yaw: float, pitch: float, zoom: float, w: float, h: float):
    cy, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy_], [0, 1, 0], [-sy_, 0, cy]]); Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    R = Rx @ Ry
    P = V @ R.T
    d = 7.0
    f = min(w, h) * 0.19 * zoom * d            # an object spanning +-2 fills about 3/4 of the shorter screen side
    k = f / (P[:, 2] + d)
    return np.stack([w / 2 + P[:, 0] * k, h / 2 - P[:, 1] * k], 1), P, R


def render(painter, scene_data, rect, yaw: float, pitch: float, zoom: float = 1.0, labels: bool = True, t: float = 0.0) -> None:
    """Draw a built scene (see build()) into `rect` of a QPainter, flat-shaded, far faces first."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QColor, QFont, QPen, QPolygonF
    V, F, C, centres, names = scene_data[:5]
    if len(scene_data) > 5:
        V, centres = animate(scene_data, t)                       # moving parts, if any
    xy, P, R = project(V, yaw, pitch, zoom, rect.width(), rect.height())
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    n = np.cross(b - a, c - a); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    facing = n[:, 2] < 0.05                                       # camera looks down -z: keep faces turned toward it (both windings tolerated)
    light = np.array([-0.4, 0.6, -0.7]); light /= np.linalg.norm(light)
    lit = np.clip(np.abs(n @ light), 0, 1) * 0.65 + 0.35
    order = np.argsort(-(a[:, 2] + b[:, 2] + c[:, 2]))
    painter.save(); painter.translate(rect.left(), rect.top()); painter.setPen(Qt_NoPen())
    for i in order:
        col = np.clip(C[i] * lit[i], 0, 255)
        painter.setBrush(QColor(int(col[0]), int(col[1]), int(col[2])))
        tri = F[i]
        painter.drawPolygon(QPolygonF([QPointF(*xy[tri[0]]), QPointF(*xy[tri[1]]), QPointF(*xy[tri[2]])]))
    if labels:
        cx, _, _ = project(centres, yaw, pitch, zoom, rect.width(), rect.height())
        painter.setFont(QFont("Arial", max(10, int(rect.height() / 45)), QFont.Weight.Bold))
        fm, gap = painter.fontMetrics(), int(rect.height() / 22)
        for side in (0, 1):                                           # two tidy columns, no overlapping text
            col = sorted(((float(y), float(x), n) for (x, y), n in zip(cx, names) if n and (x >= rect.width() / 2) == bool(side)))
            ty = -1e9
            for y, x, name in col:
                ty = max(ty + gap, y - gap * 2)
                tx = rect.width() * 0.90 - fm.horizontalAdvance(name) if side else rect.width() * 0.10
                ex = tx - 8 if side else tx + fm.horizontalAdvance(name) + 8
                painter.setPen(QPen(QColor(0, 230, 255, 170), 1.4)); painter.drawLine(QPointF(x, y), QPointF(ex, ty - fm.height() / 4))
                painter.setPen(QColor(255, 255, 255)); painter.drawText(QPointF(tx, ty), name)
    painter.restore()


def Qt_NoPen():
    from PyQt6.QtCore import Qt
    return Qt.PenStyle.NoPen


# ── turning it by hand or by gesture ─────────────────────────────────────────────────────────
class ObjectView:
    """yaw/pitch/zoom with inertia and a slow idle spin. Nothing here needs a camera: feed it nudges or hands."""
    def __init__(self) -> None:
        self.yaw, self.pitch, self.zoom, self.vyaw, self.vpitch, self.idle = 0.5, 0.25, 1.0, 0.0, 0.0, 0.0
        self.t, self.anim_on = 0.0, True                               # animation clock; A pauses it
        self._prev: tuple | None = None
        self._prev_dist: float | None = None

    def reset(self) -> None:
        keep = (self.t, self.anim_on)
        self.__init__(); self.t, self.anim_on = keep

    def nudge(self, dyaw: float, dpitch: float) -> None:
        self.vyaw += dyaw; self.vpitch += dpitch; self.idle = 0.0

    def zoom_by(self, k: float) -> None:
        self.zoom = min(3.0, max(0.35, self.zoom * k)); self.idle = 0.0

    def step(self, dt: float) -> None:
        if self.anim_on:
            self.t += dt
        self.yaw += self.vyaw * dt; self.pitch = max(-1.4, min(1.4, self.pitch + self.vpitch * dt))
        damp = math.exp(-2.5 * dt); self.vyaw *= damp; self.vpitch *= damp
        self.idle += dt
        if self.idle > 3.0 and abs(self.vyaw) < 0.05:
            self.yaw += 0.35 * dt                                    # a slow turn when nobody is touching it

    def apply_hands(self, hands, dt: float) -> bool:
        """One hand moving = turn the object (it follows the hand). Two hands moving apart/together = zoom."""
        if len(hands) >= 2:
            a, b = _centre(hands[0]), _centre(hands[1])
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            if self._prev_dist and d > 0.02:
                self.zoom_by(min(1.08, max(0.92, d / self._prev_dist)))
            self._prev_dist, self._prev = d, None
            return True
        self._prev_dist = None
        if not hands:
            self._prev = None
            return False
        c = _centre(hands[0])
        if self._prev is not None and dt > 0:
            dx, dy = (c[0] - self._prev[0]) / dt, (c[1] - self._prev[1]) / dt
            if abs(dx) > 0.15 or abs(dy) > 0.15:                      # ignore tremor: only a deliberate move turns it
                self.nudge(max(-9, min(9, dx * 2.4)) * dt * 6, max(-9, min(9, dy * 2.4)) * dt * 6)
        self._prev = c
        return True


def _centre(h) -> tuple[float, float]:
    lm = h.landmarks
    return (sum(lm[i][0] for i in (0, 5, 9, 17)) / 4, sum(lm[i][1] for i in (0, 5, 9, 17)) / 4)


# ── built-in objects and AI-written ones ─────────────────────────────────────────────────────
def _orbit(r, y=0.0):
    return {"shape": "torus", "pos": [0, y, 0], "size": [r, 0.01, 0.01], "color": "#334455"}


BUILTIN = {
    "cube": {"name": "Cube", "facts": ["6 equal square faces, 12 edges, 8 corners.", "Volume = side³."], "parts": [{"shape": "box", "pos": [0, 0, 0], "size": [1, 1, 1], "color": "#3aa0ff", "label": "face"}]},
    "pyramid": {"name": "Pyramid", "facts": ["A square base and four triangular faces.", "Volume = ⅓ × base area × height."], "parts": [{"shape": "cone", "pos": [0, 0, 0], "size": [1.4, 1.1, 1.4], "color": "#e0b040", "label": "apex"}]},
    "torus": {"name": "Torus", "facts": ["A doughnut shape: a circle swept around an axis."], "parts": [{"shape": "torus", "pos": [0, 0, 0], "size": [1.2, 0.45, 1.2], "color": "#d060c0", "label": "tube"}]},
    "solar system": {"name": "Solar system", "facts": ["Eight planets orbit the Sun.", "Sizes and distances are not to scale.", "Light from the Sun takes about 8 minutes to reach Earth."],
                     "parts": [{"shape": "sphere", "pos": [0, 0, 0], "size": [0.6, 0.6, 0.6], "color": "#ffcc33", "label": "Sun"}, _orbit(1.1), _orbit(1.6), _orbit(2.2),
                               {"shape": "sphere", "pos": [1.1, 0, 0], "size": [0.1, 0.1, 0.1], "color": "#b0a090", "label": "Mercury"},
                               {"shape": "sphere", "pos": [-0.5, 0, 1.4], "size": [0.17, 0.17, 0.17], "color": "#3a7bff", "label": "Earth"},
                               {"shape": "sphere", "pos": [0, 0, -2.2], "size": [0.14, 0.14, 0.14], "color": "#d05a30", "label": "Mars"}]},
    "atom": {"name": "Atom", "facts": ["A nucleus of protons and neutrons, orbited by electrons.", "Most of an atom is empty space."],
             "parts": [{"shape": "sphere", "pos": [0, 0, 0], "size": [0.3, 0.3, 0.3], "color": "#ff5050", "label": "nucleus"}, _orbit(1.3), {"shape": "sphere", "pos": [1.3, 0, 0], "size": [0.09, 0.09, 0.09], "color": "#40c0ff", "label": "electron"},
                       {"shape": "sphere", "pos": [-0.9, 0, 0.9], "size": [0.09, 0.09, 0.09], "color": "#40c0ff"}]},
    "dna": {"name": "DNA double helix", "facts": ["Two strands wound into a helix, joined by base pairs (A-T, C-G).", "About 2 nm wide."],
            "parts": sum(([{"shape": "sphere", "pos": [math.cos(i * 0.6) * 0.8, -1.5 + i * 0.25, math.sin(i * 0.6) * 0.8], "size": [0.11, 0.11, 0.11], "color": "#40a0ff", "label": "strand" if i == 6 else ""},
                           {"shape": "sphere", "pos": [-math.cos(i * 0.6) * 0.8, -1.5 + i * 0.25, -math.sin(i * 0.6) * 0.8], "size": [0.11, 0.11, 0.11], "color": "#ff7050", "label": "base pair" if i == 6 else ""},
                           {"shape": "cylinder", "pos": [0, -1.5 + i * 0.25, 0], "size": [0.03, 0.8, 0.03], "color": "#889999"} if False else {"shape": "disc", "pos": [0, -1.5 + i * 0.25, 0], "size": [0.05, 0.05, 0.05], "color": "#99aa99"}] for i in range(12)), [])},
}


def _decorate_builtins() -> None:
    def an(kind, axis="y", speed=30.0, amp=0.0, pivot=None):
        a = {"kind": kind, "axis": axis, "speed": speed, "amp": amp}
        if pivot: a["pivot"] = pivot
        return a
    speeds = {"Sun": an("spin", "y", 12), "Mercury": an("orbit", "y", 50), "Earth": an("orbit", "y", 22), "Mars": an("orbit", "y", 12)}
    for p in BUILTIN["solar system"]["parts"]:
        if p.get("label") in speeds: p["anim"] = speeds[p["label"]]
    el = [p for p in BUILTIN["atom"]["parts"] if p["shape"] == "sphere" and p["color"] == "#40c0ff"]
    for p, a in zip(el, (an("orbit", "y", 110), an("orbit", "x", 75))): p["anim"] = a
    for p in BUILTIN["dna"]["parts"]: p["anim"] = an("orbit", "y", 25)
    BUILTIN["torus"]["parts"][0]["anim"] = an("spin", "x", 25)
    BUILTIN["cube"]["parts"][0]["anim"] = an("pulse", "y", 0.4, 0.06)
    BUILTIN["pyramid"]["parts"][0]["anim"] = an("bob", "y", 0.5, 0.1)
    hub = [0, 0.7, 0.5]
    blades = [{"shape": "box", "pos": [0, 0.7 + 0.75, 0.5], "size": [0.07, 0.75, 0.02], "color": "#f2f2f2", "anim": an("spin", "z", 80, 0, hub)},
              {"shape": "box", "pos": [0, 0.7 - 0.75, 0.5], "size": [0.07, 0.75, 0.02], "color": "#f2f2f2", "anim": an("spin", "z", 80, 0, hub)},
              {"shape": "box", "pos": [0.75, 0.7, 0.5], "size": [0.75, 0.07, 0.02], "color": "#f2f2f2", "anim": an("spin", "z", 80, 0, hub), "label": "blade"},
              {"shape": "box", "pos": [-0.75, 0.7, 0.5], "size": [0.75, 0.07, 0.02], "color": "#f2f2f2", "anim": an("spin", "z", 80, 0, hub)}]
    BUILTIN["windmill"] = {"name": "Wind turbine", "facts": ["Wind turns the blades; a generator turns that motion into electricity.", "Large turbines can have blades over 80 m long.", "Power rises with the cube of wind speed."],
                           "parts": [{"shape": "cone", "pos": [0, -0.6, 0], "size": [0.45, 1.3, 0.45], "color": "#dcdcdc", "label": "tower"}, {"shape": "sphere", "pos": hub, "size": [0.14, 0.14, 0.14], "color": "#888888", "label": "hub"}] + blades}
    BUILTIN["earth"] = {"name": "Earth and Moon", "facts": ["Earth turns once a day; the Moon circles it about every 27 days.", "About 71% of Earth's surface is water.", "The Moon is about 384,000 km away."],
                        "parts": [{"shape": "sphere", "pos": [0, 0, 0], "size": [0.9, 0.9, 0.9], "color": "#2f6fd0", "label": "Earth", "anim": an("spin", "y", 25)}] +
                                 [{"shape": "sphere", "pos": [x, y, z], "size": [0.28, 0.12, 0.28], "color": "#3f9a4a", "anim": an("orbit", "y", 25)} for x, y, z in ((0.55, 0.3, 0.55), (-0.5, 0.1, 0.65), (0.1, 0.55, -0.6), (-0.6, -0.3, -0.5))] +
                                 [{"shape": "sphere", "pos": [2.0, 0.2, 0], "size": [0.22, 0.22, 0.22], "color": "#b8b8b8", "label": "Moon", "anim": an("orbit", "y", 14)}]}


_decorate_builtins()


def find_builtin(name: str) -> Scene | None:
    key = re.sub(r"\b(the|a|an|3d|model|of|animated|animation)\b", "", name.lower()).strip()
    key = {"wind turbine": "windmill", "turbine": "windmill", "wind mill": "windmill", "earth and moon": "earth", "moon": "earth", "planet earth": "earth", "globe": "earth"}.get(key, key)
    for k, spec in BUILTIN.items():
        if k == key or k in key.split() or key == k.replace(" ", ""):
            return parse_spec(spec)
    return None


SPEC_PROMPT = ("You design small 3D models that are drawn from simple shapes and can MOVE. Reply ONLY JSON: "
               '{"name":"...","facts":["3-6 short true facts"],"parts":[{"shape":"sphere|box|cylinder|cone|torus|disc","pos":[x,y,z],"size":[a,b,c],"color":"#rrggbb",'
               '"label":"part name","rot":[rx,ry,rz],"mirror":"x","anim":{"kind":"spin|orbit|pulse|bob|swing","axis":"x|y|z","speed":90,"amp":0.1,"pivot":[x,y,z]}}]}. '
               "Units: the whole object fits within +-2, y is up. sphere size=radii; box size=half-extents; cylinder size=[radius, half-height, radius] with its axis along y; "
               "cone size=[base radius, half-height, base radius] (apex up); torus size=[major, minor, major] lying flat. "
               "'rot' is in DEGREES (rotate a cylinder 90 about x to lay it along z; wheels need this). 'mirror':'x' adds the same part reflected across x (left/right wheels, wings, legs). "
               "'anim': spin = turn in place (speed deg/s); orbit = circle the pivot (default the origin); swing = rock back and forth (amp degrees, speed Hz, pivot = the hinge); "
               "pulse = grow/shrink (amp 0.05-0.2, speed Hz); bob = move up/down (amp units, speed Hz). Animate what really moves in real life (wheels spin, blades turn, a heart pulses, a pendulum swings, planets orbit). "
               "Use 12-50 parts, realistic proportions and colours, label the 4-8 most important parts. Be accurate; do not invent facts. "
               'Example for a wind turbine: {"name":"Wind turbine","facts":["..."],"parts":[{"shape":"cone","pos":[0,-0.6,0],"size":[0.45,1.3,0.45],"color":"#dddddd","label":"tower"},'
               '{"shape":"box","pos":[0,1.45,0.5],"size":[0.07,0.75,0.02],"color":"#ffffff","anim":{"kind":"spin","axis":"z","speed":80,"pivot":[0,0.7,0.5]}}]}. '
               'Example for a car wheel pair: {"shape":"cylinder","pos":[0.7,-0.3,0.9],"size":[0.3,0.1,0.3],"color":"#222222","rot":[0,0,90],"mirror":"x","anim":{"kind":"spin","axis":"x","speed":240}}.')


class ModelError(RuntimeError):
    """A 3D model could not be made; the message says why in words the user can act on."""


def explain_ai_error(e: Exception) -> str:
    kind = getattr(e, "kind", "")
    hint = {"auth": "an AI key was rejected", "rate_limit": "the AI quota is used up right now", "unavailable": "no healthy AI is connected",
            "network": "there is no internet route to the AI", "timeout": "the AI took too long"}.get(kind, "the AI request failed")
    return f"{hint} ({str(e)[:120]}). Open the AI PROVIDERS window and press Test all."


def make_spec(hub, request: str) -> Scene:
    """Built-in model if there is one, else ask the AI for a spec. Asks for a strong model first, then ANY connected model (the old
    version demanded a mid-strength model and failed outright when only light ones were connected); retries once if the JSON is unusable."""
    s = find_builtin(request)
    if s:
        return s
    from core.ai.types import Request
    msgs = [{"role": "user", "content": f"Object: {request[:120]}"}]
    last: Exception | None = None
    for tier in (1, 0):
        for attempt in range(2):
            try:
                r = hub.ask(Request(messages=msgs, system=SPEC_PROMPT, task="code", min_tier=tier, max_output_tokens=2800, timeout=90, cacheable=False))
            except Exception as e:
                last = e
                break                                                  # this tier has nobody: try the next
            try:
                return parse_spec(r.text)
            except (ValueError, KeyError) as e:
                last = e
                msgs = msgs[:1] + [{"role": "assistant", "content": r.text[:1500]}, {"role": "user", "content": f"That was not usable ({str(e)[:80]}). Reply with ONLY the JSON."}]
    raise ModelError(explain_ai_error(last) if last is not None else "the AI gave no usable model")


FACTS_PROMPT = "Give 4 short, true, specific facts about the object, each under 20 words. Reply ONLY JSON: {\"facts\": [\"...\"]}. If unsure of something, leave it out."


def _facts(hub, name: str) -> list[str]:
    try:
        from core.ai.types import Request
        t = hub.ask(Request(messages=[{"role": "user", "content": name[:80]}], system=FACTS_PROMPT, task="research", max_output_tokens=300, timeout=40, cacheable=False)).text
        return [str(f)[:160] for f in json.loads(t[t.find("{"):t.rfind("}") + 1]).get("facts", [])][:5]
    except Exception:
        return []


def make_scene(hub, request: str, online: bool = True, library=None) -> Scene:
    """ANY object: 1) a built-in model  2) a real model from the free online libraries  3) a model the AI designs from primitives.
    `source` records which, so the screen never pretends a sketch is a scan."""
    s = find_builtin(request)
    if s:
        return s
    if online:
        try:
            from core.model_sources import Library
            m = (library or Library()).find(request)
        except Exception:
            m = None
        if m is not None:
            return Scene(m.name[:40], _facts(hub, m.name) if hub else [], [], m.built(), "online", m.credit)
    s = make_spec(hub, request)
    s.source = "AI-designed (approximate)"
    return s
