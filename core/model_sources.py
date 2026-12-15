"""
Real 3D models from free libraries, shown in the 3D view.
  readers    STL (binary + text), OBJ, GLB (positions, node transforms, base colours, and colours sampled from the texture)
  simplify   vertex clustering: a 2-million-face scan becomes a few thousand faces that draw smoothly in software
  sources    1) curated Khronos glTF sample models (instant)  2) NASA 3D Resources  3) Wikimedia Commons 3D files
Downloads are capped at 25 MB, cached on disk and only ever READ as geometry (never executed). If nothing is found the AI designs a model instead.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np

MAX_BYTES, MAX_FACES = 25 * 1024 * 1024, 3600
CACHE = Path(__file__).resolve().parent.parent / "models" / "3d"
UA = {"User-Agent": "Ephraim-AI/1 (personal assistant; 3D viewer)"}


def _dedupe(tri_v):
    uniq, inv = np.unique(np.round(tri_v, 5), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)


def parse_stl(data: bytes):
    if len(data) >= 84 and 84 + struct.unpack("<I", data[80:84])[0] * 50 == len(data):
        n = struct.unpack("<I", data[80:84])[0]
        arr = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
        return (*_dedupe(arr["v"].reshape(-1, 3).astype(float)), None)
    pts = re.findall(rb"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", data)
    if len(pts) < 3:
        raise ValueError("not a readable STL file")
    return (*_dedupe(np.array(pts[: len(pts) // 3 * 3], float)), None)


def parse_obj(data: bytes):
    V, F = [], []
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) for t in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            F += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    if not V or not F:
        raise ValueError("not a readable OBJ file")
    return np.array(V, float), np.array(F), None


_CT = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _node_matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    M = np.eye(4)
    if "scale" in n: M = np.diag([*n["scale"], 1.0]) @ M
    if "rotation" in n:
        x, y, z, w = n["rotation"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M = np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) @ M
    if "translation" in n: M[:3, 3] += n["translation"]
    return M


def parse_glb(data: bytes):
    """Binary glTF -> (V, F, per-face RGB). Colour = material base colour; textured materials are sampled from the texture at each face."""
    if data[:4] != b"glTF":
        raise ValueError("not a GLB file")
    off, gltf, binc = 12, None, b""
    while off + 8 <= len(data):
        ln, typ = struct.unpack("<II", data[off:off + 8]); chunk = data[off + 8:off + 8 + ln]
        if typ == 0x4E4F534A: gltf = json.loads(chunk)
        elif typ == 0x004E4942: binc = chunk
        off += 8 + ln
    if not gltf:
        raise ValueError("GLB has no scene description")
    raw = np.frombuffer(binc, np.uint8)

    def accessor(i):
        a = gltf["accessors"][i]; bv = gltf["bufferViews"][a["bufferView"]]; nc = _NC[a["type"]]; dt = np.dtype("<" + _CT[a["componentType"]]); isz = dt.itemsize
        stride, base = bv.get("byteStride") or isz * nc, bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        out = np.empty((a["count"], nc), dt)
        for c in range(nc):
            idx = base + np.arange(a["count"])[:, None] * stride + c * isz + np.arange(isz)[None]
            out[:, c] = raw[idx].view(dt).ravel()
        return out

    def texture_array(tex_i):
        try:
            import io
            from PIL import Image
            img = gltf["images"][gltf["textures"][tex_i]["source"]]; bv = gltf["bufferViews"][img["bufferView"]]; o = bv.get("byteOffset", 0)
            return np.asarray(Image.open(io.BytesIO(binc[o:o + bv["byteLength"]])).convert("RGB"))
        except Exception:
            return None

    Vs, Fs, Cs, base = [], [], [], 0

    def visit(ni, parent):
        nonlocal base
        n = gltf["nodes"][ni]; M = parent @ _node_matrix(n)
        if "mesh" in n:
            for prim in gltf["meshes"][n["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                    continue
                P = accessor(prim["attributes"]["POSITION"]).astype(float); P = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3]
                F = accessor(prim["indices"]).astype(int).reshape(-1, 3) if "indices" in prim else np.arange(len(P)).reshape(-1, 3)
                mats = gltf.get("materials") or [{}]
                pbr = mats[prim.get("material", 0)].get("pbrMetallicRoughness", {}) if prim.get("material", 0) < len(mats) else {}
                col = np.array(pbr.get("baseColorFactor", [0.7, 0.7, 0.7, 1])[:3]) * 255
                C = np.tile(col, (len(F), 1))
                tex = pbr.get("baseColorTexture")
                if tex is not None and "TEXCOORD_0" in prim["attributes"]:
                    arr = texture_array(tex["index"])
                    if arr is not None:
                        uv = accessor(prim["attributes"]["TEXCOORD_0"]).astype(float)[F].mean(1)
                        px = np.clip((uv[:, 0] % 1.0) * arr.shape[1], 0, arr.shape[1] - 1).astype(int); py = np.clip((uv[:, 1] % 1.0) * arr.shape[0], 0, arr.shape[0] - 1).astype(int)
                        C = arr[py, px].astype(float) * (col / 255.0)
                Vs.append(P); Fs.append(F + base); Cs.append(C); base += len(P)
        for c in n.get("children", []):
            visit(c, M)
    for ni in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        visit(ni, np.eye(4))
    if not Vs:
        raise ValueError("GLB contains no triangle meshes")
    return np.vstack(Vs), np.vstack(Fs), np.vstack(Cs)


READERS = {".stl": parse_stl, ".obj": parse_obj, ".glb": parse_glb}


def simplify(V, F, C, max_faces: int = MAX_FACES):
    """Vertex clustering: snap vertices to a grid, merge, drop collapsed faces; coarsen until small enough."""
    if len(F) <= max_faces:
        return V, F, C
    ext = float((V.max(0) - V.min(0)).max()) or 1.0
    n = int(np.sqrt(max_faces) * 3)
    while True:
        key = np.floor((V - V.min(0)) / (ext / n)).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        V2 = np.stack([np.bincount(inv, V[:, k]) / np.bincount(inv) for k in range(3)], 1)
        F2 = inv[F]
        keep = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
        if keep.sum() <= max_faces or n < 8:
            return V2, F2[keep], (C[keep] if C is not None else None)
        n = int(n * 0.8)


def normalize(V, size: float = 3.6):
    V = V - (V.max(0) + V.min(0)) / 2
    return V * (size / (float(np.abs(V).max()) * 2 or 1.0))


@dataclass
class Model:
    name: str
    V: np.ndarray
    F: np.ndarray
    C: np.ndarray
    credit: str = ""

    def built(self):
        return (self.V, self.F, self.C.astype(float), np.zeros((0, 3)), [])


def load_model(name: str, ext: str, data: bytes, credit: str = "", default_color=(120, 170, 220)) -> Model:
    V, F, C = READERS[ext.lower()](data)
    if len(V) < 3 or len(F) < 1:
        raise ValueError("the model has no surface")
    if C is None:
        C = np.tile(default_color, (len(F), 1)).astype(float)
    V, F, C = simplify(V, F, C)
    return Model(name, normalize(V), F, C, credit)


KHRONOS_RAW = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Models/main/2.0/{n}/glTF-Binary/{n}.glb"
KHRONOS = {"Duck": ["duck", "rubber duck"], "Avocado": ["avocado"], "BoomBox": ["boombox", "radio", "stereo"], "DamagedHelmet": ["helmet", "damaged helmet"],
           "Lantern": ["lantern", "lamp"], "Fox": ["fox"], "CesiumMan": ["man", "person", "human", "walking man"], "CesiumMilkTruck": ["truck", "milk truck", "lorry"],
           "WaterBottle": ["bottle", "water bottle"], "AntiqueCamera": ["camera", "antique camera"], "Corset": ["corset"], "SheenChair": ["chair", "armchair"],
           "Buggy": ["buggy", "dune buggy", "vehicle"], "BrainStem": ["robot", "brainstem"], "Box": ["box"], "BarramundiFish": ["fish", "barramundi"],
           "GearboxAssy": ["gearbox", "gear box", "gears"], "ReciprocatingSaw": ["saw", "power tool"], "2CylinderEngine": ["engine", "motor", "2 cylinder engine"],
           "ToyCar": ["car", "toy car"], "Suzanne": ["monkey", "suzanne"]}
NASA_LIST = "https://data.jsdelivr.com/v1/package/gh/nasa/NASA-3D-Resources@master/flat"
NASA_FILE = "https://cdn.jsdelivr.net/gh/nasa/NASA-3D-Resources@master{path}"
COMMONS = "https://commons.wikimedia.org/w/api.php"
_STOP = {"the", "a", "an", "of", "model", "d", "in", "3d", "show", "me", "to", "and", "for"}


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP and len(t) > 1}


class Library:
    def __init__(self, http=None, cache: Path | None = None) -> None:
        self.http, self.cache = http, Path(cache or CACHE)

    def _get(self, url: str, **kw):
        import requests
        r = (self.http or requests).get(url, timeout=kw.pop("timeout", 30), headers=UA, **kw)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        return r

    def _download(self, url: str) -> bytes:
        cp = self.cache / (hashlib.sha1(url.encode()).hexdigest() + ".bin")
        if cp.exists():
            return cp.read_bytes()
        data = self._get(url, timeout=60).content
        if len(data) > MAX_BYTES:
            raise RuntimeError("model file is larger than 25 MB")
        self.cache.mkdir(parents=True, exist_ok=True); cp.write_bytes(data)
        return data

    def khronos(self, q: str):
        qt, out = _tokens(q), []
        for name, words in KHRONOS.items():
            for w in words:
                wt = _tokens(w)
                if wt and (wt <= qt or w == q.lower().strip()):
                    out.append((name, KHRONOS_RAW.format(n=name), ".glb", "Khronos glTF sample model (see its repository for the licence)", 10 + len(wt)))
        return sorted(out, key=lambda x: -x[4])

    def nasa(self, q: str):
        qt = _tokens(q)
        if not qt:
            return []
        out = []
        for f in self._get(NASA_LIST).json().get("files", []):
            path, ext = f["name"], f["name"].lower()[f["name"].rfind("."):]
            if ext not in READERS or f.get("size", 0) > MAX_BYTES:
                continue
            ov = len(qt & _tokens(path))
            if ov:
                out.append((Path(path).stem, NASA_FILE.format(path=quote(path)), ext, "NASA 3D Resources (public domain)", ov * 5 + {".glb": 2, ".stl": 1, ".obj": 0}[ext] - f.get("size", 0) / 1e8))
        return sorted(out, key=lambda x: -x[4])

    def commons(self, q: str):
        data = self._get(COMMONS, params={"action": "query", "generator": "search", "gsrsearch": f"filetype:3d {q}", "gsrnamespace": 6, "gsrlimit": 6,
                                           "prop": "imageinfo", "iiprop": "url|size", "format": "json"}).json()
        qt, out = _tokens(q), []
        for p in (data.get("query", {}).get("pages", {}) or {}).values():
            ii = (p.get("imageinfo") or [{}])[0]; url = ii.get("url", "")
            if url.lower().endswith(".stl") and ii.get("size", 0) <= MAX_BYTES:
                out.append((re.sub(r"^File:|\.stl$", "", p["title"], flags=re.I), url, ".stl", "Wikimedia Commons (check the file page for its licence)", len(qt & _tokens(p["title"])) + 1))
        return sorted(out, key=lambda x: -x[4])

    def find(self, query: str, budget_s: float = 40.0) -> Model | None:
        """First model that downloads AND parses: Khronos, then NASA, then Commons. Every failure just moves on."""
        t0 = time.monotonic()
        for source in (self.khronos, self.nasa, self.commons):
            if time.monotonic() - t0 > budget_s:
                break
            try:
                cands = source(query)
            except Exception:
                continue
            for name, url, ext, credit, _s in cands[:3]:
                try:
                    return load_model(name, ext, self._download(url), credit)
                except Exception:
                    continue
        return None
