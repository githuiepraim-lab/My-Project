import io, json, os, struct, types
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from core import model_sources as M
from core import object3d as O


def cube_mesh(scale=1.0, off=(0, 0, 0)):
    v = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * scale + off
    f = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    return v, f


def stl_binary(v, f):
    out = b"\0" * 80 + struct.pack("<I", len(f))
    for t in f: out += struct.pack("<3f", 0, 0, 0) + b"".join(struct.pack("<3f", *v[i]) for i in t) + b"\0\0"
    return out


def stl_ascii(v, f):
    return ("solid x\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {a} {b} {c}\n" for a, b, c in v[t]) + "endloop\nendfacet\n" for t in f) + "endsolid x\n").encode()


def glb(v, f, color=(1, 0, 0, 1), node=None, texture=None, uv=None):
    """A minimal valid binary glTF: one mesh, optional node transform, optional base-colour texture."""
    pos = v.astype("<f4").tobytes(); idx = f.astype("<u2").ravel().tobytes(); binc = pos + idx; views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}, {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)}]
    acc = [{"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3"}, {"bufferView": 1, "componentType": 5123, "count": f.size, "type": "SCALAR"}]
    attrs = {"POSITION": 0}; mat = {"pbrMetallicRoughness": {"baseColorFactor": list(color)}}; extra = {}
    if texture is not None:
        uvb = uv.astype("<f4").tobytes(); views.append({"buffer": 0, "byteOffset": len(binc), "byteLength": len(uvb)}); acc.append({"bufferView": 2, "componentType": 5126, "count": len(v), "type": "VEC2"}); binc += uvb
        views.append({"buffer": 0, "byteOffset": len(binc), "byteLength": len(texture)}); binc += texture
        attrs["TEXCOORD_0"] = 2; mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        extra = {"textures": [{"source": 0}], "images": [{"bufferView": 3, "mimeType": "image/png"}]}
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, **(node or {})}], "meshes": [{"primitives": [{"attributes": attrs, "indices": 1, "material": 0}]}],
         "materials": [mat], "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(binc)}], **extra}
    j = json.dumps(g).encode(); j += b" " * (-len(j) % 4); binc += b"\0" * (-len(binc) % 4)
    return b"glTF" + struct.pack("<II", 2, 12 + 8 + len(j) + 8 + len(binc)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(binc), 0x004E4942) + binc


def png_halves():                         # left half red, right half green
    from PIL import Image
    im = Image.new("RGB", (8, 8)); [im.putpixel((x, y), (255, 0, 0) if x < 4 else (0, 255, 0)) for x in range(8) for y in range(8)]
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def test_stl_binary_and_ascii_give_the_same_indexed_mesh():
    v, f = cube_mesh()
    for data in (stl_binary(v, f), stl_ascii(v, f)):
        V, F, C = M.parse_stl(data); assert len(V) == 8 and len(F) == 12 and C is None and np.allclose(np.abs(V), 1)
    with pytest.raises(ValueError): M.parse_stl(b"not an stl")


def test_obj_handles_quads_slashes_and_negative_indices():
    obj = b"# c\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/1 2/1/1 3/1/1 4/1/1\nf -4 -3 -2\n"
    V, F, _ = M.parse_obj(obj); assert len(V) == 4 and len(F) == 3 and F.max() < 4
    with pytest.raises(ValueError): M.parse_obj(b"nothing here")


def test_glb_reads_geometry_colour_and_node_transforms():
    v, f = cube_mesh()
    V, F, C = M.parse_glb(glb(v, f, color=(1, 0.5, 0, 1)))
    assert len(V) == 8 and len(F) == 12 and np.allclose(C[0], [255, 127.5, 0])
    V2, _, _ = M.parse_glb(glb(v, f, node={"translation": [10, 0, 0], "scale": [2, 2, 2]}))
    assert np.allclose(V2[:, 0].min(), 8) and np.allclose(V2[:, 0].max(), 12)                              # scaled x2 then moved
    with pytest.raises(ValueError): M.parse_glb(b"nope")


def test_glb_textures_are_sampled_so_models_keep_their_real_colours():
    v = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0), (3, 0, 0), (2, 1, 0)], float); f = np.array([(0, 1, 2), (3, 4, 5)])
    uv = np.array([(0.1, 0.5), (0.2, 0.5), (0.15, 0.6), (0.8, 0.5), (0.9, 0.5), (0.85, 0.6)])         # first triangle on the red half, second on the green half
    _, _, C = M.parse_glb(glb(v, f, color=(1, 1, 1, 1), texture=png_halves(), uv=uv))
    assert C[0][0] > 200 and C[0][1] < 50 and C[1][1] > 200 and C[1][0] < 50


def test_big_meshes_are_simplified_and_everything_is_centred_and_scaled():
    n = 60; xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n)); V = np.c_[xs.ravel() * 100 + 500, ys.ravel() * 50, np.sin(xs.ravel() * 6)]
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j; F += [(a, a + 1, a + n), (a + 1, a + n + 1, a + n)]
    F = np.array(F); assert len(F) > M.MAX_FACES
    V2, F2, C2 = M.simplify(V, F, np.ones((len(F), 3)))
    assert 100 < len(F2) <= M.MAX_FACES and len(C2) == len(F2) and F2.max() < len(V2)
    N = M.normalize(V2); assert np.allclose((N.max(0) + N.min(0)) / 2, 0, atol=1e-9) and abs(np.abs(N).max() - 1.8) < 1e-9
    assert M.simplify(*cube_mesh(), None)[1].shape == (12, 3)


def test_load_model_gives_a_drawable_model_with_a_default_colour_for_plain_meshes():
    v, f = cube_mesh(5, (100, 0, 0)); m = M.load_model("Cube", ".stl", stl_binary(v, f), "credit")
    assert m.credit == "credit" and np.allclose(m.C[0], (120, 170, 220)) and abs(np.abs(m.V).max() - 1.8) < 1e-9
    d = m.built(); assert len(d) == 5 and d[3].shape == (0, 3) and d[4] == []


class Http:
    """Fake internet: url-prefix -> (status, bytes|json). Records requests."""
    def __init__(self, routes): self.routes, self.calls = routes, []
    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append(url)
        for k, v in self.routes.items():
            if url.startswith(k):
                st, body = v
                return types.SimpleNamespace(status_code=st, content=body if isinstance(body, bytes) else b"", json=lambda b=body: b)
        return types.SimpleNamespace(status_code=404, content=b"", json=lambda: {})


CUBE_GLB = glb(*cube_mesh())


def lib(tmp_path, routes): return M.Library(Http(routes), tmp_path / "cache")


def test_curated_models_are_found_by_everyday_words(tmp_path):
    L = lib(tmp_path, {})
    for q, name in (("a rubber duck", "Duck"), ("show me the engine", "2CylinderEngine"), ("camera", "AntiqueCamera"), ("a toy car", "ToyCar"), ("monkey", "Suzanne")):
        assert L.khronos(q)[0][0] == name, q
    assert L.khronos("space shuttle") == [] and L.khronos("")[:1] == []


def test_find_downloads_parses_caches_and_credits(tmp_path):
    http = Http({M.KHRONOS_RAW.format(n="Duck"): (200, CUBE_GLB)}); L = M.Library(http, tmp_path / "c")
    m = L.find("rubber duck"); assert m and m.name == "Duck" and "Khronos" in m.credit and len(m.F) == 12
    assert L.find("rubber duck") and len(http.calls) == 1                                           # second time comes from the disk cache


def test_nasa_and_commons_are_searched_when_the_curated_list_has_nothing(tmp_path):
    listing = {"files": [{"name": "/3D Models/Hubble/hubble.glb", "size": 1000}, {"name": "/3D Models/Mars Rover/curiosity.stl", "size": 1000}, {"name": "/readme.md", "size": 5},
                         {"name": "/3D Models/Huge/huge.glb", "size": 99 * 1024 * 1024}]}
    v, f = cube_mesh(); http = Http({M.NASA_LIST: (200, listing), "https://cdn.jsdelivr.net/gh/nasa": (200, stl_binary(v, f))})
    L = M.Library(http, tmp_path / "c"); m = L.find("curiosity mars rover")
    assert m and "NASA" in m.credit and m.name == "curiosity"
    assert L.nasa("huge")[0][1].endswith("huge.glb") is False if L.nasa("huge") else True               # over the 25 MB cap: never offered
    commons = {"query": {"pages": {"1": {"title": "File:Space rocket.stl", "imageinfo": [{"url": "https://upload.wikimedia.org/x/rocket.stl", "size": 2000}]},
                                   "2": {"title": "File:Big.stl", "imageinfo": [{"url": "https://upload.wikimedia.org/big.stl", "size": 99 * 1024 * 1024}]}}}}
    http2 = Http({M.NASA_LIST: (500, {}), M.COMMONS: (200, commons), "https://upload.wikimedia.org/x/rocket.stl": (200, stl_binary(v, f))})
    m2 = M.Library(http2, tmp_path / "c2").find("space rocket"); assert m2 and "Commons" in m2.credit and "Big" not in m2.name


def test_one_broken_source_or_file_never_stops_the_search(tmp_path):
    http = Http({M.KHRONOS_RAW.format(n="Duck"): (200, b"this is not a glb"), M.NASA_LIST: (200, {"files": [{"name": "/a/duck.obj", "size": 50}]}), "https://cdn.jsdelivr.net/gh/nasa": (200, b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")})
    m = M.Library(http, tmp_path / "c").find("duck"); assert m and "NASA" in m.credit                  # Khronos file was corrupt -> NASA worked
    assert M.Library(Http({}), tmp_path / "c3").find("unobtainium widget") is None
    big = Http({M.KHRONOS_RAW.format(n="Duck"): (200, b"x" * (M.MAX_BYTES + 10))}); assert M.Library(big, tmp_path / "c4").find("duck") is None


def test_make_scene_order_builtin_then_online_then_ai(tmp_path):
    class Hub:
        def __init__(self): self.n = 0
        def ask(self, req):
            self.n += 1
            if "facts about" in req.system: return types.SimpleNamespace(text=json.dumps({"facts": ["It quacks.", "It floats."]}))
            return types.SimpleNamespace(text=json.dumps({"name": "Gadget", "parts": [{"shape": "box", "size": [1], "color": "#ff0000", "label": "body"}]}))
    h = Hub(); assert O.make_scene(h, "solar system", library=M.Library(Http({}), tmp_path)).source == "built-in" and h.n == 0
    L = M.Library(Http({M.KHRONOS_RAW.format(n="Duck"): (200, CUBE_GLB)}), tmp_path / "c")
    s = O.make_scene(h, "rubber duck", library=L); assert s.source == "online" and s.built is not None and s.facts == ["It quacks.", "It floats."] and "Khronos" in s.credit
    s2 = O.make_scene(h, "mystery gadget", library=M.Library(Http({}), tmp_path / "c2")); assert s2.source.startswith("AI-designed") and s2.parts and s2.built is None
    s3 = O.make_scene(h, "mystery gadget", online=False); assert s3.source.startswith("AI-designed")


def test_a_downloaded_model_travels_to_the_screen_and_draws(tmp_path, monkeypatch):
    import actions.show_object as A
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([]); globals()["_keep"] = app
    v, f = cube_mesh(); scene = O.Scene("Cube-ish", ["fact"], [], M.load_model("Cube-ish", ".stl", stl_binary(v, f), "Khronos glTF sample model (x)").built(), "online", "Khronos glTF sample model (x)")
    monkeypatch.setattr("core.object3d.make_scene", lambda hub, name, **k: scene); monkeypatch.setattr("core.ai.get_hub", lambda: None)
    sent = []; out = A.show_object({"object": "cube thing"}, types.SimpleNamespace(camera_object=sent.append))
    spec = json.loads(sent[0]); assert spec["mesh"].endswith(".npz") and "real model" in out and "Khronos" in out
    ui = pytest.importorskip("ui"); shown = []
    fake = types.SimpleNamespace(_log=types.SimpleNamespace(append_log=print), _on_camstage=lambda c, t: None, _camera_stage=types.SimpleNamespace(show_object=shown.append, hide_object=lambda: None))
    ui.MainWindow._on_object(fake, sent[0])
    s = shown[0]; assert s.built is not None and s.source == "online" and len(s.built[1]) == 12 and s.credit.startswith("Khronos")
    from PyQt6.QtCore import QRect
    from PyQt6.QtGui import QColor, QImage, QPainter
    im = QImage(400, 300, QImage.Format.Format_RGB32); im.fill(QColor(0, 0, 0)); p = QPainter(im); O.render(p, s.built, QRect(0, 0, 400, 300), 0.6, 0.4, 1.0); p.end()
    assert im.pixelColor(200, 150) != QColor(0, 0, 0)                                              # the mesh really is drawn
