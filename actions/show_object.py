"""show_object — show any object in 3D, floating on the full-screen camera, with labelled parts and facts. The user turns it with hand
gestures (move a hand; two hands apart to zoom; fist resets) or the mouse. Use when the user asks to see / show / explain an object in 3D."""
from __future__ import annotations

from pathlib import Path


def show_object(parameters: dict, player=None) -> str:
    fn = getattr(player, "camera_object", None)
    if fn is None:
        return "The 3D view needs the app window."
    name = str(parameters.get("object", "")).strip()
    if str(parameters.get("mode", "show")).lower() == "hide":
        fn(""); return "3D object hidden."
    if not name:
        return "Which object should I show?"
    try:
        from core.ai import get_hub
        from core.object3d import make_scene
        scene = make_scene(get_hub(), name)
    except Exception as e:
        from core.object3d import ModelError, explain_ai_error
        why = str(e) if isinstance(e, ModelError) else explain_ai_error(e)
        return f"I could not build a 3D model of '{name}': {why}"
    import json
    from dataclasses import asdict
    if scene.built is not None:                                   # a real downloaded model: hand it over as a file, not as JSON
        import hashlib, tempfile
        import numpy as np
        path = str(Path(tempfile.gettempdir()) / f"jarvis3d_{hashlib.sha1(name.encode()).hexdigest()[:10]}.npz")
        np.savez_compressed(path, V=scene.built[0], F=scene.built[1], C=scene.built[2])
        fn(json.dumps({"name": scene.name, "facts": scene.facts, "mesh": path, "credit": scene.credit, "source": scene.source}))
    else:
        fn(json.dumps({"name": scene.name, "facts": scene.facts, "source": scene.source, "parts": [asdict(p) for p in scene.parts]}))
    return (f"Showing a 3D {scene.name} on the full-screen camera. Move your hand to turn it, use two hands to zoom, make a fist to reset. "
            + (f"This is a real model ({scene.credit.split(' (')[0]}). " if scene.credit else "It is an approximate low-poly model designed by the AI. ") + (scene.facts[0] if scene.facts else ""))


TOOL = {"name": "show_object",
        "description": "Show ANY object in 3D floating on the full-screen camera with labelled parts and facts; the user rotates/zooms it with hand gestures. "
                       "Params: object (e.g. 'solar system', 'a car engine', 'human heart'); mode: show | hide.",
        "parameters": {"type": "OBJECT", "properties": {"object": {"type": "STRING"}, "mode": {"type": "STRING"}}, "required": []},
        "handler": show_object}
