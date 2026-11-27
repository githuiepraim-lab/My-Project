"""show_object — show any object in 3D, floating on the full-screen camera, with labelled parts and facts. The user turns it with hand
gestures (move a hand; two hands apart to zoom; fist resets) or the mouse. Use when the user asks to see / show / explain an object in 3D."""
from __future__ import annotations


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
        from core.object3d import make_spec
        scene = make_spec(get_hub(), name)
    except Exception as e:
        return f"Sir, I could not build a 3D model of that ({type(e).__name__}: {str(e)[:80]})."
    import json
    from dataclasses import asdict
    fn(json.dumps({"name": scene.name, "facts": scene.facts, "parts": [asdict(p) for p in scene.parts]}))
    return (f"Showing a 3D {scene.name} on the full-screen camera. Move your hand to turn it, use two hands to zoom, make a fist to reset. "
            f"It is an approximate low-poly model. " + (scene.facts[0] if scene.facts else ""))


TOOL = {"name": "show_object",
        "description": "Show ANY object in 3D floating on the full-screen camera with labelled parts and facts; the user rotates/zooms it with hand gestures. "
                       "Params: object (e.g. 'solar system', 'a car engine', 'human heart'); mode: show | hide.",
        "parameters": {"type": "OBJECT", "properties": {"object": {"type": "STRING"}, "mode": {"type": "STRING"}}, "required": []},
        "handler": show_object}
