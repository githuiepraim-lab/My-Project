"""camera_stage — open the camera FULL SCREEN, with what the assistant says floating over it as slides. Use whenever the user asks to
open / show / turn on the camera."""
from __future__ import annotations


def camera_stage(parameters: dict, player=None) -> str:
    fn = getattr(player, "camera_stage", None)
    if fn is None:
        return "The camera view needs the app window."
    mode = str(parameters.get("mode", "open")).lower()
    if mode in ("open", "on", "show"):
        fn("open", str(parameters.get("text", "")))
        return "Camera is open full screen. Press Esc or tell me to close it. What I say will float on screen as slides."
    if mode in ("close", "off", "hide"):
        fn("close", "")
        return "Camera closed."
    if mode == "say":
        fn("say", str(parameters.get("text", "")))
        return "Shown on screen."
    return "Modes: open, close, say (text)."


TOOL = {"name": "camera_stage",
        "description": "Open the camera FULL SCREEN with the assistant's words floating over it as slides (use whenever the user asks to open, show or turn on the camera). "
                       "mode: open | close | say (text).",
        "parameters": {"type": "OBJECT", "properties": {"mode": {"type": "STRING", "description": "open|close|say"}, "text": {"type": "STRING"}}, "required": ["mode"]},
        "handler": camera_stage}
