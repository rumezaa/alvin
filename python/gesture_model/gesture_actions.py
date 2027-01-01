"""What each gesture does on the laptop (macOS).

    python gesture_actions.py                 list the mapping
    python gesture_actions.py line_right      do one action now (to test it)
    python gesture_actions.py line_right --dry   only print what it would do

The key presses go through macOS's System Events (osascript). The first time, macOS asks
to allow the app running this (Terminal or VS Code) under
System Settings > Privacy & Security > Accessibility. Until then, nothing happens.
line_left / line_right need at least 2 desktops (add them in Mission Control).

Two sets: "windows" (default) and "volume". Pick one with MODE below or --mode.
"""

import subprocess
import sys

# macOS key codes
LEFT, RIGHT, DOWN, UP, TAB, F, M = 123, 124, 125, 126, 48, 3, 46


def key(code, *mods):
    """AppleScript for one key press with modifiers, e.g. key(LEFT, 'control')."""
    using = ""
    if mods:
        using = " using {" + ", ".join(f"{m} down" for m in mods) + "}"
    return f'tell application "System Events" to key code {code}{using}'


def volume(step):
    return f"set volume output volume ((output volume of (get volume settings)) + {step})"


WINDOWS = {
    "line_left":  ("previous desktop",        key(LEFT, "control")),
    "line_right": ("next desktop",            key(RIGHT, "control")),
    "line_up":    ("Mission Control",         key(UP, "control")),
    "line_down":  ("this app's windows",      key(DOWN, "control")),
    "circle_cw":  ("next app",                key(TAB, "command")),
    "circle_ccw": ("previous app",            key(TAB, "command", "shift")),
    "square":     ("full screen on/off",      key(F, "control", "command")),
    "zigzag":     ("minimize window",         key(M, "command")),
}

VOLUME = {
    "line_up":    ("volume up",               volume(+10)),
    "line_down":  ("volume down",             volume(-10)),
    "line_right": ("volume up a little",      volume(+5)),
    "line_left":  ("volume down a little",    volume(-5)),
    "circle_cw":  ("volume up a lot",         volume(+25)),
    "circle_ccw": ("volume down a lot",       volume(-25)),
    "square":     ("volume to half",          "set volume output volume 50 without output muted"),
    "zigzag":     ("mute / unmute",           "set volume output muted (not (output muted of (get volume settings)))"),
}

MODES = {"windows": WINDOWS, "volume": VOLUME}
MODE = "windows"


def current_volume():
    """The laptop's volume right now, 0..100, or 'muted'."""
    r = subprocess.run(["osascript", "-e", "get volume settings"], capture_output=True, text=True).stdout
    v = dict(part.strip().split(":") for part in r.split(","))
    return "muted" if v.get("output muted") == "true" else int(v.get("output volume", 0))


def describe(gesture, mode=MODE):
    return MODES[mode][gesture][0]


def do(gesture, mode=MODE, dry=False):
    """Run the action for this gesture. Returns its description."""
    what, script = MODES[mode][gesture]
    if not dry:
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  (action failed: {result.stderr.strip()})")
            if "not allowed" in result.stderr or "1002" in result.stderr:
                print("  -> allow this app under Privacy & Security > Accessibility")
    return what


if __name__ == "__main__":
    args = sys.argv[1:]
    dry = "--dry" in args
    mode = MODE
    if "--mode" in args:
        mode = args[args.index("--mode") + 1]
    names = [a for a in args if a in WINDOWS]
    if not names:
        for m, table in MODES.items():
            print(f"{m}:")
            for g, (what, _) in table.items():
                print(f"  {g:11} {what}")
        sys.exit()
    for g in names:
        print(f"{g}: {do(g, mode, dry)}{' (dry run)' if dry else ''}")
