"""
Measure the display's luminance response and write luminance_lut.csv.

Run on the participant display, in the darkened testing room, after the monitor
has warmed up, with the monitor settings that will be used for testing.

  MEASURE mode: fills the screen with each grey level in turn. Hold the meter
  flat against the centre of the screen, type the reading, press Enter.
  Lux readings are converted to cd/m^2 as lux / pi (pre-registration, BR
  section (2)); choose "cd/m2" if you are using a luminance meter instead.

  VERIFY mode: shows each target luminance from plr_config.py so you can
  check the achieved values; results are written to luminance_verify.csv.

Keys: digits and '.' to type, Backspace to correct, Enter to accept,
Escape to quit (measurements so far are saved).
"""
import csv
import math
import os
from datetime import datetime

from psychopy import core, event, gui, visual

import plr_config as cfg
from plr_lut import level_for, level_to_rgb, load_lut

HERE = os.path.dirname(os.path.abspath(__file__))
# Dense at the low end, where the 1 and 9 cd/m^2 targets sit
LEVELS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112,
          128, 144, 160, 176, 192, 208, 224, 240, 255]


def read_number(win, level_rgb, prompt):
    """Full-screen patch with a small entry readout in the corner.
    The patch is a drawn rectangle, not win.color: a win.color change only appears
    after a second flip, which would show the previous level until a key is pressed."""
    typed = ""
    patch = visual.Rect(win, width=2.1, height=2.1, units="norm", fillColor=level_rgb,
                        lineColor=None, colorSpace="rgb")
    label = visual.TextStim(win, text="", pos=(-0.95, -0.95), anchorHoriz="left",
                            anchorVert="bottom", height=0.04, units="norm", color=(1, 0, 0))
    while True:
        patch.draw()
        label.text = f"{prompt}: {typed}_"
        label.draw()
        win.flip()
        for key in event.waitKeys():
            if key == "escape":
                return None
            if key in ("return", "num_enter") and typed:
                try:
                    return float(typed)
                except ValueError:
                    typed = ""
            elif key == "backspace":
                typed = typed[:-1]
            elif key in ("period", "num_decimal"):
                typed += "."
            elif key.replace("num_", "").isdigit():
                typed += key.replace("num_", "")


def main():
    info = {"mode": ["measure", "verify"], "meter units": ["lux", "cd/m2"],
            "meter model": "", "monitor settings": ""}
    if not gui.DlgFromDict(info, title="Luminance calibration").OK:
        core.quit()
    to_cd = (lambda v: v / math.pi) if info["meter units"] == "lux" else (lambda v: v)

    win = visual.Window(cfg.SCREEN_RES_PX, fullscr=True, screen=cfg.SCREEN_NUMBER,
                        color=(-1, -1, -1), colorSpace="rgb", units="norm", allowGUI=False)
    event.Mouse(visible=False)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    if info["mode"] == "measure":
        rows = []
        for level in LEVELS:
            value = read_number(win, level_to_rgb(level), f"grey level {level} ({info['meter units']})")
            if value is None:
                break
            rows.append({"level": level, "reading": value, "cd_m2": round(to_cd(value), 4)})
        out = os.path.join(HERE, cfg.LUT_FILE)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["level", "reading", "cd_m2"])
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(HERE, "luminance_lut_info.txt"), "w") as f:
            f.write(f"measured {stamp}\nunits {info['meter units']}\nmeter {info['meter model']}\n"
                    f"monitor settings {info['monitor settings']}\n")
        win.close()
        levels, lums = load_lut(out)
        print(f"\nWrote {out}. Display range {lums[0]:.2f}-{lums[-1]:.2f} cd/m^2.")
        for name, target in targets():
            try:
                lvl, got = level_for(target, levels, lums)
                print(f"  {name:<14} target {target:>6.1f}  -> level {lvl:>3}  (~{got:.2f} cd/m^2)")
            except ValueError as e:
                print(f"  {name:<14} PROBLEM: {e}")
    else:
        levels, lums = load_lut(os.path.join(HERE, cfg.LUT_FILE))
        rows = []
        for name, target in targets():
            lvl, predicted = level_for(target, levels, lums)
            value = read_number(win, level_to_rgb(lvl), f"{name} target {target} ({info['meter units']})")
            if value is None:
                break
            rows.append({"name": name, "target_cd_m2": target, "level": lvl,
                         "predicted_cd_m2": round(predicted, 3), "measured_cd_m2": round(to_cd(value), 3),
                         "when": stamp})
        with open(os.path.join(HERE, "luminance_verify.csv"), "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["name"])
            if f.tell() == 0:
                w.writeheader()
            w.writerows(rows)
        win.close()
        for r in rows:
            print(r)
    core.quit()


def targets():
    return [("background", cfg.LUM_BACKGROUND), ("rest", cfg.LUM_REST),
            ("fixation", cfg.LUM_FIXATION), ("text", cfg.LUM_TEXT),
            ("bright_white", cfg.LUM_BRIGHT[0]), ("bright_grey", cfg.LUM_BRIGHT[1]),
            ("dark_black", cfg.LUM_DARK[0]), ("dark_grey", cfg.LUM_DARK[1])]


if __name__ == "__main__":
    main()
