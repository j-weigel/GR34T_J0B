"""
Imagery pupillary light response task (Kay, Keogh, Andrillon & Pearson, 2022),
implemented for an EyeLink 1000 Plus in PsychoPy (Coder) with pylink.

Trial (20 s + rating):
  0-1 s    grey 26 cd/m^2 + white fixation          BASELINE_ONSET
  1-6 s    one or four triangles on grey             STIM_ONSET
  6-14 s   black 1 cd/m^2 + white fixation           REST_ONSET
  14-20 s  grey + fixation; two beeps at 15 s        IMAGERY_SCREEN_ONSET, BEEP1_ONSET, BEEP2_ONSET
  then     vividness rating 1-4 (untimed)            RATING_ONSET, RESPONSE, TRIAL_END

Every event is an EyeLink message, written into the EDF on the tracker's clock (the
same clock as the pupil samples), so each sample can be matched to what was on the
screen. Each trial also starts with a TRIAL_INFO message giving its condition, and the
session has messages for the instructions, calibration, the start and end of the main
trials, the after-image question and the end of the task. Every message is also
written, with its PsychoPy time, to <base>_events.csv. Full list with explanations:
Trigger_Codebook.xlsx (PLR task sheet) in the AphantasiaThesisTasks folder.

Requirements on the Display PC:
  - PsychoPy (standalone) with pylink available
  - EyeLinkCoreGraphicsPsychoPy.py (from the EyeLink Developers Kit's PsychoPy
    examples) copied into this folder
  - luminance_lut.csv from luminance_calibration.py

Escape during a trial aborts the session; the EDF recorded so far is still retrieved.
"""
import csv
import os
import random
import time
from datetime import datetime

from psychopy import core, event, gui, logging, visual
from psychopy import prefs
prefs.hardware["audioLib"] = ["PTB", "sounddevice", "pyo", "pygame"]
from psychopy import sound  # noqa: E402  (must follow the audio prefs)

import pylink  # noqa: E402

import plr_config as cfg  # noqa: E402
from plr_lut import level_for, level_to_rgb, load_lut  # noqa: E402
from plr_stimuli import deg_to_pix, make_trials, polygons_pix  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


class Abort(Exception):
    pass


class LoggedTracker:
    """Passes everything through to the pylink tracker; sendMessage also writes each
    message, with its PsychoPy and wall-clock time, to <base>_events.csv. That file is
    a backup of the EDF's MSG lines, for checking alignment and for dummy-mode runs."""

    def __init__(self, tracker, path):
        self._tracker = tracker
        self._fh = open(path, "w", newline="")
        self._log = csv.writer(self._fh)
        self._log.writerow(["psychopy_time", "unix_time", "message"])

    def __getattr__(self, name):
        return getattr(self._tracker, name)

    def sendMessage(self, text):
        self._tracker.sendMessage(text)
        self._log.writerow([f"{core.getTime():.5f}", f"{time.time():.5f}", text])
        self._fh.flush()

    def close_log(self):
        if not self._fh.closed:
            self._fh.close()


# ---------------------------------------------------------------------------
# Session setup
# ---------------------------------------------------------------------------
def session_dialog():
    info = {"participant": "", "session": ["pre", "post"], "eye": [cfg.DEFAULT_EYE, "LEFT" if cfg.DEFAULT_EYE == "RIGHT" else "RIGHT"],
            "ambient lux (display black)": "", "experimenter": "", "dummy mode (no tracker)": False}
    dlg = gui.DlgFromDict(info, title="Imagery PLR task", sortKeys=False)
    if not dlg.OK or not info["participant"].strip():
        core.quit()
    return info


def edf_name(participant, session):
    """EDF names on the Host PC are limited to 8 characters, letters/digits/underscore."""
    pid = "".join(c for c in participant if c.isalnum())[:5]
    return f"P{pid}{session[:2].upper()}"[:8]


def resolve_colours():
    levels, lums = load_lut(os.path.join(HERE, cfg.LUT_FILE))
    names = {"background": cfg.LUM_BACKGROUND, "rest": cfg.LUM_REST, "fixation": cfg.LUM_FIXATION,
             "text": cfg.LUM_TEXT, "practice": cfg.PRACTICE_LUM}
    for lum in cfg.LUM_BRIGHT + cfg.LUM_DARK:
        names[f"stim_{lum:g}"] = lum
    colours, achieved = {}, {}
    for name, target in names.items():
        level, got = level_for(target, levels, lums)
        colours[name] = level_to_rgb(level)
        achieved[name] = (target, level, got)
    return colours, achieved


def connect_tracker(dummy, edf, info, win):
    tracker = pylink.EyeLink(None if dummy else cfg.EYELINK_IP)
    tracker.openDataFile(edf)
    tracker.sendCommand(f"add_file_preamble_text 'Imagery PLR task, participant {info['participant']}, "
                        f"session {info['session']}'")
    tracker.setOfflineMode()
    pylink.pumpDelay(100)

    w, h = cfg.SCREEN_RES_PX
    tracker.sendCommand(f"screen_pixel_coords = 0 0 {w - 1} {h - 1}")
    tracker.sendMessage(f"DISPLAY_COORDS 0 0 {w - 1} {h - 1}")
    tracker.sendCommand(f"sample_rate {cfg.SAMPLE_RATE}")
    tracker.sendCommand("binocular_enabled = NO")
    tracker.sendCommand(f"active_eye = {info['eye']}")
    tracker.sendCommand(f"pupil_size_diameter = {'YES' if cfg.PUPIL_DIAMETER else 'NO'}")
    tracker.sendCommand(f"calibration_type = {cfg.CALIBRATION_TYPE}")
    tracker.sendCommand("recording_parse_type = GAZE")
    tracker.sendCommand("select_parser_configuration 0")

    version = 0 if dummy else tracker.getTrackerVersion()
    file_samples = "LEFT,RIGHT,GAZE,HREF,RAW,AREA,GAZERES,BUTTON,STATUS,INPUT"
    link_samples = "LEFT,RIGHT,GAZE,GAZERES,AREA,STATUS"
    if version > 3:  # EyeLink 1000 / 1000 Plus: add head-target data for remote mode
        file_samples += ",HTARGET"
        link_samples += ",HTARGET"
    tracker.sendCommand("file_event_filter = LEFT,RIGHT,FIXATION,SACCADE,BLINK,MESSAGE,BUTTON,INPUT")
    tracker.sendCommand(f"file_sample_data = {file_samples}")
    tracker.sendCommand("link_event_filter = LEFT,RIGHT,FIXATION,SACCADE,BLINK,BUTTON,FIXUPDATE,INPUT")
    tracker.sendCommand(f"link_sample_data = {link_samples}")

    if dummy:  # no calibration or drift checks in dummy mode, so no graphics needed
        return tracker
    try:
        from EyeLinkCoreGraphicsPsychoPy import EyeLinkCoreGraphicsPsychoPy
    except ImportError:  # also accept it inside the copied pylink folder
        from pylink.EyeLinkCoreGraphicsPsychoPy import EyeLinkCoreGraphicsPsychoPy
    genv = EyeLinkCoreGraphicsPsychoPy(tracker, win)
    genv.setCalibrationColors((-1, -1, -1), win.color)  # black target on the 26 cd/m^2 grey
    genv.setTargetType("circle")
    genv.setTargetSize(int(deg_to_pix(0.8)))
    genv.setCalibrationSounds("off", "off", "off")  # the .wav files are not in this folder
    pylink.openGraphicsEx(genv)
    return tracker


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
class Screens:
    def __init__(self, win, colours):
        self.win, self.c = win, colours
        arm, lw = deg_to_pix(cfg.FIX_SIZE_DEG), deg_to_pix(cfg.FIX_LINE_DEG)
        self.fix = [visual.Rect(win, width=arm, height=lw, fillColor=colours["fixation"],
                                lineColor=None, colorSpace="rgb"),
                    visual.Rect(win, width=lw, height=arm, fillColor=colours["fixation"],
                                lineColor=None, colorSpace="rgb")]
        self.text = visual.TextStim(win, text="", color=colours["text"], colorSpace="rgb",
                                    height=deg_to_pix(0.8), wrapWidth=deg_to_pix(28))
        # Full-screen rectangles rather than win.color, whose changes appear one frame late
        w, h = cfg.SCREEN_RES_PX
        self.bg = {name: visual.Rect(win, width=w + 4, height=h + 4, fillColor=colours[name],
                                     lineColor=None, colorSpace="rgb")
                   for name in ("background", "rest")}

    def draw_fix(self, bg="background"):
        self.bg[bg].draw()
        for r in self.fix:
            r.draw()

    def draw_text(self, text):
        self.bg["background"].draw()
        self.text.text = text
        self.text.draw()

    def message(self, text):
        self.draw_text(text)
        self.win.flip()


def stimulus_shapes(win, trial, colour):
    if trial.get("practice"):
        return [visual.Circle(win, radius=deg_to_pix(cfg.PRACTICE_DIAMETER_DEG) / 2, edges=128,
                              fillColor=colour, lineColor=None, colorSpace="rgb")]
    return [visual.ShapeStim(win, vertices=v, fillColor=colour, lineColor=None, colorSpace="rgb",
                             closeShape=True)
            for v in polygons_pix(trial["set_size"], trial["orientation"])]


def check_abort():
    if event.getKeys(["escape"]):
        raise Abort


def run_phase(win, n_frames, draw, tracker, onset_msg, frame_events=None):
    """Flip for exactly n_frames; send onset_msg right after the first flip.
    frame_events maps frame index -> callable(onset_time) run right after that flip."""
    frame_events = frame_events or {}
    onset = None
    for i in range(n_frames):
        draw()
        t = win.flip()
        if i == 0:
            onset = t
            tracker.sendMessage(onset_msg)
        if i in frame_events:
            frame_events[i]()
        check_abort()
    return onset


# ---------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------
def run_trial(win, tracker, scr, beeps, trial, idx, frame_rate, dummy, drift_check=False):
    nf = lambda s: int(round(s * frame_rate))  # noqa: E731
    stim_colour = scr.c["practice"] if trial.get("practice") else scr.c[f"stim_{trial['stim_lum']:g}"]
    shapes = stimulus_shapes(win, trial, stim_colour)

    # Grey screen up before recording starts so nothing changes at baseline onset
    scr.bg["background"].draw()
    win.flip()
    tracker.sendMessage(f"TRIALID {idx}")
    # The condition up front, so the recording shows what this trial is before it starts
    tracker.sendMessage("TRIAL_INFO " + " ".join(
        f"{k}={trial[k]}" for k in ("brightness", "stim_lum", "set_size", "orientation", "practice")
        if k in trial))
    tracker.sendCommand(f"record_status_message 'Trial {idx} {trial.get('brightness', 'practice')} "
                        f"SS{trial.get('set_size', '-')}'")
    tracker.setOfflineMode()
    if drift_check and not dummy:
        tracker.sendMessage("DRIFT_CHECK_START")
        w, h = cfg.SCREEN_RES_PX
        while True:
            try:
                if tracker.doDriftCorrect(w // 2, h // 2, 1, 1) != pylink.ESC_KEY:
                    break
                tracker.doTrackerSetup()  # ESC during drift check -> recalibrate
            except RuntimeError:
                break
        tracker.sendMessage("DRIFT_CHECK_END")
    if tracker.startRecording(1, 1, 1, 1) != 0:
        raise RuntimeError("EyeLink failed to start recording")
    pylink.pumpDelay(100)  # let the tracker settle before baseline onset

    def draw_stim():
        scr.bg["background"].draw()
        for s in shapes:
            s.draw()

    run_phase(win, nf(cfg.DUR_BASELINE), scr.draw_fix, tracker, "BASELINE_ONSET")
    run_phase(win, nf(cfg.DUR_PERCEPTION), draw_stim, tracker, "STIM_ONSET")
    run_phase(win, nf(cfg.DUR_REST), lambda: scr.draw_fix("rest"), tracker, "REST_ONSET")

    def beep_event(snd, label):
        def _fire():
            snd.play()
            tracker.sendMessage(label)
        return _fire

    b1 = nf(cfg.BEEP_ONSET)
    run_phase(win, nf(cfg.DUR_IMAGERY_SCREEN), scr.draw_fix, tracker, "IMAGERY_SCREEN_ONSET",
              {b1: beep_event(beeps[0], "BEEP1_ONSET"), b1 + nf(cfg.BEEP_SOA): beep_event(beeps[1], "BEEP2_ONSET")})

    # Kay et al. (2022) anchor only the endpoints
    scr.draw_text("Vividness?\n\n1 = not vivid at all, no shape appeared in imagery\n\n"
                  "4 = very vivid, almost like seeing it\n\n(press 1, 2, 3 or 4)")
    win.flip()
    tracker.sendMessage("RATING_ONSET")
    t0 = core.getTime()
    event.clearEvents()
    keys = event.waitKeys(keyList=list(cfg.RATING_KEYS) + ["escape"], timeStamped=True)
    key, t_key = keys[0]
    if key == "escape":
        raise Abort
    tracker.sendMessage(f"RESPONSE {key} rt={t_key - t0:.4f}")
    scr.bg["background"].draw()
    win.flip()
    tracker.sendMessage("TRIAL_END")
    pylink.pumpDelay(100)
    tracker.stopRecording()

    trial = dict(trial, trial_index=idx, vividness=int(key), rating_rt=round(t_key - t0, 4))
    for k in ("brightness", "stim_lum", "set_size", "orientation", "vividness", "practice"):
        if k in trial:
            tracker.sendMessage(f"!V TRIAL_VAR {k} {trial[k]}")
    tracker.sendMessage("TRIAL_RESULT 0")
    return trial


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    info = session_dialog()
    os.makedirs(DATA_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(DATA_DIR, f"{info['participant']}_{info['session']}_{stamp}")
    logging.LogFile(base + "_psychopy.log", level=logging.INFO)

    colours, achieved = resolve_colours()
    seed = random.SystemRandom().randrange(2 ** 31)
    trials = make_trials(random.Random(seed))
    edf = edf_name(info["participant"], info["session"])

    # No monitor gamma: luminance_lut.csv (measured through this same pipeline) replaces it
    win = visual.Window(cfg.SCREEN_RES_PX, fullscr=True, screen=cfg.SCREEN_NUMBER, units="pix",
                        color=colours["background"], colorSpace="rgb", allowGUI=False, winType="pyglet")
    win.mouseVisible = False
    frame_rate = win.getActualFrameRate(nIdentical=20, nMaxFrames=200) or 60.0
    scr = Screens(win, colours)
    beeps = [sound.Sound(cfg.BEEP_FREQ_HZ, secs=cfg.BEEP_DUR) for _ in range(2)]

    tracker = LoggedTracker(connect_tracker(info["dummy mode (no tracker)"], edf, info, win),
                            base + "_events.csv")
    tracker.sendMessage(f"SESSION_INFO participant={info['participant']} session={info['session']} "
                        f"seed={seed} frame_rate={frame_rate:.3f}")
    for name, (target, level, got) in achieved.items():
        tracker.sendMessage(f"LUMINANCE {name} target={target} level={level} lut_cd={got:.3f}")

    meta = dict(info, edf=edf, seed=seed, frame_rate=round(frame_rate, 3), started=stamp,
                **{f"lum_{k}": f"{v[0]}->{v[2]:.2f}(L{v[1]})" for k, v in achieved.items()})
    with open(base + "_session.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerows(meta.items())

    fieldnames = ["participant", "session", "trial_index", "practice", "brightness", "stim_lum",
                  "set_size", "orientation", "vividness", "rating_rt"]
    out = open(base + "_trials.csv", "w", newline="")
    writer = csv.DictWriter(out, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    aborted = False
    try:
        scr.message("In each trial a shape will appear. Look at it carefully and remember its size, "
                    "orientation and brightness.\n\nThe screen will then go dark. Keep your eyes on the cross.\n\n"
                    "When the screen turns grey again you will hear two beeps. As soon as you hear them, "
                    "imagine the shape as vividly as you can, in the same place, while keeping your eyes on the cross.\n\n"
                    "Then rate how vivid your image was from 1 to 4.\n\nPlease keep your head on the chin rest "
                    "and try not to blink during the beeps-to-rating period.\n\nPress SPACE to continue.")
        tracker.sendMessage("INSTRUCTIONS_ONSET")
        if event.waitKeys(keyList=["space", "escape"])[0] == "escape":
            raise Abort

        if not info["dummy mode (no tracker)"]:
            scr.message("Eye-tracker setup. The experimenter will start calibration.")
            tracker.sendMessage("CALIBRATION_START")
            tracker.doTrackerSetup()
            tracker.sendMessage("CALIBRATION_END")
            scr.message("Calibration finished.\n\nPress SPACE to begin.")
        else:
            scr.message("Dummy mode: calibration skipped.\n\nPress SPACE to begin.")
        if event.waitKeys(keyList=["space", "escape"])[0] == "escape":
            raise Abort

        if cfg.N_PRACTICE:
            tracker.sendMessage(f"PRACTICE_START n={cfg.N_PRACTICE}")
        for p in range(cfg.N_PRACTICE):
            run_trial(win, tracker, scr, beeps, {"practice": 1}, f"P{p + 1}", frame_rate, info["dummy mode (no tracker)"])
        if cfg.N_PRACTICE:
            scr.message("Practice finished. Press SPACE to begin the main task.")
            event.waitKeys(keyList=["space"])

        # Drift checks before the trial that follows 30%, 60% and 90% of the main trials
        # (with 32 trials: before trials 11, 20 and 30)
        drift_before = {int(round(f * len(trials))) + 1 for f in cfg.DRIFT_CHECK_AT}
        tracker.sendMessage(f"MAIN_TRIALS_START n={len(trials)}")
        for i, trial in enumerate(trials, start=1):
            result = run_trial(win, tracker, scr, beeps, trial, i, frame_rate, info["dummy mode (no tracker)"],
                               drift_check=i in drift_before)
            writer.writerow(dict(result, participant=info["participant"], session=info["session"], practice=0))
            out.flush()
        tracker.sendMessage("MAIN_TRIALS_END")

        # Post-task after-image question (exclusion criterion, Kay et al. 2022)
        scr.message("One last question.\n\nWhen the grey screen came back and you heard the beeps, could you "
                    "ever still SEE an after-image of the shape (not an imagined one)?\n\nY = yes     N = no")
        tracker.sendMessage("AFTERIMAGE_QUESTION_ONSET")
        ans = event.waitKeys(keyList=["y", "n"])[0]
        tracker.sendMessage(f"AFTERIMAGE_REPORT {ans}")
        with open(base + "_session.csv", "a", newline="") as f:
            csv.writer(f).writerow(["afterimage_report", ans])
        scr.message("Thank you! The task is finished.\n\nPlease wait for the experimenter.")
        tracker.sendMessage("TASK_END")
    except Abort:
        aborted = True
        tracker.sendMessage("SESSION_ABORTED")
    finally:
        out.close()
        try:
            tracker.stopRecording()
        except Exception:
            pass
        tracker.setOfflineMode()
        pylink.pumpDelay(500)
        tracker.closeDataFile()
        tracker.close_log()
        if not info["dummy mode (no tracker)"]:
            scr.message("Transferring eye-tracking data, please wait...")
            tracker.receiveDataFile(edf, base + ".edf")
        tracker.close()
        pylink.closeGraphics()
        win.close()
        print(f"{'ABORTED: ' if aborted else ''}data saved with prefix {base}")
        if not aborted:
            print("Ask the participant about after-images and note their answer timing in the session log.")
        core.quit()


if __name__ == "__main__":
    main()
