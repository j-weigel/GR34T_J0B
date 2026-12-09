# Imagery pupillary light response (PLR) task: EyeLink 1000 Plus

This implements Component 4 of the NF Aphantasia pre-registration (v37) and follows
Kay, Keogh, Andrillon & Pearson (2022, *eLife* 11:e72484) as closely as our hardware allows.
It's written in PsychoPy (Coder) with SR Research's `pylink`. The pre-registration lists
"PsychoPy or MATLAB with Psychtoolbox" as still to be decided, so this choice needs to go into it.

| File | Purpose |
|---|---|
| `plr_config.py` | All parameters. Each value is tagged [KAY], [PREREG] or [OURS] |
| `luminance_calibration.py` | Measures the display and writes `luminance_lut.csv` (cd/m² for each grey level) |
| `plr_task.py` | The experiment (32 trials, about 12 minutes) |
| `plr_stimuli.py`, `plr_lut.py` | Stimulus geometry, trial list and luminance lookup |
| `analyze_plr.py` | Pre-registered preprocessing and PLR scoring from EyeLink `.asc` files |

---

## Part 1: One-time setup on the Display PC

1. **Install the EyeLink Developers Kit** from the SR Research support site (you need a login).
   It includes `pylink`, the `edf2asc` converter, and the PsychoPy example scripts.
2. **Install PsychoPy** (the standalone version). In the Coder shell, run `import pylink`.
   If that fails, install the package `sr-research-pylink` through PsychoPy's plugin/package
   manager (or with `pip install sr-research-pylink` into PsychoPy's Python).
3. **Copy this `plr_task` folder** to the Display PC. Then find `EyeLinkCoreGraphicsPsychoPy.py`
   among the Developers Kit's PsychoPy examples (searching for the file name is easiest) and copy
   it into this folder. The task uses it for calibration graphics.
4. **Set up the network.** Give the Display PC's tracker Ethernet port the static IP `100.1.1.2`
   with mask `255.255.255.0`. The Host PC is `100.1.1.1`, which is already set in `plr_config.py`.
5. **Edit `plr_config.py`.** Set `SCREEN_RES_PX` to the native resolution, and set
   `SCREEN_WIDTH_CM` to the width of the lit image area, measured with a ruler.

## Part 2: Display luminance (do this before any participant, and again if monitor settings change)

Kay et al. specify every luminance in cd/m², so the 8-bit grey levels have to be measured on our display.

1. On the monitor's own menu, turn off dynamic contrast, eco mode, auto-brightness and any
   "picture mode". Fix the brightness and contrast, and write the settings down. This should be
   the same monitor, at the same settings, as the binocular rivalry task.
2. Let the monitor warm up for at least 30 minutes, and darken the room the same way it will be for testing.
3. Run `luminance_calibration.py` and choose **measure**. Hold the meter flat against the screen
   centre, type each reading, and press Enter. Lux readings are converted as lux ÷ π, as in the
   pre-registration.
4. The console then prints the grey level that will be used for each target. **The display must
   reach 117 cd/m² at the top and 1 cd/m² or less at the bottom.** If it doesn't, change the
   brightness setting and measure again.
5. Run it again in **verify** mode and keep `luminance_verify.csv` for the deviation log.

Targets: background 26, rest screen 1, Bright stimuli 117 and 65, Dark stimuli 1 and 9 (cd/m²).
A lux meter is least accurate at 1 and 9 cd/m² (about 3 and 28 lux), and the pre-registration
already notes this. If you can borrow a luminance meter (spot photometer), use it and choose
"cd/m2" in the dialog.

## Part 3: EyeLink Host PC settings (set once and record them)

- Mount: **Desktop** with the chin rest. Eye-to-screen distance is **57 cm**, and camera-to-eye
  distance should be within SR Research's desktop-mount range (roughly 50–70 cm).
- **1000 Hz**, **monocular**, **right eye** (Kay recorded the right eye; the pre-registration only
  says "monocular"). Pupil-CR tracking.
- **Pupil size: Diameter.** The script also sends `pupil_size_diameter = YES`; check the Host's
  Set Options screen to confirm it took effect.
- Pupil tracking algorithm: **Centroid or Ellipse.** The pre-registration doesn't say which. Pick
  one, record it, and use it at both time points.
- Illuminator at its default (75%). Adjust focus and thresholds as usual.

## Part 4: Running a session

1. **Dry run first:** tick "dummy mode" in the start dialog. This runs the full task without the tracker.
2. Turn the room lights off. With the display black, measure ambient light and enter it in the
   dialog (the pre-registration requires it to be recorded for every session).
3. Seat the participant at the chin rest and set up the camera image on the Host PC.
4. Open `plr_task.py` in PsychoPy Coder and click Run. Enter the participant ID, the session
   (pre or post) and the eye.
5. The instructions appear, then calibration. On the Display PC keyboard press **C** to
   calibrate, **V** to validate, and **Esc** to continue. Calibration runs on the 26 cd/m² grey,
   which also gives the participant time to adapt to the background.
6. The task runs 32 trials of about 21 s each. Trial order is randomised independently for each
   session, and the seed is logged. Pressing **Escape** aborts the session, and the EDF is still saved.
7. At the end, the participant answers an on-screen yes/no question about after-images. If they
   answer yes, ask whether it lasted past the black screen into the imagery period. Kay excluded
   only after-images that lasted that long, so write the answer down.
8. Output goes to `data/`: `<id>_<session>_<time>.edf`, `_trials.csv` (conditions and ratings),
   `_session.csv` (settings, achieved luminances and the after-image answer), `_events.csv` (every
   EyeLink message with its PsychoPy time, a backup of the EDF's messages), and a PsychoPy log.
   Every message, what the participant is doing at that point and how it's used in the analysis
   is listed on the "PLR task" sheet of `Trigger_Codebook.xlsx` in the `AphantasiaThesisTasks` folder.

## Part 5: Analysis

```bash
edf2asc -y data/P001_pre_20261025_101500.edf
```
```bash
python analyze_plr.py data/P001_pre_20261025_101500.asc --out results
```
This produces `results/participants.csv`, which holds the PLR score
(`plr_dark_minus_bright`), the per-set-size scores, the perceptual PLR (positive control), the
set-size effect (engagement check), trial exclusions, the `drop_plr_component` flag and gaze
eccentricity. It also produces `trials.csv`, `waveforms.csv` and a Fig. 1B-style plot for each file.
I tested the analysis on simulated EyeLink data. It has not yet been run on a real recording.

---

## Where we differ from Kay et al. (2022)

| | Kay et al. 2022 | Ours | Status |
|---|---|---|---|
| Eye tracker | Pupil Labs glasses, 200 Hz, 3D model in mm | EyeLink 1000 Plus desktop mount, 1000 Hz, arbitrary units | Already disclosed in the pre-registration |
| Track-loss metric | Pupil Labs confidence < 0.6 on > 50% of samples excludes the participant | > 20% missing in the analysis epoch excludes the trial; > 30% of trials lost drops the component | Already disclosed |
| Blinks | Cubic spline interpolation | Linear interpolation for gaps under 100 ms | **Not marked as a deviation in the pre-registration** |
| Smoothing | Hanning-window moving average | 50 ms moving average, downsampled to 100 Hz | **Not marked as a deviation** |
| Trial exclusion when baseline is outside 2–8 mm | Yes | Not possible in arbitrary units | **Pre-registration doesn't mention it.** Add it, or record an artificial pupil of known size to convert units to mm |
| Presentation software | MATLAB + Psychtoolbox | PsychoPy | Software choice still has to be filled into the pre-registration |
| Monitor | Dell U2419H, 60 Hz, measured with a chroma meter | Our LCD, measured with a lux meter | Luminance targets are the same; the measurement is approximate |

Timing, luminances, stimulus sizes, the 32-trial design, the beep cue, the 1–4 vividness rating,
the baseline window, the imagery window (15–20 s), the absence of catch trials, and the after-image
exclusion all match both sources.

## Pre-registration issues to fix before registering

1. **Blink rule conflict.** The Field 11 pupillometry section says gaps longer than 100 ms "mark the
   trial for exclusion". The Analysis Plan instead excludes trials with more than 20% track loss.
   Ordinary blinks last about 100–400 ms, and each trial lasts about 20 s, so the Field 11 rule
   would exclude nearly every trial. The code uses the Analysis Plan rule; set
   `LONG_GAP_EXCLUDES_TRIAL` to switch rules. I'd suggest revising Field 11: interpolate blinks up
   to a stated maximum (for example 500 ms), leave longer gaps as missing, and keep the 20% rule.
2. **No padding around blinks.** EyeLink pupil values are distorted for a short time before and
   after each detected blink. Padding of 50–100 ms is common. `BLINK_PAD_MS` is 0 for now; choose
   a value and state it.
3. **Track-loss epoch isn't defined.** The code uses the baseline window plus the imagery window.
4. **Pupil measure isn't defined.** "Arbitrary units as recorded" leaves open whether it's area or
   diameter, and a dark-minus-bright difference in area scales differently. The code records
   diameter, which is closer to Kay's mm diameter.
5. **How set sizes are combined isn't defined.** Kay reported Set-Size-One and Set-Size-Four
   separately. The pre-registration gives a single dark-minus-bright score. The code outputs the
   trial-pooled score, both per-set-size scores, and their mean. Name the primary one.
6. **The Set-Size-Four stimuli aren't all unique.** I took the four-triangle layout from Kay's
   Fig. 1A: two tip-to-tip pairs, offset diagonally, with a bounding box of 18.9° × 10.8° that
   matches the text. That layout looks the same after a 180° rotation, so for Set-Size-Four the
   0°/180° stimuli are identical, as are the 90°/270° stimuli. That leaves 24 distinct images, not
   32, which weakens the pre-registration's claim that every trial shows a new stimulus. The best
   fix is to ask R. Keogh (the corresponding author) for the original stimulus files or MATLAB
   code. Otherwise, disclose it.
7. **Gaze position changes measured pupil size** with a desktop tracker. The pre-registration
   doesn't mention this. Kay checked eccentricity. The code reports mean gaze eccentricity during
   imagery for each trial and participant, so the same check is possible.
8. **Which eye** isn't stated. The code uses the right eye, following Kay.
9. A minor point: Kay's Methods says pupil-difference scores are Bright minus Dark, but their
   Results and figures use Dark minus Bright. The pre-registration correctly uses Dark minus Bright.

## Details neither source specifies (our choices, all in `plr_config.py`)

- Fixation cross: 0.6° across, 0.08° lines, at 117 cd/m².
- Beeps: 1000 Hz, 100 ms each, 200 ms onset to onset, with the first at 15.0 s.
- Set-Size-Four gap between triangle tips: 1.15°, estimated from Fig. 1A.
- Rating screen text in dark grey (9 cd/m²). Only the endpoints 1 and 4 are labelled, as in Kay.
- No practice trials. Set `N_PRACTICE` above 0 to add some; they use a mid-grey circle so none of
  the 32 stimuli is shown in advance.
- No fixed gap between trials. The next trial starts about 0.2 s after the rating, on the same
  grey screen.
- Calibration: HV9, with a black target on the 26 cd/m² background.
