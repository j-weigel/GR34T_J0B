# EEG imagery probe task: EGI Net Station

This implements the "Imagery probe task specification (EEG)" in the NF Aphantasia
pre-registration (v37). The task was designed for this study and does not replicate a
published paradigm. It's written in PsychoPy (Coder), and sends
event markers to Net Station with EGI's `egi-pynetstation` package. 

| File | Purpose |
|---|---|
| `imagery_probe_task.py` | The EEG block: optional resting state (8 + 8 min), then the imagery probe task (about 12 min) |
| `netstation_marker_test.py` | Sends every marker code with its attributes, so you can check they arrive in Net Station |
| `EEG_Stimuli/Stimuli Final-Final EEG Stimuli.csv` | Forms A and B (frozen after the norm check), read by the task |

---

## Part 1: One-time setup

1. **Check the Net Station version and amplifier.** `egi-pynetstation` (v2.x) syncs its clock
   to the amplifier by NTP, so it needs **Net Station 5** with an amplifier that runs an NTP
   server (NA400-series). It does not support the older "simple" clock. If the lab
   is on Net Station 4 or an NA300, stop and talk to John: the marker class will need the
   older ECI package instead.
2. **Install PsychoPy** (the standalone version) on the stimulus computer. Then install the marker
   package into PsychoPy's Python. It needs Python 3.9 or newer. Version 2.1.0 is in
   `packages/` and has no dependencies, so it installs without internet. From the
   `EEG Task` folder, run (on Windows; on a Mac use `/Applications/PsychoPy.app/Contents/MacOS/python`):

   ```
   "C:\Program Files\PsychoPy\python.exe" -m pip install --no-index --find-links packages egi-pynetstation
   ```

   With internet, PsychoPy's Tools → Plugins/Packages Manager → Packages, or
   `pip install egi-pynetstation`, also works. Check it in Coder's Shell with
   `import egi_pynetstation; print(egi_pynetstation.__version__)`. The scripts also run
   with version 1.x (from the lab's older EEG tasks), but 1.x has no clock-drift correction
   and no session summary.
3. **Set up the network.** Connect the stimulus computer to the Net Station acquisition computer with
   Ethernet and give it a static IP on the same subnet. EGI's defaults are already set in
   `CONFIG` in `imagery_probe_task.py`: Net Station `10.10.10.42`, ECI port `55513`, amplifier
   NTP server `10.10.10.51`. **Check all three against the lab's setup** and edit them if they differ.
4. **Check the clocks** (2.x only). In PsychoPy's Python, run `python -m egi_pynetstation.check_clocks`.
5. **Test the markers.** Open a session in Net Station Acquisition without recording, then run
   `netstation_marker_test.py`. It starts a recording, sends the 20 codes (`STRT` at the
   recording start, then one per second), and prints a clock summary (`ok: True` is what you want). Check in Net Station that every code
   arrived with its attributes.
6. **Measure marker-to-display latency** (required by the pre-registration). Tape a
   photodiode (EGI's AV tester, or a photocell into the amp's DIN input) to a corner of the
   display and run `example5_psychopy_photocell_drift.py` from the egi-pynetstation repository
   on the stimulus computer, with the display at the task's settings. The offset is the gap
   between each software event and its DIN. Record it in the reproducibility archive; **do not**
   correct the data for it.
7. **Fix the display.** Use the same monitor, viewing distance and room lighting at both visits,
   with the monitor's dynamic contrast, eco mode, and auto-brightness turned off, as for the
   other tasks.

## Part 2: Running a session

1. Apply the net and check impedances in Net Station (below 50 kΩ). **Don't start the
   recording in Net Station** (paused is fine): the script starts it and marks the start with `STRT`, so the resting state and the task are
   one continuous recording, as the pre-registration requires.
2. Run `imagery_probe_task.py` and fill in the dialog:
   - **participant**: the participant ID
   - **visit**: `pre` or `post`
   - **form**: `A` or `B`, taken from the pre-generated form-order sequence (block size 4) made by the
     randomization script. The script warns you if this form was already used at this
     participant's other visit, or if this visit already has data.
   - **resting state first**: leave this ticked. It runs 8 min eyes open (fixation cross), then
     8 min eyes closed, ended by a tone. Untick it only if the resting state is recorded another way.
   - **sync**: `Y` sends markers. `N` writes the local logs only.
   - **test run**: windowed, with 20 s resting blocks and 5 trials per block. Never use it for real data.
3. Press SPACE on the experimenter screen to start the recording. The participant then presses SPACE
   to start each part.
4. ESC quits at any time. It sends `ABRT`, stops the recording, and closes the files.
5. **J jumps ahead** (experimenter only) to the next part of the session:
   eyes-open rest → eyes-closed rest → block 1 → block 2 → end. Jumping from eyes-closed rest passes over the
   practice and goes straight to block 1. A J during the practice also goes to block 1. Each jump
   sends a `SKIP` marker with the part it left (attribute `stge`). A rest period that is cut short still gets
   its end marker (`REOE`/`RECE`), and the tone still plays at the end of eyes-closed rest. A trial cut short
   is logged with `skipped` = 1 in `*_trials.csv`. Its markers stop where it was cut, so check
   for `SKIP` before segmenting. In a real session, a stray J loses the rest of that part.

## Task structure (from the pre-registration unless marked)

- 3 practice trials (imagery "a green pear", Rest, imagery "a wooden spoon"). These are not marked
  as trials: only `PRAC` marks where they start.
- 2 blocks of 15, with a participant-paced break between them. Each block is three groups of five trials, each
  group having 4 imagery trials and 1 Rest trial at a random position. Two Rest trials never come in a row. That gives 12 imagery + 3
  Rest trials per block, 24 + 6 in all. The 24 items of the form are shuffled for each participant and visit.
- Trial timing, counted in screen frames from the cue (0 s):

| Time | Screen | Marker |
|---|---|---|
| jitter 1.0–1.5 s before BL | fixation cross | |
| −2.0 s | fixation cross (baseline) | `BL__` |
| 0 s | cue phrase, or "Rest", for 1.5 s | `CUE_` |
| +1.5 s | fixation cross | |
| +2, +3, … +8 s | fixation cross | `W1__` … `W7__` |
| +10 s | tone, then the rating screen (imagery) or a blank grey screen (Rest) for 3 s | `END_` |
| key press | the chosen number is boxed, and the screen stays until the 3 s are up | `RATE` |

Each trial lasts 16.0–16.5 s, so the 30 trials take about 8.1 min.

### Markers

Net Station event codes must be exactly 4 characters, so the pre-registered names are padded
with `_`. Every trial marker carries these attributes: `ttyp` (`img`/`rest`), `form`, `item` (the
phrase), `itm#` (row in the stimulus file, 0 = Rest), `trl#` (1–30), and `blk#`. `RATE` also carries
`resp` (1–4) and `rt__` (in s, from the tone). Other codes: `REO_`/`REOE` mark the start and end of
eyes-open rest, `REC_`/`RECE` the start and end of eyes-closed rest, plus `STRT` (recording start), `SKIP` (J pressed),
`PRAC`, `BLK_`, `BRK_`, `TEND`, and `ABRT`. Each event's description field holds a readable
name (for example, `Baseline` or `ImageryWindow3`) and its label holds the item phrase.

In BrainVision Analyzer, segment on `BL__` and `W1__`–`W7__` (2 s each), and separate imagery
from Rest trials with `ttyp`. Confirm during the setup test that the attributes come through
the MFF import (open item #5).

### Output (in `data/`)

- `*_trials.csv`: one row per trial. It holds the item, the jitter, the onsets of BL, CUE and END
  on the PsychoPy clock, `cue_to_end_s` (should be 10.0), vividness, rating RT, and dropped frames.
- `*_markers.csv`: every marker as sent, with its PsychoPy and wall-clock time.
- `*_info.txt`: the dialog values, the random seed, the measured frame rate, and the audio library.
- `*_netstation_summary.txt`: egi-pynetstation's clock and health report for the session.

Timing is counted in frames, so a dropped frame delays everything after it in that
trial by one frame. Each marker is still sent on the flip it belongs to. Check the
`dropped_frames` column. On the lab computer, running fullscreen, it should be 0.

## Unspecified details ([OURS] in the code)

These are not in the pre-registration. Each should be confirmed or logged:

- The order of the practice trials (imagery, Rest, imagery).
- Text and fixation-cross color (white), font (Arial), and sizes. The background is PsychoPy's
  mid-grey, which is uncalibrated. The pre-registration only asks for the same background
  luminance at both visits, so record it with the photometer.
- The tone: 1000 Hz, 150 ms. The rating screen layout: only points 1 and 4 have labels, the anchors from
  Keogh & Pearson (2018).
- On Rest trials, the 3 s "blank interval" is a plain grey screen with no fixation cross.
- The order rule. The pre-registration's "no more than two consecutive trials of the same type"
  cannot be met with 12 imagery and 3 Rest trials per block. The script uses groups of 4 imagery + 1 Rest
  with no two Rest trials in a row, which can produce up to 8 imagery trials in a row. The
  sentence in the pre-registration needs to be changed to match.
- The resting-state screens and instructions (fixation cross with eyes open, blank screen with eyes
  closed, a tone at the end).
