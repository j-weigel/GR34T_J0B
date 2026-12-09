# Binocular Rivalry Priming (BRP) Task

A PsychoPy task that measures how much mental imagery primes binocular rivalry (Pearson et al., 2008). The
eye-dominance calibration and the priming score follow Monzel et al. (2025). Participants wear red/green
anaglyph glasses: the GREEN lens goes over the LEFT eye and the RED lens over the RIGHT eye.

## Files

| File | What it is |
|---|---|
| `BRP_Aphantasia.py` | The task (PsychoPy Coder script) |
| `run_experiment.sh` | Runs the task with PsychoPy's bundled Python |
| `data/` | Output files, one set per participant |
| `BRP_Aphantasia.backup-2026-10-28.py` | Version before the manual brightness phase and trigger codes were removed |

## Running it

```bash
./run_experiment.sh            # real run, fullscreen
./run_experiment.sh --pilot    # windowed, participant ID "pilot"
./run_experiment.sh --test     # windowed, shortened timings, all responses simulated (never for real participants)
./run_experiment.sh --selftest # no window; checks the calibration and scoring logic and prints a log
```

Press ESC at any time to quit; the data recorded so far is saved.

## Task flow

1. **Instructions**
2. **Eye-dominance calibration** (Monzel et al., 2025, Supplemental Material). This balances the two eyes so
   neither grating dominates by default.
   - A single grating is shown at full contrast for 7 s (red on the first trial).
   - The red/green rivalry patch flashes for 0.75 s, and the participant reports which was more dominant.
   - A 3 s blank follows.
   - The next adapter is whichever grating was reported. If the adapted grating still won, the other grating's
     contrast goes up 10%.
   - Calibration stops after at least 10 non-mixed trials once more than 80% of the last 10 non-mixed trials
     were switches. The cap is 60 trials, after which `calib_failed` is set to True.
   - Both gratings start at 5.5 cd/m² mean luminance (11 cd/m² peak, as in Pearson et al., 2011).
3. **Practice round:** 9 trials (4 R, 4 G, 1 mock)
4. **Rounds 1 and 2:** 48 trials each (21 R, 21 G, 6 mock), with a break screen between them

Each trial runs in this order:
- A cue letter (R or G) for 0.75 s.
- The participant imagines the cued grating for 6 s.
- The rivalry patch flashes for 0.75 s.
- The participant reports what they saw.

Mock trials show a split patch (half red, half green, the same image to both eyes). The correct report on a mock
trial is "mixed".

**Response keys:** F = green vertical, J = red horizontal, SPACE = mixed

## Output (`data/`)

- `<participant>_BRP_Aphantasia_<date>.csv`: one row per screen or trial
  - `eyeCalib.*` columns: calibration trials
  - `round`, `cueColour`, `response.*`: main trials
- `..._summary.csv`: one row per participant
  - `roomLux`, the lux meter reading entered at the start
  - the calibration result: `final_red_contrast`, `final_green_contrast`, `n_calib_trials`, `calib_failed`
  - `priming_score`, with the counts behind it (`n_RR`, `n_RG`, `n_RM`, `n_GR`, `n_GG`, `n_GM`)
  - `mock_bias_score` and `mock_bias_flag`, which are quality checks only
- `.log` / `.psydat`: PsychoPy's own log and data object

**Priming score** (the improved formula from Monzel et al., 2025), computed from the real rounds only, with
practice and mock trials excluded:

    priming_score = (n_RR + n_GG + 0.5*n_RM + 0.5*n_GM) / (n_RR + n_GG + n_RG + n_GR + n_RM + n_GM)

0.5 = no priming. Mixed trials are kept, and no one is excluded for having many of them.

## Settings

The settings are at the top of `BRP_Aphantasia.py`:
- display and colours: `displayWhiteLuminance`, `redXY`, `greenXY`, `startLuminance`
- eye-dominance calibration: `adapterDuration`, `STEP`, `SWITCH_THRESHOLD`, `MAX_TRIALS`, …

Trial counts, timings and the Gabor size are set at the start of `run()`. Settings marked "NOT specified in
paper" are our own choices.

## Before running participants

- [ ] **Screen height:** measure the visible screen area with a ruler and set `screenHeightCm` (it sets the
      stimulus size in degrees). Check the participant sits 57 cm from the screen.
- [ ] **Screen white luminance:** set `displayWhiteLuminance`, the cd/m² of full white. This needs a
      photometer or colorimeter; the lux meter cannot measure it (see below). Until then the value is a
      placeholder (100), so the cd/m² and CIE values are nominal.
- [ ] **Glasses:** close each eye in turn while the rivalry patch is shown. The left (green-lens) eye should see
      only the vertical grating and the right (red-lens) eye only the horizontal one. Visible ghosting of the
      other grating means the lenses don't match the screen colours.
- [ ] **Keyboard permission:** on a Mac, PsychoPy needs Input Monitoring permission
      (System Settings → Privacy & Security), or key presses won't register.
- [ ] **Room lighting:** see below.

## Lux meter

Room light interferes with imagery (Sherwood & Pearson, 2010), and the Pearson studies ran in a darkened room.
In this task the lux meter measures **room lighting**, so it can be kept the same for every participant:

1. Set the room up as it will be for testing: lights off or dimmed, door closed, blinds down.
2. Place the meter where the participant's eyes will be, facing the screen. Measure with the task showing its
   black background, either the blank screen between trials or `--pilot` mode.
3. Enter the reading in the **roomLux** box of the startup dialog. The task won't start until it is a number,
   and it is saved in both the main data file and `_summary.csv`. (`--test` skips the dialog, so it is blank there.)
4. Keep the reading as low as practical and the same across sessions. Neither paper gives a target value, so
   consistency is what matters. If a reading is noticeably higher than usual, find and remove the light source
   before starting.

What the lux meter can't do: it measures illuminance (light falling *on* the sensor), not the luminance
(cd/m²) or colour of the screen, so it can't supply `displayWhiteLuminance` or confirm the CIE colours.
That needs a photometer, colorimeter or spectroradiometer.

## References

- Monzel, M., Scholz, C. O., … Reuter, M. (2025). Why indecisive trials matter: Improving the binocular rivalry
  imagery priming score for the assessment of aphantasia. *Behavior Research Methods, 57*, 248.
- Pearson, J., Clifford, C. W. G., & Tong, F. (2008). The functional impact of mental imagery on conscious
  perception. *Current Biology, 18*(13), 982–986.
- Pearson, J., Rademaker, R. L., & Tong, F. (2011). Evaluating the mind's eye: The metacognition of visual
  imagery. *Psychological Science, 22*(12), 1535–1542.
- Sherwood, R., & Pearson, J. (2010). Closing the mind's eye: Incoming luminance signals disrupt visual
  imagery. *PLoS ONE, 5*(12), e15217.
