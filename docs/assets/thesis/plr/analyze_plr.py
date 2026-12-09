"""
Pre-registered preprocessing and scoring for the imagery PLR task.

Usage:
    edf2asc -y data/P001_pre_20261025_101500.edf        (SR Research tool, Developers Kit)
    python analyze_plr.py data/P001_pre_20261025_101500.asc [more .asc files] --out results

Pipeline (pre-registration, Field 11 "Pupillometry" and Analysis Plan exclusions):
  1. Missing samples = pupil 0/absent, plus samples inside EyeLink parser blinks
     (optionally padded by BLINK_PAD_MS).
  2. Track loss per trial = proportion of missing samples in the analysis epoch
     (baseline window + imagery window), computed before interpolation.
  3. Gaps shorter than INTERP_MAX_GAP_MS are linearly interpolated; longer gaps stay missing.
  4. 50 ms centred moving average, then 100 Hz (10-sample bin means).
  5. Baseline = mean of the 0.5 s before STIM_ONSET. Imagery = mean of the 5 s from
     BEEP1_ONSET. Perception = mean of the 5 s from STIM_ONSET (positive control).
     Each is baseline-subtracted.
  6. Trials with track loss > 20% are excluded; participants losing > 30% of trials
     are flagged for dropping the PLR component.
  7. PLR = mean(imagined dark) - mean(imagined bright); higher = stronger imagery PLR.

Outputs (in --out): trials.csv, participants.csv, waveforms.csv, and plots if
matplotlib is installed.
"""
import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd

import plr_config as cfg

TRIAL_VARS = ("brightness", "stim_lum", "set_size", "orientation", "vividness", "practice")


# ---------------------------------------------------------------------------
# ASC parsing
# ---------------------------------------------------------------------------
def parse_asc(path):
    """Return session messages and a list of trials, each with samples, blinks, events, vars."""
    trials, session, cur = [], {}, None
    sample_re = re.compile(r"^(\d+)\s")
    with open(path, errors="replace") as f:
        for line in f:
            m = sample_re.match(line)
            if m:
                if cur is not None:
                    parts = line.split()
                    t = int(parts[0])
                    x = float(parts[1]) if parts[1] != "." else np.nan
                    y = float(parts[2]) if parts[2] != "." else np.nan
                    p = float(parts[3]) if parts[3] != "." else 0.0
                    cur["samples"].append((t, x, y, p))
                continue
            if line.startswith("MSG"):
                _, t, *rest = line.split(maxsplit=2)
                t, text = int(t), (rest[0].strip() if rest else "")
                if text.startswith("TRIALID"):
                    cur = {"id": text.split()[1], "samples": [], "blinks": [], "events": {}, "vars": {}}
                elif cur is None:
                    key = text.split()[0]
                    session.setdefault(key, []).append(text)
                elif text.startswith("!V TRIAL_VAR"):
                    _, _, name, *val = text.split()
                    cur["vars"][name] = " ".join(val)
                elif text.startswith("TRIAL_RESULT"):
                    trials.append(cur)
                    cur = None
                else:
                    cur["events"].setdefault(text.split()[0], t)
                    if text.startswith("RESPONSE"):
                        cur["vars"].setdefault("vividness", text.split()[1])
            elif line.startswith("EBLINK") and cur is not None:
                parts = line.split()
                cur["blinks"].append((int(parts[2]), int(parts[3])))
    for tr in trials:
        tr["samples"] = np.asarray(tr["samples"], float).reshape(-1, 4)
    return session, trials


# ---------------------------------------------------------------------------
# Signal processing
# ---------------------------------------------------------------------------
def runs(mask):
    """(start, stop) index pairs of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def preprocess(tr, ms_per_sample):
    t, x, y, p = tr["samples"].T
    missing = ~(p > 0)
    for start, end in tr["blinks"]:
        missing |= (t >= start - cfg.BLINK_PAD_MS) & (t <= end + cfg.BLINK_PAD_MS)
    clean = np.where(missing, np.nan, p)

    long_gaps = 0
    for a, b in runs(missing):
        gap_ms = (b - a) * ms_per_sample
        if gap_ms < cfg.INTERP_MAX_GAP_MS and a > 0 and b < len(clean):
            clean[a:b] = np.interp(t[a:b], [t[a - 1], t[b]], [clean[a - 1], clean[b]])
        else:
            long_gaps += 1

    win = max(1, int(round(cfg.SMOOTH_MS / ms_per_sample)))
    smooth = pd.Series(clean).rolling(win, center=True, min_periods=win // 2 + 1).mean().to_numpy()

    step = max(1, int(round(1000 / cfg.DOWNSAMPLE_HZ / ms_per_sample)))
    n = len(smooth) // step
    ds_t = t[: n * step].reshape(n, step)[:, 0]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-missing bins -> NaN is intended
        ds_p = np.nanmean(smooth[: n * step].reshape(n, step), axis=1)
        ds_x = np.nanmean(x[: n * step].reshape(n, step), axis=1)
        ds_y = np.nanmean(y[: n * step].reshape(n, step), axis=1)
    return {"t": t, "missing": missing, "ds_t": ds_t, "ds_p": ds_p, "ds_x": ds_x, "ds_y": ds_y,
            "long_gaps": long_gaps}


def window_mask(times, start, dur_ms):
    return (times >= start) & (times < start + dur_ms)


def pix_to_deg(px):
    cm = px * cfg.SCREEN_WIDTH_CM / cfg.SCREEN_RES_PX[0]
    return np.degrees(cm / cfg.VIEW_DIST_CM)


def score_trial(tr, ms_per_sample, centre):
    ev = tr["events"]
    if "STIM_ONSET" not in ev or "BEEP1_ONSET" not in ev:
        return None
    pp = preprocess(tr, ms_per_sample)
    stim, beep = ev["STIM_ONSET"], ev["BEEP1_ONSET"]
    base_ms, img_ms, perc_ms = (1000 * cfg.BASELINE_WINDOW_S, 1000 * cfg.IMAGERY_WINDOW_S,
                                1000 * cfg.PERCEPTION_WINDOW_S)

    raw_base = window_mask(pp["t"], stim - base_ms, base_ms)
    raw_img = window_mask(pp["t"], beep, img_ms)
    epoch = raw_base | raw_img
    track_loss = float(pp["missing"][epoch].mean()) if epoch.any() else 1.0
    long_gaps_epoch = sum(1 for a, b in runs(pp["missing"] & epoch)
                          if (b - a) * ms_per_sample >= cfg.INTERP_MAX_GAP_MS)

    ds_t, ds_p = pp["ds_t"], pp["ds_p"]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        baseline = np.nanmean(ds_p[window_mask(ds_t, stim - base_ms, base_ms)])
        imagery = np.nanmean(ds_p[window_mask(ds_t, beep, img_ms)])
        perception = np.nanmean(ds_p[window_mask(ds_t, stim, perc_ms)])
        img = window_mask(ds_t, beep, img_ms)
        ecc = np.nanmean(np.hypot(pix_to_deg(pp["ds_x"][img] - centre[0]),
                                  pix_to_deg(pp["ds_y"][img] - centre[1])))

    excluded = track_loss > cfg.MAX_TRIAL_TRACK_LOSS or np.isnan(baseline) or np.isnan(imagery)
    if cfg.LONG_GAP_EXCLUDES_TRIAL and long_gaps_epoch:
        excluded = True
    v = tr["vars"]
    row = {"trial": tr["id"], **{k: v.get(k) for k in TRIAL_VARS},
           "baseline": baseline, "imagery_raw": imagery, "perception_raw": perception,
           "imagery_bc": imagery - baseline, "perception_bc": perception - baseline,
           "track_loss_epoch": round(track_loss, 4), "long_gaps_epoch": long_gaps_epoch,
           "imagery_gaze_ecc_deg": ecc, "excluded": bool(excluded)}
    wave = pd.DataFrame({"trial": tr["id"], "time_s": (ds_t - ev["BASELINE_ONSET"]) / 1000,
                         "pupil_bc": ds_p - baseline})
    return row, wave


# ---------------------------------------------------------------------------
# Participant-level scores
# ---------------------------------------------------------------------------
def summarise(trials):
    ok = trials[~trials["excluded"]]
    out = {"n_trials": len(trials), "n_excluded": int(trials["excluded"].sum()),
           "prop_excluded": trials["excluded"].mean()}
    out["drop_plr_component"] = out["prop_excluded"] > cfg.MAX_PARTICIPANT_TRIAL_LOSS

    def diff(df, col):
        d = df[df.brightness == "dark"][col].mean()
        b = df[df.brightness == "bright"][col].mean()
        return d - b

    out["plr_dark_minus_bright"] = diff(ok, "imagery_bc")
    for ss in (1, 4):
        out[f"plr_ss{ss}"] = diff(ok[ok.set_size == ss], "imagery_bc")
    out["plr_mean_of_setsizes"] = np.nanmean([out["plr_ss1"], out["plr_ss4"]])
    out["perceptual_plr_dark_minus_bright"] = diff(ok, "perception_bc")
    out["setsize_effect_imagery_4_minus_1"] = (ok[ok.set_size == 4].imagery_bc.mean()
                                               - ok[ok.set_size == 1].imagery_bc.mean())
    out["mean_vividness"] = pd.to_numeric(trials.vividness, errors="coerce").mean()
    out["mean_imagery_gaze_ecc_deg"] = ok.imagery_gaze_ecc_deg.mean()
    for b in ("bright", "dark"):
        for ss in (1, 4):
            sel = ok[(ok.brightness == b) & (ok.set_size == ss)]
            out[f"n_{b}_ss{ss}"] = len(sel)
    return out


def plot(waves, trials, label, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    keep = trials.loc[~trials.excluded, ["trial", "brightness"]]
    w = waves.merge(keep, on="trial")
    w["time_s"] = w.time_s.round(2)
    fig, ax = plt.subplots(figsize=(9, 4))
    for b, colour in (("bright", "#d9534f"), ("dark", "#4a6fa5")):
        g = w[w.brightness == b].groupby("time_s").pupil_bc
        m, se = g.mean(), g.sem()
        ax.plot(m.index, m, color=colour, label=b)
        ax.fill_between(m.index, m - se, m + se, color=colour, alpha=0.25, linewidth=0)
    for x in (1, 6, 14, 15, 20):
        ax.axvline(x, color="0.6", linestyle=":", linewidth=1)
    ax.set_xlim(0, 21)
    ax.set_xlabel("Time from baseline onset (s)")
    ax.set_ylabel("Pupil change from baseline (EyeLink units)")
    ax.set_title(f"{label}: perception 1-6 s, rest 6-14 s, imagery 15-20 s")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{label}_waveform.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asc", nargs="+")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_trials, all_waves, people = [], [], []
    for path in args.asc:
        label = os.path.splitext(os.path.basename(path))[0]
        session, trials = parse_asc(path)
        coords = session.get("DISPLAY_COORDS", ["DISPLAY_COORDS 0 0 1919 1079"])[0].split()[1:]
        centre = ((float(coords[0]) + float(coords[2])) / 2, (float(coords[1]) + float(coords[3])) / 2)
        main_trials = [t for t in trials if t["vars"].get("practice") not in ("1",)]
        if not main_trials:
            print(f"{label}: no trials found")
            continue
        ts = main_trials[0]["samples"][:, 0]
        ms_per_sample = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0

        rows, waves = [], []
        for tr in main_trials:
            scored = score_trial(tr, ms_per_sample, centre)
            if scored:
                rows.append(scored[0])
                waves.append(scored[1])
        trials_df = pd.DataFrame(rows)
        trials_df["set_size"] = pd.to_numeric(trials_df.set_size)
        waves_df = pd.concat(waves)
        summary = {"file": label, **summarise(trials_df),
                   "afterimage_report": " ".join(session.get("AFTERIMAGE_REPORT", ["?"])).split()[-1],
                   "sample_rate_hz": round(1000 / ms_per_sample)}
        people.append(summary)
        all_trials.append(trials_df.assign(file=label))
        all_waves.append(waves_df.assign(file=label))
        plot(waves_df, trials_df, label, args.out)
        print(f"{label}: PLR (dark - bright) = {summary['plr_dark_minus_bright']:.3f}; "
              f"excluded {summary['n_excluded']}/{summary['n_trials']} trials; "
              f"after-image report: {summary['afterimage_report']}")

    pd.concat(all_trials).to_csv(os.path.join(args.out, "trials.csv"), index=False)
    pd.concat(all_waves).to_csv(os.path.join(args.out, "waveforms.csv"), index=False)
    pd.DataFrame(people).to_csv(os.path.join(args.out, "participants.csv"), index=False)


if __name__ == "__main__":
    main()
