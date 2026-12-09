"""Luminance lookup table: measured cd/m^2 per 8-bit grey level -> grey level per target."""
import csv
import numpy as np

# Dips smaller than this (cd/m^2; about 0.8 lux) between neighbouring levels are
# treated as meter noise at the dark end. Larger dips mean a bad reading.
NOISE_CD = 0.25


def _pool_adjacent_violators(y):
    """Least-squares non-decreasing fit (isotonic regression) for small noisy dips."""
    blocks = [[v, 1] for v in y]  # [mean, count]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            m0, n0 = blocks[i]
            m1, n1 = blocks.pop(i + 1)
            blocks[i] = [(m0 * n0 + m1 * n1) / (n0 + n1), n0 + n1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[m] * n for m, n in blocks])


def load_lut(path):
    levels, lums = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:  # utf-8-sig: tolerate Excel's BOM
        for row in csv.DictReader(f):
            levels.append(float(row["level"]))
            lums.append(float(row["cd_m2"]))
    order = np.argsort(levels)
    levels, lums = np.asarray(levels)[order], np.asarray(lums)[order]

    drops = np.flatnonzero(np.diff(lums) < 0)
    big = [i for i in drops if lums[i] - lums[i + 1] > NOISE_CD]
    if big:
        bad = ", ".join(f"level {levels[i]:g} ({lums[i]:.2f}) > level {levels[i + 1]:g} ({lums[i + 1]:.2f})"
                        for i in big)
        raise ValueError(f"{path}: luminance falls as grey level rises: {bad} cd/m^2. "
                         "Re-measure those levels.")
    if len(drops):
        lums = _pool_adjacent_violators(lums)

    # Merge levels that end up with equal luminance so the inverse lookup is well defined
    uniq, idx = np.unique(lums, return_inverse=True)
    levels = np.array([levels[idx == k].mean() for k in range(len(uniq))])
    return levels, uniq


def level_for(target_cd, levels, lums):
    """Nearest 8-bit level for a target luminance, and the luminance it actually gives."""
    if not lums[0] <= target_cd <= lums[-1]:
        raise ValueError(
            f"Target {target_cd} cd/m^2 is outside the display's measured range "
            f"{lums[0]:.2f}-{lums[-1]:.2f} cd/m^2. Adjust monitor brightness and re-measure."
        )
    exact = np.interp(target_cd, lums, levels)
    level = int(round(exact))
    return level, float(np.interp(level, levels, lums))


def level_to_rgb(level):
    """8-bit grey level -> PsychoPy 'rgb' colour space (-1..1)."""
    v = level / 127.5 - 1.0
    return (v, v, v)
