"""Stimulus geometry and trial list. Pure numpy, so it can be checked without PsychoPy."""
import math
import random

import numpy as np

import plr_config as cfg


def deg_to_pix(deg):
    """Visual angle -> pixels, linear scaling (at 57 cm, 1 deg ~ 1 cm, as Kay specified
    sizes in cm). Linear scaling keeps the triangles exactly equilateral on screen."""
    cm = deg * cfg.VIEW_DIST_CM * math.pi / 180
    return cm * cfg.SCREEN_RES_PX[0] / cfg.SCREEN_WIDTH_CM


def _triangle_right(base_x, top_y, side):
    """Equilateral triangle pointing right, vertical base at base_x (y-down coordinates)."""
    h = side * math.sqrt(3) / 2
    return [(base_x, top_y), (base_x, top_y + side), (base_x + h, top_y + side / 2)]


def _triangle_left(base_x, top_y, side):
    h = side * math.sqrt(3) / 2
    return [(base_x, top_y), (base_x, top_y + side), (base_x - h, top_y + side / 2)]


def polygons_deg(set_size, orientation):
    """List of triangles (each 3 x 2 array, degrees, y up, centred on the bounding box)."""
    if set_size == 1:
        s = cfg.SS1_SIDE_DEG
        h = s * math.sqrt(3) / 2
        tris = [[(-s / 2, -h / 2), (s / 2, -h / 2), (0, h / 2)]]  # apex up, y up already
        tris = [np.asarray(t, float) for t in tris]
    else:
        s = cfg.SS4_SIDE_DEG
        h = s * math.sqrt(3) / 2
        g = cfg.SS4_TIP_GAP_DEG
        width, height = cfg.SS4_EXTENT_DEG
        dx, dy = width - (2 * h + g), height - s
        bowtie = [_triangle_right(0, 0, s), _triangle_left(2 * h + g, 0, s)]
        lower = [[(x + dx, y + dy) for x, y in t] for t in bowtie]
        tris = [np.asarray(t, float) for t in bowtie + lower]
        tris = [t * [1, -1] + [-width / 2, height / 2] for t in tris]  # y-down -> y-up, centre
    th = -math.radians(orientation)  # clockwise
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return [t @ rot.T for t in tris]


def polygons_pix(set_size, orientation):
    return [deg_to_pix(t) for t in polygons_deg(set_size, orientation)]


def make_trials(rng=None):
    """32 unique stimuli: 2 brightness x 2 luminance levels x 2 set sizes x 4 orientations."""
    rng = rng or random.Random()
    trials = []
    for brightness, lums in (("bright", cfg.LUM_BRIGHT), ("dark", cfg.LUM_DARK)):
        for lum in lums:
            for set_size in (1, 4):
                for ori in cfg.ORIENTATIONS:
                    trials.append({"brightness": brightness, "stim_lum": lum,
                                   "set_size": set_size, "orientation": ori})
    rng.shuffle(trials)
    return trials
