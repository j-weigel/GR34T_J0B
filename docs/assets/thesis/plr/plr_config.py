"""
Shared parameters for the imagery pupillary light response (PLR) task.

Everything a lab member might need to change lives here. Values marked
[KAY] come from Kay, Keogh, Andrillon & Pearson (2022, eLife 11:e72484);
values marked [PREREG] come from the NF Aphantasia pre-registration (v37);
values marked [OURS] are not specified by either source and are our choice
(each is listed in README.md under "Unspecified details").
"""

# ---------------------------------------------------------------------------
# Display geometry -- MEASURE THESE on the lab display
# ---------------------------------------------------------------------------
SCREEN_RES_PX = (1920, 1080)      # [OURS] set to the display's native resolution
SCREEN_WIDTH_CM = 53.1            # [OURS] visible image width; Dell U2419H = 52.7 cm. MEASURE.
VIEW_DIST_CM = 57.0               # [KAY][PREREG] eye-to-screen distance, chin rest
SCREEN_NUMBER = 0                 # PsychoPy screen index for the participant display

# ---------------------------------------------------------------------------
# Luminance targets in cd/m^2 [KAY][PREREG]
# Converted to 8-bit grey levels using luminance_lut.csv, which is produced by
# luminance_calibration.py. No gamma correction is applied by PsychoPy: the
# measured lookup table replaces it.
# ---------------------------------------------------------------------------
LUT_FILE = "luminance_lut.csv"
# Multiplies every luminance below, keeping all their ratios. 1.0 = Kay's absolute values.
# Below 1.0 only if the display cannot reach 117 cd/m^2; that is a pre-registration
# deviation and must be logged. The scaled values are what get logged and shown.
LUM_SCALE = 0.69
LUM_BACKGROUND = 26.0 * LUM_SCALE              # grey baseline / imagery / rating screen
LUM_REST = 1.0 * LUM_SCALE                     # black after-image-fade screen
LUM_FIXATION = 117.0 * LUM_SCALE               # [OURS] "white" cross; set to the brightest stimulus value
LUM_BRIGHT = (117.0 * LUM_SCALE, 65.0 * LUM_SCALE)  # white, light grey
LUM_DARK = (1.0 * LUM_SCALE, 9.0 * LUM_SCALE)       # black, dark grey
LUM_TEXT = 9.0 * LUM_SCALE                     # [OURS] rating-screen text (dark grey, as in Kay Fig. 1A)

# ---------------------------------------------------------------------------
# Stimulus geometry in degrees of visual angle
# ---------------------------------------------------------------------------
SS1_SIDE_DEG = 12.5               # [KAY] equilateral triangle, 12.5 cm sides at 57 cm
SS4_SIDE_DEG = SS1_SIDE_DEG / 2   # [KAY] four triangles with equal total area -> half the side
# Set-Size-Four layout: two "bow-ties" (tip-to-tip pairs), the lower one offset
# down and to the right, read from Kay Fig. 1A. The bounding box is fixed to the
# reported 18.9 x 10.8 deg; the tip gap was estimated from the figure. [OURS]
SS4_EXTENT_DEG = (18.9, 10.8)     # width, height at 0 deg orientation [KAY]
SS4_TIP_GAP_DEG = 1.15            # [OURS] estimated from Fig. 1A
ORIENTATIONS = (0, 90, 180, 270)  # [KAY] clockwise rotation; 0 = SS1 apex up / SS4 as in Fig. 1A

FIX_SIZE_DEG = 0.6                # [OURS] fixation cross arm-to-arm length
FIX_LINE_DEG = 0.08               # [OURS] fixation cross line width

# ---------------------------------------------------------------------------
# Trial timeline in seconds [KAY][PREREG]
# ---------------------------------------------------------------------------
DUR_BASELINE = 1.0                # grey + white fixation
DUR_PERCEPTION = 5.0              # stimulus on grey
DUR_REST = 8.0                    # black + white fixation
DUR_IMAGERY_SCREEN = 6.0          # grey + white fixation
BEEP_ONSET = 1.0                  # into the imagery screen -> 5 s imagery window
BEEP_FREQ_HZ = 1000               # [OURS]
BEEP_DUR = 0.10                   # [OURS]
BEEP_SOA = 0.20                   # [OURS] onset-to-onset of the two beeps
RATING_KEYS = ("1", "2", "3", "4")

# Optional practice trials (not in Kay or the pre-registration; default off).
# They use a mid-grey circle, so no stimulus from the 32-item set is pre-exposed.
N_PRACTICE = 0
PRACTICE_LUM = 40.0 * LUM_SCALE
PRACTICE_DIAMETER_DEG = 10.0

# ---------------------------------------------------------------------------
# EyeLink [PREREG]
# ---------------------------------------------------------------------------
EYELINK_IP = "100.1.1.1"
SAMPLE_RATE = 1000
DEFAULT_EYE = "RIGHT"             # [KAY] recorded the right eye; pre-reg says only "monocular"
PUPIL_DIAMETER = True             # [OURS] diameter rather than area (Kay analysed diameter)
CALIBRATION_TYPE = "HV9"
DRIFT_CHECK_AT = (0.30, 0.60, 0.90)  # [OURS] drift check after these fractions of the main trials

# ---------------------------------------------------------------------------
# Analysis [PREREG] unless marked
# ---------------------------------------------------------------------------
BASELINE_WINDOW_S = 0.5           # [KAY][PREREG] immediately before perception onset
IMAGERY_WINDOW_S = 5.0            # [KAY][PREREG] from the first beep
PERCEPTION_WINDOW_S = 5.0         # positive control (perceptual PLR)
INTERP_MAX_GAP_MS = 100           # [PREREG] linear interpolation only for shorter gaps
BLINK_PAD_MS = 0                  # [OURS] padding around parser blinks; pre-reg silent (see README)
SMOOTH_MS = 50                    # [PREREG] moving average
DOWNSAMPLE_HZ = 100               # [PREREG]
MAX_TRIAL_TRACK_LOSS = 0.20       # [PREREG] within the analysis epoch
MAX_PARTICIPANT_TRIAL_LOSS = 0.30 # [PREREG] drop PLR component above this
LONG_GAP_EXCLUDES_TRIAL = False   # [PREREG conflict] see README, "Pre-registration issues" #1
