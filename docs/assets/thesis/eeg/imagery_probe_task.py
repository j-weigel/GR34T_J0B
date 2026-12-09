#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
imagery_probe_task.py -- EEG imagery probe task (PsychoPy + EGI Net Station)

Implements the "Imagery probe task specification (EEG)" of the NF Aphantasia
pre-registration (v37). The task is designed for this study; it does not
replicate a published paradigm. Values tagged [PREREG] come from the
pre-registration; values tagged [OURS] are not specified there (each is listed
in README.md under "Unspecified details").

EEG block, one continuous Net Station recording (pre-registered order):
    1. resting state, eyes open, 8 min        (optional here; see README)
    2. resting state, eyes closed, 8 min      (optional here; see README)
    3. imagery probe task, about 12 min

Imagery probe task
    3 practice trials (imagery, Rest, imagery; items from neither form), then
    2 blocks of 15 trials with a participant-paced break. Each block is three
    groups of five trials (4 imagery + 1 Rest, Rest at a random position in the
    group, never two Rest trials in a row): 12 imagery + 3 Rest per block,
    24 + 6 in all. Each form's 24 items are shuffled for every participant and
    visit.

    Trial (times relative to cue onset, 0 ms):
        jitter 1000-1500 ms  fixation cross
        -2000 ms   BL    fixation cross (baseline)
            0 ms   CUE   item phrase, or "Rest", for 1500 ms
         1500 ms         fixation cross
        +2000 ... +8000 ms   W1 ... W7 (one per second, no change on screen)
       +10000 ms   END   tone; imagery trials: vividness rating 1-4 (3 s,
                         fixed); Rest trials: blank grey screen (3 s)
                   RATE  at the rating key press

Event markers go to Net Station through EGI's egi-pynetstation package (ECI
over Ethernet, with the clock synced to the amplifier by NTP). Each marker is
sent on the screen flip it belongs to, and carries the trial type, form, item
and trial number as event attributes. Every marker is also written to a local
_markers.csv log, and every trial to a _trials.csv file.

Run from PsychoPy Coder: open this file and press Run. ESC quits at any time.
J (experimenter) ends the current part and jumps to the next: eyes-open rest
-> eyes-closed rest -> block 1 (passing over the practice) -> block 2 -> end.
Each jump sends a SKIP marker, and a trial cut short is logged with skipped = 1.
Run netstation_marker_test.py first to check that markers reach Net Station.
"""

import csv
import functools
import glob
import os
import random
import time
from datetime import datetime

from psychopy import prefs
prefs.hardware['audioLib'] = ['PTB', 'sounddevice', 'pyo', 'pygame']
from psychopy import core, event, gui, sound, visual  # noqa: E402  (must follow the audio prefs)
from psychopy.hardware import keyboard  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = dict(
    fullscreen=True,
    screen_index=0,
    window_size_pix=(1280, 800),          # used only when not fullscreen
    bg_color=(0, 0, 0),                   # [PREREG] mid-grey (PsychoPy rgb, -1..1)
    text_color=(1, 1, 1),                 # [OURS]
    font='Arial',                         # [OURS]
    text_height_pix=32,                   # instructions [OURS]
    cue_height_pix=48,                    # cue phrase [OURS]
    wrap_width_pix=1400,
    fix_size_pix=30,                      # [OURS] fixation cross arm-to-arm
    fix_line_pix=4,                       # [OURS]

    # --- stimuli ---
    stimuli_csv=os.path.join(HERE, 'EEG_Stimuli', 'Stimuli Final-Final EEG Stimuli.csv'),
    n_items_per_form=24,                  # [PREREG]
    practice_trials=[('imagery', 'a green pear'),     # [PREREG] items; order [OURS]
                     ('rest', 'Rest'),
                     ('imagery', 'a wooden spoon')],
    rest_cue='Rest',                      # [PREREG]

    # --- trial structure [PREREG] ---
    n_blocks=2,
    groups_per_block=3,                   # each group: 4 imagery + 1 Rest
    imagery_per_group=4,
    rest_per_group=1,

    # --- trial timing, s [PREREG] ---
    jitter=(1.0, 1.5),                    # fixation before the baseline
    baseline_dur=2.0,                     # BL at -2 s
    cue_dur=1.5,
    imagery_end=10.0,                     # END + tone, relative to cue onset
    window_onsets=(2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),    # W1-W7
    rating_dur=3.0,                       # fixed, whether or not a key is pressed
    rating_keys=('1', '2', '3', '4'),
    rating_anchors={'1': 'No image at all, you only "know"\nthat you are thinking of the item',
                    '4': 'Perfectly vivid'},                # [PREREG] Keogh & Pearson (2018)

    # --- tone ending the imagery period [OURS] ---
    tone_hz=1000,
    tone_dur=0.15,
    tone_volume=0.5,

    # --- resting state (same recording, before the task) ---
    rest_eo_dur=480.0,                    # [PREREG] 8 min eyes open
    rest_ec_dur=480.0,                    # [PREREG] 8 min eyes closed

    # --- EGI Net Station (check these against the lab's Net Station setup) ---
    # 'egi'  -- egi-pynetstation (Net Station 5 + amplifier with an NTP server)
    # 'none' -- no hardware; log files only (also used when sync = N)
    marker_backend='egi',
    ns_ip='10.10.10.42',                  # Net Station acquisition computer
    ns_port=55513,                        # Net Station ECI port
    ntp_ip='10.10.10.51',                 # amplifier's NTP server

    # --- keys ---
    start_key='space',
    quit_key='escape',
    skip_key='j',                         # experimenter: jump ahead to the next part

    data_dir=os.path.join(HERE, 'data'),
)

# Applied when "test run" is ticked in the start dialog: windowed, 20 s resting
# blocks, 1 group per block (5 trials per block). Never use for real data.
TEST_OVERRIDES = dict(fullscreen=False, rest_eo_dur=20.0, rest_ec_dur=20.0,
                      groups_per_block=1)

# Net Station event codes: exactly 4 characters. The pre-registered names are
# BL, CUE, W1-W7, END and RATE; segment in BrainVision Analyzer on BL__ and
# W1__-W7__ and select imagery vs Rest trials by the 'ttyp' attribute.
CODES = dict(
    baseline='BL__',
    cue='CUE_',
    windows=('W1__', 'W2__', 'W3__', 'W4__', 'W5__', 'W6__', 'W7__'),
    end='END_',
    rating='RATE',
    rest_eo_start='REO_',                 # resting state, eyes open: start
    rest_eo_end='REOE',
    rest_ec_start='REC_',                 # resting state, eyes closed: start
    rest_ec_end='RECE',
    practice_start='PRAC',                # practice trials send no trial markers
    block_start='BLK_',                   # attribute blk# = 1 or 2
    break_start='BRK_',
    task_end='TEND',
    aborted='ABRT',
    exp_start='STRT',                     # recording start (sent with start=0.0 s)
    skipped='SKIP',                       # skip key pressed; attribute stge = part skipped
)

# Readable names, sent as each event's description (shown in Net Station)
DESCRIPTIONS = {
    'BL__': 'Baseline', 'CUE_': 'Cue', 'END_': 'ImageryEnd', 'RATE': 'Rating',
    'REO_': 'RestEyesOpenStart', 'REOE': 'RestEyesOpenEnd',
    'REC_': 'RestEyesClosedStart', 'RECE': 'RestEyesClosedEnd',
    'PRAC': 'PracticeStart', 'BLK_': 'BlockStart', 'BRK_': 'Break',
    'TEND': 'TaskEnd', 'ABRT': 'Aborted', 'STRT': 'ExperimentStart',
    'SKIP': 'Skipped',
}
DESCRIPTIONS.update({w: 'ImageryWindow{}'.format(i)
                     for i, w in enumerate(CODES['windows'], start=1)})


# =============================================================================
# EVENT MARKERS
# =============================================================================
class Marker:
    """Sends a Net Station event (on the next screen flip, so it is locked to
    the stimulus) and logs it locally with PsychoPy and wall-clock timestamps.
    egi-pynetstation timestamps the event on the calling thread. Version 2.x
    then does the network write on a worker thread, so a send never stalls the
    display; 1.x writes before returning (a few ms on a direct Ethernet link).
    Works with both."""

    def __init__(self, cfg, win, log_path, backend):
        self.cfg, self.win = cfg, win
        self.backend = backend
        self.clock = core.Clock()
        self.recording = False
        self._fh = open(log_path, 'w', newline='')
        self.writer = csv.writer(self._fh)
        self.writer.writerow(['psychopy_time', 'unix_time', 'code', 'label', 'attributes'])

        self.ns = None
        if backend == 'egi':
            # this import path works in egi-pynetstation 1.x and 2.x
            from egi_pynetstation.NetStation import NetStation
            self.ns = NetStation(cfg['ns_ip'], cfg['ns_port'])
            # Connect early: the 2.x drift model needs NTP samples before it
            # engages (drift_warmup lets a provisional model start after about
            # 20 s). 1.x has no drift correction and no drift_warmup argument.
            try:
                self.ns.connect(ntp_ip=cfg['ntp_ip'], drift_warmup=True)
            except TypeError:
                self.ns.connect(ntp_ip=cfg['ntp_ip'])

    def begin_rec(self):
        """Start the Net Station recording, which must not already be running
        (a paused session is fine), and mark its start."""
        if self.ns is not None:
            self.ns.begin_rec()
        self.recording = True
        self._send_now(CODES['exp_start'], 'ExperimentStart', start=0.0)

    def _send_now(self, code, label='', attrs=None, start='now'):
        attrs = attrs or {}
        t = self.clock.getTime()
        if self.ns is not None:
            self.ns.send_event(event_type=code, label=label[:256],
                               desc=DESCRIPTIONS.get(code, code), data=attrs, start=start)
        self.writer.writerow([round(t, 5), round(time.time(), 5), code, label,
                              ';'.join('{}={}'.format(k, v) for k, v in attrs.items())])
        self._fh.flush()

    def on_flip(self, code, label='', attrs=None):
        """Send on the next win.flip() (stimulus-locked)."""
        self.win.callOnFlip(self._send_now, code, label, attrs)

    def now(self, code, label='', attrs=None):
        """Send immediately (not frame-locked)."""
        self._send_now(code, label, attrs)

    def close(self, summary_path=None):
        if self._fh.closed:
            return
        if self.ns is not None:
            if self.recording:
                self.ns.end_rec()             # 2.x flushes queued events first
            if summary_path and hasattr(self.ns, 'session_summary'):    # 2.x only
                with open(summary_path, 'w') as fh:
                    for k, v in self.ns.session_summary().items():
                        fh.write('{}: {}\n'.format(k, v))
            self.ns.disconnect()
        self._fh.close()


# =============================================================================
# STIMULI AND TRIAL ORDER
# =============================================================================
def load_forms(cfg):
    """Returns ({'A': [(item_no, category, phrase)], 'B': [...]}, [problems])."""
    forms, problems = {'A': [], 'B': []}, []
    with open(cfg['stimuli_csv'], encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            for f in ('A', 'B'):
                phrase = (row.get('Form ' + f) or '').strip()
                if phrase:
                    forms[f].append((int(row['#']), row['Category'].strip(), phrase))
    for f, items in forms.items():
        if len(items) != cfg['n_items_per_form']:
            problems.append('Form {} has {} items, expected {}.'.format(
                f, len(items), cfg['n_items_per_form']))
        for _, _, phrase in items:
            try:
                phrase.encode('ascii')        # Net Station attributes are ASCII only
            except UnicodeEncodeError:
                problems.append('Non-ASCII character in "{}".'.format(phrase))
    return forms, problems


def block_trial_types(cfg, rng):
    """One block: groups of (imagery x4 + Rest x1), each group shuffled, with
    no two Rest trials in a row across group boundaries."""
    while True:
        types = []
        for _ in range(cfg['groups_per_block']):
            group = ['imagery'] * cfg['imagery_per_group'] + ['rest'] * cfg['rest_per_group']
            rng.shuffle(group)
            types += group
        if not any(a == b == 'rest' for a, b in zip(types, types[1:])):
            return types


def make_trials(cfg, items, form, rng):
    """Returns a list of blocks, each a list of trial dicts."""
    order = list(items)
    rng.shuffle(order)
    blocks, trial_no = [], 0
    for b in range(1, cfg['n_blocks'] + 1):
        block = []
        for ttype in block_trial_types(cfg, rng):
            trial_no += 1
            if ttype == 'imagery':
                item_no, category, phrase = order.pop(0)
            else:
                item_no, category, phrase = 0, 'Rest', cfg['rest_cue']
            block.append(dict(block=b, trial=trial_no, ttype=ttype, form=form,
                              item_no=item_no, category=category, cue=phrase))
        blocks.append(block)
    return blocks


def previous_forms(cfg, participant):
    """Forms used in earlier sessions of this participant (from _trials.csv files)."""
    used = set()
    for path in glob.glob(os.path.join(cfg['data_dir'], '{}_eeg-*_trials.csv'.format(participant))):
        with open(path, newline='') as fh:
            for row in csv.DictReader(fh):
                if row.get('practice') == '0':
                    used.add((row['visit'], row['form']))
    return used


def alert(msg, title='EEG imagery probe task'):
    dlg = gui.Dlg(title=title)
    dlg.addText(msg)
    dlg.show()
    return dlg.OK


# =============================================================================
# EXPERIMENT
# =============================================================================
class ImageryProbeTask:

    def __init__(self, cfg, info):
        self.cfg, self.info = cfg, info
        self.rng = random.Random(info['seed'])
        self.win = visual.Window(size=cfg['window_size_pix'], fullscr=cfg['fullscreen'],
                                 screen=cfg['screen_index'], units='pix',
                                 color=cfg['bg_color'], colorSpace='rgb',
                                 allowGUI=not cfg['fullscreen'])
        self.win.mouseVisible = False
        self.win.recordFrameIntervals = True
        self.kb = keyboard.Keyboard()
        event.globalKeys.add(key=cfg['quit_key'], func=self.quit, name='quit')
        event.globalKeys.add(key=cfg['skip_key'], func=self.request_skip, name='skip')
        self.stage = None                 # part of the EEG block now running (see run())
        self.skip_requested = False
        self.practice_done = False

        self.frame_rate = self.win.getActualFrameRate(nIdentical=20, nMaxFrames=200) or 60.0
        self.frame_dur = 1.0 / self.frame_rate

        tc = cfg['text_color']
        self.text = visual.TextStim(self.win, text='', font=cfg['font'], color=tc,
                                    height=cfg['text_height_pix'], wrapWidth=cfg['wrap_width_pix'])
        self.cue = visual.TextStim(self.win, text='', font=cfg['font'], color=tc,
                                   height=cfg['cue_height_pix'], wrapWidth=cfg['wrap_width_pix'])
        s = cfg['fix_size_pix'] / 2
        self.fix = visual.ShapeStim(self.win, vertices=((-s, 0), (s, 0), (0, 0), (0, s), (0, -s)),
                                    closeShape=False, lineWidth=cfg['fix_line_pix'], lineColor=tc)
        self.blank = visual.TextStim(self.win, text='')
        self._make_rating_screen()
        self.tone = sound.Sound(cfg['tone_hz'], secs=cfg['tone_dur'], volume=cfg['tone_volume'],
                                stereo=True)
        # PsychoPy < 2026 names the library in sound.audioLib; 2026+ picks a
        # backend class, so check the class of the Sound object instead
        self.audio_lib = type(self.tone).__module__.rsplit('_', 1)[-1]

        os.makedirs(cfg['data_dir'], exist_ok=True)
        self.stem = os.path.join(cfg['data_dir'], '{}_eeg-{}_form{}_{}'.format(
            info['participant'], info['visit'], info['form'], info['date']))
        backend = cfg['marker_backend'] if info['sync'] == 'Y' else 'none'
        self.marker = Marker(cfg, self.win, self.stem + '_markers.csv', backend)

        self._tfh = open(self.stem + '_trials.csv', 'w', newline='')
        self.rows = csv.DictWriter(self._tfh, fieldnames=[
            'participant', 'visit', 'form', 'seed', 'practice', 'block', 'trial', 'ttype',
            'item_no', 'category', 'cue', 'jitter_s', 'bl_onset', 'cue_onset', 'end_onset',
            'trial_offset', 'cue_to_end_s', 'vividness', 'rating_rt', 'dropped_frames',
            'skipped'])
        self.rows.writeheader()

        with open(self.stem + '_info.txt', 'w') as fh:
            for k, v in info.items():
                fh.write('{}: {}\n'.format(k, v))
            fh.write('frame_rate: {:.3f}\n'.format(self.frame_rate))
            fh.write('audio_lib: {}\n'.format(self.audio_lib))
            fh.write('marker_backend: {}\n'.format(backend))
            if self.marker.ns is not None:
                import egi_pynetstation
                fh.write('egi_pynetstation: {}\n'.format(
                    getattr(egi_pynetstation, '__version__', '?')))

    def _make_rating_screen(self):
        cfg = self.cfg
        tc = cfg['text_color']
        self.rating_title = visual.TextStim(self.win, text='How vivid was your image?',
                                            font=cfg['font'], color=tc,
                                            height=cfg['text_height_pix'], pos=(0, 160))
        self.rating_nums, self.rating_labels = {}, []
        xs = (-360, -120, 120, 360)
        for x, key in zip(xs, cfg['rating_keys']):
            self.rating_nums[key] = visual.TextStim(self.win, text=key, font=cfg['font'], color=tc,
                                                    height=cfg['cue_height_pix'], pos=(x, 20))
            if key in cfg['rating_anchors']:
                self.rating_labels.append(visual.TextStim(
                    self.win, text=cfg['rating_anchors'][key], font=cfg['font'], color=tc,
                    height=cfg['text_height_pix'] * 0.6, pos=(x, -60), wrapWidth=320,
                    anchorVert='top'))
        self.rating_box = visual.Rect(self.win, width=80, height=80, lineColor=tc,
                                      lineWidth=3, fillColor=None)

    def draw_rating(self, chosen=None):
        self.rating_title.draw()
        for stim in self.rating_nums.values():
            stim.draw()
        for stim in self.rating_labels:
            stim.draw()
        if chosen is not None:
            self.rating_box.pos = self.rating_nums[chosen].pos
            self.rating_box.draw()

    def nf(self, secs):
        return int(round(secs * self.frame_rate))

    # ---- utilities -------------------------------------------------------
    def quit(self):
        self.marker.now(CODES['aborted'], 'aborted')
        self.close_files()
        self.win.close()
        core.quit()

    def close_files(self):
        self.marker.close(self.stem + '_netstation_summary.txt')
        if not self._tfh.closed:
            self._tfh.close()

    def wait_for_space(self, msg):
        """Show `msg` until SPACE (or the skip key) is pressed. Flips every frame
        so the global keys (quit, skip) are checked."""
        self.text.text = msg
        self.kb.clearEvents()
        while not self.skip_requested:
            self.text.draw()
            self.win.flip()
            if self.kb.getKeys(keyList=[self.cfg['start_key']], waitRelease=False):
                return

    def show_for(self, secs, stim, code_start=None, code_end=None):
        """Show `stim` for `secs` (frame-counted); markers on the first flip and
        on the flip after the last frame."""
        n = self.nf(secs)
        for i in range(n):
            if i == 0 and code_start:
                self.marker.on_flip(code_start, code_start)
            stim.draw()
            self.win.flip()
            if self.skip_requested:
                break
        if code_end:
            self.marker.on_flip(code_end, code_end)
        self.fix.draw()
        self.win.flip()

    # ---- parts of the EEG block and the skip key ------------------------
    def request_skip(self):
        """Skip key: end the current part; run() then moves on to the next one."""
        if self.stage is None or self.skip_requested:
            return
        self.skip_requested = True
        self.marker.now(CODES['skipped'], 'skipped', {'stge': self.stage})

    def run(self, blocks, resting_state=True):
        """Run the EEG block one part at a time. The skip key ends the current
        part and jumps to the next one, passing over the practice: eyes-open rest
        -> eyes-closed rest -> block 1 -> block 2 -> end."""
        parts = []                        # (name, function, a skip can land here)
        if resting_state:
            parts += [('rest_eo', self.run_rest_eo, True),
                      ('rest_ec', self.run_rest_ec, True)]
        parts.append(('practice', self.run_practice, False))
        parts += [('block{}'.format(b), functools.partial(self.run_block, b, block), True)
                  for b, block in enumerate(blocks, start=1)]
        skipping = False
        for name, func, skip_target in parts:
            if skipping and not skip_target:
                continue
            self.stage, self.skip_requested = name, False
            func()
            skipping = self.skip_requested
        self.stage, self.skip_requested = None, False

        self.marker.now(CODES['task_end'], 'task_end')
        self.text.text = 'All done. Thank you!\n\nPlease stay still until\nthe experimenter comes in.'
        self.text.draw()
        self.win.flip()
        core.wait(2.0)

    # ---- resting state ---------------------------------------------------
    def run_rest_eo(self):
        cfg = self.cfg
        self.wait_for_space('For the next {:.0f} minutes, please keep your eyes OPEN\n'
                            'and look at the cross in the middle of the screen.\n\n'
                            'Relax, keep still, and let your mind wander.\n'
                            'Try not to blink more than you need to.\n\n'
                            'Press SPACE to begin.'.format(cfg['rest_eo_dur'] / 60))
        if self.skip_requested:
            return
        self.show_for(cfg['rest_eo_dur'], self.fix, CODES['rest_eo_start'], CODES['rest_eo_end'])

    def run_rest_ec(self):
        cfg = self.cfg
        self.wait_for_space('Now, for the next {:.0f} minutes, please keep your eyes CLOSED.\n\n'
                            'Relax, keep still, and let your mind wander.\n'
                            'A tone will tell you when to open your eyes.\n\n'
                            'Press SPACE, then close your eyes.'.format(cfg['rest_ec_dur'] / 60))
        if self.skip_requested:
            return
        self.blank.draw()
        self.win.flip()
        n = self.nf(cfg['rest_ec_dur'])
        for i in range(n):
            if i == 0:
                self.marker.on_flip(CODES['rest_ec_start'], CODES['rest_ec_start'])
            self.blank.draw()
            self.win.flip()
            if self.skip_requested:
                break
        self.play_tone_on_flip()                # tells the participant to open their eyes
        self.marker.on_flip(CODES['rest_ec_end'], CODES['rest_ec_end'])
        self.blank.draw()
        self.win.flip()

    def play_tone_on_flip(self):
        """Start the tone with the next flip (scheduled to the flip time with PTB)."""
        if self.audio_lib == 'ptb':
            self.tone.play(when=self.win.getFutureFlipTime(clock='ptb'))
        else:
            self.win.callOnFlip(self.tone.play)

    # ---- imagery probe task ---------------------------------------------
    def run_trial(self, t, practice=False):
        """One trial, timed in frames from its first flip. The skip key ends it
        early (logged with skipped = 1)."""
        cfg = self.cfg
        imagery = t['ttype'] == 'imagery'
        jitter = self.rng.uniform(*cfg['jitter'])
        f_bl = self.nf(jitter)
        f_cue = f_bl + self.nf(cfg['baseline_dur'])
        f_cue_off = f_cue + self.nf(cfg['cue_dur'])
        f_end = f_cue + self.nf(cfg['imagery_end'])
        f_last = f_end + self.nf(cfg['rating_dur'])
        f_windows = {f_cue + self.nf(s): code
                     for s, code in zip(cfg['window_onsets'], CODES['windows'])}

        attrs = {'ttyp': 'img' if imagery else 'rest', 'form': t['form'],
                 'item': t['cue'], 'itm#': t['item_no'], 'trl#': t['trial'], 'blk#': t['block']}
        label = t['cue']
        self.cue.text = t['cue']
        onsets = {}

        def stamp(name):
            self.win.callOnFlip(lambda: onsets.setdefault(name, self.marker.clock.getTime()))

        chosen, rt = None, None
        n_dropped_before = self.win.nDroppedFrames
        for i in range(f_last):
            if not practice:
                if i == f_bl:
                    self.marker.on_flip(CODES['baseline'], label, attrs)
                elif i == f_cue:
                    self.marker.on_flip(CODES['cue'], label, attrs)
                elif i in f_windows:
                    self.marker.on_flip(f_windows[i], label, attrs)
                elif i == f_end:
                    self.marker.on_flip(CODES['end'], label, attrs)
            if i == f_bl:
                stamp('bl')
            elif i == f_cue:
                stamp('cue')
            elif i == f_end:
                stamp('end')
                self.play_tone_on_flip()
                self.win.callOnFlip(self.kb.clock.reset)
                self.win.callOnFlip(self.kb.clearEvents)

            if f_cue <= i < f_cue_off:
                self.cue.draw()
            elif i < f_end:
                self.fix.draw()
            elif imagery:
                self.draw_rating(chosen)
            else:
                self.blank.draw()
            self.win.flip()
            if self.skip_requested:
                break

            if imagery and i >= f_end and chosen is None:
                keys = self.kb.getKeys(keyList=list(cfg['rating_keys']), waitRelease=False)
                if keys:
                    chosen, rt = keys[0].name, keys[0].rt
                    if not practice:
                        self.marker.now(CODES['rating'], label,
                                        dict(attrs, resp=int(chosen), rt__=round(rt, 4)))
        offset = self.marker.clock.getTime()

        def rnd(x):
            return round(x, 4) if x is not None else ''

        self.rows.writerow(dict(
            participant=self.info['participant'], visit=self.info['visit'],
            form=t['form'], seed=self.info['seed'], practice=int(practice), block=t['block'],
            trial=t['trial'], ttype=t['ttype'], item_no=t['item_no'], category=t['category'],
            cue=t['cue'], jitter_s=round(jitter, 4),
            bl_onset=rnd(onsets.get('bl')), cue_onset=rnd(onsets.get('cue')),
            end_onset=rnd(onsets.get('end')), trial_offset=rnd(offset),
            cue_to_end_s=rnd(onsets['end'] - onsets['cue']) if 'end' in onsets else '',
            vividness=chosen or '', rating_rt=rnd(rt),
            dropped_frames=self.win.nDroppedFrames - n_dropped_before,
            skipped=int(self.skip_requested)))
        self._tfh.flush()

    def run_practice(self):
        self.wait_for_space(
            'In this task, a short phrase will appear on the screen,\n'
            'such as "a purple umbrella".\n\n'
            'When it appears, bring the item to mind and hold it\n'
            'for as long as the cross is on the screen, in whatever way\n'
            'comes naturally. There is no right or wrong experience,\n'
            'and it is fine if little or nothing comes.\n\n'
            'A tone will tell you when to stop. Then rate how vivid\n'
            'your image was, from 1 (no image at all) to 4 (perfectly vivid),\n'
            'using the keys 1 to 4. You have 3 seconds to answer.\n\n'
            'Press SPACE to continue.')
        if self.skip_requested:
            return
        self.wait_for_space(
            'Sometimes the word "Rest" will appear instead.\n\n'
            'On those trials, just watch the cross\n'
            'without trying to imagine anything.\n\n'
            'Please keep your eyes open and on the cross\n'
            'the whole time, and keep as still as you can.\n\n'
            'There will be three practice trials first.\n\n'
            'Press SPACE to begin the practice.')
        if self.skip_requested:
            return
        self.marker.now(CODES['practice_start'], 'practice')
        for n, (ttype, cue) in enumerate(self.cfg['practice_trials'], start=1):
            self.run_trial(dict(block=0, trial=n, ttype=ttype, form=self.info['form'],
                                item_no=0, category='practice', cue=cue), practice=True)
            if self.skip_requested:
                return
        self.practice_done = True

    def run_block(self, b, block):
        if b > 1:
            self.marker.now(CODES['break_start'], 'break')
            msg = 'Take a short break.\n\nPress SPACE when you are ready to continue.'
        elif self.practice_done:
            msg = ('That is the end of the practice.\n\n'
                   'Do you have any questions? If so,\n'
                   'please ask the experimenter now.\n\n'
                   'Press SPACE to begin the task.')
        else:                             # practice was skipped
            msg = 'Press SPACE to begin the task.'
        self.wait_for_space(msg)
        if self.skip_requested:
            return
        self.marker.now(CODES['block_start'], 'block', {'blk#': b})
        for t in block:
            self.run_trial(t)
            if self.skip_requested:
                return


# =============================================================================
if __name__ == '__main__':
    info = {'participant': '',
            'visit': ['pre', 'post'],
            'form': ['A', 'B'],             # from the pre-generated form-order sequence
            'resting state first (8 + 8 min)': True,
            'sync': ['Y', 'N'],             # Y = send markers to Net Station
            'test run (short, windowed)': False}
    dlg = gui.DlgFromDict(info, title='EEG imagery probe task',
                          order=['participant', 'visit', 'form',
                                 'resting state first (8 + 8 min)', 'sync',
                                 'test run (short, windowed)'])
    if not dlg.OK:
        core.quit()
    info['participant'] = str(info['participant']).strip()
    if not info['participant']:
        alert('Please enter a participant ID.')
        core.quit()
    info['date'] = datetime.now().strftime('%Y-%m-%d_%H%M')
    info['seed'] = random.SystemRandom().randrange(1, 2 ** 31)

    cfg = dict(CONFIG)
    if info['test run (short, windowed)']:
        cfg.update(TEST_OVERRIDES)

    forms, problems = load_forms(cfg)
    if problems:
        alert('Problems with the stimulus file:\n\n' + '\n'.join(problems))
        core.quit()

    # Each form is used at one visit only.
    used = previous_forms(cfg, info['participant'])
    clashes = [v for v, f in used if f == info['form'] and v != info['visit']]
    repeats = [v for v, f in used if v == info['visit']]
    warn = []
    if clashes:
        warn.append('Form {} was already used at this participant\'s {} visit.'.format(
            info['form'], clashes[0]))
    if repeats:
        warn.append('Data for this participant\'s {} visit already exist.'.format(info['visit']))
    if warn and not alert('\n'.join(warn) + '\n\nOK = run anyway, Cancel = quit.'):
        core.quit()

    if info['sync'] != 'Y' or cfg['marker_backend'] == 'none':
        print('WARNING: no markers are sent to Net Station (log files only).')

    task = ImageryProbeTask(cfg, info)
    blocks = make_trials(cfg, forms[info['form']], info['form'], task.rng)
    task.wait_for_space('EXPERIMENTER:\n\n'
                        'Check impedances in Net Station. Do NOT start the recording\n'
                        'there (paused is fine): this script starts it when you press SPACE.')
    task.marker.begin_rec()
    task.run(blocks, resting_state=info['resting state first (8 + 8 min)'])
    task.close_files()
    task.win.close()
    core.quit()
