#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scl_story_task.py -- Skin conductance level (SCL) fear-imagery task (PsychoPy + BIOPAC)

Based on Wicken, Keogh & Pearson (2021) Proc R Soc B 288:20210267.

'stories' session (main task)
    Each participant reads 5 frightening stories, one at a time, in random
    order. Before each story there is a 50 s resting baseline ("relax, clear
    your mind, and keep still"); then the story is shown one phrase (3-7 words)
    at a time, each for a fixed duration, white Courier New on black. At the
    end the experimenter runs an unannounced recall check and ticks any story
    the participant could not recall (excluded from analysis, as in the paper).

'photos' session (optional perception control, Wicken et al. experiment 2)
    18 IAPS photos, 5 s each, back to back: 5 neutral (baseline) then 13
    frightening. Needs the licensed IAPS images in scl_stimuli/IAPS/.

SCL is recorded continuously in AcqKnowledge (BIOPAC). Event markers go to the
BIOPAC digital inputs through the Black Box Toolkit USB TTL module, following
the lab's "BIOPAC synching.txt" (COM4, 115200 baud, two-character hex codes,
'00' to clear, 'RR' to reset). The BBTK lines for 0x20-0x80 don't work, so every
code is in 1-31. The script also writes its own logs, so every phrase can be
matched to its stretch of the SCL recording. Run biopac_trigger_test.py first
to check that each line reaches AcqKnowledge.

Stories: scl_stimuli/stories/<name>.txt (climb, fly, night, shark, spider) --
one phrase per line. The filename (without .txt) is the story ID in the data.

Analysis (Wicken et al.): baseline-correct each story by subtracting the mean SCL
of its preceding baseline, then average in consecutive 5 s bins.

Run from PsychoPy Coder: open this file and press Run. ESC quits at any time.
"""

import csv
import glob
import os
import random
import time
from datetime import datetime

from psychopy import core, event, gui, visual
from psychopy.hardware import keyboard

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = dict(
    fullscreen=True,
    screen_index=0,
    window_size_pix=(1280, 800),          # used only when not fullscreen
    bg_color='black',
    text_color='white',
    font='Courier New',
    text_height_pix=40,
    wrap_width_pix=1400,

    # --- stories ---
    stories_dir=os.path.join(HERE, 'scl_stimuli', 'stories'),
    n_stories=5,
    min_words=3,
    max_words=7,
    randomize_story_order=True,
    baseline_dur=50.0,                    # s of rest before every story
    baseline_text='relax, clear your mind, and keep still',
    sentence_dur=2.5,                     # s per phrase (Wicken et al. used 2.0; 50 x 2.5 s = 125 s)
    recall_check=True,                    # experimenter recall check at the end

    # --- photos (optional perception control) ---
    iaps_dir=os.path.join(HERE, 'scl_stimuli', 'IAPS'),
    iaps_ext='.jpg',
    image_dur=5.0,
    # Order as published. 7150 appears twice in the paper's neutral list --
    # possibly a typo; check before running.
    iaps_neutral=['7006', '7010', '7150', '7045', '7150'],
    iaps_fear=['3001', '3061', '6555', '3016', '1932', '1120', '1304',
               '2120', '3530', '5972', '6370', '9620', '9908'],

    # --- BIOPAC event markers ---
    # 'bbtk'    -- Black Box Toolkit USB TTL -> BIOPAC digital inputs (lab setup)
    # 'parallel'-- parallel port -> BIOPAC STP100C/D
    # 'labjack' -- LabJack U3 digital lines -> BIOPAC STP
    # 'serial'  -- other USB serial trigger box (raw byte per code)
    # 'none'    -- no hardware; log files only (also used when sync = N)
    marker_backend='bbtk',
    serial_port='COM4',                   # BBTK port on the lab PC (check Device Manager)
    serial_baud=115200,
    parallel_address=0x0378,
    labjack_address=6008,                 # 6000 = FIO0-7, 6008 = EIO0-7
    pulse_dur=0.050,                      # s; long enough for low SCL sample rates
    max_code=0x1F,                        # BBTK lines for 0x20-0x80 don't work

    # --- keys ---
    start_key='space',
    movement_key='m',                     # experimenter flags participant movement
    quit_key='escape',

    data_dir=os.path.join(HERE, 'data'),
)

# Applied when "test run" is ticked in the start dialog.
TEST_OVERRIDES = dict(fullscreen=False, baseline_dur=3.0)

# Marker codes, all 1-31 (hex is what is sent to the BBTK; the lines that go
# high are the set bits). Rest, story-start and story-end codes identify the
# STORY (base + STORY_NUMBERS[story]); the order it came in is in the
# _markers.csv and _events.csv logs. Full table: Trigger_Codebook.xlsx in the
# AphantasiaThesisTasks folder.
CODES = dict(
    session_start=1,                      # 0x01
    session_end=2,                        # 0x02
    aborted=3,                            # 0x03
    image_neutral=4,                      # 0x04  each neutral photo onset
    image_fear=5,                         # 0x05  each frightening photo onset
    photos_end=6,                         # 0x06
    movement=7,                           # 0x07  experimenter flag
    sentence=8,                           # 0x08  every phrase onset after the first
    baseline_start_base=10,               # 0x0B-0x0F = 50 s rest before climb/fly/night/shark/spider
    story_start_base=16,                  # 0x11-0x15 = climb/fly/night/shark/spider begins (= phrase 1)
    story_end_base=24,                    # 0x19-0x1D = climb/fly/night/shark/spider ends
)

# Story file name -> number added to the *_base codes above.
STORY_NUMBERS = dict(climb=1, fly=2, night=3, shark=4, spider=5)


# =============================================================================
# EVENT MARKERS
# =============================================================================
class Marker:
    """Sends a code to BIOPAC (on the next screen flip, so it is locked to the
    stimulus) and logs it locally with PsychoPy and wall-clock timestamps.
    Flip-locked pulses are lowered by update(), which is called every frame, so
    sending a marker never stalls the display (the "Each Frame" logic in the
    lab's BIOPAC synching file)."""

    def __init__(self, cfg, win, log_path, backend):
        self.cfg, self.win = cfg, win
        self.backend = backend
        self.clock = core.Clock()
        self._high_since = None
        self._fh = open(log_path, 'w', newline='')
        self.writer = csv.writer(self._fh)
        self.writer.writerow(['psychopy_time', 'unix_time', 'code', 'hex', 'label', 'detail'])

        if self.backend == 'bbtk':
            import serial
            self.port = serial.Serial(cfg['serial_port'], cfg['serial_baud'], write_timeout=0)
            self.port.write('RR'.encode())    # clear anything left from a previous session
            self.port.flush()
            core.wait(0.1)
        elif self.backend == 'parallel':
            from psychopy import parallel
            self.port = parallel.ParallelPort(address=cfg['parallel_address'])
        elif self.backend == 'labjack':
            from psychopy.hardware.labjacks import U3
            self.port = U3()
        elif self.backend == 'serial':
            import serial
            self.port = serial.Serial(cfg['serial_port'], cfg['serial_baud'], timeout=0)
        else:
            self.port = None
        self._set_lines(0)

    def _set_lines(self, code):
        if self.backend == 'bbtk':
            self.port.write('{:02X}'.format(code).encode())
            self.port.flush()
        elif self.backend == 'parallel':
            self.port.setData(code)
        elif self.backend == 'labjack':
            self.port.setData(code, address=self.cfg['labjack_address'])

    def _lower(self):
        if self._high_since is not None:
            self._set_lines(0)
            self._high_since = None

    def _send_now(self, code, label, detail, blocking=False):
        if not 0 < code <= self.cfg['max_code']:
            raise ValueError('Marker code {} outside 1-{}'.format(code, self.cfg['max_code']))
        self._lower()                         # end any pulse still high
        t = self.clock.getTime()
        if self.backend in ('bbtk', 'parallel', 'labjack'):
            self._set_lines(code)
            self._high_since = t
        elif self.backend == 'serial':
            self.port.write(bytes([code]))
        self.writer.writerow([round(t, 5), round(time.time(), 5), code,
                              '{:02X}'.format(code), label, detail])
        self._fh.flush()
        if blocking and self._high_since is not None:
            core.wait(self.cfg['pulse_dur'], hogCPUperiod=self.cfg['pulse_dur'])
            self._lower()

    def on_flip(self, code, label, detail=''):
        """Send on the next win.flip() (stimulus-locked); update() lowers it."""
        self.win.callOnFlip(self._send_now, code, label, detail)

    def now(self, code, label, detail=''):
        """Send immediately and hold for pulse_dur (not frame-locked)."""
        self._send_now(code, label, detail, blocking=True)

    def update(self):
        """Lower the lines once the pulse has lasted pulse_dur."""
        if self._high_since is not None and \
                self.clock.getTime() - self._high_since >= self.cfg['pulse_dur']:
            self._lower()

    def finish_pulse(self):
        """Wait out and lower a flip-locked pulse that has no hold() after it."""
        if self._high_since is not None:
            core.wait(max(0.0, self._high_since + self.cfg['pulse_dur'] - self.clock.getTime()))
            self._lower()

    def close(self):
        if self._fh.closed:
            return
        self._set_lines(0)
        if self.backend in ('bbtk', 'serial'):
            self.port.close()
        self._fh.close()


# =============================================================================
# STIMULI
# =============================================================================
def load_stories(cfg):
    """Returns ([(story_id, [phrases])], [problem descriptions])."""
    files = sorted(glob.glob(os.path.join(cfg['stories_dir'], '*.txt')))
    problems = []
    if len(files) != cfg['n_stories']:
        problems.append('Expected {} story files in {}, found {}.'.format(
            cfg['n_stories'], cfg['stories_dir'], len(files)))
    stories = []
    for path in files:
        sid = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding='utf-8-sig') as fh:
            sentences = [ln.strip() for ln in fh if ln.strip()]
        if not sentences:
            problems.append('{}: file is empty.'.format(sid))
        for i, s in enumerate(sentences, start=1):
            n = len(s.split())
            if not cfg['min_words'] <= n <= cfg['max_words']:
                problems.append('{} line {}: {} words: "{}"'.format(sid, i, n, s))
        if sid not in STORY_NUMBERS:
            problems.append('{}: no marker code (add it to STORY_NUMBERS).'.format(sid))
        stories.append((sid, sentences))
    return stories, problems


def iaps_sequence(cfg):
    """Returns ([(kind, number, path)], [missing paths])."""
    seq = [('neutral', n) for n in cfg['iaps_neutral']] + \
          [('fear', n) for n in cfg['iaps_fear']]
    out = [(k, n, os.path.join(cfg['iaps_dir'], n + cfg['iaps_ext'])) for k, n in seq]
    return out, [p for _, _, p in out if not os.path.exists(p)]


def alert(msg, title='SCL story task'):
    dlg = gui.Dlg(title=title)
    dlg.addText(msg)
    dlg.show()
    return dlg.OK


# =============================================================================
# EXPERIMENT
# =============================================================================
class SCLStoryTask:

    def __init__(self, cfg, info):
        self.cfg, self.info = cfg, info
        self.win = visual.Window(size=cfg['window_size_pix'], fullscr=cfg['fullscreen'],
                                 screen=cfg['screen_index'], units='pix',
                                 color=cfg['bg_color'], allowGUI=not cfg['fullscreen'])
        self.win.mouseVisible = False
        self.kb = keyboard.Keyboard()
        event.globalKeys.add(key=cfg['quit_key'], func=self.quit, name='quit')

        self.text = visual.TextStim(self.win, text='', font=cfg['font'],
                                    color=cfg['text_color'], height=cfg['text_height_pix'],
                                    wrapWidth=cfg['wrap_width_pix'])
        self.blank = visual.TextStim(self.win, text='')

        os.makedirs(cfg['data_dir'], exist_ok=True)
        self.stem = os.path.join(cfg['data_dir'], '{}_scl-{}_{}'.format(
            info['participant'], info['session'], info['date']))
        backend = cfg['marker_backend'] if info['sync'] == 'Y' else 'none'
        self.marker = Marker(cfg, self.win, self.stem + '_markers.csv', backend)

        self._sfh = open(self.stem + '_events.csv', 'w', newline='')
        self.rows = csv.writer(self._sfh)
        self.rows.writerow(['participant', 'session', 'position', 'item_id', 'segment',
                            'num', 'text', 'n_words', 'onset', 'offset',
                            'marker_code', 'movement_flags'])
        self.movement_flags = 0

    # ---- utilities -------------------------------------------------------
    def quit(self):
        self.marker.now(CODES['aborted'], 'aborted')
        self.close_files()
        self.win.close()
        core.quit()

    def close_files(self):
        self.marker.close()
        if not self._sfh.closed:
            self._sfh.close()

    def wait_for_space(self, msg):
        self.text.text = msg
        self.text.draw()
        self.win.flip()
        self.kb.clearEvents()
        self.kb.waitKeys(keyList=[self.cfg['start_key']])

    def hold(self, dur, stim, detail=''):
        """Show `stim` for `dur` s from its first flip, watching for the
        movement-flag key. Returns (onset, offset) on the marker clock."""
        timer = core.Clock()
        onset = []
        stim.draw()
        self.win.callOnFlip(timer.reset)
        self.win.callOnFlip(lambda: onset.append(self.marker.clock.getTime()))
        self.win.flip()
        while timer.getTime() < dur:
            for _ in self.kb.getKeys(keyList=[self.cfg['movement_key']], waitRelease=False):
                self.movement_flags += 1
                self.marker.now(CODES['movement'], 'movement_flag', detail)
            self.marker.update()
            stim.draw()
            self.win.flip()
        self.marker.update()
        return onset[0], self.marker.clock.getTime()

    def log_row(self, pos, item, segment, num, text, onset, offset, code):
        self.rows.writerow([self.info['participant'], self.info['session'], pos, item,
                            segment, num, text, len(text.split()) if text else '',
                            round(onset, 4), round(offset, 4), code, self.movement_flags])
        self._sfh.flush()

    def start_screens(self, participant_msg):
        self.wait_for_space('EXPERIMENTER:\n\n'
                            'Check the SCL signal and START the AcqKnowledge recording,\n'
                            'then press SPACE.')
        self.wait_for_space(participant_msg)
        self.marker.now(CODES['session_start'], 'session_start', self.info['session'])

    # ---- stories session -------------------------------------------------
    def run_stories(self, stories):
        cfg = self.cfg
        order = list(stories)
        if cfg['randomize_story_order']:
            random.shuffle(order)

        self.start_screens('In this task you will read five short stories.\n\n'
                           'Each story appears a few words at a time.\n'
                           'Please read each phrase carefully as it appears.\n\n'
                           'Before each story there is a short rest.\n\n'
                           'Keep your hand with the sensors still and relaxed\n'
                           'throughout the task.\n\n'
                           'Press SPACE to begin.')

        for pos, (sid, sentences) in enumerate(order, start=1):
            self.movement_flags = 0

            # resting baseline
            n = STORY_NUMBERS[sid]
            code = CODES['baseline_start_base'] + n
            self.marker.on_flip(code, 'baseline_start', '{}:pos{}'.format(sid, pos))
            self.text.text = cfg['baseline_text']
            on, off = self.hold(cfg['baseline_dur'], self.text, sid)
            self.log_row(pos, sid, 'baseline', '', cfg['baseline_text'], on, off, code)

            # story, one phrase at a time; the story-start marker marks phrase 1
            for i, sentence in enumerate(sentences, start=1):
                if i == 1:
                    code = CODES['story_start_base'] + n
                    self.marker.on_flip(code, 'story_start', '{}:pos{}'.format(sid, pos))
                else:
                    code = CODES['sentence']
                    self.marker.on_flip(code, 'sentence', '{}:{}'.format(sid, i))
                self.text.text = sentence
                on, off = self.hold(cfg['sentence_dur'], self.text, sid)
                self.log_row(pos, sid, 'sentence', i, sentence, on, off, code)

            self.marker.on_flip(CODES['story_end_base'] + n, 'story_end', '{}:pos{}'.format(sid, pos))
            self.blank.draw()
            self.win.flip()
            self.marker.finish_pulse()

        self.marker.now(CODES['session_end'], 'session_end', 'stories')

        if cfg['recall_check']:
            self.recall_check([sid for sid, _ in order])
        else:
            self.wait_for_space('All done. Thank you!\n\n'
                                'Please let the experimenter know you have finished.')
            self.win.close()

    def recall_check(self, order):
        """The participant tells the experimenter what happened in each story;
        the experimenter ticks stories that were NOT recalled (for exclusion)."""
        self.wait_for_space('Thank you. Please tell the experimenter\n'
                            'what happened in each of the stories you read.')
        self.win.close()          # free the screen for the experimenter dialog

        dlg = gui.Dlg(title='Experimenter: recall check')
        dlg.addText('Tick stories the participant could NOT recall:')
        for sid in order:
            dlg.addField(sid, False)
        dlg.addField('notes', '')
        res = dlg.show()
        if dlg.OK:
            with open(self.stem + '_recall.csv', 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['participant', 'story_id', 'not_recalled', 'notes'])
                for sid, val in zip(order, res[:len(order)]):
                    w.writerow([self.info['participant'], sid, int(bool(val)), res[-1]])

    # ---- photos session (perception control) -----------------------------
    def run_photos(self, seq):
        cfg = self.cfg
        # size=None -> native pixel size ("original JPEG format and size")
        stims = [(kind, num, visual.ImageStim(self.win, image=path, units='pix'))
                 for kind, num, path in seq]

        self.start_screens('In this task you will see a series of photographs.\n\n'
                           'Some may be unpleasant. Please simply watch the screen.\n\n'
                           'Keep your hand with the sensors still and relaxed\n'
                           'throughout the task.\n\n'
                           'Press SPACE to begin.')

        for pos, (kind, num, stim) in enumerate(stims, start=1):
            code = CODES['image_neutral'] if kind == 'neutral' else CODES['image_fear']
            self.marker.on_flip(code, 'image_onset', '{}:{}:pos{}'.format(kind, num, pos))
            on, off = self.hold(cfg['image_dur'], stim, num)
            self.log_row(pos, num, kind, pos, '', on, off, code)

        self.marker.on_flip(CODES['photos_end'], 'photos_end')
        self.blank.draw()
        self.win.flip()
        self.marker.finish_pulse()
        self.marker.now(CODES['session_end'], 'session_end', 'photos')
        self.wait_for_space('All done. Thank you!\n\n'
                            'Please let the experimenter know you have finished.')
        self.win.close()


# =============================================================================
if __name__ == '__main__':
    info = {'participant': '',
            'session': ['stories', 'photos'],
            'sync': ['Y', 'N'],             # Y = send BIOPAC markers via the BBTK
            'test run (short baseline, windowed)': False}
    dlg = gui.DlgFromDict(info, title='SCL task',
                          order=['participant', 'session', 'sync',
                                 'test run (short baseline, windowed)'])
    if not dlg.OK:
        core.quit()
    info['participant'] = str(info['participant']).strip()
    if not info['participant']:
        alert('Please enter a participant ID.')
        core.quit()
    info['date'] = datetime.now().strftime('%Y-%m-%d_%H%M')

    cfg = dict(CONFIG)
    if info['test run (short baseline, windowed)']:
        cfg.update(TEST_OVERRIDES)

    if info['session'] == 'stories':
        stories, problems = load_stories(cfg)
        if not stories:
            alert('No story files found in:\n' + cfg['stories_dir'])
            core.quit()
        unknown = [sid for sid, _ in stories if sid not in STORY_NUMBERS]
        if unknown:                         # every story needs its own marker code
            alert('No marker code for: {}\nAdd them to STORY_NUMBERS.'.format(', '.join(unknown)))
            core.quit()
        if problems:
            shown = problems[:15] + (['...and {} more'.format(len(problems) - 15)]
                                     if len(problems) > 15 else [])
            if not alert('Problems with the stories:\n\n' + '\n'.join(shown) +
                         '\n\nOK = run anyway, Cancel = quit.'):
                core.quit()
    else:
        seq, missing = iaps_sequence(cfg)
        if missing:
            alert('Missing IAPS images:\n\n' + '\n'.join(missing))
            core.quit()

    if info['sync'] != 'Y' or cfg['marker_backend'] == 'none':
        print('WARNING: no markers are sent to BIOPAC (log files only).')

    task = SCLStoryTask(cfg, info)
    if info['session'] == 'stories':
        task.run_stories(stories)
    else:
        task.run_photos(seq)
    task.close_files()
    core.quit()
