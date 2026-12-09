#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2026.1.3),
    on Sat Oct 17 14:17:05 2026
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import plugins
plugins.activatePlugins()
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware
from psychopy.tools import environmenttools
from psychopy.constants import (
    NOT_STARTED, STARTED, PLAYING, PAUSED, STOPPED, STOPPING, FINISHED, PRESSED, 
    RELEASED, FOREVER, priority
)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding
import csv  # for the one-row participant summary file

from psychopy.hardware import keyboard

# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2026.1.3'
expName = 'BRP_Aphantasia'  # from the Builder filename that created this script
expVersion = ''
# a list of functions to run when the experiment ends (starts off blank)
runAtExit = []
# information about this experiment
expInfo = {
    'participant': f"{randint(0, 999999):06.0f}",
    'session': '001',
    'roomLux': '',  # lux meter reading at the participant's eye position, facing the screen (see README)
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'expVersion|hid': expVersion,
    'psychopyVersion|hid': psychopyVersion,
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = (1024, 768)
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']
    # replace default participant ID
    if prefs.piloting['replaceParticipantID']:
        expInfo['participant'] = 'pilot'

# --- Test modes (never use for real participants) ---
# --test     : full windowed run; adapters/ISI/imagery are shortened and all responses are simulated
# --selftest : no window; runs the calibration and scoring logic on simulated data and prints a log
TESTING = '--test' in sys.argv
SELFTEST = '--selftest' in sys.argv
if TESTING:
    _fullScr = False
    expInfo['participant'] = 'test'
TEST_ADAPTER_DURATION = 1.0         # seconds, replaces adapterDuration in --test
TEST_ISI_DURATION = 0.3             # seconds, replaces isiDuration in --test
TEST_IMAGERY_DURATION = 0.5         # seconds, replaces imageryDuration in --test

# ---- Display and grating colours (edit these) ----
displayWhiteLuminance = 100.0  # TODO measure: luminance (cd/m²) of full white, RGB (1,1,1), with a photometer
# CIE 1931 chromaticities of the gratings, from Pearson, Rademaker & Tong (2011, Psychol Sci 22:1535),
# whose rivalry stimuli and calibration follow Pearson et al. (2008)
redXY = (0.602, 0.353)         # red (horizontal) grating
greenXY = (0.293, 0.572)       # green (vertical) grating
# both gratings start the eye-dominance calibration at this mean luminance (cd/m²): Pearson et al. (2011)
# used a maximum luminance of 11 cd/m², and our gratings peak at twice their mean
startLuminance = 5.5

# CIE XYZ -> linear sRGB; replace with the measured display's matrix if available
_xyzToRGB = np.array([[3.2406, -1.5372, -0.4986],
                      [-0.9689, 1.8758, 0.0415],
                      [0.0557, -0.2040, 1.0570]])
_rgbToY = np.array([0.2126, 0.7152, 0.0722])


def chromaticityToRGB(xy, name):
    """Linear RGB of colour xy, scaled so that 1 cd/m² of it equals 1 (before dividing by white)."""
    x, y = xy
    rgb = _xyzToRGB @ np.array([x / y, 1.0, (1 - x - y) / y])
    if rgb.min() < 0:
        # outside the display gamut: use the nearest displayable colour at the same luminance
        logging.warning('%s chromaticity %s is outside the display gamut; clipping' % (name, xy))
        rgb = np.clip(rgb, 0, None)
    return rgb / (rgb @ _rgbToY)


redRGB = chromaticityToRGB(redXY, 'red')
greenRGB = chromaticityToRGB(greenXY, 'green')
# contrast 1.0 = Lfull, the brightest mean luminance (cd/m²) at which both gratings can be shown together
# without clipping (each profile peaks at twice its mean); a grating's contrast = its mean luminance / Lfull
Lfull = displayWhiteLuminance / (2 * (redRGB + greenRGB).max())

# ---- Eye-dominance calibration settings (edit these) ----
# Automated calibration after Monzel et al. (2025, Behav Res Methods 57:248, Supplemental Material),
# a reprogramming of Pearson et al. (2008). It runs straight after the instructions.
# "Contrast" here = a grating's mean luminance as a fraction of Lfull (above); 1.0 = full contrast.
# NOT specified in paper: the paper varies grating contrast, but our gratings are luminance increments
# on black (always 100% Michelson contrast), so their amplitude is what we scale.
adapterDuration = 7.0      # seconds the full-contrast adapter is shown (paper)
dominanceDuration = 0.75   # seconds the rivalry display is shown (paper)
isiDuration = 3.0          # seconds of blank screen after each response (paper)
firstAdapter = 'red'       # adapter on the first trial (paper)
STEP_MODE = 'multiplicative'    # NOT specified in paper: 'multiplicative' (contrast *= 1 + STEP) or 'additive' (+= STEP)
STEP = 0.10                     # paper: "10%"
MAX_CONTRAST = 1.0              # NOT specified in paper; see stepContrasts() for what happens at the ceiling
MIN_CONTRAST = 0.01             # NOT specified in paper; floor so a grating can never vanish entirely
SWITCH_RATE_WINDOW = 'rolling'  # NOT specified in paper: 'rolling' = last ROLLING_N non-mixed trials, 'cumulative' = all
ROLLING_N = 10                  # NOT specified in paper
MIN_NONMIXED = 10               # paper: at least 10 non-mixed trials
SWITCH_THRESHOLD = 0.80         # paper: the switch rate must EXCEED this (strictly greater than)
MAX_TRIALS = 60                 # NOT specified in paper; safety cap, after which calib_failed = True


def otherColour(colour):
    return 'green' if colour == 'red' else 'red'


def startContrasts():
    """Starting contrasts: both gratings at startLuminance (cd/m²).

    Returns ({'red': c, 'green': c}, list of notes on any value pushed back into [MIN_CONTRAST, MAX_CONTRAST])."""
    contrasts = {'red': startLuminance / Lfull, 'green': startLuminance / Lfull}
    notes = []
    for colour in ('red', 'green'):
        clipped = min(MAX_CONTRAST, max(MIN_CONTRAST, contrasts[colour]))
        if clipped != contrasts[colour]:
            notes.append('%s %.4f->%.4f' % (colour, contrasts[colour], clipped))
            contrasts[colour] = clipped
    return contrasts, notes


def stepContrasts(contrasts, boost):
    """Raise the `boost` grating's contrast by one step; returns (new contrasts, clamp note or '').

    NOT specified in paper: if the boosted grating would exceed MAX_CONTRAST it is held at MAX_CONTRAST and
    the OTHER grating is lowered by the remainder, so the relative contrast still shifts by one full step
    (the red:green ratio by 1 + STEP when multiplicative, their difference by STEP when additive)."""
    new = dict(contrasts)
    other = otherColour(boost)
    target = new[boost] * (1 + STEP) if STEP_MODE == 'multiplicative' else new[boost] + STEP
    notes = []
    if target > MAX_CONTRAST:
        before = new[other]
        if STEP_MODE == 'multiplicative':
            new[other] /= target / MAX_CONTRAST
        else:
            new[other] -= target - MAX_CONTRAST
        target = MAX_CONTRAST
        notes.append('%s capped at %.2f; %s lowered %.4f->%.4f' % (boost, MAX_CONTRAST, other, before, new[other]))
    if new[other] < MIN_CONTRAST:
        new[other] = MIN_CONTRAST
        notes.append('%s held at floor %.2f' % (other, MIN_CONTRAST))
    new[boost] = target
    new = {colour: round(c, 6) for colour, c in new.items()}
    return new, '; '.join(notes)


def calibTrialUpdate(contrasts, adapter, percept):
    """Score one calibration trial; returns (isSwitch or None, new contrasts, clamp note, next adapter)."""
    if percept == 'mixed':
        # ASSUMPTION (not in paper): a mixed report does not count toward the non-mixed tally,
        # leaves the contrasts unchanged and keeps the same adapter on the next trial
        return None, dict(contrasts), '', adapter
    # a switch = the reported pattern is the opposite of the adapter just shown
    isSwitch = percept != adapter
    newContrasts, clamp = dict(contrasts), ''
    if not isSwitch:
        # the adapted pattern still dominated: boost the grating that was suppressed (paper)
        newContrasts, clamp = stepContrasts(contrasts, otherColour(percept))
    # the next adapter is whichever pattern was reported dominant (paper)
    return isSwitch, newContrasts, clamp, percept


def calibSwitchRate(history):
    """Switch rate among non-mixed calibration trials (rolling window or cumulative); None if there are none."""
    switches = [t['isSwitch'] for t in history if t['percept'] != 'mixed']
    if SWITCH_RATE_WINDOW == 'rolling':
        switches = switches[-ROLLING_N:]
    if not switches:
        return None
    return sum(switches) / len(switches)


def calibDone(history):
    """Stopping rule: at least MIN_NONMIXED non-mixed trials and a switch rate above SWITCH_THRESHOLD."""
    nNonMixed = sum(t['percept'] != 'mixed' for t in history)
    rate = calibSwitchRate(history)
    return nNonMixed >= MIN_NONMIXED and rate is not None and rate > SWITCH_THRESHOLD


def dominanceCalibrationLoop(startContrasts, presentTrial, logTrial=None):
    """Run calibration trials until the stopping rule is met or MAX_TRIALS is reached.

    presentTrial(trialN, adapter, contrasts) shows one trial and returns (percept, rt), percept being
    'red', 'green' or 'mixed'; logTrial(row) receives one dict per trial. Returns a summary dict."""
    contrasts = dict(startContrasts)
    adapter = firstAdapter
    history = []
    done = False
    while len(history) < MAX_TRIALS:
        trialN = len(history) + 1
        percept, rt = presentTrial(trialN, adapter, contrasts)
        isSwitch, newContrasts, clamp, nextAdapter = calibTrialUpdate(contrasts, adapter, percept)
        history.append({'adapter': adapter, 'percept': percept, 'isSwitch': isSwitch})
        rate = calibSwitchRate(history)
        if logTrial is not None:
            logTrial({
                'trial': trialN, 'adapter': adapter,
                'redContrast': contrasts['red'], 'greenContrast': contrasts['green'],  # as displayed
                'response': percept, 'rt': rt, 'isSwitch': isSwitch,
                'nNonMixed': sum(t['percept'] != 'mixed' for t in history),
                'switchRate': None if rate is None else round(rate, 4),
                'clamp': clamp,
                'newRedContrast': newContrasts['red'], 'newGreenContrast': newContrasts['green'],
            })
        contrasts, adapter = newContrasts, nextAdapter
        if calibDone(history):
            done = True
            break
    return {
        'final_red_contrast': contrasts['red'],
        'final_green_contrast': contrasts['green'],
        'n_calib_trials': len(history),
        'n_calib_nonmixed': sum(t['percept'] != 'mixed' for t in history),
        'calib_failed': not done,
    }


def primingScore(records):
    """Optimized priming score (Monzel et al., 2025), from non-mock trials only.

    records: dicts with 'cue' ('R'/'G'), 'response' ('R'/'G'/'M', or None if no response) and 'isMock'.
    score = (n_RR + n_GG + 0.5*n_RM + 0.5*n_GM) / (n_RR + n_GG + n_RG + n_GR + n_RM + n_GM),
    where n_XY = number of trials with cue X and response Y. Mixed trials stay in the denominator.
    Returns (score or None, dict of the n_XY counts)."""
    counts = {'n_' + cue + resp: 0 for cue in 'RG' for resp in 'RGM'}
    for rec in records:
        if rec['isMock'] or rec['response'] is None:
            continue
        counts['n_%s%s' % (rec['cue'], rec['response'])] += 1
    numerator = counts['n_RR'] + counts['n_GG'] + 0.5 * (counts['n_RM'] + counts['n_GM'])
    denominator = sum(counts.values())
    return (numerator / denominator if denominator else None), counts


MOCK_BIAS_POINTS = {'congruent': 100.0, 'mixed': 50.0, 'incongruent': 0.0}  # % per mock trial
MOCK_BIAS_THRESHOLD = 66.67  # %; a mean above this flags possible colour bias (even after calibration) or inattention


def mockTrialBias(cue, response):
    """Bias (%) for one mock trial: 100 if the reported colour matches the cue, 50 if mixed, 0 if the opposite colour."""
    if response == 'M':
        return MOCK_BIAS_POINTS['mixed']
    return MOCK_BIAS_POINTS['congruent'] if response == cue else MOCK_BIAS_POINTS['incongruent']


def mockBiasScore(records):
    """Mean bias (%) over the mock trials in `records` (trials without a response are skipped).

    Returns (score or None, flag), where flag is True when the score is over MOCK_BIAS_THRESHOLD."""
    points = [mockTrialBias(rec['cue'], rec['response'])
              for rec in records if rec['isMock'] and rec['response'] is not None]
    if not points:
        return None, None
    score = sum(points) / len(points)
    return score, score > MOCK_BIAS_THRESHOLD


class SimulatedObserver:
    """Stand-in participant for --test / --selftest: a logistic observer with a dominant green eye who adapts."""

    def __init__(self, eyeBias=0.8, adaptation=2.5, slope=4.0, pMixed=0.08,
                 pCongruent=0.6, pMainMixed=0.15, pMockMixed=0.85, seed=None):
        self.rng = np.random.default_rng(seed)
        self.eyeBias = eyeBias          # log-odds advantage of the green (left) eye
        self.adaptation = adaptation    # log-odds penalty for the pattern just adapted to
        self.slope = slope              # log-odds per unit of log(red / green contrast)
        self.pMixed = pMixed
        self.pCongruent = pCongruent
        self.pMainMixed = pMainMixed
        self.pMockMixed = pMockMixed

    def rt(self):
        return round(float(self.rng.uniform(0.9, 1.6)), 4)

    def calibrationPercept(self, adapter, contrasts):
        if self.rng.random() < self.pMixed:
            return 'mixed', self.rt()
        logOdds = (self.slope * np.log(contrasts['red'] / contrasts['green']) - self.eyeBias
                   + (-self.adaptation if adapter == 'red' else self.adaptation))
        pRed = 1 / (1 + np.exp(-logOdds))
        return ('red' if self.rng.random() < pRed else 'green'), self.rt()

    def mainPercept(self, cue, isMock):
        r = self.rng.random()
        if isMock:
            return ('mixed' if r < self.pMockMixed else str(self.rng.choice(['red', 'green']))), self.rt()
        cued = 'red' if cue == 'R' else 'green'
        if r < self.pCongruent:
            return cued, self.rt()
        if r < self.pCongruent + self.pMainMixed:
            return 'mixed', self.rt()
        return otherColour(cued), self.rt()

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # show participant info dialog, again until roomLux is a number
    while True:
        dlg = gui.DlgFromDict(
            dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
        )
        if dlg.OK == False:
            core.quit()  # user pressed cancel
        try:
            expInfo['roomLux'] = float(expInfo['roomLux'])
            break
        except (TypeError, ValueError):
            gui.criticalDlg('Room lux', 'Enter the lux meter reading as a number (e.g. 0.8).')
    # return expInfo
    return expInfo


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)
    
    # data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
    if dataDir is None:
        dataDir = _thisDir
    filename = u'data/%s_%s_%s' % (expInfo['participant'], expName, expInfo['date'])
    # make sure filename is relative to dataDir
    if os.path.isabs(filename):
        dataDir = os.path.commonprefix([dataDir, filename])
        filename = os.path.relpath(filename, dataDir)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version=expVersion,
        extraInfo=expInfo, runtimeInfo=None,
        originPath='BRP_Aphantasia.py',
        savePickle=True, saveWideText=True,
        dataFileName=dataDir + os.sep + filename, sortColumns='time'
    )
    # store pilot mode in data file
    thisExp.addData('piloting', PILOTING, priority=priority.LOW)
    thisExp.addData('testMode', TESTING, priority=priority.LOW)
    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)
    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Filename to save log file and data files as, doesn't need an extension.
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # set how much information should be printed to the console / app
    if PILOTING:
        logging.console.setLevel(
            prefs.piloting['pilotConsoleLoggingLevel']
        )
    else:
        logging.console.setLevel('warning')
    # save a log file for detail verbose info
    logFile = logging.LogFile(filename+'.log')
    if PILOTING:
        logFile.setLevel(
            prefs.piloting['pilotLoggingLevel']
        )
    else:
        logFile.setLevel(
            logging.getLevel('info')
        )
    
    return logFile


def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=0,
            winType='pyglet', allowGUI=False, allowStencil=False,
            monitor='testMonitor', color=[-1,-1,-1], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='height',
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [-1,-1,-1]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'height'
    if expInfo is not None:
        # get/measure frame rate if not already in expInfo
        if win._monitorFrameRate is None:
            win._monitorFrameRate = win.getActualFrameRate(infoMsg='Attempting to measure frame rate of screen, please wait...')
        expInfo['frameRate'] = win._monitorFrameRate
    win.hideMessage()
    if PILOTING:
        # show a visual indicator if we're in piloting mode
        if prefs.piloting['showPilotingIndicator']:
            win.showPilotingIndicator()
        # always show the mouse in piloting mode
        if prefs.piloting['forceMouseVisible']:
            win.mouseVisible = True
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker, eyetracker, etc.) and add them to 
    the device manager (deviceManager)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---
    ioConfig = {}
    ioSession = ioServer = eyetracker = None
    
    # store ioServer object in the device manager
    deviceManager.ioServer = ioServer
    
    # create a default keyboard (e.g. to check for escape)
    if deviceManager.getDevice('defaultKeyboard') is None:
        deviceManager.addDevice(
            # --test simulates all responses, so it uses the pyglet backend, which needs no HID / Input Monitoring access
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='event' if TESTING else 'ptb'
        )
    # return True if completed successfully
    return True

def pauseExperiment(thisExp, win=None, timers=[], currentRoutine=None):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    currentRoutine : psychopy.data.Routine
        Current Routine we are in at time of pausing, if any. This object tells PsychoPy what Components to pause/play/dispatch.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # start a timer to figure out how long we're paused for
    pauseTimer = core.Clock()
    # pause any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.pause()
    # make sure we have a keyboard
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        defaultKeyboard = deviceManager.addKeyboard(
            deviceClass='keyboard',
            deviceName='defaultKeyboard',
            backend='PsychToolbox',
        )
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # dispatch messages on response components
        if currentRoutine is not None:
            for comp in currentRoutine.getDispatchComponents():
                comp.device.dispatchMessages()
        # sleep 1ms so other threads can execute
        clock.time.sleep(0.001)
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.play()
    # reset any timers
    for timer in timers:
        timer.addTime(-pauseTimer.getTime())


def run(expInfo, thisExp, win, globalClock=None, thisSession=None):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # update experiment info
    expInfo['date'] = data.getDateStr()
    expInfo['expName'] = expName
    expInfo['expVersion'] = expVersion
    expInfo['psychopyVersion'] = psychopyVersion
    # make sure window is set to foreground to prevent losing focus
    win.winHandle.activate()
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # get device handles from dict of input devices
    ioServer = deviceManager.ioServer
    # get/create a default keyboard (e.g. to check for escape)
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='PsychToolbox'
        )
    eyetracker = deviceManager.getDevice('eyetracker')
    # make sure we're running in the directory for this experiment
    os.chdir(_thisDir)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation

    # ---- Task settings (edit these) ----
    roundNames = ['practice', '1', '2']  # a practice round, then two real rounds
    # per round: rivalry trials per cue (R and G) plus mock trials (split patch), all in random order
    roundSpecs = {
        'practice': {'nPerCue': 4, 'nMock': 1},
        '1': {'nPerCue': 21, 'nMock': 6},
        '2': {'nPerCue': 21, 'nMock': 6},
    }
    cueDuration = 0.75           # seconds the R / G cue is shown
    imageryDuration = 6.0        # seconds the participant imagines the cued pattern
    if TESTING:
        imageryDuration = TEST_IMAGERY_DURATION
    presentationDuration = 0.75  # seconds the red/green Gabor patch is shown
    responseTimeout = None       # seconds allowed to respond (None = wait for a key press)
    cueMap = {'R': 'red', 'G': 'green'}
    responseMap = {'f': 'green', 'j': 'red', 'space': 'mixed'}

    # ---- Viewing geometry (display luminance and grating colours are set at the top of the file) ----
    viewingDistanceCm = 57.0     # eye-to-screen distance
    screenHeightCm = 19.0        # TODO measure: height of the visible screen area

    # ---- Gabor settings ----
    spatialFreq = 1.0            # cycles per degree
    gaborSigma = 1.5             # SD of the Gaussian envelope (degrees)
    annulusInner = 0.5           # radius (deg) of the blank centre around fixation
    annulusRamp = 0.25           # width (deg) of the soft edge on the inside of the annulus

    # --- Initialize components for the text screens ---
    instrText = visual.TextStim(win=win, name='instrText',
        text=(
            'Please put on the red/green glasses\n'
            '(GREEN lens over your LEFT eye, RED lens over your RIGHT eye).\n\n'
            'First you will do a short eye-balancing task.\n'
            'Then you will do a PRACTICE round of %d trials, followed by TWO real rounds of %d trials.\n'
            'Keep your eyes on the centre of the screen throughout.\n\n'
            'Each trial has four parts:\n\n'
            '1. CUE: the letter R or G appears.\n'
            '      R = imagine the RED HORIZONTAL pattern\n'
            '      G = imagine the GREEN VERTICAL pattern\n\n'
            '2. IMAGINE: picture that pattern in your mind\n'
            '    as vividly as you can.\n\n'
            '3. LOOK: a red/green striped patch flashes briefly.\n\n'
            '4. REPORT: which pattern did you mostly see?\n'
            '      F = green vertical      J = red horizontal\n'
            '      SPACE = mixed\n\n'
            'Press SPACE to continue to the eye-balancing task.'
        ) % tuple(2 * roundSpecs[r]['nPerCue'] + roundSpecs[r]['nMock'] for r in ('practice', '1')),
        font='Arial',
        pos=(0, 0), draggable=False, height=0.027, wrapWidth=1.2, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR', alignText='left',
        depth=0.0);
    instrKey = keyboard.Keyboard(deviceName='defaultKeyboard')
    breakText = visual.TextStim(win=win, name='breakText',
        text='',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.035, wrapWidth=1.2, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    thanksText = visual.TextStim(win=win, name='thanksText',
        text='Thank you! This part is complete.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.04, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # --- Initialize components for the trial phases ---
    cueText = visual.TextStim(win=win, name='cueText',
        text='',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);

    # ---- Build the red/green anaglyph Gabor patch ----
    # red = horizontal grating (seen by the RIGHT eye through the red lens)
    # green = vertical grating (seen by the LEFT eye through the green lens)
    # both share one Gaussian envelope with a blank centre, so the patch is an annulus around fixation
    gaborHalfWidth = 4 * gaborSigma  # deg; the envelope is ~0 by 4 SD, so the patch edge is invisible
    _res = 512
    _x = np.linspace(-gaborHalfWidth, gaborHalfWidth, _res)  # degrees
    _X, _Y = np.meshgrid(_x, _x)
    _R = np.sqrt(_X ** 2 + _Y ** 2)
    _envelope = np.exp(-_R ** 2 / (2 * gaborSigma ** 2))
    # raised-cosine hole in the centre: 0 inside annulusInner, rising to 1 over annulusRamp
    _hole = np.clip((_R - annulusInner) / annulusRamp, 0, 1)
    _envelope *= (1 - np.cos(np.pi * _hole)) / 2
    # luminance profile for a mean luminance of 1 cd/m² (peaks at 2 at the envelope centre)
    _redProfile = _envelope * (1 + np.cos(2 * np.pi * spatialFreq * _Y))    # horizontal stripes
    _greenProfile = _envelope * (1 + np.cos(2 * np.pi * spatialFreq * _X))  # vertical stripes

    def makeGaborImage(redLum, greenLum, redMask=1.0, greenMask=1.0):
        """RGB image of the Gabor with the given mean luminances (cd/m²); the masks limit each grating to part of the patch."""
        linear = ((_redProfile * redMask)[..., None] * redLum * redRGB
                  + (_greenProfile * greenMask)[..., None] * greenLum * greenRGB) / displayWhiteLuminance
        if linear.max() > 1:
            logging.warning('Gabor luminance exceeds the display maximum; clipping')
            linear = np.clip(linear, 0, 1)
        # sRGB gamma encoding, so the displayed luminance follows the profile above
        encoded = np.where(linear <= 0.0031308, 12.92 * linear,
                           1.055 * linear ** (1 / 2.4) - 0.055)
        # note: PsychoPy reads RGB image arrays as 0..1 (unlike greyscale arrays, which are -1..1)
        return encoded

    # patch size in 'height' units (fraction of the screen height)
    gaborSize = 2 * viewingDistanceCm * np.tan(np.deg2rad(gaborHalfWidth)) / screenHeightCm

    gaborImage = visual.ImageStim(
        win=win,
        name='gaborImage',
        image=makeGaborImage(startLuminance, startLuminance), mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(gaborSize, gaborSize),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)

    # full-contrast single gratings (mean luminance Lfull) used as adapters in the eye-dominance calibration
    adapterImages = {
        colour: visual.ImageStim(
            win=win,
            name='adapterImage_' + colour,
            image=makeGaborImage(Lfull if colour == 'red' else 0.0, Lfull if colour == 'green' else 0.0),
            mask=None, anchor='center',
            ori=0.0, pos=(0, 0), draggable=False, size=(gaborSize, gaborSize),
            color=[1,1,1], colorSpace='rgb', opacity=None,
            flipHoriz=False, flipVert=False,
            texRes=128.0, interpolate=True, depth=-1.0)
        for colour in ('red', 'green')
    }

    # ---- Mock (piecemeal) patch: green vertical stripes on one half, red horizontal on the other ----
    # raised-cosine edge, annulusRamp wide, along the vertical midline
    _rightHalf = np.clip(_X / annulusRamp + 0.5, 0, 1)
    _rightHalf = (1 - np.cos(np.pi * _rightHalf)) / 2
    greenHalfMask = {'left': 1 - _rightHalf, 'right': _rightHalf}

    def makeMockImage(redLum, greenLum, greenSide):
        """RGB image of the split patch, with green on `greenSide` ('left' / 'right') and red on the other half."""
        return makeGaborImage(redLum, greenLum,
                              redMask=1 - greenHalfMask[greenSide], greenMask=greenHalfMask[greenSide])

    # images are set to the calibrated luminances once the eye-dominance calibration is done
    mockImages = {
        side: visual.ImageStim(
            win=win,
            name='mockImage_' + side,
            image=makeMockImage(startLuminance, startLuminance, side), mask=None, anchor='center',
            ori=0.0, pos=(0, 0), draggable=False, size=(gaborSize, gaborSize),
            color=[1,1,1], colorSpace='rgb', opacity=None,
            flipHoriz=False, flipVert=False,
            texRes=128.0, interpolate=True, depth=-1.0)
        for side in ('left', 'right')
    }
    fixDot = visual.ShapeStim(
        win=win, name='fixDot',
        size=(0.012, 0.012), vertices='circle',
        ori=0.0, pos=(0, 0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=-2.0, interpolate=True)
    responsePrompt = visual.TextStim(win=win, name='responsePrompt',
        text='Which pattern did you mostly see?\n\nF = green vertical      J = red horizontal\nSPACE = mixed',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.035, wrapWidth=1.2, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    # F / J / SPACE report, timed from the onset of the Gabor patch
    respKey = keyboard.Keyboard(deviceName='defaultKeyboard')
    responseClock = core.Clock()

    # --- Initialize components for the eye-dominance calibration ---
    dominanceInstrText = visual.TextStim(win=win, name='dominanceInstrText',
        text=(
            'Eye-balancing task. Please keep the glasses on.\n\n'
            'On each trial, one striped pattern appears for a few seconds.\n'
            'Just look at it, keeping your eyes on the centre dot.\n\n'
            'Then a red/green patch flashes briefly. Report which pattern was\n'
            'MORE DOMINANT in that brief patch:\n'
            '      F = green vertical      J = red horizontal\n'
            '      SPACE = perfectly mixed (only if neither one clearly dominated)\n\n'
            'Press SPACE to begin.'
        ),
        font='Arial',
        pos=(0, 0), draggable=False, height=0.027, wrapWidth=1.2, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR', alignText='left',
        depth=0.0);
    dominancePrompt = visual.TextStim(win=win, name='dominancePrompt',
        text='Which pattern was more dominant?\n\nF = green vertical      J = red horizontal\nSPACE = perfectly mixed',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.035, wrapWidth=1.2, ori=0.0,
        color='white', colorSpace='rgb', opacity=None,
        languageStyle='LTR',
        depth=0.0);
    calibAdapterDuration = TEST_ADAPTER_DURATION if TESTING else adapterDuration
    calibIsiDuration = TEST_ISI_DURATION if TESTING else isiDuration
    # simulated participant, only used in --test
    observer = SimulatedObserver() if TESTING else None

    # create some handy timers

    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    if ioServer is not None:
        ioServer.syncClock(globalClock)
    logging.setDefaultClock(globalClock)
    if eyetracker is not None:
        eyetracker.enableEventReporting()
    win.flip()  # flip window to reset last flip timer
    # store the exact time the global clock started
    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )

    # ---- Helpers for running each screen ----
    class QuitExperiment(Exception):
        """Raised when the escape key is pressed."""

    def checkQuit():
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]) or thisExp.status == FINISHED:
            raise QuitExperiment

    def showTextUntilSpace(textStim, name):
        """Show a text screen until SPACE is pressed (one data row per screen)."""
        win.callOnFlip(instrKey.clearEvents, eventType='keyboard')
        thisExp.timestampOnFlip(win, name + '.started')
        screenClock = core.Clock()
        while True:
            textStim.draw()
            win.flip()
            checkQuit()
            if instrKey.getKeys(keyList=['space'], waitRelease=False):
                break
            if TESTING and screenClock.getTime() > 0.5:
                break  # --test: text screens advance by themselves
        thisExp.addData(name + '.stopped', globalClock.getTime(format='float'))
        thisExp.nextEntry()

    def showStims(stims, duration, name):
        """Draw `stims` for `duration` seconds, counted in screen frames for precise timing."""
        nFrames = max(1, int(round(duration / frameDur)))
        # timeOnFlip can only fill in attributes that already exist
        stims[0].tStartRefresh = stims[0].tStopRefresh = None
        thisExp.timestampOnFlip(win, name + '.started')
        win.timeOnFlip(stims[0], 'tStartRefresh')
        for frameN in range(nFrames):
            for stim in stims:
                stim.draw()
            win.flip()
            checkQuit()
        # the stimuli disappear on the next flip
        thisExp.timestampOnFlip(win, name + '.stopped')
        win.timeOnFlip(stims[0], 'tStopRefresh')

    class SimulatedKey:
        """Stands in for a key press in --test mode."""
        def __init__(self, percept, rt):
            self.name = {v: k for k, v in responseMap.items()}[percept]
            self.rt = rt

    def getResponse(prompt=responsePrompt, simulate=None):
        """Show the report prompt until F, J or SPACE is pressed; returns the key (None on timeout).

        In --test, `simulate()` returns (percept, rt) and the prompt is shown for a single frame."""
        thisExp.timestampOnFlip(win, 'response.started')
        win.callOnFlip(responseClock.reset)
        if TESTING and simulate is not None:
            prompt.draw()
            win.flip()
            checkQuit()
            return SimulatedKey(*simulate())
        while True:
            prompt.draw()
            win.flip()
            checkQuit()
            # includes any key pressed while the Gabor was still on screen
            keys = respKey.getKeys(keyList=list(responseMap), waitRelease=False)
            if keys:
                return keys[0]
            if responseTimeout is not None and responseClock.getTime() >= responseTimeout:
                return None

    def presentDominanceTrial(trialN, adapter, contrasts):
        """One eye-dominance calibration trial: adapter, brief rivalry display, report, ISI. Returns (percept, rt)."""
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        gaborImage.image = makeGaborImage(contrasts['red'] * Lfull, contrasts['green'] * Lfull)
        # 1. Adapter: a single grating at full contrast
        showStims([adapterImages[adapter], fixDot], calibAdapterDuration, 'eyeCalib.adapter')
        # 2. Rivalry display at the current contrasts; start the response clock at its onset
        win.callOnFlip(respKey.clock.reset)
        win.callOnFlip(respKey.clearEvents, eventType='keyboard')
        showStims([gaborImage, fixDot], dominanceDuration, 'eyeCalib.rivalry')
        # 3. Report: F = green, J = red, SPACE = perfectly mixed
        key = getResponse(dominancePrompt, simulate=lambda: observer.calibrationPercept(adapter, contrasts))
        # 4. Inter-stimulus interval on the main task's background
        showStims([fixDot], calibIsiDuration, 'eyeCalib.isi')
        if key is None:
            # only possible if responseTimeout is set: treated like a mixed report (no contrast change)
            return 'mixed', None
        return responseMap[key.name], key.rt

    def logDominanceTrial(row):
        for name, value in row.items():
            thisExp.addData('eyeCalib.' + name, value)
        thisExp.nextEntry()

    def makeTrialList(spec):
        """Rivalry trials (equal R and G cues) plus mock trials, with mock cue and green side balanced as far as possible."""
        trialList = [{'cue': cue, 'isMock': False, 'greenSide': ''}
                     for cue in ('R', 'G') for _ in range(spec['nPerCue'])]
        # mock cues alternate R/G and green sides run left, right, right, left, ... (both from a random start),
        # so e.g. 6 mocks give 3 R + 3 G cues and 3 green-left + 3 green-right, crossed 2/1 and 1/2
        cues = ['R', 'G'] if random() < 0.5 else ['G', 'R']
        sides = ['left', 'right'] if random() < 0.5 else ['right', 'left']
        for i in range(spec['nMock']):
            trialList.append({'cue': cues[i % 2], 'isMock': True, 'greenSide': sides[(i + i // 2) % 2]})
        return trialList

    try:
        # --- Instructions ---
        showTextUntilSpace(instrText, 'instructions')

        # --- Automated eye-dominance calibration (Monzel et al., 2025), both gratings starting at startLuminance ---
        calibStart, startNotes = startContrasts()
        expInfo['startLuminance'] = startLuminance
        expInfo['Lfull'] = round(Lfull, 4)
        expInfo['startRedContrast'] = round(calibStart['red'], 6)
        expInfo['startGreenContrast'] = round(calibStart['green'], 6)
        expInfo['startClamped'] = '; '.join(startNotes)
        showTextUntilSpace(dominanceInstrText, 'eyeCalibInstructions')
        calibSummary = dominanceCalibrationLoop(calibStart, presentDominanceTrial, logDominanceTrial)
        expInfo.update(calibSummary)

        # --- Hand-off: the calibrated contrasts are used for every rivalry and mock trial from here on ---
        mainContrasts = {'red': calibSummary['final_red_contrast'], 'green': calibSummary['final_green_contrast']}
        mainRedLuminance = mainContrasts['red'] * Lfull
        mainGreenLuminance = mainContrasts['green'] * Lfull
        gaborImage.image = makeGaborImage(mainRedLuminance, mainGreenLuminance)
        for side, mockStim in mockImages.items():
            mockStim.image = makeMockImage(mainRedLuminance, mainGreenLuminance, side)
        realRecords = []  # cue / response / isMock of every trial in the real (non-practice) rounds

        for roundN, roundName in enumerate(roundNames):
            # --- Screen before each real round ---
            if roundName != 'practice':
                if roundN > 0 and roundNames[roundN - 1] == 'practice':
                    breakText.text = 'Practice complete!\n\nThe real task starts now.\n\n'
                else:
                    breakText.text = 'Round %s complete. Take a short break if you need one.\n\n' % roundNames[roundN - 1]
                breakText.text += 'Round %s of %d\n\nPress SPACE when you are ready to begin.' % (
                    roundName, len([r for r in roundNames if r != 'practice']))
                showTextUntilSpace(breakText, 'roundBreak')

            # set up handler to look after randomisation of conditions etc
            # rivalry trials (equal numbers of R and G cues) and mock trials, fully shuffled within the round
            trials = data.TrialHandler2(
                name='trials',
                nReps=1,
                method='random',
                extraInfo=expInfo,
                originPath=-1,
                trialList=makeTrialList(roundSpecs[roundName]),
                seed=None,
                isTrials=True,
            )
            thisExp.addLoop(trials)  # add the loop to the experiment
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()

            roundRecords = []
            for thisTrial in trials:
                thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
                cue = thisTrial['cue']
                isMock = thisTrial['isMock']
                thisExp.addData('round', roundName)
                thisExp.addData('trial', trials.thisN + 1)
                thisExp.addData('cueColour', cueMap[cue])
                thisExp.addData('redContrast', mainContrasts['red'])
                thisExp.addData('greenContrast', mainContrasts['green'])

                # 1. Cue: R or G
                cueText.text = cue
                showStims([cueText], cueDuration, 'cue')

                # 2. Imagery: blank screen with fixation dot
                showStims([fixDot], imageryDuration, 'imagery')

                # 3. Presentation: red/green Gabor (mock trials: the split patch); start the response clock at its onset
                presentationStim = mockImages[thisTrial['greenSide']] if isMock else gaborImage
                win.callOnFlip(respKey.clock.reset)
                win.callOnFlip(respKey.clearEvents, eventType='keyboard')
                showStims([presentationStim, fixDot], presentationDuration, 'presentation')

                # 4. Report: F = green, J = red, SPACE = mixed
                key = getResponse(simulate=lambda: observer.mainPercept(cue, isMock))
                if key is not None:
                    percept = responseMap[key.name]
                    responseCode = {'red': 'R', 'green': 'G', 'mixed': 'M'}[percept]
                    thisExp.addData('response.key', key.name)
                    thisExp.addData('response.rt', key.rt)  # seconds from Gabor onset
                    thisExp.addData('response.percept', percept)
                    thisExp.addData('response.code', responseCode)
                    # mock trials show both patterns side by side, so the correct report is "mixed"
                    if isMock:
                        score = 'mock_correct' if percept == 'mixed' else 'mock_incorrect'
                        thisExp.addData('mock.biasScore', mockTrialBias(cue, responseCode))
                    # relative to the cued (imagined) pattern
                    elif percept == 'mixed':
                        score = 'mixed'
                    elif percept == cueMap[cue]:
                        score = 'congruent'
                    else:
                        score = 'incongruent'
                    thisExp.addData('response.score', score)
                else:
                    responseCode = None
                    thisExp.addData('response.key', None)
                roundRecords.append({'cue': cue, 'response': responseCode, 'isMock': isMock})
                if presentationStim.tStartRefresh is not None and presentationStim.tStopRefresh is not None:
                    thisExp.addData('presentation.duration',
                        round(presentationStim.tStopRefresh - presentationStim.tStartRefresh, 4))
                thisExp.nextEntry()

            # completed all trials in this round
            trials.status = FINISHED
            # one summary row per round
            thisExp.addData('round', roundName)
            thisExp.addData('round.priming_score', primingScore(roundRecords)[0])
            thisExp.nextEntry()
            if roundName != 'practice':
                realRecords.extend(roundRecords)
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()

        # --- Participant summary: optimized priming score across the real rounds (practice excluded) ---
        primingScoreValue, primingCounts = primingScore(realRecords)
        scoreSummary = {
            'priming_score': primingScoreValue,
            'n_nonmock_trials': sum(primingCounts.values()),
            'n_mixed': primingCounts['n_RM'] + primingCounts['n_GM'],
            # for quality checks only; nobody is excluded on this basis
            'n_mock_incorrect': sum(r['isMock'] and r['response'] not in ('M', None) for r in realRecords),
            'n_mock_trials': sum(r['isMock'] and r['response'] is not None for r in realRecords),
        }
        # mean mock-trial bias over the real rounds (12 mocks; practice excluded); a flag only, nobody is excluded
        scoreSummary['mock_bias_score'], scoreSummary['mock_bias_flag'] = mockBiasScore(realRecords)
        scoreSummary.update(primingCounts)
        for name, value in scoreSummary.items():
            thisExp.addData(name, value)
        # the same values, plus the calibration results, as a one-row *_summary.csv
        summaryRow = {name: expInfo.get(name) for name in (
            'participant', 'session', 'date', 'roomLux', 'startLuminance', 'Lfull',
            'startRedContrast', 'startGreenContrast', 'startClamped')}
        summaryRow['testMode'] = TESTING
        summaryRow.update(calibSummary)
        summaryRow.update(scoreSummary)
        with open(thisExp.dataFileName + '_summary.csv', 'w', newline='') as _f:
            writer = csv.DictWriter(_f, fieldnames=list(summaryRow))
            writer.writeheader()
            writer.writerow(summaryRow)

        # --- Thank-you screen ---
        showStims([thanksText], 3.0, 'thanks')
        thisExp.nextEntry()
    except QuitExperiment:
        endExperiment(thisExp, win=win)
        return
    # mark experiment as finished
    endExperiment(thisExp, win=win)


def saveData(thisExp):
    """
    Save data from this experiment
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    filename = thisExp.dataFileName
    # these shouldn't be strictly necessary (should auto-save)
    thisExp.saveAsWideText(filename + '.csv', delim='auto')
    thisExp.saveAsPickle(filename)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    # stop any playback components
    if thisExp.currentRoutine is not None:
        for comp in thisExp.currentRoutine.getPlaybackComponents():
            comp.stop()
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # return console logger level to WARNING
    logging.console.setLevel(logging.WARNING)
    # mark experiment handler as finished
    thisExp.status = FINISHED
    # run any 'at exit' functions
    for fcn in runAtExit:
        fcn()
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    thisExp.abort()  # or data files will save again on exit
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


def runSelfTest():
    """--selftest: check the calibration and scoring logic on simulated data (no window) and print a log."""
    global SWITCH_RATE_WINDOW

    def simulate(observer, verbose):
        start, notes = startContrasts()
        rows = []
        summary = dominanceCalibrationLoop(
            start, lambda n, adapter, c: observer.calibrationPercept(adapter, c), rows.append)
        if verbose:
            print('Start: both gratings %.2f cd/m² / Lfull %.4f -> start contrasts red %.4f, green %.4f %s'
                  % (startLuminance, Lfull, start['red'], start['green'], notes or ''))
            print('%5s %7s %8s %8s %8s %7s %9s %8s  %s' % (
                'trial', 'adapter', 'red_c', 'green_c', 'response', 'switch', 'nonmixed', 'swRate', 'clamp'))
            for r in rows:
                print('%5d %7s %8.4f %8.4f %8s %7s %9d %8s  %s' % (
                    r['trial'], r['adapter'], r['redContrast'], r['greenContrast'], r['response'],
                    '-' if r['isSwitch'] is None else r['isSwitch'], r['nNonMixed'],
                    '-' if r['switchRate'] is None else '%.2f' % r['switchRate'], r['clamp']))
            print('Summary:', summary)
        # checks on every trial: contrast only changes after a non-switch, and in the right direction
        prev = None
        for r in rows:
            assert MIN_CONTRAST <= r['redContrast'] <= MAX_CONTRAST and MIN_CONTRAST <= r['greenContrast'] <= MAX_CONTRAST
            if prev is not None:
                assert r['adapter'] == (prev['adapter'] if prev['response'] == 'mixed' else prev['response'])
            if r['isSwitch'] is False:
                boosted = otherColour(r['response'])
                if r['newRedContrast'] / r['newGreenContrast'] == r['redContrast'] / r['greenContrast']:
                    # only allowed once both gratings are pinned (one at the ceiling, the other at the floor)
                    assert 'floor' in r['clamp']
                else:
                    assert (r['newRedContrast'] / r['newGreenContrast'] > r['redContrast'] / r['greenContrast']) == (boosted == 'red')
            else:
                assert (r['newRedContrast'], r['newGreenContrast']) == (r['redContrast'], r['greenContrast'])
            prev = r
        assert rows[0]['adapter'] == firstAdapter
        if not summary['calib_failed']:
            assert rows[-1]['nNonMixed'] >= MIN_NONMIXED and rows[-1]['switchRate'] > SWITCH_THRESHOLD
        return summary, rows

    print('=== 1. Simulated calibration (rolling window, seed 1) ===')
    simulate(SimulatedObserver(seed=1), verbose=True)

    print('\n=== 2. Ceiling clamp ===')
    new, note = stepContrasts({'red': 0.95, 'green': 0.50}, 'red')
    print('boost red from red 0.95 / green 0.50 ->', new, '|', note)
    assert new['red'] == MAX_CONTRAST and abs(new['red'] / new['green'] - 1.1 * 0.95 / 0.50) < 1e-4

    print('\n=== 3. Observer who never switches -> MAX_TRIALS safety cap ===')
    stubborn = SimulatedObserver(seed=2, pMixed=0.0)
    stubborn.calibrationPercept = lambda adapter, c: (adapter, 1.0)
    summary, rows = simulate(stubborn, verbose=False)
    print('Summary:', summary, '| clamp events:', sum(bool(r['clamp']) for r in rows))
    assert summary['calib_failed'] and summary['n_calib_trials'] == MAX_TRIALS

    print('\n=== 4. Rolling vs cumulative switch-rate window (same observer, 20 seeds) ===')
    for window in ('rolling', 'cumulative'):
        SWITCH_RATE_WINDOW = window
        results = [simulate(SimulatedObserver(seed=s), verbose=False)[0] for s in range(20)]
        print('%-10s mean trials %.1f, failed %d/20' % (
            window, np.mean([r['n_calib_trials'] for r in results]), sum(r['calib_failed'] for r in results)))
    SWITCH_RATE_WINDOW = 'rolling'

    print('\n=== 5. Worked priming-score example (one real round: 42 rivalry + 6 mock trials) ===')
    records = ([{'cue': 'R', 'response': resp, 'isMock': False} for resp in 'R' * 14 + 'G' * 5 + 'M' * 2]
               + [{'cue': 'G', 'response': resp, 'isMock': False} for resp in 'G' * 12 + 'R' * 6 + 'M' * 3]
               + [{'cue': cue, 'response': resp, 'isMock': True} for cue, resp in zip('RGRGRG', 'MMRMGM')])
    score, counts = primingScore(records)
    print('counts:', counts)
    num = counts['n_RR'] + counts['n_GG'] + 0.5 * (counts['n_RM'] + counts['n_GM'])
    den = sum(counts.values())
    print('numerator   = n_RR + n_GG + 0.5*(n_RM + n_GM) = 14 + 12 + 0.5*(2 + 3) = %.1f' % num)
    print('denominator = n_RR + n_GG + n_RG + n_GR + n_RM + n_GM = 14 + 12 + 5 + 6 + 2 + 3 = %d' % den)
    print('priming_score = %.1f / %d = %.6f   (mock trials ignored; n_mock_incorrect = %d)' % (
        num, den, score, sum(r['isMock'] and r['response'] != 'M' for r in records)))
    assert counts == {'n_RR': 14, 'n_RG': 5, 'n_RM': 2, 'n_GR': 6, 'n_GG': 12, 'n_GM': 3}
    assert abs(score - 28.5 / 42) < 1e-12

    print('\n=== 6. Worked mock bias example (12 mock trials from the two real rounds) ===')
    mocks = [{'cue': cue, 'response': resp, 'isMock': True} for cue, resp in zip('RGRGRGRGRGRG', 'RGMMRMRRMMGM')]
    for rec in mocks:
        print('  cue %s, response %s -> %3.0f%%' % (rec['cue'], rec['response'], mockTrialBias(rec['cue'], rec['response'])))
    bias, flag = mockBiasScore(mocks)
    print('mock_bias_score = (4 x 100 + 6 x 50 + 2 x 0) / 12 = %.2f%%  -> over %.2f%%? %s' % (bias, MOCK_BIAS_THRESHOLD, flag))
    assert abs(bias - 700 / 12) < 1e-9 and flag is False
    assert mockBiasScore([{'cue': 'R', 'response': 'R', 'isMock': True}] * 12) == (100.0, True)
    # 4 congruent + 8 mixed = 66.666...%, which is not over the threshold
    assert mockBiasScore([{'cue': 'R', 'response': 'R', 'isMock': True}] * 4
                         + [{'cue': 'G', 'response': 'M', 'isMock': True}] * 8) == (800 / 12, False)
    # 5 congruent + 7 mixed = 70.83% -> flagged
    assert mockBiasScore([{'cue': 'G', 'response': 'G', 'isMock': True}] * 5
                         + [{'cue': 'R', 'response': 'M', 'isMock': True}] * 7)[1] is True
    print('\nAll self-test checks passed.')


# if running this experiment as a script...
if __name__ == '__main__':
    if SELFTEST:
        runSelfTest()
        sys.exit()
    # call all functions in order
    if not TESTING:
        expInfo = showExpInfoDlg(expInfo=expInfo)
    thisExp = setupData(expInfo=expInfo)
    logFile = setupLogging(filename=thisExp.dataFileName)
    win = setupWindow(expInfo=expInfo)
    setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)
    run(
        expInfo=expInfo, 
        thisExp=thisExp, 
        win=win,
        globalClock='float'
    )
    saveData(thisExp=thisExp)
    quit(thisExp=thisExp, win=win)
