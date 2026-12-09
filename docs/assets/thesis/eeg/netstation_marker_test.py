#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
netstation_marker_test.py -- check that every imagery-probe marker reaches
Net Station with its attributes.

Connects to Net Station with the settings in imagery_probe_task.py, starts a
recording, waits for the NTP drift model to warm up, then sends each event
code used by the task (with the same attributes a real trial carries), one
per second, and prints the clock/health summary. Afterwards, open the
recording in Net Station (or import it into BrainVision Analyzer) and check
that all codes and attributes are there, in this order:

    STRT REO_ REOE REC_ RECE PRAC BLK_ BL__ CUE_ W1__ ... W7__ END_ RATE BRK_ TEND

Run from PsychoPy Coder (no window is opened). This does not measure
marker-to-display latency; see README.md for the photodiode test.
"""

import time

from imagery_probe_task import CODES, CONFIG, DESCRIPTIONS

WARMUP_S = 30.0          # lets the 2.x provisional drift model engage


def main():
    import egi_pynetstation
    from egi_pynetstation.NetStation import NetStation   # works in 1.x and 2.x

    cfg = CONFIG
    print('egi-pynetstation version: {}'.format(getattr(egi_pynetstation, '__version__', '?')))
    print('Connecting to Net Station at {}:{} (NTP {})...'.format(
        cfg['ns_ip'], cfg['ns_port'], cfg['ntp_ip']))
    ns = NetStation(cfg['ns_ip'], cfg['ns_port'])
    try:
        ns.connect(ntp_ip=cfg['ntp_ip'], drift_warmup=True)
    except TypeError:                     # 1.x has no drift_warmup
        ns.connect(ntp_ip=cfg['ntp_ip'])
    ns.begin_rec()
    ns.send_event(event_type=CODES['exp_start'], label='ExperimentStart',
                  desc=DESCRIPTIONS[CODES['exp_start']], start=0.0)
    print('Recording. Waiting {:.0f} s for the clock model...'.format(WARMUP_S))
    time.sleep(WARMUP_S)

    attrs = {'ttyp': 'img', 'form': 'A', 'item': 'a shiny red apple',
             'itm#': 1, 'trl#': 1, 'blk#': 1}
    sequence = ([(CODES[k], 'test', {}) for k in
                 ('rest_eo_start', 'rest_eo_end', 'rest_ec_start', 'rest_ec_end',
                  'practice_start')] +
                [(CODES['block_start'], 'block', {'blk#': 1}),
                 (CODES['baseline'], attrs['item'], attrs),
                 (CODES['cue'], attrs['item'], attrs)] +
                [(code, attrs['item'], attrs) for code in CODES['windows']] +
                [(CODES['end'], attrs['item'], attrs),
                 (CODES['rating'], attrs['item'], dict(attrs, resp=3, rt__=0.8123)),
                 (CODES['break_start'], 'break', {}),
                 (CODES['task_end'], 'task_end', {})])

    for code, label, data in sequence:
        ns.send_event(event_type=code, label=label, desc=DESCRIPTIONS.get(code, code),
                      data=data)
        print('sent {}  {}'.format(code, data))
        time.sleep(1.0)

    ns.end_rec()
    if hasattr(ns, 'session_summary'):    # 2.x only
        print('\nNet Station session summary:')
        for k, v in ns.session_summary().items():
            print('  {}: {}'.format(k, v))
        errors = ns.event_errors()
        print('\nEvent send errors: {}'.format(errors if errors else 'none'))
    ns.disconnect()


if __name__ == '__main__':
    main()
