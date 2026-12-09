#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
biopac_trigger_test.py -- check the BBTK USB TTL -> BIOPAC connection before a session.

Start an AcqKnowledge recording with the digital input channels visible, then run
this. It pulses each line on its own (0x01, 0x02, 0x04, 0x08, 0x10, then 0x20,
0x40, 0x80, which are expected NOT to work), then every code scl_story_task.py uses.
Each pulse is 1 s long so it's easy to see; the gap between pulses is 1 s.
"""
import time

import serial

PORT, BAUD = 'COM4', 115200      # match CONFIG in scl_story_task.py
PULSE, GAP = 1.0, 1.0

ser = serial.Serial(PORT, BAUD, write_timeout=0)
ser.write('RR'.encode()); ser.flush(); time.sleep(0.1)


def pulse(code, label):
    print('{:>3}  0x{:02X}  {}'.format(code, code, label))
    ser.write('{:02X}'.format(code).encode()); ser.flush()
    time.sleep(PULSE)
    ser.write('00'.encode()); ser.flush()
    time.sleep(GAP)


try:
    print('--- single lines (lines for 0x20-0x80 reportedly dead) ---')
    for bit in range(8):
        pulse(1 << bit, 'line bit {}'.format(bit))
    print('--- task codes ---')
    from scl_story_task import CODES, STORY_NUMBERS
    for name, code in CODES.items():
        if name.endswith('_base'):
            for story, n in STORY_NUMBERS.items():
                pulse(code + n, '{} {}'.format(name[:-5], story))
        else:
            pulse(code, name)
finally:
    ser.write('00'.encode()); ser.flush()
    ser.close()
