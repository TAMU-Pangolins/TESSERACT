#!/usr/bin/env python3
"""Deterministic stand-in for the TALYS executable, used by the optimizer tests.

Reads talys.inp from stdin and energies.txt from the working directory, and
writes ap.tot, binary.tot and (with astro y) astrorate.p in TALYS 1.95's
layouts. The binary proton cross section depends on rvadjust a; the
exclusive (a,p) cross section is the binary one times an exit fraction that
falls with energy and depends on T 13 25, which mimics the (a,2p) loss.

FAKE_TALYS_NO_BINARY=1 suppresses binary.tot. FAKE_TALYS_LOG=<path>
appends each input file to <path>. FAKE_TALYS_KILL=always makes every run
kill itself with SIGTERM (as a host's memory or process policy would);
FAKE_TALYS_KILL=<path> does so once, while <path> exists, and removes it.
FAKE_TALYS_KILL_ASTRO=1 kills only the astro y (rate) runs;
FAKE_TALYS_KILL_AFTER=<counter file>:<n> kills every run after the n-th.
FAKE_TALYS_SEGV_RV=<x> crashes with SIGSEGV when rvadjust a > x (a crash that
depends on the parameters). FAKE_TALYS_SEGV_AFTER=<counter file>:<n> crashes
with SIGSEGV on every run after the n-th (a host that breaks mid-fit).
FAKE_TALYS_FAIL=1 exits 1 on every run. FAKE_TALYS_NO_RATE=1 writes no
astrorate.p (a rate run that fails).
"""
import math
import os
import signal
import sys

lines = sys.stdin.read().splitlines()


def die(signum=signal.SIGTERM):
    os.kill(os.getpid(), signum)


kill = os.environ.get('FAKE_TALYS_KILL')
if kill == 'always' or (kill and os.path.exists(kill)):
    if kill != 'always':
        os.remove(kill)
    die()
if os.environ.get('FAKE_TALYS_KILL_ASTRO') == '1' and 'astro   y' in lines:
    die()
for variable, signum in (('FAKE_TALYS_KILL_AFTER', signal.SIGTERM),
                         ('FAKE_TALYS_SEGV_AFTER', signal.SIGSEGV)):
    after = os.environ.get(variable)
    if after:
        counter, limit = after.rsplit(':', 1)
        count = int(open(counter).read()) + 1 if os.path.exists(counter) else 1
        with open(counter, 'w') as fh:
            fh.write(str(count))
        if count > int(limit):
            die(signum)
segv = os.environ.get('FAKE_TALYS_SEGV_RV')
if segv:
    for line in lines:
        words = line.split()
        if words[:2] == ['rvadjust', 'a'] and float(words[2]) > float(segv):
            die(signal.SIGSEGV)
if os.environ.get('FAKE_TALYS_FAIL') == '1':
    sys.exit(1)

log = os.environ.get('FAKE_TALYS_LOG')
if log:
    with open(log, 'a') as fh:
        fh.write('\n'.join(lines) + '\n----\n')

values = {}
for line in lines:
    words = line.split()
    if len(words) >= 2:
        values[' '.join(words[:-1])] = words[-1]

rv = float(values.get('rvadjust a', '1.0'))
temperature = float(values.get('T 13 25', '2.0'))
with open('energies.txt') as fh:
    energies = [float(word) for word in fh.read().split()]


def binary(e):
    return 400.0 * math.exp(-14.0 * rv / math.sqrt(e))


def exclusive(e):
    return binary(e) / (1.0 + math.exp((e - 5.0) / (0.4 * temperature)))


# Real TALYS 1.95: astro y skips the cross-section output (talysreaction.f: no call
# output), and binary.tot needs filetotal, which defaults to y for > 1 energy.
astro = values.get('astro') == 'y'
filetotal = values.get('filetotal', 'y' if len(energies) > 1 else 'n').startswith('y')

with open(os.devnull if astro else 'ap.tot', 'w') as fh:
    fh.write('# a +  22Mg: Total exclusive   (a,p)   cross section\n#         \n#         \n')
    fh.write(f'# # energies = {len(energies):5d}\n')
    fh.write('#    E       Total     Discrete       Continuum  (a,gp)\n')
    for e in energies:
        s = exclusive(e)
        fh.write(f'{e:12.5E}{s:12.5E}{s:12.5E}{0.0:12.5E}{0.0:12.5E}\n')

if os.environ.get('FAKE_TALYS_NO_BINARY') != '1' and filetotal and not astro:
    names = ['gamma', 'neutron', 'proton', 'deuteron', 'triton', 'helium-3', 'alpha']
    with open('binary.tot', 'w') as fh:
        fh.write('# a +  22Mg Binary cross sections\n# \n# \n')
        fh.write(f'# # energies = {len(energies):5d}\n')
        fh.write('#    E       ' + ''.join(f'  {name:8s} ' for name in names) + '\n')
        for e in energies:
            row = [1e-3 * binary(e), 0.0, binary(e), 0.0, 0.0, 0.0, 0.0]
            fh.write(f'{e:12.5E}' + ''.join(f'{v:12.5E}' for v in row) + '\n')

if values.get('astro') == 'y' and os.environ.get('FAKE_TALYS_NO_RATE') != '1':
    grid = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
            0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    with open('astrorate.p', 'w') as fh:
        fh.write('# Reaction rate for  22Mg(a,p)\n#    T       Rate       MACS\n')
        for t9 in grid:
            fh.write(f'{t9:8.4f} {1e3 * rv * math.exp(-3.0 / max(t9, 0.1)):12.5E} {0.0:12.5E}\n')
