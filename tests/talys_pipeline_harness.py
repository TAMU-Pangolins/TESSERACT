"""Run talys_opt_with_unc.main() end to end against the deterministic fake TALYS.

Used by test_talys_observable.py. Running this file with --regenerate-golden
rewrites the exclusive-path golden outputs in fixtures/talys_observable from
the current code; those files were generated from commit 7fbe619, before the
fit_observable and fit_rate_source options existed. The golden test runs the
7fbe619 module itself (from git) on the same machine when it can, since the
last bit of a Powell fit differs between platforms.
"""
import contextlib
import io
import math
import os
from pathlib import Path
import shutil
import stat
import sys
from unittest.mock import patch

import numpy as np

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'talys_observable'
GOLDEN_NPZ = FIXTURES / 'golden_exclusive.npz'
GOLDEN_LOG = FIXTURES / 'golden_exclusive.log'
GOLDEN_INPUTS = FIXTURES / 'golden_exclusive_inputs.txt'
REFERENCE_COMMIT = '7fbe619'

CONFIG = """[basics]
reaction = 22Mg(a,p)25Al
projectile_Z = 2
projectile_A = 4
target_Z = 12
target_A = 22
ejectile_Z = 1
ejectile_A = 1
residual_Z = 13
residual_A = 25
[talys]
method = Powell
maxiter = 2
xtol = 1e-2
ftol = 1e-2
exp_file = {exp_file}
talys_output_dir = {out_root}
debug_every = 0
e_fit_min = 1.0
talys_grid_step = 0.1
prior_rel_std = 0.5
{extra}
\\opt
rvadjust a 1.0 0.8 1.2
T 13 25 2.0 1.0 5.0
\\opt
"""


def write_data(path):
    """Twenty 0.2 MeV bins from 1.1 to 4.9 MeV with a fixed pseudo-random scatter."""
    rows = ['# E_cm sigma dsigma  dE=0.2']
    for i in range(20):
        e = 1.1 + 0.2 * i
        lab = e * 26.0 / 22.0
        sigma = 400.0 * math.exp(-14.0 * 1.05 / math.sqrt(lab)) / (1.0 + math.exp((lab - 5.0) / 1.0))
        sigma *= 1.0 + 0.08 * math.sin(3.0 * i)
        rows.append(f'{e!r},{sigma!r},{0.1 * sigma!r}')
    path.write_text('\n'.join(rows) + '\n')


def run_pipeline(root, extra='', env=None, argv_extra=(), module=None):
    """Run module.main() (default: talys_opt_with_unc) in root; return (npz, log, stdout)."""
    if module is None:
        import talys_opt_with_unc as module
    optimizer = module

    root = Path(root)
    bin_dir = root / 'bin'
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / 'talys'
    shutil.copy(FIXTURES / 'fake_talys.py', fake)
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    exp_file = root / '22Mg_ap_25Al_integrated_xs_dE_0.2_run0.csv'
    write_data(exp_file)
    out_root = root / 'talys_opt'
    cfg_path = root / 'tesseract.in'
    cfg_path.write_text(CONFIG.format(exp_file=exp_file, out_root=out_root, extra=extra))
    scratch = root / 'tmp'
    scratch.mkdir(exist_ok=True)
    environment = {'PATH': f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                   'TMPDIR': str(scratch), 'MPLBACKEND': 'Agg',
                   'FAKE_TALYS_LOG': str(root / 'talys_inputs.txt')}
    environment.update(env or {})
    argv = ['talys_opt_with_unc.py', '--input', str(cfg_path), *argv_extra]
    import tempfile
    saved_structure = os.environ.pop('TALYS_STRUCPATH', None)
    with patch.dict(os.environ, environment), patch.object(sys, 'argv', argv), \
         patch.object(tempfile, 'tempdir', str(scratch)), \
         contextlib.redirect_stdout(io.StringIO()) as captured:
        try:
            optimizer.main()
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise
        finally:
            if saved_structure is not None:
                os.environ['TALYS_STRUCPATH'] = saved_structure
    npz = out_root / 'RUN_0' / f'talys_results_{exp_file.stem}.npz'
    return npz, out_root / 'talys_optimization.out', captured.getvalue()


def load_reference_module(commit=REFERENCE_COMMIT):
    """talys_opt_with_unc.py as of commit, imported from git; None when git or the commit is absent."""
    import importlib.util
    import subprocess
    import tempfile
    repo = Path(__file__).resolve().parent.parent
    try:
        source = subprocess.run(['git', 'show', f'{commit}:talys_opt_with_unc.py'], cwd=repo,
                                capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    directory = Path(tempfile.mkdtemp(prefix='talys_reference_', dir=os.environ.get('TMPDIR')))
    path = directory / f'talys_opt_{commit}.py'
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(f'talys_opt_{commit}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shutil.rmtree(directory, ignore_errors=True)
    return module


def normalise_log(text, root):
    """Drop the timestamp and replace the temporary directory."""
    lines = [line for line in text.splitlines(keepends=True) if not line.startswith('Date/Time')]
    return ''.join(lines).replace(str(root), '<ROOT>')


def regenerate():
    import tempfile
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as directory:
        npz, log, _ = run_pipeline(directory)
        with np.load(npz, allow_pickle=False) as saved:
            np.savez(GOLDEN_NPZ, **{key: saved[key] for key in saved.files})
        GOLDEN_LOG.write_text(normalise_log(log.read_text(), directory))
        shutil.copy(Path(directory) / 'talys_inputs.txt', GOLDEN_INPUTS)
    print(f'wrote {GOLDEN_NPZ}, {GOLDEN_LOG} and {GOLDEN_INPUTS}')


if __name__ == '__main__':
    if '--regenerate-golden' in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        regenerate()
