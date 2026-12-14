"""Runs every test and check in this folder against the tigramite in the repository root
(which must have causal_effects_as_cube.patch applied) and prints a summary.

    python dev/tests_patch/run_all.py            # from the repository root

A script passes if it exits without error, prints no line starting with "FAIL", and, where
an expected_*.txt file exists for it, prints exactly that output.
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = {  # script -> file with its expected output
    'compare_regression_unpatched.py': 'expected_regression_unpatched.txt',
    'compare_bootstrap_unpatched.py': 'expected_bootstrap_unpatched.txt',
    'check_shapes_table.py': 'expected_shapes_table.txt',
}

scripts = sorted(f for f in os.listdir(HERE)
                 if f.endswith('.py') and f not in ('run_all.py', '_setup.py'))
failed = []
for script in scripts:
    start = time.time()
    run = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE,
                         capture_output=True, text=True)
    out = run.stdout
    lines = out.splitlines()
    n_ok = sum(l.lstrip().startswith('OK') for l in lines)
    n_fail = sum(l.lstrip().startswith('FAIL') for l in lines)
    problems = []
    if run.returncode != 0:
        problems.append('error:\n' + run.stderr.strip()[-800:])
    if n_fail:
        problems.append('\n'.join(l for l in lines if l.lstrip().startswith('FAIL')))
    if script in EXPECTED:
        expected = open(os.path.join(HERE, EXPECTED[script])).read()
        if out.strip() != expected.strip():
            problems.append('output differs from ' + EXPECTED[script])
    status = 'FAIL' if problems else 'ok  '
    print(f"{status} {script:40s} {n_ok:3d} OK lines  ({time.time() - start:.0f} s)")
    for p in problems:
        print('     ' + p.replace('\n', '\n     '))
    if problems:
        failed.append(script)

print(f"\n{len(scripts) - len(failed)} of {len(scripts)} scripts passed.")
sys.exit(1 if failed else 0)
