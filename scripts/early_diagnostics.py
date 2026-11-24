#!/usr/bin/env python3
"""Run a Round 1–3 diagnostic module from its OGPC source tree."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', choices=('1', '2', '3'))
    parser.add_argument('module', help='Diagnostic module, for example cli, runner, or verify')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    runtime = project / 'vendor/diagnostics' / f'round{args.round}'
    if not args.module.isidentifier() or not (runtime / 'diagnostics' / f'{args.module}.py').is_file():
        parser.error(f'Unknown diagnostic module for Round {args.round}: {args.module}')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (runtime, project))),
               PYTHONSAFEPATH='1', OGPC_ROOT=str(project))
    os.execve(sys.executable, [sys.executable, '-m', f'diagnostics.{args.module}', *args.args], env)


if __name__ == '__main__':
    main()
