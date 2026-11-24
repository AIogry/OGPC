"""Read-only review of an OGPC Markdown plan, its local inputs and a proposed new output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from stat import S_ISDIR, S_ISREG
from urllib.parse import unquote, urlsplit

from impls.utils.baseline_support import baseline_artifact

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path("impls/exp/baseline")
OLD_CHECKOUT = Path("/home/eai/Research/CoGHP")
ARCHIVE = OLD_CHECKOUT / BASELINE
RAW_STORE = Path("/data/qijunrong/06-RL/offline-rl/data")
TEACHER_STORE = Path("/data/qijunrong/06-RL/offline-rl/exp/baseline")
# Inline links used by the repository's plans. Shell blocks and inline code can contain examples.
LINK = re.compile(r'''!?\[[^\]\n]*\]\(\s*(?:<([^>\n]+)>|([^\s)]+))(?:\s+["'][^\n]*?["'])?\s*\)''')


def plan_links(text):
    fence = None
    for line in text.splitlines():
        marker = re.match(r'^ {0,3}(`{3,}|~{3,})(.*)$', line)
        if fence:
            if marker and not marker[2].strip() and marker[1][0] == fence[0] and len(marker[1]) >= len(fence):
                fence = None
            continue
        if marker:
            fence = marker[1]
            continue
        line = re.sub(r'(`+).*?\1', '', line)
        for match in LINK.finditer(line):
            target = urlsplit(match[1] or match[2])
            if target.scheme == 'file' or (not target.scheme and not target.netloc and target.path):
                yield unquote(target.path)


def sha256(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def resolve_input(base, value):
    path = (base / Path(value).expanduser()).resolve()
    if path.is_relative_to(ROOT / BASELINE):
        return baseline_artifact(BASELINE / path.relative_to(ROOT / BASELINE)).resolve()
    if path.is_relative_to(ARCHIVE):
        return baseline_artifact(path).resolve()
    return path


def review(args):
    results = []

    def record(kind, path, ok, detail):
        results.append(dict(check=kind, path=str(path), ok=ok, detail=detail))

    plan = (ROOT / args.plan).resolve()
    local = plan.is_relative_to(ROOT) and plan.suffix.lower() == '.md' and plan.is_file()
    record('plan', plan, local, 'repository Markdown' if local else 'expected a Markdown file in this checkout')
    if not local:
        return results
    identity = sha256(plan)
    results[-1]['sha256'] = identity
    if args.reference:
        path = (ROOT / args.reference).resolve()
        match = path.is_file() and sha256(path) == identity
        record('reference', path, match, 'identical bytes' if match else 'missing or differs from plan')

    inputs = set()

    def check_input(kind, path):
        inputs.add(path)
        try:
            info = path.stat()
        except OSError as error:
            record(kind, path, False, str(error))
            return
        if path.suffix.lower() == '.py' and not path.is_relative_to(ROOT):
            record(kind, path, False, 'external Python source; locate the executable version in OGPC')
        elif S_ISDIR(info.st_mode):
            record(kind, path, True, 'directory')
        elif S_ISREG(info.st_mode):
            record(kind, path, True, f'{info.st_size} bytes')
        else:
            record(kind, path, False, 'expected file or directory')

    for link in dict.fromkeys(plan_links(plan.read_text(encoding='utf-8'))):
        check_input('link', resolve_input(plan.parent, link))
    for value in args.input:
        check_input('input', resolve_input(ROOT, value))
    for value, expected in args.expect_sha256:
        path = resolve_input(ROOT, value)
        check_input('input', path)
        if not results[-1]['ok']:
            continue
        if not re.fullmatch(r'[0-9a-fA-F]{64}', expected) or not path.is_file():
            record('digest', path, False, 'expected a file and 64 hexadecimal digits')
        else:
            found = sha256(path)
            record('digest', path, found == expected.lower(), found)

    base = (ROOT / args.output_base).resolve()
    output = (ROOT / args.output).resolve()
    archives = [OLD_CHECKOUT, RAW_STORE, TEACHER_STORE]
    if os.environ.get('OGPC_BASELINE_ARTIFACTS'):
        archives.append(Path(os.environ['OGPC_BASELINE_ARTIFACTS']).expanduser().resolve())
    # An explicitly configured artifact path may also be the current checkout's normal output base.
    in_archive = any(output.is_relative_to(p) for p in archives if p != (ROOT / BASELINE).resolve())
    in_input = any(output == p or (p.is_dir() and output.is_relative_to(p)) for p in inputs)
    proposed = ROOT / args.output
    reason = None
    if not output.is_relative_to(base) or output == base:
        reason = f'outside the designated output tree {base}, or equals the tree itself'
    elif output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / 'impls/exp'):
        reason = 'in-checkout run outputs belong under impls/exp'
    elif in_archive or in_input:
        reason = 'would write inside a read-only input or archive'
    elif output.exists() or proposed.is_symlink():
        reason = 'already exists; use a fresh attempt or the registered resume procedure'
    elif any(parent.is_file() or (parent.is_symlink() and not parent.is_dir()) for parent in proposed.parents):
        reason = 'an ancestor is not a directory'
    record('output', output, reason is None, reason or 'unused path; not created or reserved')
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path, help='Markdown plan in this OGPC checkout')
    parser.add_argument('--reference', type=Path, help='optional source plan to compare byte for byte')
    parser.add_argument('--input', action='append', default=[], help='also check this file or directory (repeatable)')
    parser.add_argument('--expect-sha256', metavar=('FILE', 'HEX'), nargs=2, action='append', default=[],
                        help='stream this input and check its registered digest (repeatable)')
    parser.add_argument('--output', type=Path, required=True, help='proposed fresh run directory')
    parser.add_argument('--output-base', type=Path, default=Path('impls/exp'), help='designated output tree')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    checks = review(args)
    passed = all(item['ok'] for item in checks)
    if args.json:
        print(json.dumps(dict(scope='static plan review', passed=passed, checks=checks), ensure_ascii=False, indent=2))
    else:
        for item in checks:
            mark = 'OK' if item['ok'] else 'FAIL'
            print(f"{mark}  {item['check']}  {item['path']}  {item.get('sha256', item['detail'])}")
        print('Static plan review only. Training, simulator and GPU were not invoked.')
    return 0 if passed else 1
