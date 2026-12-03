"""Shared scientific configurations with independent seed attempts and receipts."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import re
from pathlib import Path

from impls.runtime.artifacts import read, sha, stamp, write


def config_identity(scientific):
    encoded = json.dumps(scientific, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def ensure_campaign_root(root):
    root=Path(root)
    if (root/'protocol.json').exists() or (root/'request.json').exists():
        raise ValueError(f'Use a campaign directory; this path is an already registered immutable run: {root}')


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield stream


@contextmanager
def submission(root):
    """Preserve failed registrations without replacing the last usable request."""
    root = Path(root).resolve()
    ensure_campaign_root(root)
    with locked(root/'registration.lock'):
        folder = root/'requests'
        folder.mkdir(exist_ok=True)
        numbers = [int(p.name.removeprefix('request_')) for p in folder.glob('request_*')
                   if p.name.removeprefix('request_').isdigit()]
        request = folder/f'request_{max(numbers, default=-1)+1:04d}'
        request.mkdir()
        write(request/'request.json', dict(campaign_root=str(root), request=str(request)))
        write(request/'status.json', dict(status='registering', started=stamp()))
        try:
            yield request
            registered_request(request)
        except BaseException as error:
            write(request/'status.json', dict(status='registration_failed', at=stamp(),
                                             error=f'{type(error).__name__}: {error}'))
            raise
        write(root/'active_request.json', dict(request=str(request)))


def register(directory, scientific, seeds, *, request):
    digest = config_identity(scientific)
    label = f"{scientific['body']}_{scientific['method']}_{digest}"
    if scientific.get('maze_scale') in ('medium','large'):
        label=f"{scientific['body']}_{scientific['maze_scale']}_{scientific['method']}_{digest}"
    root = Path(directory) / label
    with locked(root / 'group.lock'):
        config = root / 'config.json'
        expected = dict(schema_version=1, config_id=digest, scientific=scientific)
        if config.exists():
            if read(config) != expected:
                raise ValueError(f'Group configuration collision or modification: {root}')
        else:
            write(config, expected)
        tasks = read(root / 'tasks.json') if (root / 'tasks.json').exists() else dict(seeds=[], requests=[])
        tasks['seeds'] = sorted(set(tasks['seeds']) | set(seeds))
        if request not in tasks['requests']:
            tasks['requests'].append(request)
        write(root / 'tasks.json', tasks)
        for seed in seeds:
            (root / f'seed_{seed:03d}').mkdir(exist_ok=True)
    return dict(path=str(root.resolve()), config_id=digest, config_sha256=sha(config))


def verify(group):
    root = Path(group['path'])
    saved = read(root / 'config.json')
    if sha(root / 'config.json') != group['config_sha256'] or config_identity(saved['scientific']) != group['config_id']:
        raise ValueError(f'Experiment group identity changed: {root}')
    return saved['scientific']


def registered_request(root):
    root=Path(root).resolve()
    if (root/'active_request.json').exists():
        root=Path(read(root/'active_request.json')['request'])
    if not (root/'protocol.json').is_file():
        status = read(root/'status.json') if (root/'status.json').is_file() else {}
        raise ValueError(f'Incomplete request registration at {root}: {status}')
    protocol=read(root/'protocol.json')
    for name,digest in protocol['files'].items():
        if sha(root/name)!=digest:
            raise ValueError(f'Registered submission changed: {name}')
    return root,read(root/'config.json')


def verify_result(path):
    result = read(path)
    if result.get('status') != 'completed' or not result.get('verified_files'):
        raise ValueError(f'Incomplete result receipt: {path}')
    for name, digest in result['verified_files'].items():
        if sha(name) != digest:
            raise ValueError(f'Completed artifact changed: {name}')
    return result


def publish_result(seed_root, result, files):
    checked = {str(Path(path).resolve()): sha(path) for path in files}
    receipt = dict(result, status='completed', verified_files=checked)
    write(Path(seed_root) / 'result.json', receipt)
    return receipt


def summarize(root):
    root = Path(root)
    with locked(root / 'group.lock'):
        allocation = read(root / 'tasks.json')
        rows = []
        for seed in allocation['seeds']:
            folder = root / f'seed_{seed:03d}'
            status = dict(seed=seed, status='pending')
            if (folder / 'result.json').exists():
                try:
                    result = verify_result(folder / 'result.json')
                    status.update(status='completed', checkpoint=result.get('checkpoint'),
                                  checkpoint_sha256=result.get('checkpoint_sha256'),
                                  updates=result.get('updates'), source=result.get('source'),
                                  successes=result.get('successes'),episodes=result.get('episodes'),summary=result.get('summary'))
                except (ValueError, OSError, KeyError) as error:
                    status.update(status='invalid', reason=str(error))
            elif (folder / 'status.json').exists():
                status.update(read(folder / 'status.json'))
                status['seed'] = seed
                if status.get('attempt'):
                    log=Path(status['attempt'])/'stdout.log'
                    if log.exists():
                        with log.open('rb') as stream:
                            stream.seek(max(0,log.stat().st_size-131072))
                            text=stream.read().decode(errors='replace')
                        updates=re.findall(r'UPDATE_OK step=(\d+)\r?\n',text)
                        if updates:status['logged_updates']=int(updates[-1])
            rows.append(status)
        completed = sum(row['status'] == 'completed' for row in rows)
        summary = dict(at=stamp(), completed=completed, planned=len(rows), seeds=rows)
        write(root / 'status.json', summary)
        evaluation=read(root/'config.json')['scientific'].get('kind')=='graph_evaluation'
        lines = ['# 实验组结果', '', f"已完成 {completed}/{len(rows)} 个登记 seed。", '',
                 '| Seed | 状态 | 成功 / 回合 | 结果 |' if evaluation else '| Seed | 状态 | 最近日志 / 已验证更新数 | checkpoint |',
                 '|---:|---|---:|---|']
        for row in rows:
            target=row.get('summary') if evaluation else row.get('checkpoint')
            link=f'[结果]({target})' if target else ''
            value=f"{row['successes']} / {row['episodes']}" if evaluation and row.get('episodes') is not None else f"{row.get('logged_updates','—')} / {row.get('updates') or '—'}"
            lines.append(f"| {row['seed']} | {row['status']} | {value} | {link} |")
        (root / 'FINDINGS.md').write_text('\n'.join(lines) + '\n')
    return summary


def campaign_index(root):
    """One stable entry page for all scientific groups referenced by submissions."""
    root=Path(root)
    with locked(root/'index.lock'):
        grouped={}
        superseded=[]
        incomplete=[]
        for request in sorted((root/'requests').glob('request_*')):
            status=request/'status.json'
            state=read(status) if status.exists() else {}
            if state.get('status') in ('registering','registration_failed') or not (request/'protocol.json').exists():
                incomplete.append(dict(request=str(request), **state))
                continue
            if status.exists() and read(status).get('status')=='superseded_before_execution':
                superseded.append(str(request))
                continue
            file=request/'tasks.json'
            if not file.exists():continue
            for task in read(file)['tasks']:
                group=task['group']
                grouped[group['config_id']]=group
        lines=['# 实验组索引','','同一配置的各个 seed 汇总在对应实验组中。','',
               '| 身体 | 方法 | 配置编号 | 已完成 seed | 实验组 |','|---|---|---|---|---|']
        for ident,group in grouped.items():
            science=verify(group)
            state=summarize(group['path'])
            lines.append(f"| {science['body']} | {science['method']} | {ident[:12]} | {state['completed']}/{state['planned']} | [结果]({group['path']}/FINDINGS.md) |")
        if incomplete:
            lines.extend(('', '## 未完成的登记', ''))
            lines.extend(f"- [{Path(row['request']).name}]({row['request']}): {row.get('error', row.get('status', 'incomplete'))}"
                         for row in incomplete)
        (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
        write(root/'groups.json',dict(groups=list(grouped.values()),superseded_before_execution=superseded,
                                     incomplete_registrations=incomplete))
