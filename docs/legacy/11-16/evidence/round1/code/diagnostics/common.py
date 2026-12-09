import hashlib
import json
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return plain(value.tolist())
    if isinstance(value, float) and (value != value or abs(value) == float('inf')):
        return None
    return value


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def status(directory, state, **extra):
    write(Path(directory) / 'status.json', {'status': state, 'pid': os.getpid(), 'updated_at': stamp(), **extra})
    print(json.dumps(plain({'time': stamp(), 'status': state, **extra}), ensure_ascii=False), flush=True)
