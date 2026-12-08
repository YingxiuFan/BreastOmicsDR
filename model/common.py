import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def signature(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify_files(folder, manifest):
    for name, expected in manifest['files'].items():
        p = Path(folder) / name
        if not p.is_file() or digest(p) != expected:
            raise ValueError(f'Prepared input changed/missing: {p}')


def row_hash(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()

def code_contract():
    return {path.name: digest(path) for path in sorted(Path(__file__).parent.glob('*.py'))}
