"""Fail on accidental credentials, model weights, databases or oversized files."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=ROOT)
    errors = []
    count = total = 0
    for raw in entries.split(b'\0'):
        if not raw:
            continue
        header, name = raw.split(b'\t', 1)
        mode, oid, stage = header.split()
        name = name.decode('utf-8')
        if mode not in [b'100644', b'100755']:
            errors.append((name, 'unsupported file mode')); continue
        data = subprocess.check_output(['git', 'cat-file', 'blob', oid.decode()], cwd=ROOT)
        count += 1; total += len(data)
        path = Path(name)
        if len(data) > 25 * 1024**2:
            errors.append((name, 'exceeds 25 MiB'))
        if path.suffix.lower() in {'.safetensors', '.pt', '.pth', '.bin', '.pem', '.key', '.sqlite3', '.db', '.zip'} or path.name.lower().startswith('.env'):
            errors.append((name, 'private or large artifact'))
        if re.search(rb'\bsk-[A-Za-z0-9_-]{16,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----', data):
            errors.append((name, 'potential credential'))
    for name, reason in errors:
        print(f'BLOCKED {name}: {reason}')
    print(f'Index checked: {count} files, {total / 1024**2:.2f} MiB; {len(errors)} issues')
    return bool(errors)

if __name__ == '__main__':
    sys.exit(main())
