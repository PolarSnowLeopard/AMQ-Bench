"""Resolve the two local repository references without changing their source."""
from pathlib import Path
import hashlib
import json
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def materialize_snapshot(url, commit_sha, destination):
    """Return False for normal upstream URLs; otherwise copy the verified snapshot.

    Only a fresh local Git scaffold is created; no author identity or original
    history is included. The original pinned source is checked by archive hash.
    No code from the source repository is executed.
    """
    if not url.startswith('artifact://'):
        return False
    manifest = json.loads((ROOT/'data/repository_snapshots/manifest.json').read_text())
    item = manifest[url]
    assert commit_sha == item['commit_sha'], 'Pinned source commit mismatch'
    archive = ROOT/item['file']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==item['sha256']
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            path=(dest/info.filename).resolve()
            assert path.is_relative_to(dest), 'Unsafe archive path'
            if info.is_dir(): path.mkdir(parents=True,exist_ok=True)
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(z.read(info))
    subprocess.run(['git','init','--quiet',str(dest)],check=True,capture_output=True)
    return True
