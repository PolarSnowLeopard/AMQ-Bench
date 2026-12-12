#!/usr/bin/env python3
"""Validate the AMQ-Bench dataset or its ZIP archive without running dataset code."""
from io import BytesIO
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASET_DOI = '10.5281/zenodo.25127459'
ARCHIVE_NAME = 'AMQ_Bench_Dataset.zip'
ARCHIVE_SHA256 = 'dd2e71ac6de8da5539d54bbba8cf93c8c56b389a25984e6d041e2a71b0c45635'
ENGLISH_SHA256 = '109033fd3974226ca82b5d5790ad89e06660b8d5d6eb315aa705209e07870a98'


def validate_archive(path):
    """Check the complete release and its manifest in memory without extraction."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f'Archive checksum mismatch. Download {ARCHIVE_NAME} from https://doi.org/{DATASET_DOI}.')
    with zipfile.ZipFile(BytesIO(payload)) as package:
        checksums = json.loads(package.read('SHA256SUMS.json'))
        for name, digest in checksums.items():
            if hashlib.sha256(package.read(name)).hexdigest() != digest:
                raise ValueError(f'Checksum mismatch for {name}.')
        return _validate_data(zipfile.Path(package, 'data/'))


def validate(data_dir=ROOT / 'data'):
    return _validate_data(Path(data_dir))


def _validate_data(data_dir):
    corpus = data_dir / 'amq_bench.jsonl'
    if not corpus.exists():
        raise ValueError(f'Install {ARCHIVE_NAME} from https://doi.org/{DATASET_DOI}. See data/README.md.')
    content = corpus.read_bytes()
    if hashlib.sha256(content).hexdigest() != ENGLISH_SHA256:
        raise ValueError('Dataset checksum mismatch. Expected the AMQ-Bench English release.')
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if len(rows) != 269 or len({r['sample_id'] for r in rows}) != 269:
        raise ValueError('Expected 269 unique benchmark instances.')
    repositories = {r['repo_info']['url'].rstrip('/').removesuffix('.git') for r in rows}
    if len(repositories) != 126:
        raise ValueError('Expected 126 repository identities.')
    manifest = json.loads((data_dir / 'repository_snapshots/manifest.json').read_text())
    for row in rows:
        repo = row['repo_info']
        if not repo['url'].startswith('artifact://'):
            continue
        item = manifest[repo['url']]
        relative = Path(item['file'])
        if relative.is_absolute() or len(relative.parts) < 2 or relative.parts[0] != 'data' or '..' in relative.parts:
            raise ValueError('Invalid source-snapshot path.')
        archive = data_dir.joinpath(*relative.parts[1:]).read_bytes()
        if hashlib.sha256(archive).hexdigest() != item['sha256']:
            raise ValueError('Source-snapshot checksum mismatch.')
        if repo.get('commit', repo.get('commit_sha')) != item['commit_sha']:
            raise ValueError('Source-snapshot revision mismatch.')
        with zipfile.ZipFile(BytesIO(archive)) as z:
            if z.testzip() is not None:
                raise ValueError('Corrupted source snapshot.')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--data-dir', type=Path, default=ROOT / 'data', help='Installed data directory (default: data/).')
    source.add_argument('--zip', type=Path, help=f'Check {ARCHIVE_NAME} directly, before installation.')
    args = parser.parse_args()
    try:
        if args.zip:
            validate_archive(args.zip)
        else:
            validate(args.data_dir)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f'{error}\n')
    print('PASS: AMQ-Bench English dataset, 269 instances, 126 repositories. Checksums verified.')
