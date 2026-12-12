# Install the dataset

Download `AMQ_Bench_Dataset.zip` from [Zenodo](https://doi.org/10.5281/zenodo.25127459).
It contains 269 instances from 126 repositories.

| File | SHA-256 |
|---|---|
| `AMQ_Bench_Dataset.zip` | `dd2e71ac6de8da5539d54bbba8cf93c8c56b389a25984e6d041e2a71b0c45635` |
| `data/amq_bench.jsonl` | `109033fd3974226ca82b5d5790ad89e06660b8d5d6eb315aa705209e07870a98` |

Run the following commands from the repository root, adjusting the download
path as needed. The extraction step preserves existing files, including this
README.

```sh
archive="$HOME/Downloads/AMQ_Bench_Dataset.zip"
python3 scripts/validate_dataset.py --zip "$archive"
unzip -n "$archive" 'data/*' -x 'data/README.md'
python3 scripts/validate_dataset.py
```

The first command verifies the archive and each file listed in
`SHA256SUMS.json`. Both checks validate the corpus, instance and repository
counts, and the pinned source snapshot. To check an extracted copy elsewhere,
run `python3 scripts/validate_dataset.py --data-dir /path/to/data`.

Expected files include `amq_bench.jsonl`, `PROVENANCE.json`, the repository-snapshot
manifest and archive, and the optional 30-instance subset.

The default generation and evaluation entry points read `data/amq_bench.jsonl`.
Two instances reference `artifact://linezolid`, resolved locally using
`data/repository_snapshots/`. Preserve these files when installing the dataset.

Downloaded data are ignored by Git. The validation command uses the standard
library and does not execute dataset verification code or make network requests.
