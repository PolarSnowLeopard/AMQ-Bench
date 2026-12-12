# AMQ-Bench

**AMQ-Bench** evaluates Model Context Protocol (MCP) services constructed
from software repositories. It measures whether a service builds, starts,
and exposes tools to a client (Availability), how well the interface supports
tool use (Usability), and whether a testing agent completes the task (Utility).

This repository also includes **AMQ-Wrap**, a workflow that designs tools,
generates an MCP service, and uses diagnostic feedback to repair it.

```sh
git clone https://github.com/PolarSnowLeopard/AMQ-Bench.git
cd AMQ-Bench
```

## Dataset

Download `AMQ_Bench_Dataset.zip` from [Zenodo](https://doi.org/10.5281/zenodo.25127459).
It contains **269 instances from 126 repositories**. From the repository root,
verify the archive, extract the data, and check the installation.

```sh
archive="$HOME/Downloads/AMQ_Bench_Dataset.zip"
python3 scripts/validate_dataset.py --zip "$archive"
unzip -n "$archive" 'data/*' -x 'data/README.md'
python3 scripts/validate_dataset.py
```

Adjust the archive path to match your download. Validation uses the Python
standard library and runs offline. See [data setup](data/README.md) for
checksums and the [dataset description](docs/DATASET.md) for field definitions.

## Installation and use

Use Linux, Python 3.11 or later, and Docker. Model access requires your own API credentials.

```sh
python3 -m pip install -r requirements.txt
cp .env.example .env
# Set LLM_API_KEY and LLM_BASE_URL in the repository-root .env.
# Both AMQ-Bench and AMQ-Wrap read this configuration.
```

Generate and evaluate one service using the direct LLM baseline.

```sh
python3 scripts/run_baseline.py --model openai/gpt-5.4 --baseline-id example --sample meb_sympy_001
python3 scripts/run_benchmark.py --baseline-id example --sample meb_sympy_001
```

Run the same instance with AMQ-Wrap.

```sh
python3 -m pip install -r amq_wrap/requirements.txt
python3 amq_wrap/main.py --bench-data data/amq_bench.jsonl --output-dir submissions/example_wrap --model openrouter/openai/gpt-5.4 --sample meb_sympy_001
python3 scripts/run_benchmark.py --baseline-id example_wrap --sample meb_sympy_001
```

Each instance has one service-generation attempt with a 1,800-second wall-clock
budget, including repository preparation, model calls, generation, and internal
repair retries. The evaluator separately limits each submitted service's Docker
image build to 600 seconds. Generation writes `generation_status.json` with the
budget, elapsed time, and outcome.

These commands call models and may build and run Docker containers. Inspect the
upstream repositories and verification materials before executing new evaluations.
Other agent harnesses and Code2MCP use their original external tooling.

## Scoring

```text
TSS = (d + l + x) / 3
ACS = (p + c) / 2
RI  = (r + j) / 2
EFQ = (e + s) / 2
U   = (TSS + ACS + RI + EFQ) / 4
Q   = A * (U + V) / 2
```

Unavailable services have Q=0. Usability is reported conditionally on accessible
services. AQS averages Q over all benchmark instances. The nine measurements and
verification rules are documented in [MEASUREMENT.md](docs/MEASUREMENT.md).

## Source layout

- `amq_bench/` implements scoring and loads source snapshots.
- `amq_wrap/` contains the workflow, prompts, and dependency configuration.
- `scripts/` provides entry points for generation, evaluation, and dataset validation.
- `docs/` describes the measurements, implementation, and dataset.
- `tests/` contains offline checks.

Run the offline code checks with `python3 -m unittest discover -s tests -v`.
Implementation details and timing settings are in
[IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

## License and third-party material

The code retains its [research-use notice](LICENSE). The separate dataset
is distributed under the license listed on its Zenodo record.
Upstream repositories retain their original licenses. See the
[AMQ-Wrap dependency notices](amq_wrap/THIRD_PARTY_NOTICES.md) for details.
