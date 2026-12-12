# AMQ-Bench dataset

The [Zenodo archive](https://doi.org/10.5281/zenodo.25127459), `AMQ_Bench_Dataset.zip`,
contains 269 benchmark instances from 126 repositories. Installation
instructions and the archive checksum are in
[`data/README.md`](../data/README.md).

Each instance includes repository information, service construction requirements,
a usage task, reference information, and executable verification materials.

| Field | Meaning |
|---|---|
| sample_id | Stable instance identifier (`meb_*`) |
| repo_info | Repository URL, pinned commit, and wrapping information |
| wrap_intent | Service construction requirements |
| task.intent | Usage task for the testing agent |
| ground_truth | Expected capabilities and parameters |
| evaluation_criteria | Verification materials, including executable code |
| required_env | Environment requirements, when present |
| tags | Source and domain annotations |

Two instances use `artifact://linezolid`. AMQ-Bench resolves this URL locally
using the pinned source archive in `data/repository_snapshots/`.
`data/PROVENANCE.json` lists these instances and the original source is unchanged.

The dataset contains 121 self-collected instances, 55 adapted from ToolArena,
47 from ScienceAgentBench, and 46 from ResearchCodeBench. Usage-task difficulty
comes from `task.difficulty`, with 21 Easy, 125 Medium, and 123 Hard instances.
`repo_info.category` defines the L0–L3 wrapping classes.
The separate top-level `difficulty` field describes wrapping difficulty.
The optional `data/subsets/mini30.jsonl` file contains 30 instances selected from
the full corpus. `data/subsets/mini30_ids.json` lists their identifiers.
The full benchmark uses all 269 instances.

Upstream projects retain their own licenses. Verification scripts and repository
sources are executable material. Inspect them before running new evaluations.
