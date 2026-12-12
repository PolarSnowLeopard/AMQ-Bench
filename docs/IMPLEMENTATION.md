# Implementation notes

## Entry points

- `scripts/run_baseline.py`: direct-LLM generation using up to 30 repository files,
  8,000 characters per file, and temperature zero.
- `scripts/run_benchmark.py`: deployment, MCP access, tool-definition analysis,
  active probing, and task verification. Final scores use the [AMQ-Bench measurement definitions](MEASUREMENT.md).
- `amq_wrap/main.py`: AMQ-Wrap workflow with AST analysis, dependency-aware context,
  structured tool design, service generation, scripted checks, and LLM repair.
  The build/fix loop allows up to three repair retries.
- `amq_bench/scoring.py`: hierarchical equal-weight Usability and equal-weight AQS.
- `amq_bench/repositories.py`: local resolution of pinned source snapshots
  installed with the separate dataset.

The direct baseline script does not implement the external agent harnesses or
Code2MCP; those require their original tooling and accounts.

## Execution budgets

Every instance receives one service-generation attempt with a 1,800-second
wall-clock budget. `amq_bench/generation.py` runs the entire attempt in a worker
process and terminates its process group when the budget expires. The direct
baseline includes repository preparation, context selection, model generation,
and artifact writing. AMQ-Wrap includes S0–S3, all model calls, internal build
checks, and up to three repair retries within the same budget.

AMQ-Bench evaluation applies a separate 600-second Docker image-build timeout to
each submitted service. MCP access checks, interface probes, and task execution
follow that evaluation build. They are separate from service generation.

## Configuration

All entry points load `LLM_API_KEY` and `LLM_BASE_URL` from the repository-root
`.env`. AMQ-Wrap also accepts provider-specific environment variables. The default
AMQ-Wrap backbone is GPT-5.4; use `--model openrouter/openai/gpt-4o` for its GPT-4o
configuration. Both use the same workflow and execution budgets.

The task-execution agent defaults to GPT-5.4 and the supplementary verifier to
GPT-4o-mini. Final scores use the hierarchical equal-weight TSS/ACS/RI/EFQ and AQS
definitions in `docs/MEASUREMENT.md`. Cleanup targets only resources owned by the
current attempt.
