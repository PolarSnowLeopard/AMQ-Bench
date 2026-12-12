# AMQ-Bench measurement definitions

All computational scores use the range 0–1. Tables display scores on 0–100.
There is no intermediate rounding. Each approach has the same 269 instances.
The study evaluates 19 existing approaches and two AMQ-Wrap configurations.

## Availability

`A = int(d1_build_success and d1_service_health)`. The saved health outcome covers
MCP connection and nonempty tool discovery. Unavailable instances have Q=0;
their U is undefined and is excluded from conditional means.

## Usability

The nine observations are computed from `d2_tool_schemas` and
`gov_probe_details`. The authoritative
implementation is `amq_bench/scoring.py`.

| Symbol | Observable interface attribute | Calculation |
|---|---|---|
| d | Tool-description coverage | Nonempty descriptions / tools |
| l | Description-length adequacy | min(mean whitespace-delimited word count of nonempty descriptions / 25, 1) |
| x | Lexical distinction | Minimum pairwise Jaccard distance of lowercase whitespace-delimited description word sets; 1 when fewer than two descriptions are present |
| p | Parameter documentation | Documented parameters / parameters; schema descriptions take precedence over the Google-style Args parser |
| c | Declared constraints | Parameters with at least one of enum, default, format, pattern, minimum, maximum / parameters |
| r | Return-description signal | Tool descriptions containing any of return, output, result, produce, generate, respond, yield / tools |
| j | Response-format signal | Stored `structured=true` outcomes / tools with recorded valid-input probes |
| e | Error-handling signal | Stored `error_handled=true` / invalid-input probes with an error_handled field |
| s | Error-specificity signal | Both error_handled and error_specific true / the same invalid-input probe denominator |

The corresponding measurements are zero when the parameter or invalid-probe
denominator is zero. Parameter types remain in the
schemas but are not an additional scored atomic measure.

```
TSS = (d + l + x) / 3
ACS = (p + c) / 2
RI  = (r + j) / 2
EFQ = (e + s) / 2
U   = (TSS + ACS + RI + EFQ) / 4
```

These are measured interface properties, not semantic-correctness labels.
Description coverage, lexical distance, JSON parsing, and error keywords retain
their implemented meanings. The four-component mean is conditional on A=1.

## Utility and AQS

V=1 when A=1 and the instance-specific script or the conditional supplementary
verification passes. All other task-verification outcomes receive V=0. The saved
method labels for these checks are `verify_script` and `verify_script+llm_verify`.

```
Q_i = A_i * (U_i + V_i) / 2     # Q_i=0 when A_i=0
AQS = sum(Q_i for all 269 instances) / 269
```

Task Pass counts verified passes. Full-denominator Utility is passes / 269;
conditional task conversion is passes / accessible services. It does not
establish task-relevant service contribution. The recorded testing agent is
GPT-5.4 and the conditional supplementary verifier is GPT-4o-mini.

The optional `--skip-d3` mode performs interface analysis only and does not report
Utility or AQS. An interface-collection error is recorded explicitly; an aggregate
Usability or AQS is not computed without the required interface observations.
