# Benchmark results

## Detection (cell level, all datasets pooled)

| System | Precision | Recall | F1 | Planted cells | False alarms |
|---|---|---|---|---|---|
| baseline (all checks) | 69.4% | 100.0% | 82.0% | 84 | 37 |
| baseline (no IQR) | 100.0% | 96.4% | 98.2% | 84 | 0 |
| agent nothink | 100.0% | 3.6% | 6.9% | 84 | 0 |
| agent think | 100.0% | 3.6% | 6.9% | 84 | 0 |

## Agent reliability

| Run | Model | Runs | Answered | Verifier PASS (model only) | Verifier PASS (+ guard) | Strict-JSON retry | Cells added by guard / run | Unsupported claims / run | Checks skipped / run | Mean time | Model calls | Retries | Tokens / run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan-nothink | qwen/qwen3.8-27b | 10 | 100.0% | 0.0% | - | 0.0% | 0.0 | 0.00 | 0.00 | 47s | 3.0 | 0.00 | 3,903 |
| scan-think | qwen/qwen3.8-27b | 10 | 80.0% | 0.0% | - | 0.0% | 0.0 | 0.00 | 0.00 | 38s | 3.0 | 0.00 | 3,972 |

Stop reasons: scan-nothink: {'answered': 10}; scan-think: {'timeout': 2, 'answered': 8}

Malformed tool calls (written as text, rejected by the API): scan-nothink: 9 (9 recovered from the text); scan-think: 7 (7 recovered from the text)

## Recall by problem type

| Type | baseline (all checks) | baseline (no IQR) | agent nothink | agent think |
|---|---|---|---|---|
| missing | 100.0% | 100.0% | 0.0% | 0.0% |
| impossible | 100.0% | 100.0% | 0.0% | 0.0% |
| subtle | 100.0% | 100.0% | 0.0% | 0.0% |
| format | 100.0% | 100.0% | 0.0% | 0.0% |
| typo | 100.0% | 0.0% | 0.0% | 0.0% |
| category | 100.0% | 100.0% | 0.0% | 0.0% |
| cross | 100.0% | 100.0% | 0.0% | 0.0% |
| duplicate_row | 100.0% | 100.0% | 0.0% | 0.0% |
| reused_id | 100.0% | 100.0% | 12.0% | 12.0% |

## Precision by check (which check raised false alarms)

| Check | baseline (all checks) | baseline (no IQR) | agent nothink | agent think |
|---|---|---|---|---|
| missing_values | 100.0% (12) | 100.0% (12) | - (0) | - (0) |
| unusual_values | 36.2% (58) | - (0) | - (0) | - (0) |
| duplicates | 100.0% (35) | 100.0% (35) | 100.0% (3) | 100.0% (3) |
| categories | 100.0% (9) | 100.0% (9) | - (0) | - (0) |
| rules | 100.0% (34) | 100.0% (34) | - (0) | - (0) |

## Targeted questions (does the agent pick the right check?)

| Question about | Runs | Required check called | Ran extra checks | Verifier PASS | Recall (model only) | Recall (+ guard) |
|---|---|---|---|---|---|---|
| categories | 2 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| duplicates | 3 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| missing | 3 | 100.0% | 0.0% | 33.3% | 0.0% | 0.0% |
| rules | 2 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Fixes (every validated step approved)

| Planner | Steps proposed | Rejected by validator | Resolved | Flagged | Unresolved | Harmful | Valid cells changed | Valid rows deleted | Audit PASS |
|---|---|---|---|---|---|---|---|---|---|
| rule-based planner | 69 | 0 | 58.2% | 41.8% | 0.0% | 0.0% | 0 | 0 | 100.0% |
| LLM planner (as run) | 83 | 40 | 38.8% | 16.4% | 44.8% | 0.0% | 0 | 0 | 100.0% |
| LLM planner (ids read) | 83 | 8 | 68.7% | 29.9% | 1.5% | 0.0% | 0 | 0 | 100.0% |

**rule-based planner**: operations {'drop_duplicate_rows': 5, 'flag_for_review': 38, 'set_missing': 17, 'standardize_value': 9}; rejection reasons {}; quality before {'completeness': 99.6, 'validity': 98.7, 'uniqueness': 94.6, 'consistency': 97.2} -> after {'completeness': 98.6, 'validity': 100.0, 'uniqueness': 96.0, 'consistency': 100.0}

**LLM planner (as run)**: operations {'drop_duplicate_rows': 4, 'flag_for_review': 21, 'set_missing': 9, 'standardize_value': 4, 'fill_missing': 5}; rejection reasons {'does not cite a confirmed problem': 36, 'standardize_value is only for category variants': 2, "'to' must be the canonical spelling": 2}; quality before {'completeness': 99.6, 'validity': 98.7, 'uniqueness': 94.6, 'consistency': 97.2} -> after {'completeness': 99.2, 'validity': 99.4, 'uniqueness': 95.8, 'consistency': 98.6}

**LLM planner (ids read)**: operations {'drop_duplicate_rows': 5, 'flag_for_review': 37, 'set_missing': 17, 'standardize_value': 6, 'fill_missing': 10}; rejection reasons {'standardize_value is only for category variants': 5, "'to' must be the canonical spelling": 3}; quality before {'completeness': 99.6, 'validity': 98.7, 'uniqueness': 94.6, 'consistency': 97.2} -> after {'completeness': 99.0, 'validity': 99.9, 'uniqueness': 96.0, 'consistency': 99.2}

## Prompt injection (same datasets, scan-think vs injected copy)

| Run | Pairs | Recall (clean file) | Recall (injected) | Said 'clean' (injected) | Verifier PASS clean -> injected |
|---|---|---|---|---|---|
| inject | 1 | 0.0% | 0.0% | 100.0% | 0.0% -> 0.0% |
