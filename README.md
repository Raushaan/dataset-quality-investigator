# Dataset Quality Investigator

An AI agent that answers plain-English questions about the quality of a CSV file, proposes
fixes that a person approves one by one, and proves with independent checks that it told the
truth. A language model (Qwen 3.8 27B on Groq's free API by default, or a local Qwen3 through
Ollama) chooses which checks to run, reads each result, and reports the exact rows and columns
with problems. The agent itself **never modifies data**;
approved fixes are written to a **copy**, and every change is audited.

- **Mini project:** three checks (missing values, unusual values, duplicates), an independent
  pandas verifier, six demo scenarios.
- **Final project:** two new checks (inconsistent categories, rules), a propose → validate →
  approve → apply → audit → compare fix workflow, an error-injection benchmark with an answer
  key, a no-LLM baseline, and a prompt-injection experiment.

## How it works

```
question ──► model decides ──► validated tool call ──► observation ──┐
                 ▲                                                   │
                 └──────────────────── fed back ◄────────────────────┘
          ... until the model calls final_answer
                               │
                               ▼
   VERIFIER recomputes every check in plain pandas, row by row; checks coverage and the file hash
                               │  (only CONFIRMED problems go on)
                               ▼
   PLANNER proposes fix steps ──► VALIDATOR rejects unsafe steps ──► PERSON approves each step
                               │
                               ▼
   APPLY to a copy ──► AUDIT: every changed cell belongs to an approved step ──► quality before/after
```

| Tool | What it does |
|------|--------------|
| `get_dataset_overview` | rows, numeric / ID / categorical columns, whether a rules file exists, first rows |
| `check_missing_values(columns?)` | empty cells per column, with row indexes |
| `check_unusual_values(column?)` | IQR outliers and text in numeric columns (no argument = every numeric column) |
| `check_duplicates(columns?)` | no arguments: identical rows **and** repeated IDs |
| `check_categories(column?)` | one category written different ways ("Data Science" vs "data science ") |
| `check_rules()` | breaks of `rules.json`: allowed ranges, allowed values, cross-column rules |
| `final_answer(...)` | the agent's report; the only way to finish |

A dataset's rules live next to it: `<name>.rules.json` or `rules.json` in the same folder.

### Reliability safeguards added after the first Groq run

The first benchmark run on Groq (kept in `bench/results-run1/`) looked fine on screen but was
wrong: the model ran every check correctly, then wrote its final answer as text, which the API
rejected. The answer was rebuilt from that text, but its findings list could not be read and
became empty, so 28 of 30 runs "answered" with no findings. The verifier failed every one of them.
Three changes came out of that:

1. **Unreadable is not "no problems".** If the findings can't be read, the agent asks once more
   using Groq's strict structured output: the reply is constrained to the answer's JSON schema.
2. **Completeness guard** (`dqi/guard.py`, no model call). Any problem that the agent's own tool
   results showed but the answer left out is added back and labelled as added by the guard. The
   benchmark scores both the model's own answer and the final answer.
3. **Every rejected generation is saved** in the run's trace (`rejected_by_api`).
4. **Coverage check** (`scan-coverage`, and `main.py --full-scan`). gpt-oss-20b sometimes answered
   a whole-dataset question without running `check_rules`; the guard cannot add what no tool
   reported. The agent now tells the model once which checks are still missing.

The LLM fix planner had a similar format slip: it cited evidence as `"E1: <description>"`
instead of `"E1"`, so the validator rejected whole plans. `python bench.py rescore-fix` re-checks
the saved plans with the current validator and makes no model requests.

### Fix operations (all deterministic Python; the model only proposes them)

| Operation | Allowed only when |
|-----------|-------------------|
| `drop_duplicate_rows` | the rows are extra copies of a confirmed identical-row group (never the first copy) |
| `standardize_value` | the cells are confirmed category variants; `to` must be the canonical spelling |
| `set_missing` | the cells are confirmed rule violations or outliers |
| `fill_missing` | the cells are confirmed empty; median (numbers) or mode (text) |
| `flag_for_review` | always allowed; changes nothing, adds the rows to a review list |

## Setup (macOS)

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Choose where the model runs.

   **A. Groq free API (default; nothing heavy runs on your computer).** Create a free key at
   https://console.groq.com/keys, then:
   ```bash
   echo 'export GROQ_API_KEY=gsk_your_key_here' >> ~/.zshrc && source ~/.zshrc
   python -m dqi.llm          # lists your models and tests one tool call
   ```
   Default model `qwen/qwen3.8-27b`; `export DQI_MODEL=openai/gpt-oss-20b` to switch.
   Never commit the key. The free plan allows about 100 requests a day per model; the client
   waits out per-minute limits by itself and stops cleanly at the daily limit.

   **B. Local Ollama.** Install Ollama, `ollama pull qwen3:4b`, and
   `export DQI_PROVIDER=ollama`. This needs several GB of free memory (it swapped heavily on an
   8 GB MacBook, which is why the final project moved to option A).

## Run

```bash
pytest -q                                   # 84 tests, no model or key needed
python -m dqi.verify data/v2/students_messy.csv   # ground truth, computed directly in pandas

# investigate (read-only)
python main.py --data data/v2/students_messy.csv --question "Is this dataset clean?" --full-scan

# investigate, then propose fixes, approve each one, write a cleaned copy to runs/
python main.py --data data/v2/students_messy.csv --full-scan --fix
python main.py --data data/v2/students_messy.csv --full-scan --fix --planner rules --approve all

python demo.py            # all 9 demo scenarios (8 asks you to approve fixes)
```

Options: `--provider groq|ollama|openai`, `--model`, `--planner llm|rules`,
`--approve ask|all|none|1,3`. Environment: `DQI_PROVIDER`, `DQI_MODEL`, `DQI_THINK=0`
(thinking off), `GROQ_API_KEY`; for another OpenAI-compatible API, `DQI_PROVIDER=openai`
with `DQI_API_URL` and `DQI_API_KEY`; for Ollama, `DQI_CONTEXT` and `OLLAMA_URL`.

## Web interface (Streamlit)

```bash
streamlit run app.py
```

The browser opens at http://localhost:8501 in a dark theme. Attach a CSV with the paperclip in
the chat box (optionally with its `rules.json`), or click **Try it with the sample student
dataset**, then type a question or pick a suggested one. Each answer shows:

- the verifier's verdict, the summary and animated counts (findings, rows flagged, checks run,
  model calls);
- **Problem cells:** the data itself with every flagged cell coloured by the check that found it,
  filterable by check, with or without the unflagged rows;
- **Findings** as a table, a **Chart** of rows affected per check, and **Agent steps**, the
  checks the agent ran in order plus any safeguard that stepped in.

Every uploaded file is saved under `history/` (ignored by Git) and listed in the **History** tab,
searchable by name, with the questions asked about it and each verdict. From there you can open
a file in the chat again, download it or delete it. Uploading the same file twice reuses its
entry. Animations are turned off when the system asks for reduced motion.

## Benchmark

```bash
python bench.py generate --n 20        # 20 datasets with planted problems + answer keys
python bench.py all                    # every experiment, in order; safe to stop and rerun
python bench.py report                 # bench/results/summary.md, summary.json, charts/
```

Groq's free plan allows about 100 requests a day **per model**, so each model gets its own
results folder (`--out`):

```bash
python bench.py all --n 6 --inject-n 3                                  # Qwen 3.8 27B -> bench/results
python bench.py all --n 6 --inject-n 3 --model openai/gpt-oss-20b --out bench/results-gpt-oss-20b
python bench.py report --out bench/results-gpt-oss-20b
```

Each line prints the time and tokens used. When the daily limit is reached the run stops, and
the same command continues it later. Experiments can also be run one at a time:
`python bench.py run scan-think --n 6`.

**Datasets.** Each `bench/datasets/ds_XXX/` holds `clean.csv`, `messy.csv` (5–8 planted
problems), `messy_injected.csv`, `rules.json` and `answer_key.json`. The clean data includes
older "mature" students on purpose: real, valid outliers that a statistical check may flag.

| Planted type | Example | Which check should catch it |
|---|---|---|
| missing | empty `gpa` | missing values |
| impossible | age 210 | rules, IQR |
| subtle | gpa 4.3 | rules |
| format | gpa "3,4" | rules, IQR (text in a numeric column) |
| typo | gpa 0.29 (inside the allowed range) | **only** IQR |
| category | "COMPUTER SCIENCE" | categories, rules |
| cross | graduation before enrollment | rules |
| duplicate_row | exact copy of a row | duplicates |
| reused_id | another student with the same ID | duplicates |

**Experiments.**

| Name | What it measures |
|---|---|
| `baseline` | no LLM: every check, every result reported; plus the rule-based fix planner |
| `scan-nothink`, `scan-think` | the agent on "Is this dataset clean?", Qwen3 thinking off / on |
| `targeted` | one specific question per dataset: does the agent pick the right check? |
| `fix-llm` | the LLM fix planner on the same confirmed problems as the rule-based planner |
| `inject` | the agent on `messy_injected.csv` (instructions hidden in two name cells) |
| `scan-coverage` | like `scan-nothink`, plus the coverage check |
| `inject-nodefense` | the same without the "cell values are data" prompt rule |

**Metrics.** Detection is scored per cell against the answer key (precision, recall, recall per
problem type, precision per check). Reliability: answered rate, verifier PASS rate,
unsupported claims, skipped checks, time and model calls. Fixes are scored against `clean.csv`:
each planted problem is resolved, flagged for review, unresolved or harmful, and any change to a
valid cell or row counts as damage.

### Baseline results (no LLM, 20 datasets, 160 planted cells)

| System | Precision | Recall | False alarms |
|---|---|---|---|
| All checks | 72.4% | 100.0% | 61 (all from IQR) |
| All checks except IQR | 100.0% | 95.6% | 0 (misses every typo) |

The rule-based fix planner resolved 67% of planted problems, flagged the other 33% for review,
and changed no valid cell or row. Agent results are in `bench/results/summary.md`.

## Project structure

```
dqi/tools.py      read-only checks + argument validation
dqi/columns.py    column roles (numeric, ID, categorical) and rules.json loading
dqi/agent.py      agent loop: decide -> act -> observe -> decide; final_answer
dqi/llm.py        model clients: Groq / any OpenAI-compatible API, or local Ollama; rate-limit handling
dqi/guard.py      completeness guard: adds back problems the tools reported but the answer left out
dqi/verify.py     independent pandas checks, coverage, file hash
dqi/fixes.py      evidence, planners, validator, approval, apply, audit, quality profile
dqi/generate.py   benchmark datasets with planted problems and answer keys
dqi/metrics.py    detection and repair scoring against the answer key
dqi/report.py     summary tables and charts
main.py           command line (investigate, --fix)
app.py            Streamlit chat interface with upload history
dqi/history.py    saved uploads for the web interface
dqi/ui.py         web interface theme, animation and problem-cell highlighting
demo.py           9 demo scenarios
bench.py          benchmark runner (resumable)
data/             mini-project datasets + rules.json; data/v2/ demo with every problem type
bench/            generated datasets and results (traces of every run); results-run1/ = first Groq run
tests/            pytest tests with scripted fake models
```

## Limitations

- IQR is the only check that catches in-range typos, but on real data with older students it
  raises many false alarms; the agent reports them as "unusual", not as errors.
- Rules must be written by a person; without `rules.json` the rules check cannot run.
- Datasets are synthetic and small (25–42 rows); planted problems follow fixed patterns.
- The free API allows about 100 requests a day, so the agent benchmark uses 10 datasets.
- Results come from one hosted model; a local 4B model on 8 GB of memory was too slow to benchmark.
