# CausalImpact

**An estimand-first, assumption-aware platform for causal inference and experimentation.**

[![ci](https://github.com/M-Mashreghi/CausalImpact/actions/workflows/ci.yml/badge.svg)](https://github.com/M-Mashreghi/CausalImpact/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![version](https://img.shields.io/badge/version-0.1.0-informational)

Most analytics code answers "what number does this regression print?". CausalImpact
answers "what is the causal effect, under which assumptions, and how much should we trust
it?". It makes you state the question precisely before any model runs, checks the data
and the design before estimating, and refuses to label a result causal when its
diagnostics fail.

```text
Question → Design + DAG → Estimand → Identification → Diagnostics → Estimator
        → Sensitivity / robustness → Assumption-aware report (+ reproducibility bundle)
```

<p align="center">
  <img src="docs/images/cli_run.png" width="820" alt="Running a study from the command line">
</p>

## Screenshots

| Diagnostics dashboard: synthetic control (Iran example) | Diagnostics dashboard: randomized experiment |
|---|---|
| <img src="docs/images/dashboard_synthetic_control.png" width="420" alt="Synthetic control diagnostics"> | <img src="docs/images/dashboard_experiment.png" width="420" alt="Experiment diagnostics"> |
| **Observational study: propensity overlap** | **Policy panel: difference-in-differences** |
| <img src="docs/images/dashboard_observational.png" width="420" alt="Overlap diagnostics"> | <img src="docs/images/dashboard_panel.png" width="420" alt="Panel diagnostics"> |

<details>
<summary>Generated assumption-aware report (click to expand)</summary>
<p align="center"><img src="docs/images/report.png" width="720" alt="Generated report"></p>
</details>

## Contents

- [Screenshots](#screenshots)
- [What it does](#what-it-does)
- [Outputs](#outputs)
- [Typical uses](#typical-uses)
- [Quickstart](#quickstart)
- [Running your own study](#running-your-own-study)
- [Using it from Python](#using-it-from-python)
- [Using it over HTTP](#using-it-over-http)
- [Dashboards](#dashboards)
- [Methods reference](#methods-reference)
- [Data you need](#data-you-need)
- [Worked example: sanctions and inflation in Iran](#worked-example-sanctions-and-inflation-in-iran)
- [Reproducibility and the run registry](#reproducibility-and-the-run-registry)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Development](#development)
- [Continuous integration](#continuous-integration)
- [What it will not do](#what-it-will-not-do)
- [Status and roadmap](#status-and-roadmap)
- [Documentation](#documentation)
- [Tech stack](#tech-stack)

## What it does

You describe a study (treatment, outcome, population, assignment mechanism, causal
graph, assumptions) and provide a dataset. CausalImpact then:

1. **Validates the design.** A study moves through `Draft → Validated → AnalysisReady`
   and cannot be analysed until every identification field is filled in and every
   required assumption is justified. Adjustment sets are checked against your DAG
   (mediators, colliders and post-treatment variables are refused).
2. **Runs trust diagnostics first.** Sample-ratio mismatch, assignment integrity,
   attrition, covariate balance, propensity overlap, pre-trends, cluster counts, donor
   fit. A blocking diagnostic **withholds the estimate** instead of reporting a
   misleading one.
3. **Estimates the declared estimand** (ITT, ATE, ATT, ATC, ATO) with an estimator that
   is allowed to target it. Estimators cannot silently switch estimands.
4. **Reports** the estimate with uncertainty, every diagnostic, the assumptions (marked
   testable or untestable), robustness checks, limitations and full provenance.
5. **Makes it reproducible.** Every run has a fingerprint over data, design, estimator,
   seed and code version, and can be exported as a bundle that re-runs bit-for-bit.

Every result carries exactly one interpretation label:

| Label | Meaning |
|---|---|
| **Causal estimate supported under stated assumptions** | all blocking diagnostics pass; assumptions are justified |
| **Suggestive; important diagnostics/assumptions unresolved** | an estimate is shown, but warnings remain |
| **Causal interpretation not supported** | a blocking diagnostic failed; the causal label is refused |

## Outputs

| Output | What it is | Where |
|---|---|---|
| Effect estimate | point estimate, SE, CI, p-value, sample sizes, estimand id | `AnalysisResult.estimate` / API JSON |
| Interpretation status | one of the three labels above | every result and report |
| Diagnostics | SRM, attrition, balance (Love-plot data), overlap histograms and ESS, weight distributions, event-study and pre-trend tests, placebo tests | `AnalysisResult.diagnostics`, dashboard |
| Report | Markdown report with design, result, diagnostics, robustness, assumptions, limitations, reproducibility, method references | `report.md` in each bundle |
| Reproducibility bundle | data + design + estimand + DAG + run spec + result + report, all SHA-256 hashed | `export_bundle` / `rerun_bundle` |
| Registry | SQLite store of designs, runs and invalidation history (runs are never overwritten) | `data/causalimpact.db` |
| Benchmarks | bias, RMSE and CI coverage of estimators on simulated data with known truth | `scripts/research_gates.py` |

## Typical uses

| You want to… | Use | Estimand |
|---|---|---|
| Decide whether to ship an A/B test | SRM + attrition checks, difference in means/proportions, CUPED or regression adjustment, guardrails with multiple-testing correction, ship / no-ship / inconclusive / blocked label | ITT |
| Size an experiment before launch | power, MDE and sample-size engine (continuous or binary metrics, unequal allocation, CUPED gain) | planning only |
| Evaluate a programme without randomisation | DAG-checked adjustment set, propensity scores, overlap diagnostics, matching, IPW / overlap weights, outcome regression, doubly robust AIPW | ATE / ATT / ATC / ATO |
| Estimate the effect of a shock on a single unit (one country, region, firm) | synthetic control with in-space and in-time placebo tests | ATT of the treated unit |
| Evaluate a policy rolled out at one point in time | panel validation, 2x2 and multi-period difference-in-differences, event study, pre-trend test, cluster-robust SEs | ATT |
| Check how fragile a result is | pre-declared specification grid (every spec reported), trimming / truncation sensitivity, estimator comparison with estimand-compatibility checks | — |
| Look for heterogeneous effects | pre-specified subgroups (confirmatory) vs. holdout-validated exploration (always labelled exploratory) | subgroup ITT/ATE |
| Validate a method before trusting it | simulated data with known effects, bias / coverage benchmarks, overlap stress tests, failure-mode suite | — |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the locked
dependencies.

```bash
git clone https://github.com/M-Mashreghi/CausalImpact.git
cd CausalImpact
uv sync --extra dev

uv run pytest -m "not simulation" -n 6            # fast tests (~1 min)
uv run pytest -n 6                                 # all 733 tests incl. simulations (~2-4 min)
uv run python scripts/demo_release.py              # 3 demo analyses -> artifacts/demo_release/
uv run python examples/ab_test.py                  # a full A/B analysis in Python, prints the report
```

`demo_release.py` runs a randomized experiment (ITT), an observational study (AIPW, ATE)
and a policy panel (DiD, ATT) on synthetic data with known effects, prints each result
and writes a reproducibility bundle per analysis. Open `report.md` in any bundle to read
the full report.

Step-by-step guide for Windows PowerShell: [docs/QUICKSTART.md](docs/QUICKSTART.md).

## Running your own study

Put your data in a CSV file and describe the study in a JSON file, then:

```bash
uv run python scripts/run_analysis.py --data my_data.csv --study my_study.json --out results/my_study
```

The script prints the interpretation, the estimate and any blocking problems, and writes
a reproducibility bundle (`report.md`, `result.json`, …) to `--out`. If the design cannot
become AnalysisReady it lists what is missing and exits with code 1.

A study file has four parts:

```jsonc
{
  "estimand": {                       // what you want to estimate
    "estimand_id": "att_my_policy",
    "type": "ATT",                    // ITT | ATE | ATT | ATC | ATO
    "treatment": "treatment_start",
    "outcome": "outcome",
    "target_population": { "name": "...", "description": "...", "inclusion_criteria": ["..."] },
    "description": "..."
  },
  "design": {                         // the identification story
    "title": "...", "research_question": "...",
    "design_family": "panel",         // randomized_experiment | observational | panel
    "unit_of_analysis": "...", "assignment_mechanism": "...", "time_zero": "...",
    "interference_assessment": "...", "missingness_plan": "...",
    "inference_unit": "...", "sensitivity_plan": "...", "primary_analysis": "..."
    // plus target_population, treatment, outcome
  },
  "assumption_justifications": {      // one entry per required assumption
    "parallel_trends": "...", "no_anticipation": "..."
  },
  "run": {                            // estimator configuration and seed
    "estimator": { "kind": "synthetic_control", "placebo_period": 2007 },
    "seed": 2026
  }
}
```

[`examples/iran_sanctions/study.json`](examples/iran_sanctions/study.json) is a complete
study file to copy from. The allowed `estimator.kind` values are listed in the
[methods reference](#methods-reference).

## Using it from Python

[`examples/ab_test.py`](examples/ab_test.py) is a complete, runnable example. In short:

```python
design = StudyDesign(...)                      # question, treatment, outcome, population,
                                               # assignment, assumptions with justifications
design = design.transition(VALIDATED, ...).transition(
    ANALYSIS_READY, readiness_check=DesignReadinessValidator(estimands, dags))

spec = RunSpec(estimator=DifferenceInMeansConfig(treatment=...),
               diagnostics=DiagnosticsConfig(experiment=...), seed=1)
result = execute(AnalysisService(estimands, dags), design, spec, data)

print(result.interpretation, result.estimate)
print(render_markdown(build_report(result)))
```

## Using it over HTTP

```bash
uv run uvicorn --factory causalimpact.api.server:build_app   # http://127.0.0.1:8000, docs at /docs
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/estimands` | register the target estimand |
| `GET` | `/estimands/{estimand_id}` | read an estimand |
| `POST` | `/dags`, `/adjustment-sets` | register the causal graph and adjustment set |
| `POST` | `/designs` | create a study design (Draft) |
| `GET` | `/designs/{design_id}` | read a design |
| `POST` | `/designs/{design_id}/transitions` | Draft → Validated → AnalysisReady (validated) |
| `POST` | `/designs/{design_id}/runs` | run: estimator config + records + diagnostics |
| `GET` | `/designs/{design_id}/runs` | list the runs of a design |
| `GET` | `/runs/{run_id}` | full result: estimate, diagnostics, interpretation |
| `GET` | `/health`, `/ready` | liveness and readiness |

Callers only send whitelisted, typed estimator configurations; the API never builds
arbitrary Python objects. Results persist in the SQLite registry.

## Dashboards

```bash
uv run streamlit run src/causalimpact/dashboard/designer_app.py      # study designer
uv run streamlit run src/causalimpact/dashboard/diagnostics_app.py   # diagnostics viewer
docker compose up --build                                            # API :8000 + dashboard :8501
```

- **Study designer** walks you through a design and only promotes it to AnalysisReady
  when every required field and justified assumption is present.
- **Diagnostics dashboard** opens a bundle folder (or `result.json`) and shows the
  estimate, interpretation, balance, overlap, weights, event-study and placebo plots.

The dashboards contain no causal math; they call the same services as the API.

## Methods reference

Estimators available through study files and the API (`estimator.kind`):

| `kind` | Method | Design family | Estimand |
|---|---|---|---|
| `difference_in_means` | difference in means (Welch interval) | randomized_experiment | ITT |
| `difference_in_proportions` | difference in proportions | randomized_experiment | ITT |
| `regression_adjusted` | Lin (2013) regression adjustment, HC2 variance | randomized_experiment | ITT |
| `cuped` | CUPED pre-period variance reduction | randomized_experiment | ITT |
| `outcome_regression` | outcome regression / g-computation (bootstrap SE) | observational | ATE / ATT / ATC |
| `weighting` | IPW, stabilized, ATT, ATC or overlap weights (`scheme`: `ipw`, `stabilized`, `att`, `atc`, `overlap`) | observational | ATE / ATT / ATC / ATO |
| `aipw` | doubly robust augmented IPW | observational | ATE / ATT |
| `did_2x2` | two-period difference-in-differences | panel | ATT |
| `did_single_cohort` | multi-period DiD for one adoption cohort (`comparison`: `never_treated` or `not_yet_treated`) | panel | ATT |
| `synthetic_control` | synthetic control with donor diagnostics, in-space and in-time placebos | panel | ATT |

Also available as library functions: propensity-score matching (ATT) with matched-sample
diagnostics, overlap/positivity diagnostics and effective sample size, event-study and
pre-trend tests, cluster-robust inference, power / MDE / sample size, guardrail metrics
with Bonferroni / Holm / BH correction, specification grids, trimming sensitivity,
pre-specified and exploratory subgroup analysis, and the simulation suite (known-effect
data generators, bias / RMSE / coverage benchmarks, stress and failure-mode tests).

## Data you need

- **Experiments:** one row per unit with an id, the assigned arm and the outcome
  (optionally pre-period covariates). Arms and allocation are declared up front.
- **Observational studies:** one row per unit with a 0/1 treatment, the outcome and
  pre-treatment covariates, each declared with its measurement timing (covariates
  measured after treatment are refused).
- **Panels:** one row per unit × period with `unit_id`, `period`, `treatment_start`
  (empty for never-treated units) and `outcome`.

Column types and contracts: [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md).

## Worked example: sanctions and inflation in Iran

[`examples/iran_sanctions`](examples/iran_sanctions) estimates how the 2012 tightening of
sanctions on Iran changed its annual CPI inflation in 2012–2015, with a synthetic control
built from 141 donor countries (World Bank data, 1996–2015).

```bash
uv run python scripts/run_analysis.py \
    --data examples/iran_sanctions/inflation.csv \
    --study examples/iran_sanctions/study.json \
    --out artifacts/iran_sanctions
```

The tool estimates **+13.6 percentage points** (placebo-based 95% interval 9.2 to 18.1),
but labels it **Suggestive**, not causal: the pre-treatment fit is mediocre, Iran ranks
only 22 of 142 among placebos (p = 0.155), and the in-time placebo in 2007 already shows
a gap. This is the platform working as intended: it shows the number and says plainly why
it should not be read as a proven effect. The full write-up is in the
[example README](examples/iran_sanctions/README.md).

## Reproducibility and the run registry

- Every run stores a **fingerprint** over data hash, design, estimand, estimator config,
  seed and code version. Identical inputs give identical fingerprints.
- `export_bundle` writes the data, design, estimand, DAG, run spec, result and report to
  a folder with a SHA-256 `manifest.json`; `rerun_bundle` re-executes it and checks that
  the result matches bit-for-bit (a tampered file raises `BundleIntegrityError`).
- The **registry** (SQLite) never overwrites a run. A wrong run is invalidated, with the
  reason kept in its history:

  ```bash
  uv run python scripts/invalidate_run.py --db data/causalimpact.db --run run_<id> --reason "..."
  ```

`scripts/demo_release.py` and the Iran example write ready-made bundles to
`artifacts/demo_release/` and `artifacts/iran_sanctions/` (generated locally, not
committed).

## Configuration

Settings come from environment variables ([`.env.example`](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `CAUSALIMPACT_ENV` | `development` | `development`, `test` or `production` |
| `CAUSALIMPACT_DB_URL` | `sqlite:///./data/causalimpact.db` | registry database |
| `CAUSALIMPACT_LOG_LEVEL` | `INFO` | log level (structured logs, no data values are logged) |

Deployment notes: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Project layout

```text
src/causalimpact/
  domain/          StudyDesign, AnalysisRun, estimands, variables, assumptions, fingerprints
  validation/      data contracts and schema checks
  ingestion/       dataset versioning and hashing
  dags/            causal graphs and adjustment-set validation
  design/          assumption catalog and design readiness checks
  diagnostics/     shared balance diagnostics
  estimators/      estimator base class, OLS, design matrices, cluster-robust SEs
  experiments/     integrity, SRM, balance, attrition, estimators, CUPED, power, decisions
  observational/   eligibility, propensity, overlap, matching, weighting, outcome regression, AIPW
  panel/           panel contract, DiD, multi-period DiD, event study, pre-trends, synthetic control, placebos
  sensitivity/     specification grids, weight trimming
  heterogeneity/   pre-specified subgroups, exploratory guardrails
  simulation/      data generators, benchmarks, coverage, stress and failure-mode suites
  services/        analysis service, estimator factory, comparison, registry, study files
  reporting/       assumption-aware report builder
  api/             FastAPI application
  dashboard/       Streamlit study designer and diagnostics dashboard
  config/          settings and observability
tests/             unit/, integration/, simulation/, e2e/
scripts/           run_analysis, demo_release, research_gates, make_demo_data, invalidate_run
examples/          ab_test.py, iran_sanctions/
artifacts/         example reproducibility bundles
docs/              design, protocols, runbook, task plan
```

Layering rules and invariants: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Development

```bash
uv sync --extra dev
uv run ruff check src tests scripts          # lint
uv run ruff format src tests scripts         # format
uv run mypy                                  # strict type checking
uv run pytest -m "not simulation" -n auto    # unit, integration and e2e tests
uv run pytest -m simulation -n auto          # Monte Carlo / known-truth simulations
```

Test markers: `integration`, `simulation`, `e2e`. Warnings are treated as errors.
Adding a dependency means updating `uv.lock` and `requirements.lock` together
(`uv lock`, then `uv export --frozen --no-dev --extra dashboard --no-emit-project -o requirements.lock`).

## Continuous integration

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push
to `main` and every pull request:

| Job | Checks |
|---|---|
| lint and types | `ruff check`, `ruff format --check`, `mypy --strict` |
| tests | unit, integration and e2e tests |
| research gates | simulation suite plus `scripts/research_gates.py`: estimator bias within tolerance, CI coverage near nominal, every injected failure mode detected |
| security | `uv.lock` up to date, `requirements.lock` in sync, `pip-audit` for known vulnerabilities |

A change that makes an estimator biased or a diagnostic blind fails CI even if all unit
tests pass.

## What it will not do

- It does not take a question in plain language; you must define the design.
- It never proves an assumption: unconfoundedness and parallel trends are reported as
  assumptions, and diagnostics can only weaken or support them.
- It refuses rather than extrapolates: poor overlap, sample-ratio mismatch, differential
  attrition or a detected pre-trend block the causal label.

## Status and roadmap

Version **0.1.0**. The full **Core** track is complete, plus synthetic control and placebo
tests: **53 of 65 planned tasks**, 733 passing tests, CI with known-truth research gates.

Not yet implemented (**Advanced** track):

| Area | Task |
|---|---|
| Experiments | 2.9 clustered / stratified experiment inference · 2.11 ratio and heavy-tailed metrics · 2.12 sequential monitoring / peeking guardrails |
| Observational | 3.8 cross-fitting and double ML · 3.10 negative-control falsification hooks |
| Panel | 4.7 group-time ATT for staggered adoption · 4.8 heterogeneity-robust dynamic event study |
| Sensitivity and heterogeneity | 5.2 unmeasured-confounding sensitivity · 5.6 CATE baseline · 5.7 honest tree / forest · 5.8 policy / targeting value |
| Simulation | 7.5 nuisance misspecification and cross-fitting tests |

Until 4.7 and 4.8 land, staggered-adoption designs should not be analysed with the
single-cohort DiD. Progress ledger: [docs/TASKS.md](docs/TASKS.md); full plan with
completion records: [docs/PROJECT_PHASES_AND_TASKS.md](docs/PROJECT_PHASES_AND_TASKS.md).

## Documentation

| Document | Contents |
|---|---|
| [QUICKSTART](docs/QUICKSTART.md) | install and try everything locally (Windows) |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | layers, contracts, invariants |
| [DIAGRAMS](docs/DIAGRAMS.md) | workflow and component diagrams |
| [DESIGN_PROTOCOL](docs/DESIGN_PROTOCOL.md) | what a design must contain |
| [DATA_CONTRACT](docs/DATA_CONTRACT.md) | expected columns and types |
| [CAUSAL_ASSUMPTIONS](docs/CAUSAL_ASSUMPTIONS.md) | assumptions per design family |
| [REPORTING_STANDARD](docs/REPORTING_STANDARD.md) | what every report contains |
| [EVALUATION_PROTOCOL](docs/EVALUATION_PROTOCOL.md) | how estimators are validated |
| [DEPLOYMENT](docs/DEPLOYMENT.md) | Docker and environment setup |
| [RUNBOOK](docs/RUNBOOK.md) | operations, recovery, result invalidation |
| [SECURITY](docs/SECURITY.md) | secrets, logging, dependencies |
| [RELEASE_CHECKLIST](docs/RELEASE_CHECKLIST.md) | steps before a release |
| [ROADMAP](docs/ROADMAP.md) | longer-term direction |
| [REFERENCES](docs/REFERENCES.md) | methodological references |
| [PROJECT_PHASES_AND_TASKS](docs/PROJECT_PHASES_AND_TASKS.md) | full task plan with completion records |

## Tech stack

Python 3.12 · numpy / pandas / scipy (transparent estimator implementations) · pydantic ·
FastAPI · Streamlit · SQLite · pytest · ruff · mypy · Docker · GitHub Actions.

## License

Proprietary (see `pyproject.toml`). All rights reserved.
