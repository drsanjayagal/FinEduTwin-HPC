# FinEduTwin-HPC

**A Scalable Synthetic Academic--Financial Data Generation and Research
Benchmark Framework**

[![Tests](https://img.shields.io/badge/tests-41%20passing-brightgreen)](tests/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)](CHANGELOG.md)

FinEduTwin-HPC is a locally executable Python framework for generating
large-scale, longitudinal, relational synthetic data connecting student
academic performance, student financial conditions, institutional
resources, and institutional financial risk.

The framework supports research and experimentation in:

-   Joint modelling of student success and institutional financial risk.
-   Higher-education digital-twin and counterfactual scenario analysis.
-   Explainable machine learning on structured academic--financial data.
-   Reproducible large-scale data engineering and benchmarking.
-   Statistical, temporal, referential, fairness, privacy, and
    label-leakage audits.

> **Synthetic data, not formally private.** The dataset is generated
> without real student records, institutional records, or financial
> records. Synthetic generation is not equivalent to differential
> privacy. No differential-privacy mechanism or epsilon accounting is
> implemented. See
> [`docs/PRIVACY_AND_ETHICS.md`](docs/PRIVACY_AND_ETHICS.md).

## Project status

The DeepSeek project record reports the following generation results:

  ------------------------------------------------------------------------------------------
  Profile         Configuration                               Requested  Actual student-term
                                                   student-term records              records
  --------------- -------------------------------- -------------------- --------------------
  Development     `configs/development.yaml`                     10,000               12,793

  Validation      `configs/validation.yaml`                   1,000,000            1,284,465

  Medium          `configs/medium_10m.yaml`                  10,000,000           12,816,742

  Full scale      `configs/full_scale_100m.yaml`            100,000,000      **128,163,629**
  ------------------------------------------------------------------------------------------

The full-scale generation is reported as 56 batches on a four-core
Windows laptop with 12.7 GB RAM. The final partitioned Parquet dataset
is reported at approximately 5.9 GB.

**Validation-status note:** The project transcript contains inconsistent
statements about the final 100M validation state. Its release-status
checklist explicitly records the seven-validator suite as passed at 10M,
while instructing the user to run the strict 100M acceptance test. A
later manuscript conclusion states that all seven validators passed at
100M. Until the actual `validation/validation_summary.json` from the
100M output is checked into or attached to the release, this README does
not independently certify the 100M validation result. Run the command in
[Full validation](#full-validation) and publish the resulting report.

The transcript reports 41/41 tests passing. Re-run `pytest -q` against
the exact repository checkout before making a release claim.

## Architecture

The framework follows a layered, batch-oriented design:

1.  **Configuration:** YAML profiles are loaded and validated using
    Pydantic v2.
2.  **Dimensions:** institutions, programmes, and student attributes are
    generated.
3.  **Latent variables:** student ability, conscientiousness, and
    financial need drive related observable attributes.
4.  **Temporal simulation:** student academic and financial states are
    simulated term by term. Features at term *t* depend only on prior
    state and current-term inputs.
5.  **Institutional accounting:** revenue, expenditure, operating
    margin, liquidity, and financial risk are derived through accounting
    identities.
6.  **Scenario generation:** counterfactual institutional scenarios
    perturb institutional baselines and recompute financial outcomes.
7.  **Storage:** batches are written to staging Parquet files, then
    compacted/partitioned by academic year and academic term.
8.  **Checkpoint and manifest:** checkpoints support resumption; the
    generation manifest reconciles row counts from output files.
9.  **Validation and analytics:** streaming Polars scans operate over
    the generated Parquet dataset.

The implementation uses explicit parametric distributions and causal
dependency paths. It does not use GANs, VAEs, copulas, or post-hoc
resampling to manufacture correlations.

## Dataset schema

The dataset contains eight related tables.

  ---------------------------------------------------------------------------
  Table                       Grain                   Main purpose
  --------------------------- ----------------------- -----------------------
  `students`                  One row per student     Student-level
                                                      demographic and
                                                      admission attributes

  `institutions`              One row per institution Institution
                                                      characteristics

  `programmes`                One row per programme   Programme
                                                      characteristics and
                                                      institution link

  `student_academic`          One row per student per Academic performance,
                              academic term           progression, stress,
                                                      dropout risk, and
                                                      student-success target

  `student_financial`         One row per student per Tuition, scholarship,
                              academic term           loan, outstanding fee,
                                                      payment delay, and
                                                      financial stress

  `institutional_financial`   One row per institution Enrolment, revenue,
                              per academic term       expenditure, margin,
                                                      liquidity, volatility,
                                                      and institutional-risk
                                                      target

  `institutional_resources`   One row per institution Classroom/lab capacity,
                              per academic term       staffing, computing
                                                      resources, and
                                                      utilisation

  `institutional_scenarios`   One row per             Perturbed
                              counterfactual scenario enrolment/tuition and
                                                      simulated institutional
                                                      outcomes
  ---------------------------------------------------------------------------

### Reported full-scale composition

The project manuscript reports approximately:

-   13,888,888 students.
-   50 institutions.
-   300 programmes.
-   128,163,629 student-academic rows.
-   128,163,629 student-financial rows.
-   1,250 institutional-financial rows.
-   1,250 institutional-resources rows.
-   2,000 institutional scenarios.

The student-term target is exceeded because the student-count heuristic
and realised average persistence produce an approximately 1.28 overshoot
ratio. The framework's stated requirement is to generate at least the
requested target.

### Selected academic variables

`student_academic` includes identifiers and term keys, semester number,
course load, attendance percentage, internal assessment score,
examination score, assignment completion, learning engagement, previous
and current semester CGPA, backlog count, academic progress, academic
stress proxy, dropout-risk score, student-success label, retention
status, and completion status.

### Selected financial variables

`student_financial` includes tuition fee, scholarship amount and
percentage, education-loan amount, outstanding fee, payment-delay days,
fee-payment ratio, financial-stress index, and financial-support status.

### Selected institutional variables

`institutional_financial` includes total enrolment, new admissions,
retention and dropout counts, tuition revenue, scholarship expenditure,
research revenue, government grants, operating/faculty/infrastructure
expenditure, operating surplus, operating margin, liquidity ratio,
debt-to-revenue ratio, revenue volatility, enrolment volatility,
financial-risk score, and financial-risk label.

For the complete column-level contract, consult
[`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) and
`configs/schema.yaml`.

## Methodology

### Latent-trait generation

Student-level latent traits include:

-   Ability
-   Conscientiousness
-   Financial need

Observable attributes are generated from these traits,
institutional/programme context, previous state, and bounded stochastic
variation. Cross-variable relationships therefore emerge from shared
latent causes and dependency paths.

### Causal longitudinal simulation

The temporal generator processes active students term by term. It
updates academic and financial state after each term and stops emitting
future records after a student enters the absorbing `Dropped` state.

The documented causal checks include:

-   Features at term *t* depend only on state from terms earlier than
    *t*.
-   No `future_` or `next_` feature is included in fact tables.
-   `previous_semester_cgpa` is the lag of `current_semester_cgpa`.
-   Semester number increments sequentially.
-   No records are generated after a student's dropped term.

### Institutional financial accounting

Institutional financial variables are derived rather than independently
sampled:

``` text
total_revenue =
    tuition_revenue + research_revenue + government_grant

total_expenditure =
    operational_expenditure
    + faculty_expenditure
    + infrastructure_expenditure
    + scholarship_expenditure

operating_surplus = total_revenue - total_expenditure

operating_margin =
    operating_surplus / max(total_revenue, 1)
```

The institutional risk score combines clipped margin, liquidity, and
volatility terms through a logistic function. The same accounting logic
is applied to counterfactual scenarios.

### Deterministic labels

The student-success and institutional-financial-risk labels are
generated from stored features and configured thresholds. This supports
deterministic consistency checks. It also means that downstream ML
scores primarily demonstrate recoverability of the synthetic
label-generation rules, not predictive performance on real institutions.

## Validation suite

Seven validators are described. They use streaming operations where
possible and are designed to test the framework's documented
assumptions.

  -----------------------------------------------------------------------
  Validator                           Main checks
  ----------------------------------- -----------------------------------
  Structural                          Schema, types, nulls, uniqueness,
                                      and required fields

  Statistical                         Distributions, correlations, and
                                      configured sanity bounds

  Temporal                            Chronology, CGPA transitions,
                                      dropout consistency, and lagged
                                      state

  Referential                         Foreign-key resolution to dimension
                                      tables

  Fairness                            Per-group outcome distributions and
                                      demographic-parity differences

  Privacy                             Synthetic ID patterns, PII-like
                                      column names, duplicate sampling,
                                      and quasi-identifier diagnostics

  Leakage                             Deterministic label consistency and
                                      absence of future/next feature
                                      names
  -----------------------------------------------------------------------

Fairness and privacy checks are informational diagnostics; they are not
guarantees. A passing validation run means the dataset satisfies the
implementation's specified internal checks. It does not establish that
the assumptions match a real university.

### Full validation

``` bash
python -m fin_edutwin.cli validate \
  -i data/generated_100m \
  --full \
  --strict \
  --sample-size 100000
```

Expected output files are written under:

``` text
data/generated_100m/validation/
```

The directory should contain validator-level JSON outputs,
`validation_summary.json`, and a Markdown summary. Inspect
`validation_summary.json`; do not infer success merely because the
command completed.

## Analytics

Run:

``` bash
python -m fin_edutwin.cli analyze \
  -i data/generated_100m \
  --sample-size 100000
```

The five documented analytics outputs are:

-   `dataset_summary.json` --- totals, entity counts, and year ranges.
-   `dataset_profile.json` --- per-table schema, nulls, distinct counts,
    and numeric ranges.
-   `distribution_analysis.json` --- numeric-column quantiles.
-   `correlation_analysis.json` --- academic, financial, and
    cross-domain correlation matrices.
-   `temporal_analysis.json` --- trends by academic year and term.

The expected location is:

``` text
data/generated_100m/reports/analytics/
```

## Machine-learning baselines

The manuscript reports baseline experiments using four classifiers,
including logistic regression, random forest, XGBoost, and LightGBM.

Reported ROC-AUC values reach:

-   Up to 1.000 for student-success classification.
-   Up to 0.999 for institutional financial-risk classification.

These are internal-consistency/learnability experiments on synthetic
labels. In particular, the institutional-risk label is a deterministic
function of financial features in the experiment. Near-perfect scores
should not be interpreted as evidence of real-world predictive
performance. The manuscript's reproducibility appendix identifies the
baseline script as:

``` bash
python scripts/13_baseline_models.py \
  --dataset data/generated_100m \
  --sample-size 500000
```

## Installation

### Requirements

-   Python 3.11 or newer (Python 3.12 is recommended in the execution
    guide).
-   Git.
-   For full-scale generation, the project guide recommends at least 4
    GB free RAM and at least 10 GB free disk space.
-   A compatible environment for the dependencies in `requirements.txt`.

The project transcript records Windows testing on a four-core machine
with 12.7 GB RAM. Full-scale generation is a substantial workload; close
unnecessary applications and ensure adequate disk space.

### Clone the repository

``` bash
git clone https://github.com/drsanjayagal/FinEduTwin-HPC.git
cd FinEduTwin-HPC
```

### Create a virtual environment

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux/macOS**

``` bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Install dependencies

On Windows, the execution guide recommends binary wheels for the main
numerical/data packages to avoid requiring a local C compiler:

``` bash
pip install numpy polars pyarrow scipy scikit-learn --only-binary=:all:
pip install psutil pydantic PyYAML tqdm click pytest pytest-cov
pip install -e . --no-deps
```

Alternatively, install from the pinned/ranged dependency declarations in
the repository:

``` bash
pip install -r requirements.txt
pip install -e . --no-deps
```

Use the repository's current `pyproject.toml` and `requirements.txt` as
the authoritative dependency definitions.

## Quick start

### Verify the environment

``` bash
python -m fin_edutwin.cli system-info
python -m fin_edutwin.cli --help
pytest -q
```

The project transcript reports 41 passing tests.

### Generate a development dataset

``` bash
python -m fin_edutwin.cli generate \
  -c configs/development.yaml \
  -o data/generated_dev \
  --overwrite
```

Validate and analyse the development output:

``` bash
python -m fin_edutwin.cli validate \
  -i data/generated_dev \
  --full \
  --strict

python -m fin_edutwin.cli analyze \
  -i data/generated_dev
```

### Generate the full-scale dataset

The full-scale run is a long-running operation. The project provides a
confirmation script:

``` bash
python scripts/06_generate_100m.py
```

The CLI alternative is:

``` bash
python -m fin_edutwin.cli generate \
  -c configs/full_scale_100m.yaml \
  -o data/generated_100m \
  --overwrite
```

The project guide estimates 4--8 hours for the full-scale run at a
250,000-student batch size. This is a planning estimate, not a measured
benchmark for every machine. Checkpoints are written after each batch;
use the resume command after an interrupted run.

## CLI reference

The documented module entry point is `python -m fin_edutwin.cli`. The
installed console-script name is `fin-edutwin`.

  Command                           Purpose
  --------------------------------- ---------------------------------
  `generate -c <config> -o <out>`   Generate a dataset
  `resume -c <config> -o <out>`     Resume an interrupted run
  `validate -i <dataset>`           Validate generated data
  `analyze -i <dataset>`            Run analytics
  `report -i <dataset>`             Generate reports
  `system-info`                     Display environment information

Examples:

``` bash
python -m fin_edutwin.cli resume \
  -c configs/full_scale_100m.yaml \
  -o data/generated_100m

python -m fin_edutwin.cli report \
  -i data/generated_100m
```

For all supported flags in the checked-out version:

``` bash
python -m fin_edutwin.cli --help
python -m fin_edutwin.cli generate --help
python -m fin_edutwin.cli validate --help
```

## Reproducibility

The default random seed is `20240101`. The full-scale profile uses:

  Parameter                         Full-scale value
  ------------------------------- ------------------
  `target_student_term_records`          100,000,000
  `batch_student_size`                       250,000
  `number_of_institutions`                        50
  `number_of_programmes`                         300
  `random_seed`                             20240101
  `parallel_workers`                               1
  `max_terms_per_student`                         12

Per-batch random-number streams are derived using:

``` python
numpy.random.SeedSequence([master_seed, batch_id])
```

The same configuration and seed are intended to reproduce identical
generated values. The generation manifest records the configuration
snapshot, generator version, Python/dependency versions, and reconciled
table counts.

The project documentation states that batch size affects runtime and
memory, but not generated values. Confirm reproducibility with
`tests/test_reproducibility.py` on the exact release checkout.

## Output layout

The documented dataset layout includes:

``` text
data/generated_100m/
├── dimensions/
│   ├── students/
│   ├── institutions/
│   └── programmes/
├── facts/
│   ├── student_academic/
│   ├── student_financial/
│   ├── institutional_financial/
│   └── institutional_resources/
├── scenarios/
│   └── institutional_scenarios/
├── metadata/
│   └── generation_manifest.json
├── validation/
└── reports/
    └── analytics/
```

Fact tables are stored as partitioned Apache Parquet using Zstandard
compression, partitioned by `academic_year` and `academic_term`.
Dimension and scenario tables are stored as Parquet outputs. The exact
on-disk layout should be confirmed against the generated manifest and
current implementation.

## Operational scripts and documentation

The project record describes:

-   12 operational scripts under `scripts/`.
-   13 documentation files under `docs/`.
-   6 analysis notebooks under `notebooks/`.
-   41 tests under `tests/`.
-   GitHub Actions workflows and issue/pull-request templates under
    `.github/`.

Important documentation includes:

  ---------------------------------------------------------------------------
  File                                    Purpose
  --------------------------------------- -----------------------------------
  `docs/ARCHITECTURE.md`                  Layered design, data flow,
                                          checkpointing, and durability

  `docs/DATA_DICTIONARY.md`               Column-level schema

  `docs/DATA_GENERATION_METHODOLOGY.md`   Statistical and causal generation
                                          formulas

  `docs/PRIVACY_AND_ETHICS.md`            Privacy and ethics limitations

  `docs/REPRODUCIBILITY.md`               Reproduction instructions

  `docs/VALIDATION_PROTOCOL.md`           Seven-validator protocol

  `docs/DATASET_CARD.md`                  Dataset summary and intended use

  `docs/PERFORMANCE_BENCHMARKING.md`      Performance methodology and
                                          benchmark records

  `docs/RELEASE_CHECKLIST.md`             Release acceptance checklist
  ---------------------------------------------------------------------------

## Performance and measurement caveats

The project record reports 128,163,629 student-term rows in 56 batches
and approximately 5.9 GB of final Parquet output. The transcript
contains inconsistent performance statements: one section says 100M
wall-clock time and peak process memory were not recorded and that some
values were extrapolated from 10M measurements; another manuscript
conclusion reports bounded peak memory of 1.2 GB. Accordingly:

-   Treat the 5.9 GB output size and generated row count as reported
    dataset facts, subject to checking the actual output.
-   Do not present a 100M wall-clock time, peak RAM, or records/second
    as directly measured unless the run's measurement log is available.
-   Update `docs/PERFORMANCE_BENCHMARKING.md` with measurements from the
    actual machine and run.
-   Record CPU, RAM, operating system, Python version, dependency
    versions, elapsed time, peak RSS, output size, and throughput.

## Limitations and responsible use

1.  **No real-world validation:** the generated distributions and
    relationships reflect the model's assumptions, not a calibrated
    representation of a specific university.
2.  **No formal differential privacy:** no DP mechanism or epsilon
    accounting is implemented.
3.  **Fairness is not enforced:** group differences are reported
    descriptively; downstream models require independent fairness
    audits.
4.  **Single-node generation:** distributed generation across HPC nodes
    is future work; the full-scale profile sets `parallel_workers: 1`.
5.  **No student transfers:** each student remains in one institution
    and one programme; cross-institution/programme migration is not
    modelled.
6.  **Conservative absolute levels:** the manuscript notes that
    attendance and examination-score means are lower than typical
    real-world levels, although intended relationships between variables
    are represented.
7.  **Institutional heterogeneity is simplified:** institutions share
    generative equations with institution-level latent variation;
    institution-type-specific dynamics are not fully modelled.
8.  **Synthetic ML scores are not deployment evidence:** high ROC-AUC
    values demonstrate learnability of generated labels, not validated
    performance on real student or institutional data.

Do not use this dataset as a substitute for real institutional records,
as evidence about an actual university, or as the sole basis for
consequential student, financial, legal, or policy decisions.

## Privacy and ethics

The project states that no real student, institutional, or financial
records were used. Identifiers follow synthetic patterns:

-   `STU_\d{10}`
-   `INST_\d{5}`
-   `PROG_\d{6}`
-   `SCEN_\d{7}`

The privacy audit checks synthetic identifier formats, PII-like column
names, duplicate samples, and quasi-identifier singling-out. These
checks are descriptive and do not provide a formal privacy guarantee.

## Data availability

The source code, YAML configurations, validation reports, and generation
manifest are associated with the GitHub repository:

https://github.com/drsanjayagal/FinEduTwin-HPC

The approximately 5.9 GB full-scale dataset is intended for deposit in
Zenodo or an institutional/public research repository. The project
transcript contains the placeholder DOI `10.5281/zenodo.XXXXXXX`; this
is **not a valid DOI**. Replace it with the actual persistent DOI only
after the dataset record has been published.

Do not commit the full generated dataset to Git. The project
instructions recommend excluding generated data, staging files,
checkpoints, virtual environments, caches, and IDE files through
`.gitignore`.

## Citation

See [`CITATION.cff`](CITATION.cff) in the repository for the canonical
software citation.

**Project:** FinEduTwin-HPC v0.1.0\
**Author:** Dr. Sanjay Agal\
**Affiliation:** Department of Artificial Intelligence and Data Science,
Faculty of Engineering and Technology, Parul University, Vadodara,
Gujarat, India.

**Manuscript title:**

*A Machine Learning-Driven Framework for Generating and Validating
Large-Scale Synthetic Academic--Financial Data for Joint Student Success
and Institutional Financial Risk Prediction*

Add the final journal reference and the actual software/dataset DOI when
assigned. Do not use placeholder identifiers in a published citation.

## License

The project is identified as MIT-licensed. See [`LICENSE`](LICENSE) for
the authoritative license text.

## Author and project

**Dr. Sanjay Agal**\
Department of Artificial Intelligence and Data Science\
Faculty of Engineering and Technology\
Parul University, Vadodara, Gujarat, India

-   GitHub: https://github.com/drsanjayagal
-   Repository: https://github.com/drsanjayagal/FinEduTwin-HPC

------------------------------------------------------------------------

*This README consolidates the repository design, commands, dataset
description, and status information documented in the supplied
FinEduTwin-HPC project transcript. Verify all release-sensitive claims
against the actual source checkout, generated manifest, validation
summary, and benchmark logs before publishing a tagged release.*
