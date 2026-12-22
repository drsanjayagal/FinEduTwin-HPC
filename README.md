# FinEduTwin-HPC

**A Machine Learning-Driven Framework for Generating and Validating
Large-Scale Synthetic Academic--Financial Data for Joint Student Success
and Institutional Financial Risk Prediction**

[![Version](https://img.shields.io/badge/version-0.1.0-informational)]()
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

FinEduTwin-HPC is a modular, reproducible framework for generating
large-scale, longitudinal, relational synthetic data that connects
student academic outcomes, student financial conditions, and
institutional financial risk. It is designed for research in
higher-education analytics, educational data mining, institutional risk
modelling, digital-twin simulation, fairness auditing, privacy
assessment, and explainable machine learning.

> **Important scope statement:** FinEduTwin-HPC generates synthetic data
> using explicit statistical and causal mechanisms. It is **not** a
> formal differential-privacy mechanism, and its generated data should
> not be described as differentially private.

## Table of contents

-   [Project objectives](#project-objectives)
-   [Key capabilities](#key-capabilities)
-   [Architecture](#architecture)
-   [Dataset design](#dataset-design)
-   [Generation profiles and reported
    scale](#generation-profiles-and-reported-scale)
-   [Methodology](#methodology)
-   [Validation and responsible-use
    audits](#validation-and-responsible-use-audits)
-   [Machine-learning baselines](#machine-learning-baselines)
-   [Technology stack](#technology-stack)
-   [Installation](#installation)
-   [Configuration and
    reproducibility](#configuration-and-reproducibility)
-   [Command-line interface](#command-line-interface)
-   [Output organisation](#output-organisation)
-   [Research results at a glance](#research-results-at-a-glance)
-   [Known limitations](#known-limitations)
-   [Intended use](#intended-use)
-   [Repository contents](#repository-contents)
-   [Data availability](#data-availability)
-   [Citation](#citation)
-   [License](#license)
-   [Author](#author)

## Project objectives

The project addresses the lack of a shareable, longitudinal dataset in
which academic, student-financial, and institutional-financial variables
are represented together at scale.

The framework is designed to:

1.  Generate at least 100 million student-term records using a
    deterministic, batch-oriented workflow.
2.  Represent students, institutions, programmes, academic facts,
    financial facts, institutional resources, and counterfactual
    scenarios in a relational schema.
3.  Encode cross-variable dependencies through latent traits and
    term-by-term transitions rather than post-hoc correlation
    adjustment.
4.  Construct student-success and institutional-financial-risk outcomes
    from documented model equations.
5.  Validate structural, statistical, temporal, referential, fairness,
    privacy, and label-leakage properties.
6.  Support reproducible downstream machine-learning experiments.

## Key capabilities

-   **Large-scale generation:** batch-oriented generation with staged
    Parquet output and a partitioning pass.
-   **Longitudinal modelling:** term-by-term student state transitions,
    with a maximum of 12 terms per student in the reported
    configuration.
-   **Relational data model:** eight connected dimension, fact, and
    scenario tables.
-   **Deterministic execution:** per-batch random-number streams derived
    from NumPy `SeedSequence`.
-   **Checkpoint and resume:** atomic checkpoint state and stale
    staging-file handling.
-   **Streaming data operations:** Polars `scan_parquet` is used by
    validators and analytics so that processing can operate over
    partitioned data.
-   **Financial accounting identities:** institutional revenue,
    expenditure, margin, and risk variables are linked through
    documented equations.
-   **Quality assurance:** seven validators and five streaming analytics
    profilers.
-   **Baseline ML evaluation:** logistic regression, random forest, and
    optional XGBoost and LightGBM models.

## Architecture

The framework is organised into the following layers:

  -----------------------------------------------------------------------
  Layer                               Responsibility
  ----------------------------------- -----------------------------------
  Configuration                       Pydantic v2 configuration
                                      validation, defaults, and named
                                      YAML profiles

  Pipelines                           Generation orchestration,
                                      checkpoint management, and manifest
                                      management

  Generators                          Institution, programme, student,
                                      temporal, institutional-financial,
                                      and scenario generation

  Models                              Latent-variable sampling, bounded
                                      distributions, outcome models, and
                                      financial equations

  Storage                             Per-batch staging, Parquet writing,
                                      and partitioning by academic year
                                      and term

  Validation                          Seven streaming validators

  Analytics                           Five streaming profiling operations

  CLI                                 Generation, resume, validation,
                                      analysis, reporting, and
                                      system-information operations
  -----------------------------------------------------------------------

The generation workflow is:

1.  Load and validate the selected YAML configuration.
2.  Generate institution and programme dimensions using reserved
    random-number streams.
3.  Iterate over student batches using a batch-specific random-number
    stream.
4.  Generate student attributes and simulate academic and financial
    states term by term.
5.  Write batch outputs to staging Parquet files.
6.  Update partial institutional aggregates and checkpoint state.
7.  Finalise institutional financial facts and generate counterfactual
    scenarios.
8.  Partition staged facts by academic year and academic term.
9.  Finalise the student dimension and reconcile row counts in the
    generation manifest.
10. Run validation and analytics over the resulting Parquet dataset.

## Dataset design

FinEduTwin-HPC produces eight tables.

  ---------------------------------------------------------------------------------------------------------------------
  Table                       Grain            Primary key                                             Rows in reported
                                                                                                         full-scale run
  --------------------------- ---------------- -------------------------------------------------- ---------------------
  `students`                  One row per      `student_id`                                                  13,888,888
                              student                                                             

  `institutions`              One row per      `institution_id`                                                      50
                              institution                                                         

  `programmes`                One row per      `programme_id`                                                       300
                              programme                                                           

  `student_academic`          One row per      `(student_id, academic_year, academic_term)`                 128,163,629
                              student per term                                                    

  `student_financial`         One row per      `(student_id, academic_year, academic_term)`                 128,163,629
                              student per term                                                    

  `institutional_financial`   One row per      `(institution_id, academic_year, academic_term)`                   1,250
                              institution per                                                     
                              term                                                                

  `institutional_resources`   One row per      `(institution_id, academic_year, academic_term)`                   1,250
                              institution per                                                     
                              term                                                                

  `institutional_scenarios`   One row per      `scenario_id`                                                      2,000
                              counterfactual                                                      
                              scenario                                                            
  ---------------------------------------------------------------------------------------------------------------------

The reported full-scale inventory contains **270,220,996 rows across the
eight tables**. The final partitioned Parquet output is approximately
**5,931 MB (about 5.9 GB)**.

### Main variable groups

**Student dimension** - Synthetic student identifier - Admission year
and term - Gender category - Socioeconomic category - Prior academic
performance - Entrance score - First-generation-student indicator

**Student academic facts** - Attendance - Internal assessment -
Examination score - CGPA - Backlog count - Academic stress proxy -
Dropout risk - Student-success label

**Student financial facts** - Tuition - Scholarship - Loan - Outstanding
fee - Payment delay - Fee-payment ratio - Financial-stress index -
Financial-support status

**Institutional financial facts** - Enrolment and retention counts -
Tuition revenue - Scholarship expenditure - Research revenue -
Government grants - Operating expenditure - Faculty and infrastructure
expenditure - Operating surplus and margin - Liquidity ratio -
Debt-to-revenue ratio - Revenue volatility - Institutional financial
risk

**Institutional resource facts** - Classroom and laboratory capacity -
Faculty and administrative counts - Utilisation - Pressure index

**Institutional scenarios** - Enrolment change - Tuition change -
Simulated revenue - Retention - Simulated margin - Risk

### Calendar convention

The framework assigns a Fall--Spring pair to an academic year. In the
reported full-scale configuration, the observed calendar span is 2018
Fall to 2030 Fall. A student admitted in Fall of year `Y` reaches term
12 in Spring of year `Y+6`; a student admitted in Spring of year `Y`
reaches term 12 in Fall of year `Y+6`.

## Generation profiles and reported scale

Four configuration profiles are described in the project manuscript:

  ------------------------------------------------------------------------------------------
  Profile         Configuration                         Requested scale   Reported generated
                                                                                     records
  --------------- -------------------------------- -------------------- --------------------
  Development     `configs/development.yaml`                     10,000               12,793

  Validation      `configs/validation.yaml`                   1,000,000            1,284,465

  Medium          `configs/medium_10m.yaml`                  10,000,000           12,816,742

  Full scale      `configs/full_scale_100m.yaml`            100,000,000          128,163,629
  ------------------------------------------------------------------------------------------

The generated student-term count can exceed the requested target because
the configuration's student-count heuristic is conservative relative to
the realised average number of terms per student. The reported
implementation is designed to meet or exceed the requested record
target.

The full-scale configuration reported: - 50 synthetic institutions - 300
programmes - 13,888,888 synthetic students - 128,163,629 student-term
records - 2,000 counterfactual scenarios - Approximately 5.9 GB of final
partitioned Parquet output

## Methodology

### Latent traits and dependency modelling

The generator uses latent student traits for ability, conscientiousness,
and financial need. Observable features are generated from these traits,
contextual variables, prior state, and stochastic noise.

The reported student latent vector is sampled from a correlated
trivariate normal distribution with equicorrelation `ρ = 0.25`.
Institutional latent traits use a separate correlated structure with
reported equicorrelation `ρ = 0.30`.

### Term-by-term academic simulation

Academic variables are generated sequentially. Attendance, internal
assessment, examination performance, CGPA, backlog, engagement, and
stress are linked through documented equations and previous-term state.
The transition design prevents future-term state from entering features
for an earlier term.

### Student financial simulation

Student financial variables are derived from programme tuition,
scholarship status, loan assistance, payment delay, and financial need.
Financial stress evolves autoregressively, with scholarship support
represented in the transition equation.

### Institutional financial construction

Institutional financial variables are computed using transparent
accounting identities. Total revenue combines tuition revenue, research
revenue, and government grants. Total expenditure combines operating,
faculty, infrastructure, and scholarship expenditure. Operating margin,
liquidity, revenue volatility, and related terms feed the institutional
risk score.

### Outcome construction

The student-success label is defined from stored rounded CGPA and
backlog:

-   Success is positive when rounded CGPA is at least 2.0 and backlog
    count is zero.

The institutional financial-risk label is defined from the stored
rounded institutional risk score:

-   High risk is positive when the rounded risk score is at least 0.60.

These labels are intentionally deterministic from stored features. This
makes label consistency testable; it does not demonstrate real-world
predictive validity.

## Validation and responsible-use audits

The framework describes seven validators, executed through streaming
Polars queries.

  -----------------------------------------------------------------------
  Validator                           Purpose
  ----------------------------------- -----------------------------------
  Structural                          Table presence, required columns,
                                      null rates, uniqueness, and sampled
                                      integrity checks

  Statistical                         Descriptive statistics, selected
                                      correlations, and configured sanity
                                      bounds

  Temporal                            Term ordering, CGPA transitions,
                                      dropout consistency, and
                                      lagged-state checks

  Referential                         Foreign-key resolution to dimension
                                      tables

  Fairness                            Group selection rates and
                                      demographic-parity differences

  Privacy                             Synthetic identifier patterns,
                                      PII-like column names, duplicate
                                      sampling, and quasi-identifier
                                      singling-out

  Leakage                             Determinism of outcome labels from
                                      stored rounded features
  -----------------------------------------------------------------------

The manuscript reports that all seven validators passed with zero
findings at the full-scale validation run. Fairness and privacy results
are descriptive audits, not guarantees.

### Reported fairness audit

The reported demographic-parity differences are:

  Grouping                    Difference
  ------------------------- ------------
  Gender                          0.0096
  Socioeconomic category          0.0365
  First-generation status         0.0008

These values describe the generated dataset under the reported
configuration. The framework does not enforce demographic parity, and
downstream models require their own fairness assessment.

### Reported privacy audit

The manuscript reports: - Zero non-conforming synthetic identifiers
across 13.9 million students. - Zero PII-named columns. - Zero exact
duplicates in a 100,000-row sample. - 14.96% quasi-identifier
singling-out at student-population level.

**These checks do not establish differential privacy or guarantee that
re-identification is impossible.** No formal privacy budget or `(ε, δ)`
accounting is implemented in version 0.1.0.

## Machine-learning baselines

The reported baseline evaluation includes: - Logistic regression -
Random forest - XGBoost, where available - LightGBM, where available

Two tasks are described:

1.  **Student success:** a 500,000-record sample with a student-wise
    train/test split and 27 features. Features that directly encode the
    target are excluded.
2.  **Institutional financial risk:** 1,250 institution-term rows with
    an institution-wise split and 38 features. The target is
    deterministic from observable financial features included in the
    experiment.

The manuscript reports ROC-AUC up to 1.000 for student success and 0.999
for institutional risk. These results demonstrate recoverability of the
framework's own outcome equations under the stated experiment. They
should not be interpreted as evidence of equivalent predictive
performance on real institutional data.

## Technology stack

  Component                  Technology
  -------------------------- ----------------------------------------------
  Language                   Python
  Configuration validation   Pydantic v2
  Numerical computation      NumPy, SciPy
  Dataframe processing       Polars
  Parquet I/O                PyArrow and Polars
  Storage format             Parquet
  Compression                Zstandard (Zstd)
  Baseline ML                scikit-learn
  Optional ML backends       XGBoost, LightGBM
  Testing                    41-test suite, as reported in the manuscript

The manuscript's experimental environment reports Python 3.15.2 and the
following package versions: NumPy 2.5.5, Polars 2.2.0, PyArrow 26.0.1,
SciPy 1.18.1, scikit-learn 1.10.0, Pydantic 2.14.4, PyYAML 6.0.5, and
psutil 7.2.2. The reproducibility checklist specifies Python 3.11 or
newer. Use the repository's actual dependency files as the installation
authority.

## Installation

### Requirements

-   Python 3.11 or newer
-   Git
-   Sufficient disk space for the selected generation profile
-   A Windows, Linux, or macOS Python environment compatible with the
    installed dependencies

The full-scale dataset reported in the manuscript occupies approximately
5.9 GB in partitioned Parquet format. Additional free space is required
for staging files, intermediate outputs, validation, and backups.

### Clone the repository

``` bash
git clone https://github.com/drsanjayagal/FinEduTwin-HPC.git
cd FinEduTwin-HPC
```

### Create and activate a virtual environment

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux or macOS**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

The editable installation command follows the project's reproducibility
checklist. Install dependencies from the repository's
`requirements.txt`; do not substitute unverified package versions.

## Configuration and reproducibility

The framework uses YAML configuration profiles and a Pydantic v2
configuration model. The model rejects unknown configuration keys and
validates configured ranges.

The reproducibility checklist in the manuscript specifies:

-   Python 3.11 or newer.
-   Install dependencies from `requirements.txt`.
-   Install the project in editable mode using
    `pip install -e . --no-deps`.
-   Keep `configs/default.yaml` present and unmodified.
-   Select the intended profile, such as `configs/full_scale_100m.yaml`
    for full-scale generation.
-   Use `random_seed: 20240101` to reproduce the reported configuration.
-   Use `max_terms_per_student: 12` for the reported experiments.

### Deterministic random-number streams

Per-batch random-number generators are derived from:

``` python
numpy.random.SeedSequence([master_seed, batch_id])
```

Reserved non-negative batch identifiers are used for institution,
programme, and institutional-financial generation so their streams do
not collide with student batch identifiers. This design supports
reproducibility across batch processing and resume operations.

### Checkpointing and resume

The pipeline writes checkpoint state atomically after batches. On
resume, it skips completed batches and prunes staging files that are not
represented in the checkpoint state. The manifest reconciles completed
row counts from Parquet metadata after the partition pass.

## Command-line interface

The project manuscript identifies the following CLI operations:

  -----------------------------------------------------------------------
  Operation                           Purpose
  ----------------------------------- -----------------------------------
  `generate`                          Generate synthetic data using a
                                      configuration profile

  `resume`                            Resume an interrupted generation
                                      run

  `validate`                          Execute data-quality validators

  `analyze`                           Run streaming analytics and
                                      profiling

  `report`                            Produce reports from generation,
                                      validation, or analytics outputs

  `system-info`                       Report system information
  -----------------------------------------------------------------------

The manuscript does not specify the installed console-script name or the
complete argument syntax. To avoid publishing invented commands, inspect
the entry point declared in the repository's packaging configuration and
then use its help output:

``` bash
# Replace <cli-entry-point> with the actual script declared by the project.
<cli-entry-point> --help
<cli-entry-point> generate --help
<cli-entry-point> validate --help
```

The full validation mode described in the manuscript is:

``` text
validate --full --strict --sample-size 100000
```

Run the command through the actual installed CLI entry point in your
checkout.

## Output organisation

The documented pipeline uses: - A staging area containing per-batch
Parquet files. - A partition pass that organises final fact data by
academic year and academic term. - Dimension and fact tables. -
Institutional scenario output. - An atomic checkpoint state file. - A
generation manifest containing reconciled row counts.

The exact root output directory and all filenames should be taken from
the selected YAML configuration and the repository implementation; they
are not assumed here.

## Research results at a glance

The manuscript reports the following outcomes for the evaluated
configuration:

-   128,163,629 student-term records at full scale.
-   270,220,996 total rows across eight tables.
-   Approximately 5,931 MB of final Parquet output.
-   50 synthetic institutions and 300 programmes.
-   Seven validators passing with zero findings in the reported
    full-scale validation.
-   41 passing tests.
-   Pearson correlations consistent with the generator's designed
    dependencies, including attendance--examination `r = 0.582`,
    internal-assessment--examination `r = 0.859`, and
    backlog--examination `r = -0.838`.
-   Baseline ROC-AUC up to 1.000 for student success and 0.999 for
    institutional financial risk in the reported experiments.

These are results reported for the described synthetic configuration and
evaluation protocol. They are not claims of external validity against
real institutional data.

## Known limitations

1.  **No formal differential privacy:** the framework does not implement
    an `(ε, δ)`-DP mechanism or privacy-budget accounting.
2.  **Descriptive privacy and fairness audits:** the reported metrics
    are diagnostics, not guarantees of anonymity, fairness, or absence
    of re-identification risk.
3.  **No external validation against real institutional data:** the
    generated relationships are validated against the framework's own
    design assumptions.
4.  **Conservative absolute feature levels:** the manuscript reports
    mean attendance of 53.14%, mean examination score of 36.48, and mean
    CGPA of 2.135. These levels are lower than typical institutional
    values discussed in the manuscript. Users requiring different
    marginal levels should recalibrate the generator and document the
    changes.
5.  **Competing latent-trait paths:** shared latent traits can produce
    cross-domain correlations that differ from simple intuitive
    expectations. Consult the reported correlation matrix before
    interpreting association directions.
6.  **Machine-learning results are internal-consistency tests:** high
    scores reflect recoverability of synthetic outcome equations and do
    not establish real-world predictive performance.
7.  **Single-node generation:** the reported implementation does not
    distribute generation across cluster nodes. Parallel-worker support
    is described as reserved for future work.
8.  **Performance measurement caveat:** the manuscript states that 100M
    wall-clock time and peak process memory were not recorded during
    execution and that some 100M performance values are extrapolated
    from 10M measurements. Do not report extrapolated values as direct
    measurements.

## Intended use

FinEduTwin-HPC is intended for: - Research on synthetic educational and
institutional-financial data. - Testing relational and longitudinal
data-processing pipelines. - Benchmarking educational data-mining
methods on generated data. - Studying model behaviour under known
synthetic dependency structures. - Demonstrating validation,
fairness-audit, and privacy-audit workflows. - Exploring institutional
policy scenarios in controlled simulations. - Teaching and reproducible
research in higher-education analytics.

It should not be used as a substitute for external validation,
institutional financial statements, real student records, or evidence
for consequential decisions about individual students or institutions.

## Repository contents

The project manuscript describes a release containing source code, YAML
configurations, operational scripts, documentation, and tests. The exact
live repository tree may evolve. The repository URL is:

https://github.com/drsanjayagal/FinEduTwin-HPC

Consult the repository itself for the current file and directory layout.

## Data availability

The manuscript states that source code, configuration files, validation
reports, and the generation manifest are available in the GitHub
repository.

It also describes a planned Zenodo deposit for the approximately 5.9 GB
full-scale dataset. The manuscript contains a placeholder DOI
(`10.5281/zenodo.XXXXXXX`). **This placeholder is not a valid dataset
DOI.** Replace it with the actual Zenodo DOI only after the record has
been published and the identifier assigned.

## Citation

If you use this software or its generated data in academic work, cite
the associated FinEduTwin-HPC research paper and the software release
when the final bibliographic details are available.

The manuscript title is:

> A Machine Learning-Driven Framework for Generating and Validating
> Large-Scale Synthetic Academic--Financial Data for Joint Student
> Success and Institutional Financial Risk Prediction

**Author:** Sanjay Agal\
**Affiliation:** Department of Artificial Intelligence and Data Science,
Faculty of Engineering and Technology, Parul University, Vadodara,
Gujarat, India.

Add the final journal citation, DOI, software version, and dataset DOI
here after publication or repository archival. Do not cite placeholder
identifiers.

## License

The project manuscript identifies FinEduTwin-HPC version 0.1.0 as
released under the MIT License. Refer to the repository's `LICENSE` file
for the authoritative license text and verify that it is present in the
release you use.

## Author

**Dr. Sanjay Agal**\
Department of Artificial Intelligence and Data Science\
Faculty of Engineering and Technology\
Parul University, Vadodara, Gujarat, India

GitHub: https://github.com/drsanjayagal

Project: https://github.com/drsanjayagal/FinEduTwin-HPC

------------------------------------------------------------------------

*Documentation note: This README describes the implementation and
experimental details stated in the project manuscript. Where the
manuscript does not provide an exact executable name, command syntax, or
output root path, this README deliberately avoids inventing one. Update
those details from the released source code before tagging a public
software release.*
