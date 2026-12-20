"""The workhorse: vectorized student × term simulation.

Loop over terms (≤12), vectorize over students (~250K). Enforces strict causality:
  term t uses state from terms < t. No future information ever enters a feature.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .. import constants as C
from ..config import GenerationConfig
from ..models.distributions import sigmoid, truncated_normal
from ..models.outcome_models import bernoulli
from ..models.latent_variables import sample_student_traits
from ..utils.reproducibility import derive_child_rng
from .base_generator import GenerationContext


def simulate_cohort_terms(
    students: pl.DataFrame,
    programmes: pl.DataFrame,
    institutions: pl.DataFrame,
    ctx: GenerationContext,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (academic_df, financial_df) for all terms of `students`."""
    cfg: GenerationConfig = ctx.config
    rng = derive_child_rng(ctx.master_rng, f"temporal_batch_{ctx.batch_id}")

    # ---- unpack student state ----
    n = students.height
    ability = students["_latent_ability"].to_numpy()
    conscientious = students["_latent_conscientiousness"].to_numpy()
    financial_need = students["_latent_financial_need"].to_numpy()

    prior_cgpa = (students["prior_academic_performance"].to_numpy() / 25.0).clip(0.0, 4.0)
    admission_year = students["admission_year"].to_numpy()
    admission_term = students["admission_term"].to_numpy()
    socio = students["socioeconomic_category"].to_numpy()
    student_ids = students["student_id"].to_numpy()

    # Assign each student a programme deterministically
    prog_ids = programmes["programme_id"].to_numpy()
    prog_inst = programmes["institution_id"].to_numpy()
    prog_fee = programmes["annual_tuition_fee"].to_numpy()
    prog_diff = programmes["academic_difficulty_index"].to_numpy()
    prog_employ = programmes["employability_index"].to_numpy()

    prog_idx = rng.integers(0, len(prog_ids), size=n)
    assigned_programme = prog_ids[prog_idx]
    assigned_inst = prog_inst[prog_idx]
    base_fee = prog_fee[prog_idx]
    difficulty = prog_diff[prog_idx]
    employability = prog_employ[prog_idx]

    # scholarship amount per student (annual)
    sch_min = cfg.scholarship_distribution["low"]
    sch_max = cfg.scholarship_distribution["high"]
    eligible = students["scholarship_eligibility"].to_numpy().astype(bool)
    scholarship_pct = np.where(
        eligible,
        np.clip(rng.beta(2, 3, size=n) * (sch_max - sch_min) + sch_min, 0.0, 1.0),
        0.0,
    )
    has_scholarship = scholarship_pct > 0.0
    financial_support_status = np.where(
        has_scholarship,
        np.where(scholarship_pct > 0.75, "FullScholarship", "PartialScholarship"),
        np.where(rng.random(n) < 0.15, "LoanAssisted", "SelfFunded"),
    )

    # ---- state vectors ----
    active = np.ones(n, dtype=bool)
    cgpa = prior_cgpa.copy()
    attendance_prev = np.full(n, 80.0)
    fin_stress = np.clip(0.5 + 0.3 * financial_need, 0.0, 1.0)
    academic_year = admission_year.copy()
    academic_term = admission_term.copy()
    term_idx = np.zeros(n, dtype=np.int32)       # count of terms seen so far
    semester_number = np.zeros(n, dtype=np.int32)  # 1..max
    dropout_risk_prev = np.zeros(n)

    # accumulators
    acad_frames: list[pl.DataFrame] = []
    fin_frames: list[pl.DataFrame] = []

    max_terms = cfg.max_terms_per_student

    for step in range(max_terms):
        idx = np.where(active)[0]
        if idx.size == 0:
            break

        m = idx.size
        semester_number[idx] += 1

        # ---- term-level sampling ----
        # attendance ~ beta driven by conscientiousness and financial stress
        att_a = 2.0 + 1.5 * conscientious[idx] - 1.2 * fin_stress[idx] + 0.5 * attendance_prev[idx] / 100.0
        att_a = np.clip(att_a, 0.3, 6.0)
        attendance = 100.0 * rng.beta(att_a, 2.0)
        attendance = np.clip(attendance, cfg.attendance_distribution["low"], cfg.attendance_distribution["high"])

        # course load (in courses) — depends on semester number (early = heavier)
        load = rng.integers(3, 7, m)
        load = np.where(semester_number[idx] >= 6, load - 1, load).clip(2, 6)

        # internal assessment score (0-100)
        base_internal = (
            35.0
            + 0.35 * attendance
            + 6.0 * ability[idx]
            + 4.0 * conscientious[idx]
            - 3.0 * difficulty[idx]
            + 2.5 * (cgpa[idx] - 2.5)
        )
        internal = truncated_normal(rng, mean=base_internal.mean(),
                                    sd=8.0 + 0.05 * base_internal.std(),
                                    low=0.0, high=100.0, size=m)
        internal = np.clip(base_internal + rng.normal(0, 6.0, m), 0.0, 100.0)

        # examination score (0-100)
        exam_base = (
            0.55 * internal
            + 0.20 * attendance
            + 5.0 * ability[idx]
            - 4.0 * difficulty[idx]
            + 2.0 * (cgpa[idx] - 2.5)
        )
        exam = np.clip(exam_base + rng.normal(0, 7.0, m), 0.0, 100.0)

        # assignment completion
        assign = np.clip(0.75 + 0.15 * conscientious[idx] + rng.normal(0, 0.10, m), 0.0, 1.0)

        # learning engagement index
        engagement = np.clip(0.4 + 0.004 * attendance + 0.10 * conscientious[idx]
                             + 0.05 * assign, 0.0, 1.0)

        # academic stress proxy
        stress = np.clip(0.3 + 0.15 * (load - 3) + 0.20 * fin_stress[idx]
                         + 0.05 * (100.0 - attendance) / 20.0, 0.0, 1.0)

        # semester CGPA: 60% previous + 40% new performance signal
        new_score = 0.55 * internal + 0.45 * exam  # 0-100
        new_cgpa_contrib = new_score / 25.0        # to 0-4 scale
        # small autoregression for stability
        rho = cfg.temporal_correlation_parameters.cgpa_autoregressive
        current_cgpa = np.clip(rho * cgpa[idx] + (1 - rho) * new_cgpa_contrib, 0.0, 4.0)

        # backlog count
        backlog = (exam < 40).astype(np.int32) + (internal < 40).astype(np.int32)

        # academic progress index (0-1)
        progress = np.clip(0.4 + 0.5 * (current_cgpa / 4.0) + 0.1 * engagement, 0.0, 1.0)

        # ---- financial ----
        tuition_fee = base_fee[idx].round(2)
        scholarship_amount = (tuition_fee * scholarship_pct[idx]).round(2)
        # Loan amounts correlate with gap after scholarship
        loan = np.where(
            financial_support_status[idx] == "LoanAssisted",
            ((tuition_fee - scholarship_amount) * rng.uniform(0.3, 0.9, m)).round(2),
            0.0,
        )
        # Some students still have outstanding fees
        outstanding = np.clip(
            (tuition_fee - scholarship_amount - loan) * rng.uniform(0.0, 0.9, m), 0.0, None
        ).round(2)
        payment_delay = np.where(outstanding > 0,
                                 rng.integers(0, 91, m), rng.integers(0, 15, m)).astype(np.int32)
        fee_payment_ratio = (1.0 - outstanding / np.maximum(tuition_fee, 1.0)).clip(0.0, 1.0)

        new_fin_stress = np.clip(
            0.5 + 0.15 * financial_need[idx] + 0.25 * (payment_delay / 90.0)
            + 0.15 * (1.0 - fee_payment_ratio) - 0.10 * (scholarship_amount / np.maximum(tuition_fee, 1.0)),
            0.0, 1.0,
        )
        rho_f = cfg.temporal_correlation_parameters.financial_stress_autoregressive
        new_fin_stress = np.clip(rho_f * fin_stress[idx] + (1 - rho_f) * new_fin_stress, 0.0, 1.0)

        # ---- dropout / risk ----
        # logistic on stress, financial, cgpa, engagement, backlog
        logit_drop = (
            -3.5
            + 1.8 * stress
            + 1.5 * new_fin_stress
            - 1.2 * (current_cgpa / 4.0)
            - 1.0 * engagement
            + 0.6 * backlog
        )
        dropout_p = sigmoid(logit_drop)
        # baseline probability also from config
        dropout_p = np.clip(dropout_p * (cfg.student_dropout_probability / max(dropout_p.mean(), 1e-6)),
                            0.0, 0.9)
        dropped_now = bernoulli(rng, dropout_p)
        # first two terms have extra inertia (don't drop immediately)
        dropped_now = dropped_now & (semester_number[idx] >= 2)

        risk_score = np.clip(dropout_p, 0.0, 1.0)

        # ---- student success label (causal: based only on semester state) ----
        success_threshold = cfg.outcome_thresholds.student_success_cgpa
        success_label = (current_cgpa >= success_threshold) & (backlog == 0)

        # ---- retention / completion status ----
        retention = np.where(dropped_now, "Dropped", "Retained")
        # If this is final semester and not dropped → Completed (approximation)
        at_end = semester_number[idx] >= max_terms
        completion = np.where(
            dropped_now, "DroppedOut",
            np.where(at_end, "Completed", "InProgress"),
        )
        # If a student just completed the final term, mark completed
        retention = np.where(at_end & ~dropped_now, "Graduated", retention)

        # ---- emit academic frame ----
        acad_frames.append(pl.DataFrame({
            "student_id": student_ids[idx],
            "institution_id": assigned_inst[idx],
            "programme_id": assigned_programme[idx],
            "academic_year": academic_year[idx].astype(np.int32),
            "academic_term": academic_term[idx],
            "semester_number": semester_number[idx].astype(np.int32),
            "course_load": load.astype(np.int32),
            "attendance_percentage": attendance.round(2),
            "internal_assessment_score": internal.round(2),
            "examination_score": exam.round(2),
            "assignment_completion_rate": assign.round(3),
            "learning_engagement_index": engagement.round(3),
            "previous_semester_cgpa": cgpa[idx].round(3),
            "current_semester_cgpa": current_cgpa.round(3),
            "backlog_count": backlog.astype(np.int32),
            "academic_progress_index": progress.round(3),
            "academic_stress_proxy": stress.round(3),
            "dropout_risk_score": risk_score.round(4),
            "student_success_label": success_label.astype(np.int8),
            "retention_status": retention,
            "completion_status": completion,
        }))

        fin_frames.append(pl.DataFrame({
            "student_id": student_ids[idx],
            "institution_id": assigned_inst[idx],
            "academic_year": academic_year[idx].astype(np.int32),
            "academic_term": academic_term[idx],
            "tuition_fee": tuition_fee,
            "scholarship_amount": scholarship_amount,
            "scholarship_percentage": scholarship_pct[idx].round(3),
            "education_loan_amount": loan,
            "outstanding_fee": outstanding,
            "payment_delay_days": payment_delay.astype(np.int32),
            "fee_payment_ratio": fee_payment_ratio.round(3),
            "financial_stress_index": new_fin_stress.round(3),
            "financial_support_status": financial_support_status[idx],
        }))

        # ---- state update ----
        cgpa[idx] = current_cgpa
        attendance_prev[idx] = attendance
        fin_stress[idx] = new_fin_stress
        dropout_risk_prev[idx] = risk_score

        # advance calendar
        advance_to_spring = academic_term[idx] == "Fall"
        academic_term[idx] = np.where(advance_to_spring, "Spring", "Fall")
        academic_year[idx] = academic_year[idx] + np.where(~advance_to_spring, 1, 0)

        # drop out
        active[idx[dropped_now]] = False
        # also deactivate students who reached max terms
        active[idx[semester_number[idx] >= max_terms]] = False

    academic = pl.concat(acad_frames, how="vertical") if acad_frames else pl.DataFrame()
    financial = pl.concat(fin_frames, how="vertical") if fin_frames else pl.DataFrame()
    return academic, financial