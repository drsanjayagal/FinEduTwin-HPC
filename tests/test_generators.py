"""Generator unit tests — schema compliance, determinism, and stability."""

from __future__ import annotations

import numpy as np
import polars as pl

from fin_edutwin.generators.base_generator import batch_context
from fin_edutwin.generators.institution_generator import InstitutionGenerator
from fin_edutwin.generators.programme_generator import ProgrammeGenerator
from fin_edutwin.generators.student_generator import StudentGenerator


def test_institution_generator_columns(small_config):
    ctx = batch_context(small_config, batch_id=0)
    df = InstitutionGenerator().generate(ctx)
    expected = {
        "institution_id", "institution_type", "institution_size_category",
        "university_funding_model", "geographic_region",
        "institution_age_category", "programme_diversity",
        "faculty_student_ratio", "infrastructure_index",
        "research_intensity", "institutional_reputation_index",
        "operational_efficiency_index",
    }
    assert expected.issubset(set(df.columns))
    assert df.height == small_config.number_of_institutions


def test_institution_generator_deterministic(small_config):
    a = InstitutionGenerator().generate(batch_context(small_config, batch_id=0))
    b = InstitutionGenerator().generate(batch_context(small_config, batch_id=0))
    assert a.equals(b)


def test_institution_generator_different_batches_differ(small_config):
    a = InstitutionGenerator().generate(batch_context(small_config, batch_id=0))
    b = InstitutionGenerator().generate(batch_context(small_config, batch_id=1))
    # Different batch_id → different RNG streams → different values
    assert not a["institutional_reputation_index"].equals(
        b["institutional_reputation_index"]
    )


def test_programme_generator_columns(small_config):
    ctx = batch_context(small_config, batch_id=0)
    inst = InstitutionGenerator().generate(ctx)
    ctx2 = batch_context(small_config, batch_id=1)
    prog = ProgrammeGenerator().generate(ctx2)
    expected = {
        "programme_id", "institution_id", "discipline_category",
        "programme_level", "programme_duration", "annual_tuition_fee",
        "programme_capacity", "programme_demand_index",
        "employability_index", "academic_difficulty_index",
    }
    assert expected.issubset(set(prog.columns))
    assert prog.height == small_config.number_of_programmes
    # All FKs must resolve
    assert set(prog["institution_id"].unique()).issubset(
        set(inst["institution_id"].unique())
    )


def test_student_generator_stable_ids(small_config):
    """The global_id_offset determines student_id values; two calls with the same offset produce the same IDs."""
    ctx = batch_context(small_config, batch_id=0)
    a = StudentGenerator(global_id_offset=1000, n_students=10).generate(ctx)
    b = StudentGenerator(global_id_offset=1000, n_students=10).generate(ctx)
    assert a["student_id"].to_list() == b["student_id"].to_list()
    # IDs are zero-padded to 10 digits
    for sid in a["student_id"].to_list():
        assert sid.startswith("STU_")
        assert len(sid) == 14  # STU_ + 10 digits


def test_student_generator_offsets_produce_disjoint_ids(small_config):
    ctx = batch_context(small_config, batch_id=0)
    a = StudentGenerator(global_id_offset=0, n_students=100).generate(ctx)
    b = StudentGenerator(global_id_offset=100, n_students=100).generate(ctx)
    overlap = set(a["student_id"].to_list()) & set(b["student_id"].to_list())
    assert len(overlap) == 0