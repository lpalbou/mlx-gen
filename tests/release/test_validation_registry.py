import json
from pathlib import Path

from mflux.lora_validation_registry import (
    FLUX3_KLEIN_Q8_HAMMERSHOI_PROFILE_ID,
    FLUX3_KLEIN_Q8_RELIGHT_ANGLES_EDIT_PROFILE_ID,
)
from mflux.release.validation_registry import (
    BERNINI_R_1_3B_PROFILE_ID,
    BERNINI_R_1_3B_REPORT,
    MASKED_EDIT_MATRIX_PROFILE_ID,
    STATUS_FAIL,
    STATUS_NOT_AVAILABLE,
    STATUS_PASS,
    default_validation_profile_id_for_model,
    get_model_validation,
    get_validation_profile,
)


def test_default_profile_prefers_exact_row_evidence_over_base_model_fallback():
    # The 8bit package row must not default to the source checkpoint's masked-matrix records
    # (which only match through the base_model fallback); its own exact evidence wins.
    profile_id = default_validation_profile_id_for_model("AbstractFramework/qwen-image-8bit")
    validation = get_model_validation("AbstractFramework/qwen-image-8bit", profile_id=profile_id)
    assert profile_id != MASKED_EDIT_MATRIX_PROFILE_ID
    assert validation.records
    assert {record.model for record in validation.records} == {"AbstractFramework/qwen-image-8bit"}


def test_default_profile_uses_exact_masked_matrix_rows():
    for model in [
        "Qwen/Qwen-Image",
        "AbstractFramework/qwen-image-4bit",
        "AbstractFramework/z-image-8bit",
    ]:
        assert default_validation_profile_id_for_model(model) == MASKED_EDIT_MATRIX_PROFILE_ID, model


def test_base_model_fallback_still_serves_source_repacks_without_exact_rows():
    # No profile holds exact rows for the never-published bf16 repack; it inherits the source
    # checkpoint's records through the documented base-model fallback.
    profile_id = default_validation_profile_id_for_model("AbstractFramework/qwen-image-bf16")
    validation = get_model_validation("AbstractFramework/qwen-image-bf16", profile_id=profile_id)
    assert validation.records
    assert {record.model for record in validation.records} == {"Qwen/Qwen-Image"}


def test_bernini_alias_defaults_to_experimental_failed_video_profile_bound_to_report():
    profile_id = default_validation_profile_id_for_model("bernini-r-1.3b")
    validation = get_model_validation("bernini-r-1.3b", profile_id=profile_id)

    assert profile_id == BERNINI_R_1_3B_PROFILE_ID
    assert validation.status == STATUS_FAIL
    assert len(validation.records) == 3
    assert {record.model for record in validation.records} == {"ByteDance/Bernini-R-1.3B-Diffusers"}
    assert {record.public_task for record in validation.records} == {"text-to-video", "video-to-video"}
    assert {record.mode for record in validation.records} == {
        "reference-video",
        "reference-video-edit",
        "latent-video",
    }
    assert all(record.artifact_path and record.artifact_path.endswith(".mp4") for record in validation.records)
    assert all(Path(record.artifact_path).is_file() for record in validation.records if record.artifact_path)
    assert all(
        record.evidence_type == "model_backed_video_and_recorded_adversarial_visual_failure"
        for record in validation.records
    )
    assert all(record.status == STATUS_FAIL for record in validation.records)
    report = json.loads(Path(BERNINI_R_1_3B_REPORT).read_text())
    assert report["schema_version"] == 3
    assert report["machine_contract_passed"] is True
    assert report["visual_review_complete"] is True
    assert report["visual_quality_passed"] is False
    assert report["passed"] is False


def test_flux3_klein_q8_adapter_records_name_the_package_and_its_settings():
    package = "AbstractFramework/flux-3-image-klein-8bit"
    edit = get_model_validation(package, profile_id=FLUX3_KLEIN_Q8_RELIGHT_ANGLES_EDIT_PROFILE_ID)
    text = get_model_validation(package, profile_id=FLUX3_KLEIN_Q8_HAMMERSHOI_PROFILE_ID)

    assert (edit.status, text.status) == (STATUS_PASS, STATUS_PASS)
    assert [record.mode for record in edit.records] == ["edit-reference", "edit-reference"]
    assert [record.mode for record in text.records] == ["text-only"]
    adapters = ("TrueRelight", "angles-lora", "Hammershoi")
    for record, adapter in zip((*edit.records, *text.records), adapters):
        assert record.model == package and record.family == "FLUX.3 Image Klein"
        assert record.evidence_date == "2026-12-01" and record.evidence_type == "manual_visual_review"
        assert record.artifact_path is None
        assert adapter in record.reviewer_notes
        assert "16 steps, seed 7" in record.reviewer_notes and "scale 1.0" in record.reviewer_notes
        # No image of these checks is published, so no record names a file a host could not open.
        assert record.source_images == ()
    for record in edit.records:
        assert "The reference is a synthetic " in record.reviewer_notes
        assert "no image of this check is published" in record.reviewer_notes
    assert get_validation_profile(FLUX3_KLEIN_Q8_RELIGHT_ANGLES_EDIT_PROFILE_ID).canonical_source == ""
    assert "hmrsh style" in text.records[0].prompt
    assert "<ref_image_0>" in edit.records[0].prompt and edit.records[1].prompt.startswith("<mva> ")
    assert get_validation_profile(FLUX3_KLEIN_Q8_RELIGHT_ANGLES_EDIT_PROFILE_ID).records == edit.records


def test_flux3_klein_adapter_records_cover_the_8bit_package_only():
    for model in (
        "AbstractFramework/flux-3-image-klein-4bit",
        "AbstractFramework/flux-3-image-klein-bf16",
        "black-forest-labs/flux-3-image-klein",
    ):
        for profile_id in (FLUX3_KLEIN_Q8_RELIGHT_ANGLES_EDIT_PROFILE_ID, FLUX3_KLEIN_Q8_HAMMERSHOI_PROFILE_ID):
            validation = get_model_validation(model, profile_id=profile_id)
            assert (validation.status, validation.records) == (STATUS_NOT_AVAILABLE, ()), (model, profile_id)
