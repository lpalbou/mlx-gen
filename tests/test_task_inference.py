from pathlib import Path

import pytest

import mlxgen
from mflux import task_inference
from mflux.task_inference import (
    CANVAS_POLICY_EXACT_RESIZE,
    CANVAS_POLICY_SOURCE_ASPECT,
    MODE_EDIT_REFERENCE,
    MODE_FIRST_FRAME_I2V,
    MODE_LATENT_IMG2IMG,
    MODE_MULTI_REFERENCE,
    MODE_TEXT_ONLY,
    TaskInferenceError,
)


def test_public_resolver_uses_image_presence_for_image_models():
    assert mlxgen.infer_task(model="flux2-klein-4b") == "text-to-image"
    assert mlxgen.infer_task(model="flux2-klein-4b", image_count=1) == "image-to-image"
    assert mlxgen.infer_task(model="flux2-klein-4b", image_count=2) == "image-to-image"


def test_generation_plan_exposes_internal_mode_for_flux2():
    assert mlxgen.resolve_generation_plan(model="flux2-klein-4b").mode == MODE_TEXT_ONLY
    assert mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=1).mode == MODE_EDIT_REFERENCE
    assert (
        mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=1, has_image_strength=True).mode
        == MODE_LATENT_IMG2IMG
    )
    assert mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=2).mode == MODE_MULTI_REFERENCE


def test_generation_plan_requires_strength_for_qwen_base_latent_i2i():
    with pytest.raises(TaskInferenceError, match="image-strength is required"):
        mlxgen.resolve_generation_plan(model="qwen-image", image_count=1)

    latent = mlxgen.resolve_generation_plan(model="qwen-image", image_count=1, has_image_strength=True)
    assert latent.mode == MODE_LATENT_IMG2IMG
    assert latent.model_override is None

    # Edit-reference on base Qwen resolves to the masked route, which cannot run without a mask.
    with pytest.raises(TaskInferenceError, match="mask-path is required"):
        mlxgen.resolve_generation_plan(model="qwen-image", image_count=1, i2i_mode="edit")


def test_qwen_base_native_inpaint_resolves_on_trusted_rows_and_exact_2512_row():
    for model in [
        "qwen-image",
        "Qwen/Qwen-Image",
        "AbstractFramework/qwen-image-4bit",
        "AbstractFramework/qwen-image-2512-8bit",
    ]:
        plan = mlxgen.resolve_generation_plan(model=model, image_count=1, has_mask=True)
        assert plan.capability_id == "qwen.base-inpaint", model
        assert plan.control_model is None, model
        assert plan.handler_id == "qwen.generate", model

    # The exact validated control-inpaint row keeps the sidecar route as its only masked route.
    control_plan = mlxgen.resolve_generation_plan(
        model="AbstractFramework/qwen-image-8bit",
        image_count=1,
        has_mask=True,
    )
    assert control_plan.capability_id == "qwen.control-inpaint"
    assert control_plan.control_model is not None

    with pytest.raises(TaskInferenceError, match="cannot be combined with --mask-path"):
        mlxgen.resolve_generation_plan(model="qwen-image", image_count=1, has_mask=True, has_image_strength=True)

    # Untrusted inferred rows without an exact proof stay fail-closed.
    with pytest.raises(TaskInferenceError, match="mask-path is only supported"):
        mlxgen.resolve_generation_plan(model="AbstractFramework/qwen-image-2512-4bit", image_count=1, has_mask=True)


def test_masked_capability_requires_mask_option():
    with pytest.raises(TaskInferenceError, match="mask-path is required"):
        mlxgen.resolve_generation_plan(model="z-image-turbo", image_count=1, i2i_mode="edit")


def test_every_row_exposes_at_most_one_masked_route():
    for model in [
        "qwen-image",
        "Qwen/Qwen-Image",
        "AbstractFramework/qwen-image-8bit",
        "AbstractFramework/qwen-image-4bit",
        "AbstractFramework/qwen-image-2512-8bit",
        "qwen-image-edit",
        "qwen-image-edit-2509",
        "qwen-image-edit-2511",
        "z-image",
        "z-image-turbo",
        "AbstractFramework/z-image-8bit",
        "AbstractFramework/z-image-turbo-8bit",
        "flux2-klein-4b",
        "flux2-klein-base-9b",
    ]:
        capabilities = mlxgen.get_model_capabilities(model=model)
        masked = [capability.id for capability in capabilities.capabilities if capability.supports_mask]
        assert len(masked) <= 1, f"{model} exposes multiple masked routes: {masked}"


def test_base_fibo_no_longer_advertises_unvalidated_latent_i2i():
    capabilities = mlxgen.get_model_capabilities(model="fibo")
    assert MODE_LATENT_IMG2IMG not in {capability.mode for capability in capabilities.capabilities}

    with pytest.raises(TaskInferenceError, match="supports text-to-image only"):
        mlxgen.resolve_generation_plan(model="fibo", image_count=1)

    with pytest.raises(TaskInferenceError, match="supports text-to-image only"):
        mlxgen.resolve_generation_plan(model="fibo", image_count=1, i2i_mode="latent")


def test_public_resolver_uses_wan_model_capability():
    assert mlxgen.infer_task(model="Wan-AI/Wan2.2-T2V-A14B-Diffusers") == "text-to-video"
    assert mlxgen.infer_task(model="Wan-AI/Wan2.2-T2V-A14B-Diffusers", video_count=1) == "video-to-video"
    assert mlxgen.infer_task(model="Wan-AI/Wan2.2-I2V-A14B-Diffusers", image_count=1) == "image-to-video"
    assert mlxgen.infer_task(model="Wan-AI/Wan2.2-TI2V-5B-Diffusers", image_count=1) == "image-to-video"
    assert (
        mlxgen.resolve_generation_plan(model="Wan-AI/Wan2.2-I2V-A14B-Diffusers", image_count=1).mode
        == MODE_FIRST_FRAME_I2V
    )
    assert (
        mlxgen.resolve_generation_plan(model="Wan-AI/Wan2.2-T2V-A14B-Diffusers", video_count=1).capability_id
        == "wan.video-video"
    )
    with pytest.raises(TaskInferenceError, match="does not support video-to-video latent editing"):
        mlxgen.resolve_generation_plan(model="Wan-AI/Wan2.2-TI2V-5B-Diffusers", video_count=1)


def test_public_resolver_video_mask_constraints():
    plan = mlxgen.resolve_generation_plan(
        model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        video_count=1,
        has_video_mask=True,
    )
    assert plan.capability_id == "wan.video-video"

    with pytest.raises(TaskInferenceError, match="--video-mask-path requires --video or --video-path"):
        mlxgen.resolve_generation_plan(model="Wan-AI/Wan2.2-T2V-A14B-Diffusers", has_video_mask=True)

    with pytest.raises(TaskInferenceError, match="--video-mask-path cannot be combined with --mask-path"):
        mlxgen.resolve_generation_plan(
            model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            video_count=1,
            has_video_mask=True,
            has_mask=True,
        )

    with pytest.raises(TaskInferenceError, match="only supported for video-to-video routes with mask support"):
        mlxgen.resolve_generation_plan(
            model="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            video_count=1,
            has_video_mask=True,
        )


def test_public_resolver_rejects_wan_fixed_task_contradictions():
    with pytest.raises(TaskInferenceError, match="text-to-video model does not accept input images"):
        mlxgen.infer_task(model="Wan-AI/Wan2.2-T2V-A14B-Diffusers", image_count=1)

    with pytest.raises(TaskInferenceError, match="image-to-video model requires --image"):
        mlxgen.infer_task(model="Wan-AI/Wan2.2-I2V-A14B-Diffusers")

    with pytest.raises(TaskInferenceError, match="does not support video-to-video latent editing"):
        mlxgen.infer_task(model="Wan-AI/Wan2.2-I2V-A14B-Diffusers", video_count=1)


def test_public_resolver_rejects_generic_wan_names_without_specific_config():
    with pytest.raises(TaskInferenceError, match="Cannot infer a supported Wan model config"):
        mlxgen.infer_task(model="models/my-wan-video-folder", image_count=1)


def test_public_resolver_rejects_explicit_task_image_contradictions():
    with pytest.raises(TaskInferenceError, match="image-to-image requires --image"):
        mlxgen.infer_task(model="Qwen/Qwen-Image", task="image-to-image")

    with pytest.raises(TaskInferenceError, match="text-to-image cannot be combined with --image"):
        mlxgen.infer_task(model="Qwen/Qwen-Image", task="text-to-image", image_count=1)


def test_task_edit_is_compatibility_alias_for_image_to_image_mode():
    plan = mlxgen.resolve_generation_plan(model="flux2-klein-4b", task="edit", image_count=1)

    assert plan.public_task == "image-to-image"
    assert plan.mode == MODE_EDIT_REFERENCE


def test_edit_only_models_require_an_image_in_auto_mode():
    with pytest.raises(TaskInferenceError, match="image-to-image requires --image"):
        mlxgen.resolve_generation_plan(model="qwen-image-edit")


def test_qwen_edit_versions_expose_distinct_reference_modes():
    regular_capabilities = mlxgen.get_model_capabilities(model="qwen-image-edit")
    edit_2509_capabilities = mlxgen.get_model_capabilities(model="qwen-image-edit-2509")
    edit_2511_capabilities = mlxgen.get_model_capabilities(model="qwen-image-edit-2511")
    regular_modes = {capability.mode for capability in regular_capabilities.capabilities}
    edit_2509_modes = {capability.mode for capability in edit_2509_capabilities.capabilities}
    edit_2511_modes = {capability.mode for capability in edit_2511_capabilities.capabilities}

    assert regular_capabilities.label == "Qwen Image Edit"
    assert edit_2509_capabilities.label == "Qwen Image Edit 2509"
    assert edit_2511_capabilities.label == "Qwen Image Edit 2511"
    assert regular_modes == {MODE_EDIT_REFERENCE}
    assert edit_2509_modes == {MODE_EDIT_REFERENCE, MODE_MULTI_REFERENCE}
    assert edit_2511_modes == {MODE_EDIT_REFERENCE, MODE_MULTI_REFERENCE}

    with pytest.raises(TaskInferenceError, match="does not support multi-reference"):
        mlxgen.resolve_generation_plan(model="qwen-image-edit", image_count=2)
    assert mlxgen.resolve_generation_plan(model="qwen-image-edit-2509", image_count=2).mode == MODE_MULTI_REFERENCE


def test_qwen_prepared_edit_versions_inherit_distinct_reference_modes():
    regular_modes = {
        capability.mode
        for capability in mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-edit-8bit").capabilities
    }
    edit_2509_modes = {
        capability.mode
        for capability in mlxgen.get_model_capabilities(
            model="AbstractFramework/qwen-image-edit-2509-8bit"
        ).capabilities
    }

    assert regular_modes == {MODE_EDIT_REFERENCE}
    assert edit_2509_modes == {MODE_EDIT_REFERENCE, MODE_MULTI_REFERENCE}


def test_image_strength_is_rejected_for_edit_reference_mode():
    with pytest.raises(TaskInferenceError, match="image-strength is only supported for latent"):
        mlxgen.resolve_generation_plan(
            model="flux2-klein-4b",
            image_count=1,
            i2i_mode="edit",
            has_image_strength=True,
        )

    with pytest.raises(TaskInferenceError, match="image-strength is only supported for latent"):
        mlxgen.resolve_generation_plan(
            model="qwen-image-edit",
            image_count=1,
            has_image_strength=True,
        )


def test_mask_and_outpaint_options_are_checked_against_capabilities():
    with pytest.raises(TaskInferenceError, match="does not expose unified generation capabilities"):
        mlxgen.resolve_generation_plan(model="fibo-edit", image_count=1, has_mask=True)

    with pytest.raises(TaskInferenceError, match="mask-path is only supported"):
        mlxgen.resolve_generation_plan(model="fibo", image_count=1, has_mask=True)

    flux2_inpaint = mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=1, has_mask=True)
    flux2_base_inpaint = mlxgen.resolve_generation_plan(model="flux2-klein-base-9b", image_count=1, has_mask=True)
    assert flux2_inpaint.capability_id == "flux2.inpaint"
    assert flux2_base_inpaint.capability_id == "flux2.inpaint"

    with pytest.raises(TaskInferenceError, match="cannot be combined with --mask-path"):
        mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=1, has_mask=True, has_image_strength=True)

    with pytest.raises(TaskInferenceError, match="mask-path is only supported"):
        mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=2, has_mask=True)

    qwen_inpaint = mlxgen.resolve_generation_plan(
        model="qwen-image-edit-2511",
        image_count=1,
        has_mask=True,
    )
    qwen_base_inpaint = mlxgen.resolve_generation_plan(
        model="qwen-image-edit",
        image_count=1,
        has_mask=True,
    )
    qwen_2509_inpaint = mlxgen.resolve_generation_plan(
        model="qwen-image-edit-2509",
        image_count=1,
        has_mask=True,
    )
    qwen_base_control_inpaint = mlxgen.resolve_generation_plan(
        model="AbstractFramework/qwen-image-8bit",
        image_count=1,
        has_mask=True,
    )
    assert qwen_inpaint.capability_id == "qwen.inpaint"
    assert qwen_base_inpaint.capability_id == "qwen.inpaint"
    assert qwen_2509_inpaint.capability_id == "qwen.inpaint"
    assert qwen_base_control_inpaint.capability_id == "qwen.control-inpaint"
    assert (
        qwen_base_control_inpaint.control_model
        == "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors"
    )

    flux2_outpaint = mlxgen.resolve_generation_plan(model="flux2-klein-base-4b", image_count=1, has_outpaint=True)
    flux2_distilled_outpaint = mlxgen.resolve_generation_plan(
        model="flux2-klein-4b",
        image_count=1,
        has_outpaint=True,
    )
    qwen_outpaint = mlxgen.resolve_generation_plan(
        model="qwen-image-edit-2511",
        image_count=1,
        has_outpaint=True,
    )
    qwen_base_outpaint = mlxgen.resolve_generation_plan(
        model="qwen-image-edit",
        image_count=1,
        has_outpaint=True,
    )
    qwen_2509_outpaint = mlxgen.resolve_generation_plan(
        model="qwen-image-edit-2509",
        image_count=1,
        has_outpaint=True,
    )
    assert flux2_outpaint.capability_id == "flux2.outpaint"
    # Distilled Klein reaches the same latent-locked outpaint route as base Klein; only the
    # guidance default and the recorded evidence differ.
    assert flux2_distilled_outpaint.capability_id == "flux2.outpaint"
    assert qwen_outpaint.capability_id == "qwen.outpaint"
    assert qwen_base_outpaint.capability_id == "qwen.outpaint"
    assert qwen_2509_outpaint.capability_id == "qwen.outpaint"

    with pytest.raises(TaskInferenceError, match="outpaint-padding is only supported"):
        mlxgen.resolve_generation_plan(model="z-image-turbo", image_count=1, has_outpaint=True)

    z_image_inpaint = mlxgen.resolve_generation_plan(model="z-image-turbo", image_count=1, has_mask=True)
    assert z_image_inpaint.capability_id == "z-image.inpaint"
    assert z_image_inpaint.handler_id == "z-image-turbo.generate"

    # Non-turbo masked edit is not supported for the moment: the 2026-07-15 matrix measured
    # reproducible geometry artifacts on the non-turbo row.
    with pytest.raises(TaskInferenceError, match="mask-path is only supported"):
        mlxgen.resolve_generation_plan(model="z-image", image_count=1, has_mask=True)

    with pytest.raises(TaskInferenceError, match="cannot be combined with --mask-path"):
        mlxgen.resolve_generation_plan(model="z-image-turbo", image_count=1, has_mask=True, has_image_strength=True)


def test_reframe_option_is_limited_to_validated_edit_capabilities():
    flux2 = mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=1, has_reframe=True)
    qwen = mlxgen.resolve_generation_plan(model="qwen-image-edit-2511", image_count=1, has_reframe=True)
    qwen_base = mlxgen.resolve_generation_plan(model="qwen-image-edit", image_count=1, has_reframe=True)
    qwen_2509 = mlxgen.resolve_generation_plan(model="qwen-image-edit-2509", image_count=1, has_reframe=True)

    assert flux2.mode == MODE_EDIT_REFERENCE
    assert flux2.capability_id == "flux2.reframe"
    assert qwen.mode == MODE_EDIT_REFERENCE
    assert qwen.capability_id == "qwen.reframe"
    assert qwen_base.mode == MODE_EDIT_REFERENCE
    assert qwen_base.capability_id == "qwen.reframe"
    assert qwen_2509.mode == MODE_EDIT_REFERENCE
    assert qwen_2509.capability_id == "qwen.reframe"

    with pytest.raises(TaskInferenceError, match="reframe-padding is only supported"):
        mlxgen.resolve_generation_plan(model="qwen-image", image_count=1, has_reframe=True)

    with pytest.raises(TaskInferenceError, match="reframe-padding is only supported"):
        mlxgen.resolve_generation_plan(model="z-image-turbo", image_count=1, has_reframe=True)

    with pytest.raises(TaskInferenceError, match="reframe-padding is only supported"):
        mlxgen.resolve_generation_plan(model="flux2-klein-base-4b", image_count=1, has_reframe=True)

    with pytest.raises(TaskInferenceError, match="reframe-padding is only supported"):
        mlxgen.resolve_generation_plan(model="ernie-image-turbo", image_count=1, has_reframe=True)

    with pytest.raises(TaskInferenceError, match="does not expose unified generation capabilities"):
        mlxgen.resolve_generation_plan(model="fibo-edit", image_count=1, has_reframe=True)


def test_model_capabilities_are_publicly_inspectable():
    capabilities = mlxgen.get_model_capabilities(model="flux2-klein-4b")

    assert capabilities.schema_version == 17
    assert capabilities.family == "flux2"
    assert {capability.mode for capability in capabilities.capabilities} >= {
        MODE_TEXT_ONLY,
        MODE_LATENT_IMG2IMG,
        MODE_EDIT_REFERENCE,
        MODE_MULTI_REFERENCE,
    }
    latent = next(capability for capability in capabilities.capabilities if capability.mode == MODE_LATENT_IMG2IMG)
    assert latent.default_canvas_policy == CANVAS_POLICY_SOURCE_ASPECT
    assert latent.canvas_policies == (CANVAS_POLICY_SOURCE_ASPECT, CANVAS_POLICY_EXACT_RESIZE)
    # Latent i2i honors --resize-mode; reference-pinned edit routes advertise none.
    assert latent.resize_modes == ("resize", "crop", "pad")
    assert latent.primary_image_index == 0
    assert latent.dimension_multiple == 16
    edit = next(capability for capability in capabilities.capabilities if capability.id == "flux2.edit")
    reframe = next(capability for capability in capabilities.capabilities if capability.id == "flux2.reframe")
    assert edit.resize_modes == ()
    assert reframe.resize_modes == ()
    assert edit.supports_outpaint is False
    assert edit.supports_reframe is False
    assert edit.supports_lora is True
    assert edit.lora_status == "mapped-unvalidated"
    assert edit.lora_target_roles == ("transformer",)
    assert reframe.supports_reframe is True
    assert reframe.supports_lora is False
    assert reframe.lora_status == "unsupported"

    base_capabilities = mlxgen.get_model_capabilities(model="flux2-klein-base-4b")
    base_edit = next(capability for capability in base_capabilities.capabilities if capability.id == "flux2.edit")
    base_outpaint = next(
        capability for capability in base_capabilities.capabilities if capability.id == "flux2.outpaint"
    )
    assert base_edit.supports_reframe is False
    assert base_edit.supports_outpaint is False
    assert base_outpaint.supports_reframe is False
    assert base_outpaint.supports_outpaint is True


def test_qwen_2511_q8_single_edit_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-edit-2511-8bit")

    edit = next(capability for capability in capabilities.capabilities if capability.id == "qwen.edit")
    inpaint = next(capability for capability in capabilities.capabilities if capability.id == "qwen.inpaint")
    reframe = next(capability for capability in capabilities.capabilities if capability.id == "qwen.reframe")
    outpaint = next(capability for capability in capabilities.capabilities if capability.id == "qwen.outpaint")
    multi = next(capability for capability in capabilities.capabilities if capability.id == "qwen.multi-reference")

    assert edit.lora_status == "validated"
    assert edit.lora_validation_profile == "lora_qwen2511_q8_single_edit_multi_angle_2026_06_08"
    assert inpaint.supports_mask is True
    assert inpaint.lora_status == "validated"
    assert inpaint.lora_validation_profile == "lora_qwen2511_q8_inpaint_lightning_2026_06_15"
    assert reframe.lora_status == "validated"
    assert reframe.lora_validation_profile == "lora_qwen2511_q8_reframe_multi_angle_2026_06_22"
    assert outpaint.lora_status == "validated"
    assert outpaint.lora_validation_profile == "lora_qwen2511_q8_outpaint_multi_angle_2026_06_22"
    assert multi.lora_status == "validated"
    assert multi.lora_validation_profile == "lora_qwen2511_q8_multi_reference_multi_angle_2026_06_22"


def test_qwen_2509_q8_single_edit_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-edit-2509-8bit")

    edit = next(capability for capability in capabilities.capabilities if capability.id == "qwen.edit")
    reframe = next(capability for capability in capabilities.capabilities if capability.id == "qwen.reframe")
    outpaint = next(capability for capability in capabilities.capabilities if capability.id == "qwen.outpaint")
    multi = next(capability for capability in capabilities.capabilities if capability.id == "qwen.multi-reference")

    assert edit.lora_status == "validated"
    assert edit.lora_validation_profile == "lora_qwen2509_q8_single_edit_multi_angle_2026_06_11"
    assert reframe.supports_lora is False
    assert reframe.lora_status == "unsupported"
    assert outpaint.supports_lora is False
    assert outpaint.lora_status == "unsupported"
    assert multi.supports_lora is False
    assert multi.lora_status == "unsupported"


def test_qwen_2512_q8_text_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-2512-8bit")

    text = next(capability for capability in capabilities.capabilities if capability.id == "qwen.text")
    latent = next(capability for capability in capabilities.capabilities if capability.id == "qwen.latent")

    assert text.lora_status == "validated"
    assert text.lora_validation_profile == "lora_qwen2512_q8_pixel_art_t2i_2026_06_11"
    assert latent.supports_lora is False
    assert latent.lora_status == "unsupported"
    assert latent.lora_validation_profile is None


def test_qwen_base_structured_control_routes_to_dedicated_capability():
    base_capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-8bit")
    control = next(capability for capability in base_capabilities.capabilities if capability.id == "qwen.control")
    source_capabilities = mlxgen.get_model_capabilities(model="Qwen/Qwen-Image")
    qwen_2512_capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-2512-8bit")

    qwen_control = mlxgen.resolve_generation_plan(
        model="AbstractFramework/qwen-image-8bit",
        has_control_image=True,
    )

    assert control.supports_control_image is True
    assert control.control_model == "InstantX/Qwen-Image-ControlNet-Union:diffusion_pytorch_model.safetensors"
    assert control.lora_status == "validated"
    assert control.lora_validation_profile == "lora_qwen_q8_control_lightning_2026_06_15"
    assert qwen_control.public_task == "text-to-image"
    assert qwen_control.capability_id == "qwen.control"
    assert qwen_control.control_model is not None
    assert (
        mlxgen.resolve_task(model="AbstractFramework/qwen-image-8bit", has_control_image=True).capability_id
        == "qwen.control"
    )
    assert mlxgen.infer_task(model="AbstractFramework/qwen-image-8bit", has_control_image=True) == "text-to-image"
    assert all(capability.id != "qwen.control" for capability in source_capabilities.capabilities)
    assert all(capability.id != "qwen.control" for capability in qwen_2512_capabilities.capabilities)

    with pytest.raises(TaskInferenceError, match="controlnet-image-path is only supported"):
        mlxgen.resolve_generation_plan(model="qwen-image-edit-2511", has_control_image=True)


def test_shared_family_override_rejects_conflicting_known_model():
    with pytest.raises(TaskInferenceError, match="conflicts with model"):
        mlxgen.get_model_capabilities(model="qwen-image", family="flux2")

    with pytest.raises(TaskInferenceError, match="conflicts with model"):
        mlxgen.resolve_generation_plan(model="qwen-image", family="flux2")


def test_family_only_local_path_is_not_enough_for_shared_capabilities(tmp_path):
    local_model = str(tmp_path / "random-folder")

    with pytest.raises(TaskInferenceError, match="not enough to configure model"):
        mlxgen.get_model_capabilities(model=local_model, family="flux2")

    with pytest.raises(TaskInferenceError, match="not enough to configure model"):
        mlxgen.resolve_generation_plan(model=local_model, family="flux2")


def test_explicit_base_model_prevents_local_variant_spoofing(tmp_path):
    qwen_base = mlxgen.get_model_capabilities(
        model=str(tmp_path / "qwen-image-8bit-custom"),
        base_model="qwen-image",
    )
    qwen_edit_spoof = mlxgen.get_model_capabilities(
        model=str(tmp_path / "qwen-image-edit-custom"),
        base_model="qwen-image",
    )
    z_image_base = mlxgen.get_model_capabilities(
        model=str(tmp_path / "z-image-turbo-custom"),
        base_model="z-image",
    )
    flux2_base = mlxgen.get_model_capabilities(
        model=str(tmp_path / "flux2-klein-base-custom"),
        base_model="flux2-klein-4b",
    )
    fibo_base = mlxgen.get_model_capabilities(
        model=str(tmp_path / "fibo-edit-custom"),
        base_model="fibo",
    )

    # Declaring --base-model downgrades a variant-looking local path to the declared base
    # capability set; masked edit stays available because it is a family-wide base route.
    assert {capability.id for capability in qwen_base.capabilities} == {
        "qwen.latent",
        "qwen.text",
        "qwen.base-inpaint",
    }
    assert {capability.id for capability in qwen_edit_spoof.capabilities} == {
        "qwen.latent",
        "qwen.text",
        "qwen.base-inpaint",
    }
    assert {capability.id for capability in z_image_base.capabilities} == {
        "z-image.latent",
        "z-image.text",
    }
    assert {capability.id for capability in flux2_base.capabilities} == {"flux2.edit", "flux2.text"}
    assert {capability.id for capability in fibo_base.capabilities} == {"fibo.text"}


def test_explicit_base_model_preserves_trusted_variant_capabilities(tmp_path):
    qwen_edit = mlxgen.get_model_capabilities(
        model=str(tmp_path / "local-qwen-edit"),
        base_model="qwen-image-edit-2511",
    )
    z_image_turbo = mlxgen.get_model_capabilities(
        model=str(tmp_path / "local-zimage-turbo"),
        base_model="z-image-turbo",
    )

    assert {capability.id for capability in qwen_edit.capabilities} == {
        "qwen.edit",
        "qwen.inpaint",
        "qwen.multi-reference",
        "qwen.outpaint",
        "qwen.reframe",
    }
    assert {capability.id for capability in z_image_turbo.capabilities} == {
        "z-image.inpaint",
        "z-image.latent",
        "z-image.text",
    }


def test_remote_looking_prepared_ids_do_not_unlock_variant_sensitive_routes():
    qwen_remote = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-edit-custom")
    z_image_remote = mlxgen.get_model_capabilities(model="AbstractFramework/z-image-turbo-custom")
    flux2_remote = mlxgen.get_model_capabilities(model="AbstractFramework/flux2-klein-base-custom")
    fibo_remote = mlxgen.get_model_capabilities(model="AbstractFramework/fibo-edit-custom")

    assert {capability.id for capability in qwen_remote.capabilities} == {"qwen.latent", "qwen.text"}
    assert {capability.id for capability in z_image_remote.capabilities} == {"z-image.latent", "z-image.text"}
    assert {capability.id for capability in flux2_remote.capabilities} == {
        "flux2.text",
        "flux2.latent",
        "flux2.edit",
        "flux2.inpaint",
        "flux2.reframe",
        "flux2.outpaint",
        "flux2.multi-reference",
    }
    assert {capability.id for capability in fibo_remote.capabilities} == {"fibo.text"}


def test_original_qwen_edit_q8_single_edit_lora_status_is_exact():
    original_edit = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-edit-8bit")
    original_edit_row = next(capability for capability in original_edit.capabilities if capability.id == "qwen.edit")
    assert original_edit_row.lora_status == "validated"
    assert original_edit_row.lora_validation_profile == "lora_qwen_edit_q8_ghibli_edit_2026_06_11"


def test_base_qwen_route_validation_statuses_are_split_cleanly():
    base_qwen = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-8bit")
    base_text = next(capability for capability in base_qwen.capabilities if capability.id == "qwen.text")
    base_latent = next(capability for capability in base_qwen.capabilities if capability.id == "qwen.latent")
    base_control = next(capability for capability in base_qwen.capabilities if capability.id == "qwen.control")
    base_control_inpaint = next(
        capability for capability in base_qwen.capabilities if capability.id == "qwen.control-inpaint"
    )
    assert base_text.lora_status == "validated"
    assert base_text.lora_validation_profile == "lora_qwen_q8_realism_t2i_2026_06_22"
    assert base_latent.lora_status == "validated"
    assert base_latent.lora_validation_profile == "lora_qwen_q8_latent_realism_2026_06_22"
    assert base_control.lora_status == "validated"
    assert base_control.lora_validation_profile == "lora_qwen_q8_control_lightning_2026_06_15"
    assert base_control_inpaint.lora_status == "validated"
    assert base_control_inpaint.lora_validation_profile == "lora_qwen_q8_control_inpaint_lightning_2026_06_21"
    # Mapping-mode truthfulness: latent i2i honors --resize-mode; the control-inpaint
    # sidecar keeps reference-pinned resize geometry (the CLI rejects the flag there).
    assert base_latent.resize_modes == ("resize", "crop", "pad")
    assert base_control.resize_modes == ()
    assert base_control_inpaint.resize_modes == ()

    native_qwen = mlxgen.get_model_capabilities(model="qwen-image")
    native_inpaint = next(capability for capability in native_qwen.capabilities if capability.id == "qwen.base-inpaint")
    assert native_inpaint.resize_modes == ("resize", "crop", "pad")


def test_zimage_q8_text_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/z-image-turbo-8bit")

    text = next(capability for capability in capabilities.capabilities if capability.id == "z-image.text")
    latent = next(capability for capability in capabilities.capabilities if capability.id == "z-image.latent")
    inpaint = next(capability for capability in capabilities.capabilities if capability.id == "z-image.inpaint")

    assert text.lora_status == "validated"
    assert text.lora_validation_profile == "lora_zimage_q8_technically_color_t2i_2026_06_11"
    assert latent.lora_status == "validated"
    assert latent.lora_validation_profile == "lora_zimage_q8_childrens_drawings_latent_2026_06_24"
    assert inpaint.lora_status == "mapped-unvalidated"


def test_flux2_klein9b_q8_edit_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/flux.2-klein-9b-8bit")

    edit = next(capability for capability in capabilities.capabilities if capability.id == "flux2.edit")
    latent = next(capability for capability in capabilities.capabilities if capability.id == "flux2.latent")
    reframe = next(capability for capability in capabilities.capabilities if capability.id == "flux2.reframe")
    multi = next(capability for capability in capabilities.capabilities if capability.id == "flux2.multi-reference")

    assert edit.lora_status == "validated"
    assert edit.lora_validation_profile == "lora_flux2_klein9b_q8_consistency_edit_2026_06_11"
    assert latent.supports_lora is False
    assert latent.lora_status == "unsupported"
    assert reframe.supports_lora is False
    assert reframe.lora_status == "unsupported"
    assert multi.lora_status == "validated"
    assert multi.lora_validation_profile == "lora_flux2_klein9b_q8_multi_reference_migration_2026_06_22"


def test_flux2_klein_base4b_q8_outpaint_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/flux.2-klein-base-4b-8bit")

    outpaint = next(capability for capability in capabilities.capabilities if capability.id == "flux2.outpaint")

    assert outpaint.lora_status == "validated"
    assert outpaint.lora_validation_profile == "lora_flux2_klein_base4b_q8_outpaint_2026_06_22"


def test_flux3_klein_q8_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/flux-3-image-klein-8bit")
    rows = {capability.id: capability for capability in capabilities.capabilities}

    assert rows["flux3.text"].lora_status == "validated"
    assert rows["flux3.text"].lora_validation_profile == "lora_flux3_klein_q8_hammershoi_t2i_2026_12_01"
    assert rows["flux3.edit"].lora_status == "validated"
    assert rows["flux3.edit"].lora_validation_profile == "lora_flux3_klein_q8_relight_angles_edit_2026_12_01"
    assert rows["flux3.multi-reference"].lora_status == "mapped-unvalidated"
    assert rows["flux3.multi-reference"].lora_validation_profile is None
    # The adapters ran on the 8-bit package only: the other packages and the source stay unvalidated.
    for model in (
        "AbstractFramework/flux-3-image-klein-4bit",
        "AbstractFramework/flux-3-image-klein-bf16",
        "black-forest-labs/flux-3-image-klein",
        "AbstractFramework/flux-3-image-klein-base-8bit",
    ):
        for row in mlxgen.get_model_capabilities(model=model).capabilities:
            assert (row.lora_status, row.lora_validation_profile) == ("mapped-unvalidated", None), (model, row.id)


@pytest.mark.fast
def test_flux2_outpaint_capability_publishes_the_fill_contract():
    # The defect this locks: `supports_outpaint: true, supports_lora: true` used to be the whole
    # story, so an application correctly concluded "outpaint supported, LoRA optional" and got a
    # silently downgraded conditioning canvas. The fill contract must be discoverable from JSON.
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/flux.2-klein-base-4b-8bit")
    outpaint = next(capability for capability in capabilities.capabilities if capability.id == "flux2.outpaint")
    row = outpaint.to_dict()

    assert row["supports_outpaint"] is True
    assert row["supports_outpaint_fill"] is True
    assert row["outpaint_fill_modes"] == ["auto", "edge", "neutral", "solid", "blur"]
    assert row["outpaint_default_fill_mode"] == "auto"
    assert row["outpaint_auto_edge_fill_max_stretch"] == 12.0
    assert row["outpaint_recommended_lora"] == "fal/flux-2-klein-4B-outpaint-lora"
    assert row["outpaint_preservation"] == "adaptive-content-aware-source-blend"
    assert row["outpaint_validated_padding"] == "5%,80%,5%,60%"
    assert row["outpaint_validated_fill_mode"] == "edge"
    assert row["outpaint_validated_max_canvas_pixels"] == 282880


@pytest.mark.fast
@pytest.mark.parametrize(
    "model",
    ["flux2-klein-4b", "AbstractFramework/flux.2-klein-4b-8bit", "AbstractFramework/flux.2-klein-9b-8bit"],
)
def test_distilled_klein_publishes_reframe_and_outpaint_as_separate_rows(model):
    # Reframe recomposes the source and outpaint preserves it. They are different guarantees, so
    # distilled weights publish both rows instead of one row whose identity flips.
    capabilities = mlxgen.get_model_capabilities(model=model)
    ids = [capability.id for capability in capabilities.capabilities]

    assert "flux2.reframe" in ids
    assert "flux2.outpaint" in ids

    reframe = next(capability for capability in capabilities.capabilities if capability.id == "flux2.reframe")
    outpaint = next(capability for capability in capabilities.capabilities if capability.id == "flux2.outpaint")

    assert reframe.supports_reframe is True
    assert reframe.supports_outpaint is False
    assert outpaint.supports_reframe is False
    assert outpaint.supports_outpaint is True
    assert outpaint.handler_id == "flux2.edit"
    assert outpaint.outpaint_preservation == "adaptive-content-aware-source-blend"
    # The green-canvas adapter proof is a base 4B q8 row; distilled rows recommend nothing.
    assert outpaint.outpaint_recommended_lora is None


@pytest.mark.fast
def test_base_klein_publishes_outpaint_without_a_reframe_row():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/flux.2-klein-base-4b-8bit")
    ids = [capability.id for capability in capabilities.capabilities]

    assert "flux2.outpaint" in ids
    assert "flux2.reframe" not in ids


@pytest.mark.fast
def test_qwen_outpaint_capability_publishes_a_fixed_fill_and_no_fill_option():
    # The Qwen edit backend has no --outpaint-fill option and always builds an edge canvas.
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/qwen-image-edit-2511-8bit")
    outpaint = next(capability for capability in capabilities.capabilities if capability.id == "qwen.outpaint")
    row = outpaint.to_dict()

    assert row["supports_outpaint"] is True
    assert row["supports_outpaint_fill"] is False
    assert row["outpaint_fill_modes"] == ["edge"]
    assert row["outpaint_default_fill_mode"] == "edge"
    assert row["outpaint_auto_edge_fill_max_stretch"] is None
    assert row["outpaint_recommended_lora"] is None
    assert row["outpaint_preservation"] == "adaptive-content-aware-source-blend"
    assert row["outpaint_validated_padding"] == "5%,80%,5%,60%"


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "capability_id"),
    [
        ("AbstractFramework/flux.2-klein-base-4b-8bit", "flux2.edit"),
        ("AbstractFramework/flux.2-klein-base-4b-8bit", "flux2.inpaint"),
        ("flux2-klein-4b", "flux2.reframe"),
        ("AbstractFramework/qwen-image-edit-2511-8bit", "qwen.edit"),
        ("AbstractFramework/qwen-image-edit-2511-8bit", "qwen.reframe"),
    ],
)
def test_non_outpaint_capabilities_expose_no_fill_contract(model, capability_id):
    capabilities = mlxgen.get_model_capabilities(model=model)
    row = next(capability for capability in capabilities.capabilities if capability.id == capability_id).to_dict()

    assert row["supports_outpaint"] is False
    assert row["supports_outpaint_fill"] is False
    assert row["outpaint_fill_modes"] == []
    assert row["outpaint_default_fill_mode"] is None
    assert row["outpaint_auto_edge_fill_max_stretch"] is None
    assert row["outpaint_recommended_lora"] is None
    assert row["outpaint_preservation"] is None
    assert row["outpaint_validated_padding"] is None
    assert row["outpaint_validated_fill_mode"] is None
    assert row["outpaint_validated_max_canvas_pixels"] is None


@pytest.mark.fast
def test_published_outpaint_fill_contract_matches_the_cli():
    # task_inference deliberately does not import the CLI parser (import weight), so the two
    # copies of the contract are locked together here instead.
    from mflux.cli.parser.parsers import OUTPAINT_FILL_AUTO, OUTPAINT_FILL_CHOICES
    from mflux.outpaint import (
        FLUX2_GREEN_BORDER_OUTPAINT_LORA_MARKERS,
        _spec_matches_marker,
    )
    from mflux.utils.outpaint_util import OutpaintUtil

    assert task_inference.FLUX2_OUTPAINT_FILL_MODES == OUTPAINT_FILL_CHOICES
    assert task_inference.FLUX2_OUTPAINT_DEFAULT_FILL_MODE == OUTPAINT_FILL_AUTO
    # `auto` selects the fill mode by the same stretch bound the fill itself applies, so the
    # published contract and OutpaintUtil must never drift apart.
    assert task_inference.FLUX2_OUTPAINT_AUTO_EDGE_FILL_MAX_STRETCH == float(OutpaintUtil.EDGE_FILL_MAX_STRETCH)
    # The adapter the contract recommends must be one the fill resolver actually recognizes.
    assert _spec_matches_marker(
        task_inference.FLUX2_OUTPAINT_RECOMMENDED_LORA,
        FLUX2_GREEN_BORDER_OUTPAINT_LORA_MARKERS,
    )
    assert FLUX2_GREEN_BORDER_OUTPAINT_LORA_MARKERS


@pytest.mark.fast
def test_published_outpaint_validated_envelope_matches_the_validation_registry():
    profile = mlxgen.get_validation_profile(profile_id="reframe_outpaint_2026_06_08")
    outpaint_notes = [record.reviewer_notes for record in profile.records if record.step == "OP"]

    assert outpaint_notes
    for note in outpaint_notes:
        assert f"padding {task_inference.OUTPAINT_VALIDATED_PADDING}" in note


def test_ernie_turbo_q8_text_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/ernie-image-turbo-8bit")

    text = next(capability for capability in capabilities.capabilities if capability.id == "ernie-image.text")
    latent = next(capability for capability in capabilities.capabilities if capability.id == "ernie-image.latent")

    assert text.supports_lora is True
    assert text.lora_status == "validated"
    assert text.lora_validation_profile == "lora_ernie_turbo_q8_anime_style_t2i_2026_06_11"
    assert latent.supports_lora is True
    assert latent.lora_status == "validated"
    assert latent.lora_validation_profile == "lora_ernie_turbo_q8_anime_style_latent_2026_06_22"


def test_lora_requests_are_checked_against_route_capabilities():
    flux2 = mlxgen.resolve_generation_plan(model="flux2-klein-4b", image_count=1, has_lora=True)
    qwen = mlxgen.resolve_generation_plan(model="qwen-image-edit-2511", image_count=1, has_lora=True)
    z_image = mlxgen.resolve_generation_plan(model="z-image-turbo", has_lora=True)
    ernie = mlxgen.resolve_generation_plan(model="ernie-image-turbo", has_lora=True)
    wan_ti2v = mlxgen.resolve_generation_plan(model="wan2.2-ti2v-5b", has_lora=True)
    wan_a14b = mlxgen.resolve_generation_plan(model="wan2.2-t2v-a14b", has_lora=True)

    assert flux2.capability_id == "flux2.edit"
    assert flux2.supports_lora is True
    assert qwen.capability_id == "qwen.edit"
    assert qwen.supports_lora is True
    assert z_image.capability_id == "z-image.text"
    assert z_image.supports_lora is True
    assert ernie.capability_id == "ernie-image.text"
    assert ernie.supports_lora is True
    assert wan_ti2v.capability_id == "wan.text-video"
    assert wan_ti2v.supports_lora is True
    assert wan_ti2v.lora_target_roles == ("transformer",)
    assert wan_a14b.capability_id == "wan.text-video"
    assert wan_a14b.supports_lora is True
    assert wan_a14b.lora_target_roles == ("high_noise_transformer", "low_noise_transformer")

    with pytest.raises(TaskInferenceError, match="LoRA mapping"):
        mlxgen.resolve_generation_plan(model="bonsai-image-ternary", has_lora=True)


def test_wan_i2v_capability_surfaces_lora_support_and_roles():
    capabilities = mlxgen.get_model_capabilities(model="wan2.2-i2v-a14b")

    first_frame = next(capability for capability in capabilities.capabilities if capability.id == "wan.first-frame")

    assert first_frame.supports_lora is True
    assert first_frame.lora_status == "mapped-unvalidated"
    assert first_frame.lora_target_roles == ("high_noise_transformer", "low_noise_transformer")


def test_wan_capabilities_advertise_canvas_policy_and_resize_mode_contract():
    # The i2v/v2v canvas+mapping contract added with --canvas-policy/--resize-mode
    # must be host-inspectable: i2v defaults to a source-ratio canvas, v2v to the
    # exact validated canvas, and text-to-video takes neither knob.
    i2v = mlxgen.get_model_capabilities(model="wan2.2-i2v-a14b")
    first_frame = next(capability for capability in i2v.capabilities if capability.id == "wan.first-frame")
    assert first_frame.canvas_policies == ("source-aspect", "exact-resize")
    assert first_frame.default_canvas_policy == "source-aspect"
    assert first_frame.resize_modes == ("resize", "crop", "pad")

    t2v = mlxgen.get_model_capabilities(model="wan2.2-t2v-a14b")
    by_id = {capability.id: capability for capability in t2v.capabilities}
    assert by_id["wan.video-video"].canvas_policies == ("exact-resize", "source-aspect")
    assert by_id["wan.video-video"].default_canvas_policy == "exact-resize"
    assert by_id["wan.video-video"].resize_modes == ("resize", "crop", "pad")
    assert by_id["wan.text-video"].canvas_policies == ()
    assert by_id["wan.text-video"].resize_modes == ()


def test_wan_ti2v_q8_text_video_lora_status_is_exact():
    capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit")

    text_video = next(capability for capability in capabilities.capabilities if capability.id == "wan.text-video")
    first_frame = next(capability for capability in capabilities.capabilities if capability.id == "wan.first-frame")

    assert text_video.supports_lora is True
    assert text_video.lora_status == "validated"
    assert text_video.lora_validation_profile == "lora_wan_ti2v5b_q8_hstoric_t2v_2026_06_11"
    assert text_video.lora_target_roles == ("transformer",)
    assert first_frame.supports_lora is True
    assert first_frame.lora_status == "validated"
    assert first_frame.lora_validation_profile == "lora_wan_ti2v5b_q8_crushit_i2v_2026_06_11"
    assert first_frame.lora_target_roles == ("transformer",)


def test_wan_a14b_q8_rows_are_exactly_validated():
    t2v_capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit")
    i2v_capabilities = mlxgen.get_model_capabilities(model="AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit")

    text_video = next(capability for capability in t2v_capabilities.capabilities if capability.id == "wan.text-video")
    first_frame = next(capability for capability in i2v_capabilities.capabilities if capability.id == "wan.first-frame")

    assert text_video.supports_lora is True
    assert text_video.lora_status == "validated"
    assert text_video.lora_validation_profile == "lora_wan_a14b_q8_lightx2v_4step_t2v_2026_06_12"
    assert text_video.lora_target_roles == ("high_noise_transformer", "low_noise_transformer")
    assert first_frame.supports_lora is True
    assert first_frame.lora_status == "validated"
    assert first_frame.lora_validation_profile == "lora_wan_a14b_q8_lightx2v_4step_i2v_2026_06_12"
    assert first_frame.lora_target_roles == ("high_noise_transformer", "low_noise_transformer")


def test_flux2_dev_handle_is_not_inferred_as_flux1_dev():
    with pytest.raises(TaskInferenceError, match="FLUX.2-dev is not supported"):
        mlxgen.resolve_generation_plan(model="black-forest-labs/FLUX.2-dev", has_lora=True)


def test_fibo_edit_exposes_no_public_generation_capabilities():
    capabilities = mlxgen.get_model_capabilities(model="fibo-edit")
    assert capabilities.capabilities == ()

    with pytest.raises(TaskInferenceError, match="does not expose unified generation capabilities"):
        mlxgen.resolve_generation_plan(model="fibo-edit", image_count=1)

    with pytest.raises(TaskInferenceError, match="does not expose unified generation capabilities"):
        mlxgen.resolve_generation_plan(model="fibo-edit", image_count=1, has_image_strength=True)

    assert mlxgen.get_model_capabilities(model="fibo-edit-rmbg").capabilities == ()


def test_model_validation_is_separate_from_route_capabilities():
    capabilities = mlxgen.get_model_capabilities(model="briaai/Fibo-Edit")
    assert capabilities.capabilities == ()

    validation = mlxgen.get_model_validation("briaai/Fibo-Edit")
    assert validation.status == "FAIL"
    assert {record.mode for record in validation.records} == {MODE_EDIT_REFERENCE}

    alias_validation = mlxgen.get_model_validation("fibo-edit")
    assert alias_validation.status == "FAIL"
    assert {record.model for record in alias_validation.records} == {"briaai/Fibo-Edit"}


def test_validation_registry_reports_variant_specific_statuses():
    qwen2509_q8 = mlxgen.get_model_validation("AbstractFramework/qwen-image-edit-2509-8bit")
    assert qwen2509_q8.status == "PASS"
    assert {record.step for record in qwen2509_q8.records} == {"B", "C", "D", "E"}
    assert {record.model for record in qwen2509_q8.records} == {"AbstractFramework/qwen-image-edit-2509-8bit"}
    for record in qwen2509_q8.records:
        assert record.artifact_path is not None
        assert Path(record.artifact_path).exists()
        if record.mode == MODE_MULTI_REFERENCE:
            assert len(record.source_images) >= 2
        for source_image in record.source_images:
            assert Path(source_image).exists()

    qwen2509_q4 = mlxgen.get_model_validation("AbstractFramework/qwen-image-edit-2509-4bit")
    assert qwen2509_q4.status == "PARTIAL"
    assert {record.model for record in qwen2509_q4.records} == {"AbstractFramework/qwen-image-edit-2509-4bit"}
    assert next(record for record in qwen2509_q4.records if record.step == "E").status == "PARTIAL"

    qwen2511_q8 = mlxgen.get_model_validation("AbstractFramework/qwen-image-edit-2511-8bit")
    assert qwen2511_q8.status == "PASS"
    assert {record.step for record in qwen2511_q8.records} == {"B", "C", "E"}
    assert {record.model for record in qwen2511_q8.records} == {"AbstractFramework/qwen-image-edit-2511-8bit"}
    assert next(record for record in qwen2511_q8.records if record.step == "E").status == "PASS"

    qwen2511_q4 = mlxgen.get_model_validation("AbstractFramework/qwen-image-edit-2511-4bit")
    assert qwen2511_q4.status == "PASS"
    assert {record.step for record in qwen2511_q4.records} == {"B", "C", "E"}
    assert {record.model for record in qwen2511_q4.records} == {"AbstractFramework/qwen-image-edit-2511-4bit"}
    assert next(record for record in qwen2511_q4.records if record.step == "E").status == "PASS"


def test_lora_validation_profiles_are_resolvable():
    cases = [
        (
            "AbstractFramework/qwen-image-edit-8bit",
            "lora_qwen_edit_q8_ghibli_edit_2026_06_11",
            MODE_EDIT_REFERENCE,
        ),
        (
            "AbstractFramework/qwen-image-edit-2511-8bit",
            "lora_qwen2511_q8_single_edit_multi_angle_2026_06_08",
            MODE_EDIT_REFERENCE,
        ),
        (
            "AbstractFramework/qwen-image-edit-2511-8bit",
            "lora_qwen2511_q8_inpaint_lightning_2026_06_15",
            MODE_EDIT_REFERENCE,
        ),
        (
            "AbstractFramework/qwen-image-edit-2509-8bit",
            "lora_qwen2509_q8_single_edit_multi_angle_2026_06_11",
            MODE_EDIT_REFERENCE,
        ),
        (
            "AbstractFramework/qwen-image-2512-8bit",
            "lora_qwen2512_q8_pixel_art_t2i_2026_06_11",
            MODE_TEXT_ONLY,
        ),
        (
            "AbstractFramework/qwen-image-8bit",
            "lora_qwen_q8_realism_t2i_2026_06_22",
            MODE_TEXT_ONLY,
        ),
        (
            "AbstractFramework/qwen-image-8bit",
            "lora_qwen_q8_latent_realism_2026_06_22",
            MODE_LATENT_IMG2IMG,
        ),
        (
            "AbstractFramework/qwen-image-edit-2511-8bit",
            "lora_qwen2511_q8_reframe_multi_angle_2026_06_22",
            MODE_EDIT_REFERENCE,
        ),
        (
            "AbstractFramework/qwen-image-edit-2511-8bit",
            "lora_qwen2511_q8_outpaint_multi_angle_2026_06_22",
            MODE_EDIT_REFERENCE,
        ),
        (
            "AbstractFramework/qwen-image-edit-2511-8bit",
            "lora_qwen2511_q8_multi_reference_multi_angle_2026_06_22",
            MODE_MULTI_REFERENCE,
        ),
        (
            "AbstractFramework/z-image-turbo-8bit",
            "lora_zimage_q8_childrens_drawings_latent_2026_06_24",
            MODE_LATENT_IMG2IMG,
        ),
        (
            "AbstractFramework/flux.2-klein-9b-8bit",
            "lora_flux2_klein9b_q8_multi_reference_migration_2026_06_22",
            MODE_MULTI_REFERENCE,
        ),
        (
            "AbstractFramework/flux.2-klein-base-4b-8bit",
            "lora_flux2_klein_base4b_q8_outpaint_2026_06_22",
            MODE_EDIT_REFERENCE,
        ),
        (
            "AbstractFramework/ernie-image-turbo-8bit",
            "lora_ernie_turbo_q8_anime_style_t2i_2026_06_11",
            MODE_TEXT_ONLY,
        ),
        (
            "AbstractFramework/ernie-image-turbo-8bit",
            "lora_ernie_turbo_q8_anime_style_latent_2026_06_22",
            MODE_LATENT_IMG2IMG,
        ),
        (
            "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
            "lora_wan_a14b_q8_lightx2v_4step_i2v_2026_06_12",
            MODE_FIRST_FRAME_I2V,
        ),
        (
            "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
            "lora_wan_a14b_q8_lightx2v_4step_t2v_2026_06_12",
            MODE_TEXT_ONLY,
        ),
    ]

    for model, profile_id, expected_mode in cases:
        validation = mlxgen.get_model_validation(model, profile_id=profile_id)
        assert validation.status == "PASS"
        assert len(validation.records) == 1
        assert validation.records[0].mode == expected_mode
        assert validation.records[0].artifact_path is not None
        assert Path(validation.records[0].artifact_path).exists()
        for source_image in validation.records[0].source_images:
            assert Path(source_image).exists()


def test_reframe_outpaint_validation_profile_reports_supported_variants():
    profile = mlxgen.get_validation_profile(mlxgen.REFRAME_OUTPAINT_PROFILE_ID)
    assert (
        profile.canonical_source == "docs/assets/validation/reframe-outpaint-2026-06-08/source-b-cropped-starship.png"
    )
    assert len(profile.records) == 30
    for record in profile.records:
        assert Path(record.artifact_path).exists()
        assert record.source_images == (profile.canonical_source,)
        assert Path(record.source_images[0]).exists()
        plan = mlxgen.resolve_generation_plan(
            model=record.model,
            image_count=1,
            has_reframe=record.step == "RF",
            has_outpaint=record.step == "OP",
        )
        assert plan.mode == MODE_EDIT_REFERENCE

    qwen2509_q4 = mlxgen.get_model_validation(
        "AbstractFramework/qwen-image-edit-2509-4bit",
        profile_id=mlxgen.REFRAME_OUTPAINT_PROFILE_ID,
    )
    assert qwen2509_q4.status == "PASS"
    assert {record.step for record in qwen2509_q4.records} == {"RF", "OP"}
    assert {record.mode for record in qwen2509_q4.records} == {MODE_EDIT_REFERENCE}

    flux9_source = mlxgen.get_model_validation(
        "black-forest-labs/FLUX.2-klein-9B",
        profile_id=mlxgen.REFRAME_OUTPAINT_PROFILE_ID,
    )
    assert flux9_source.status == "STALE"
    assert next(record for record in flux9_source.records if record.step == "RF").artifact_path.endswith(
        "flux2_9b_source_reframe_b_wide_anchors.png"
    )


def test_flux2_klein_base_starship_profile_reports_source_model_statuses():
    profile = mlxgen.get_validation_profile(mlxgen.FLUX2_KLEIN_BASE_STARSHIP_PROFILE_ID)
    assert (
        profile.canonical_source == "docs/assets/validation/reframe-outpaint-2026-06-08/source-b-cropped-starship.png"
    )
    assert len(profile.records) == 10
    for record in profile.records:
        assert Path(record.artifact_path).exists()
        for source_image in record.source_images:
            assert Path(source_image).exists()
        if record.step == "F":
            plan = mlxgen.resolve_generation_plan(
                model=record.model,
                image_count=1,
                has_outpaint=True,
            )
        elif record.step == "E":
            plan = mlxgen.resolve_generation_plan(model=record.model, image_count=2)
        elif record.step == "B":
            plan = mlxgen.resolve_generation_plan(
                model=record.model,
                image_count=1,
                has_image_strength=True,
            )
        else:
            plan = mlxgen.resolve_generation_plan(model=record.model, image_count=1)
        assert plan.mode == record.mode

    base9b = mlxgen.get_model_validation(
        "black-forest-labs/FLUX.2-klein-base-9B",
        profile_id=mlxgen.FLUX2_KLEIN_BASE_STARSHIP_PROFILE_ID,
    )
    assert base9b.status == "PASS"
    assert {record.step for record in base9b.records} == {"B", "C", "D", "E", "F"}

    prepared_base9b = mlxgen.get_model_validation(
        "AbstractFramework/flux.2-klein-base-9b-8bit",
        profile_id=mlxgen.FLUX2_KLEIN_BASE_STARSHIP_PROFILE_ID,
    )
    assert prepared_base9b.status == "PASS"
    assert {record.step for record in prepared_base9b.records} == {"B", "C", "D", "E", "F"}

    base4b = mlxgen.get_model_validation(
        "black-forest-labs/FLUX.2-klein-base-4B",
        profile_id=mlxgen.FLUX2_KLEIN_BASE_STARSHIP_PROFILE_ID,
    )
    assert base4b.status == "PARTIAL"
    assert next(record for record in base4b.records if record.step == "E").status == "PARTIAL"

    prepared_base4b = mlxgen.get_model_validation(
        "AbstractFramework/flux.2-klein-base-4b-8bit",
        profile_id=mlxgen.FLUX2_KLEIN_BASE_STARSHIP_PROFILE_ID,
    )
    assert prepared_base4b.status == "PARTIAL"
    assert next(record for record in prepared_base4b.records if record.step == "E").status == "PARTIAL"


def test_multi_reference_validation_records_list_reference_inputs():
    profile = mlxgen.get_validation_profile()

    for record in profile.records:
        if record.mode != MODE_MULTI_REFERENCE:
            continue
        assert len(record.source_images) >= 2
        for source_image in record.source_images:
            assert Path(source_image).exists()


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("flux2-klein-base-4b", True),
        ("flux2-klein-base-9b", True),
        ("AbstractFramework/flux.2-klein-base-4b-8bit", True),
        ("flux2-klein-4b", False),
        ("AbstractFramework/flux.2-klein-9b-8bit", False),
        ("qwen-image-edit-2511", True),
        ("qwen-image", True),
        ("z-image-turbo", True),
        ("ernie-image-turbo", True),
        ("fibo", True),
        ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", True),
        ("bonsai", False),
    ],
)
def test_capability_rows_publish_negative_prompt_support(model, expected):
    # Base Klein runs true classifier-free guidance and takes a negative prompt; distilled Klein
    # has no guidance branch; Bonsai's backend refuses the option. Every row of a model agrees.
    capabilities = mlxgen.get_model_capabilities(model=model)

    assert capabilities.capabilities, model
    for capability in capabilities.capabilities:
        assert capability.supports_negative_prompt is expected, capability.id
        assert capability.to_dict()["supports_negative_prompt"] is expected
