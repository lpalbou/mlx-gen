# Backlog Overview

## Project summary

MLX-Gen is an independent Apple Silicon image and video generation package derived from
[mflux](https://github.com/filipstrand/mflux). The backlog tracks model integration work,
compatibility fixes, release-readiness work, and follow-up investigations that should survive
outside chat history.

## Counts

| State | Count |
| --- | ---: |
| Planned | 17 |
| Proposed | 80 |
| Completed | 72 |
| Deprecated | 2 |
| Recurrent | 1 |

Counts are item files (recounted 2026-12-02 after proposed items 0166-0172 were filed; 2026-12-02 after item 0139 completed with the 0.41.0 release and proposed items 0161-0165 were filed; 2026-12-01 after item 0142 completed and proposed items 0156-0160 were filed; 2026-12-01 after proposed items 0151-0155 were filed; 2026-11-30 after item 0138 completed with the 0.41.0 release and follow-ups 0139-0150 were filed; 2026-11-29 after proposed items 0133-0137 were filed with the 0.40.4 release; 2026-11-26 after proposed item 0132 was filed; 2026-11-23 after item 0130 completed and follow-up 0131 was filed; 2026-11-23 after item 0128 completed and follow-up 0129 was filed; 2026-10-04 after planned items 0126 and 0127 were filed; 2026-09-09 after follow-up 0125 was filed; 2026-09-06 after item 0120 completed and follow-ups 0121-0123 were filed, which also corrected a drifted proposed count; recounted 2026-09-05 after item 0118 completed; 2026-09-04 after the MiniMax-H3 items 0117-0119 landed and 0104 moved to deprecated; previously recounted 2026-08-04 after adding item 0106; the
2026-07-25 release hygiene had moved 0093-0095, 0097-0099, and release
item 0101 to completed/), including topic-track items under
`planned/memory/`; the completed `planned/runtime_contracts/` track holds only its index.
Item 0107 was added on 2026-08-10 for the larger Bernini-model capacity/scope gate.
Items 0086-0090 came from a 2026-07-22 performance audit of a
host application built on mlx-gen, traced end-to-end against the 0.23.1 release.
Items 0093-0095 came from the 2026-07-23 follow-up audit of image-to-image
latency in the same host (the host application's backlog 0069 holds the full record).
Items 0097-0100 came from the 2026-07-25 storyboard cross-scene-consistency
investigation (verification + fixed-seed generation A/Bs; the
full record lives in the host application's backlog
`proposed/storyboard_consistency_2026_07/`).

## Completed runtime contract hardening band

The 2026-06-29 serial validation pass converted several previously theoretical concerns into
concrete shipped bugs with preserved repro commands and artifacts. Items 0067-0070 are now
completed with focused regressions, one-at-a-time real proofs, and a shared validation report.

1. Finished [progress event contract hardening](completed/0067_progress_event_contract_hardening.md)
   so masked image routes, SeedVR2 upscale/restore routes, and terminal success semantics are
   truthful for subscribers.
2. Finished [Qwen control route hardening](completed/0068_qwen_control_route_hardening.md)
   so public control-inpaint no longer crashes on the no-LoRA path and base control routes honor
   the base-Qwen blank-negative contract.
3. Finished [Z-Image CFG and inpaint repair](completed/0069_zimage_cfg_and_inpaint_repair.md)
   so guided denoise math is correct and native inpaint has refreshed same-case evidence after the
   formula fix.
4. Finished [canonical capability identity for variant routes](completed/0070_canonical_capability_identity_for_variant_routes.md)
   so spoofed local paths and remote-looking prepared ids cannot advertise unsupported
   variant-sensitive routes.

## Completed Python runtime multi-output surface

MLX-Gen now owns the shared Python multi-output execution contract for the unified
`mlxgen generate` families. Completed item 0071 records the route-resolved runtime wrapper,
overwrite/collision behavior, and the reuse-vs-reload evidence across image and video routes.

1. Finished [Python runtime serial multi-output reuse](completed/0071_python_runtime_serial_multi_output_reuse.md)
   so embedding apps can call `load_generation_model(...).generate_outputs(...)` instead of
   rebuilding seed loops, output naming, and per-seed save handling around direct model classes.

## Completed video-edit boundary, public route, and reference-proof groundwork

The 2026-07-03 video-edit pass now has three concrete outcomes: the public boundary is coherent,
the first plain public Wan `video-to-video` route is shipped, and the bounded upstream VACE
reference proof is preserved. The remaining result is intentionally split: plain source-video
editing is now real, but the local `Wan2.1-VACE-1.3B` MPS proof was still not good enough to
promote richer VACE conditioning into the public runtime yet.

1. Finished [reader-first video workflow boundary and generative video-edit contract](completed/0072_reader_first_video_workflow_boundary_and_generative_video_edit_contract.md)
   so the current CLI, docs, and ADR surfaces agree that prompt-guided source-video editing
   belongs to `mlxgen generate` and starts with plain `video-to-video`.
2. Finished [Wan VACE reference validation harness and bounded source cases](completed/0073_wan_vace_reference_validation_harness_and_bounded_source_cases.md)
   so later work has preserved local artifacts, wall time, and memory evidence instead of
   generic “VACE exists upstream” claims. The bounded portrait and ship cases ran, but they did
   not pass a release-quality visual bar on this host.
3. Finished [Wan plain generative video-to-video route](completed/0074_wan_plain_generative_video_to_video_route.md)
   so `mlxgen generate` now owns a bounded public Wan source-video edit route on `Wan2.2-T2V-A14B`
   with truthful config gating, `unipc`-only public solver support, focused tests, and a preserved
   ship-edit proof bundle.
4. Finished [Wan masked video-to-video via latent compositing](completed/0076_wan_masked_video_to_video_latent_compositing.md)
   so `--video-mask-path` locks preserved regions to the source at the measured H.264 floor
   (drift 1.7 vs 14.9 unmasked on the conference proof), with UniPC scheduler-state compositing,
   fail-closed contracts, replayable metadata, and an in-repo proof bundle under
   `docs/assets/examples/conference-masked-v2v/`.
5. Finished [Wan V2V fps resampling and audio copy-through](completed/0077_wan_v2v_fps_resampling_and_audio_copy_through.md)
   so video-to-video keeps real-time speed on any source fps (decode-time resampling with a
   drift-based skip tolerance that leaves matching-fps runs bit-identical) and copies source
   audio onto the output best-effort with the outcome recorded in metadata; the proof's first
   run exposed and fixed a `-shortest` mux bug that dropped trailing frames of short clips,
   pinned by a regression test, with the model-backed proof under
   `validation_outputs/fps_audio_proof_2026_07_05/`.
6. Finished [router descriptors, Wan decomposition phase 1, MaskUtil, metadata schema version](completed/0078_router_descriptors_wan_decomposition_mask_util_schema_version.md)
   so the `mlxgen generate` option surface is single-sourced with completeness and round-trip
   tests (fixing the silently dropped `--debug`, late metadata `video_strength` validation, an
   `mflux-completions` crash present at HEAD, and the empty z-image completion), the Wan
   runtime's validation head and twin metadata blocks are deduplicated behind
   `WanVideoRequest`/`_to_video_shared_kwargs`, user-mask loading is centralized in `MaskUtil`
   with a reference-faithful resampling policy, and image/video metadata carries
   `metadata_schema_version: 1`.
7. Finished [Wan V2V motion-fidelity ladder and control run](completed/0079_wan_v2v_motion_fidelity_ladder.md)
   so the strength-vs-gesture-preservation trade-off is measured (gesture-timing r 0.86/0.90 at
   strength 0.5/0.6, 0.73 at 0.7, 0.20 at the 0.8 default; edit landed at every strength) and
   documented with a copy-pasteable motion-preserving recipe in `docs/wan-video.md`, a paired
   Lightning-point control showing prompt language recovers the class of motion but not its
   timing, and a committed proof mirror under `docs/assets/validation/motion-ladder-2026-07-05/`.
8. Finished [Wan2.1-VACE-1.3B native MLX port](completed/0080_wan_vace_1_3b_native_port.md)
   so `wan-vace` ships reference-image object injection and learned masked source-video
   editing natively (parity proven stage-by-stage against the diffusers reference: mask
   preparation and UniPC bit-exact, transformer at the measured fp32 noise floor), with
   capability proofs that carry their own controls - a masked object replacement in the
   default generate mode (in-mask change 63.8 against a codec-floor background, 1027 s;
   repaint mode restyles in place, 239 s; the upstream pipeline on un-blanked inputs fails
   to replace and re-renders the whole frame, 2161 s CPU) and a reference-injection identity
   ablation (segmented subject transfers; same seed without the reference gives an unrelated
   ship) - in a committed proof mirror under `docs/assets/validation/wan-vace-2026-07-06/`.

## Completed masked-edit expansion band

The 2026-07-15 masked-edit surface audit identified base-Qwen native
inpaint as the strongest unsurfaced route and the Z-Image non-turbo gate as proof-blocked.
Both shipped the same day with a consolidated canonical docs page.

1. Finished [masked edit expansion: native base-Qwen and Z-Image non-turbo](completed/0082_masked_edit_expansion_qwen_zimage.md)
   so `--mask-path` works natively on trusted base Qwen rows (diffusers
   `QwenImageInpaintPipeline` port with the internal 0.85 warm start and `effective_steps`
   runtime-truth metadata; the exact validated 8bit row keeps control-inpaint) and on
   non-turbo Z-Image rows, with one masked route per row enforced by construction, plan-time
   maskless rejection, re-mirrored completions, the canonical `docs/masked-editing.md` page,
   and a visual-smoke proof bundle in `docs/assets/validation/masked-edit-2026-07-15/`.
   Control-inpaint row broadening was superseded by the native route (decision of record in
   the item); Z-Image ControlNet-inpaint stayed proposed in item 0045, refreshed with
   upstream sizing facts.
2. Promoted the smoke rows to graded matrix rows the same day: the masked-edit 5x5 matrix
   (`docs/assets/validation/masked-edit-matrix-2026-07-15/`, registry profile
   `masked_edit_matrix_5x5_2026_07_15`) scores Klein 4B q8 rows PASS across all four
   well-posed cases, the `qwen.base-inpaint` q4/2512-q8 rows PARTIAL (documented warm-start
   recolor limitation), and the Z-Image non-turbo q8 row mixed (seed-reproducible
   arm-retexture geometry failure), with an unscored partial-object-removal limitation
   demonstration folded into the masked-editing docs as a mask-design rule.

## Completed FLUX.2 Klein masked edit

The 2026-07-15 pass ported the upstream diffusers `Flux2KleinInpaintPipeline` semantics onto
the existing FLUX.2 Klein family so `--mask-path` works on distilled and base Klein rows
through unified `mlxgen generate`, with optional masked-area reference images on the backend
command and Python API.

1. Finished [FLUX.2 Klein masked edit / inpaint](completed/0081_flux2_klein_masked_edit.md)
   so the new `flux2.inpaint` capability composites unmasked latents from the re-noised
   clean source every step while the clean source rides along as conditioning tokens
   (t=10, references at t=20+), with torch-parity bilinear mask downsampling onto the
   packed latent grid, independent verification (one major guidance-default defect
   fixed pre-smoke), and model-backed q8 smoke proofs (distilled 4-step guidance-1, base
   8-step CFG guidance-4, and a reference-conditioned plaid-fill case) preserved locally in
   `validation_outputs/flux2-klein-inpaint-smoke/`. Published visual-QA proof rows remain a
   follow-up before any exact package claims a validated masked-edit row.

## Completed audit hardening band

The 2026-06-27 code-only audit and two confirmation passes inserted a new hardening
band ahead of model-expansion work. Items 0051-0057 are now completed. The residual architecture
follow-up remains proposed as item 0058. Items 0059-0061 are now quantitatively completed; items
0062-0064 remain planned until exact-quality SeedVR2 video, startup, and retention memory
statistics prove completion.

1. Finished [safe Torch checkpoint loading](completed/0051_safe_checkpoint_loading.md) before treating
   arbitrary local or remote `.pt` / `.pth` model artifacts as safe to load.
2. Finished [fail-closed PyPI publishing](completed/0052_release_publish_fail_closed.md) before running
   local release tagging or GitHub release creation.
3. Finished [prepare model-class config resolution](completed/0053_prepare_model_class_registry_resolution.md)
   before relying on `mlxgen prepare` for custom/local model paths with `--base-model`.
4. Finished [inference defaults and step validation](completed/0054_inference_defaults_and_step_validation.md)
   to stop invalid step counts early and then remove CLI/Python default drift.
5. Finished [low-RAM repeat-generation safety](completed/0055_low_ram_repeat_generation_safety.md)
   before advertising `--low-ram` as safe for all multi-seed or prompt-file runs.
6. Finished [Wan/VLM/BF16 performance hardening](completed/0056_wan_vlm_bf16_performance_hardening.md)
   as the first concrete performance and precision pass.
7. Finished [package dependency and dist hygiene](completed/0057_package_dependency_and_dist_hygiene.md)
   as release-cleanup work after the blockers above.

## Active memory validation band

The 2026-06-27 memory pass implemented several concrete memory changes. Items 0059-0061
are now completed with real process-isolated quantitative evidence. Items 0062-0064 are still
planned because the available reports did not prove a quality-preserving SeedVR2 video memory
reduction, startup/first-step peak reduction, or retention memory reduction.

The SeedVR2 1280px image follow-up now has real 3B and 7B stats. The fixed image `--low-ram` path
is stable and pixel-identical but only reduces retained physical footprint at metadata time.
Explicit tuned `--vae-tiling` reduces MLX peak sharply, with a measured non-zero pixel delta, so it
remains an opt-in memory-pressure path rather than a default quality-preserving optimization.

1. Finished [runtime memory telemetry and manifests](completed/0060_runtime_memory_telemetry_and_manifests.md)
   with sampled process peaks, MLX peaks, schema evidence, parent physical-footprint sampling, and
   telemetry overhead.
2. Finished [prompt materialization for low-RAM release](completed/0061_prompt_materialization_for_low_ram_release.md)
   with prompt-to-denoise peak RSS statistics and exact output parity on affected families.
3. Reopened [SeedVR2 chunk-bounded video noise](planned/memory/0062_seedvr2_chunk_bounded_noise.md)
   after same-video review showed the bounded `absolute_latent_frame` path changes restored pixels
   and the 7B evidence was a frame-count scaling run, not a normal 1:1 baseline/candidate proof.
   The current package default is back to `seedvr2_noise_mode=global`; the first 2026-06-28 normal
   proof was rejected because it used unsafe temporal chunking, and the corrected
   `seedvr2_temporal_quality_repair_20260628` proof demonstrates normal 149-frame 3B/7B `29/8`
   restores but does not close a memory-reduction task.
4. Validate and finish [component-wise model loading memory policy](planned/memory/0063_componentwise_model_loading_memory_policy.md)
   with startup/first-step memory statistics; keep broader initializer streaming in proposed item
   0065 until startup remains a measured blocker.
5. Validate and finish [generation retention cleanup](planned/memory/0064_generation_retention_cleanup.md)
   with stepwise/debug and hidden-state-retention memory statistics plus quality/performance checks.

## Topic tracks

- [Runtime contract hardening](planned/runtime_contracts/README.md): completed June 29 closure band
  for items 0067-0070, with the shared report in
  `docs/assets/validation/runtime-contracts-2026-06-29/runtime_contracts_report.md`.
- [Memory validation](planned/memory/README.md): items 0062-0064 keep the remaining exact-quality
  memory validation work grouped separately from runtime contract repair.

## Next recommended work

The highest-priority work is now the remaining memory-validation band. The runtime-contract
hardening band is closed and documented.

The [Bernini-R 1.3B renderer integration](completed/0105_bernini_r_1_3b_renderer_integration.md)
is complete only as a functional runtime. Its original visual pass was invalidated after 5K
full-frame review: every required case fails, the registry is `FAIL`, and the route is
experimental. Treat [item 0106](planned/0106_bernini_full_trajectory_parity_and_release_quality.md)
as urgent release-blocking work before any Bernini quality recommendation.

- Build the exact-input real-conditioning first-step and full-trajectory Bernini 1.3B parity
  ladder in item 0106, locate the cadence/tail divergence, and require a metadata-bearing official
  1.3B baseline plus passing 5K paged visual proof before promoting the registry.

1. Finish the remaining memory validation track: find and test an exact-quality SeedVR2 video
   memory reduction for item 0062 only if a larger still-supported profile proves the global-noise
   term is materially relevant; otherwise re-scope it as a low-value research item for future
   enlarged-video profiles. In parallel, run phase-isolated startup/first-step profiles for item
   0063 and retention-isolating profiles for item 0064, record statistics under
   `validation_outputs/memory/`, and only then close those remaining items.
2. Finish
   [Wan prompt adherence parity validation](planned/0015_wan_prompt_adherence_parity_validation.md)
   before treating T2V/I2V prompt or motion behavior as quality-proven; explicitly match official
   Wan negative prompts and A14B guidance pairs in Diffusers-vs-MLX runs.
3. Finish the remaining
   [first-class I2I modes and outpaint/reframe UX](planned/0019_first_class_i2i_modes_and_outpaint_reframe.md)
   work where it still adds capability beyond the now-completed Qwen and FLUX.2 route surface.
   Route ownership is much clearer now; the next useful work is UX and contract cleanup, not
   another speculative route split.
4. Finish
   [Wan2.2 TI2V-5B math and behavior parity](planned/0035_wan_ti2v5b_math_and_behavior_parity.md)
   after the current image-route work is closed. The official Wan source and local Diffusers audit
   found no tensor mismatch in the existing TI2V-5B fixtures, but public quality claims still need
   the broader behavior proof and the explicit `--flow-shift 3` route.
5. Keep proposed
   [SeedVR2 enlarged-video safe-profile certification](proposed/0048_seedvr2_enlarged_video_safe_profile_certification.md)
   as the remaining SeedVR2 proof question after release `0.18.20`. The bounded June 21 public
   proof already answers the `3B` versus `7B` comparison on the accepted slice; what remains is
   whether any enlarged SeedVR2 video recipe should graduate from explicit unsafe override to a
   documented safe public profile.
6. Preserve
   [Z-Image ControlNet follow-up](proposed/0045_zimage_controlnet_followup.md) as the next image
   follow-up after native Z-Image inpaint and the completed Qwen parity work rather than
   broadening current items again.
7. Keep proposed
   [LightX2V Wan distilled-model loader support](proposed/0041_lightx2v_wan_distilled_model_loader_support.md)
   scoped as the next Wan acceleration follow-up, not the current one. Completed
   [item 0040](completed/0040_lightx2v_wan_4step_acceleration_profiles.md) now provides the exact
   LightX2V Lightning 4-step A14B fast path on the current runtime, so 0041 should only advance if
   native distilled checkpoints still offer clearer user value than the explicit LoRA recipe.

Keep proposed
[component-wise weight streaming migration](proposed/0065_componentwise_weight_streaming_migration.md)
as the next startup-memory follow-up after real process-memory profiling. The Z-Image cache-policy
profile now shows startup/first-step peak still dominates even when retained cache falls sharply.
Do not promote it until one specific family has a measured startup peak that justifies the
family-specific migration risk. The 2026-06-29 size audit suggests the first prepared-package
candidate should be Z-Image or FLUX.2 rather than SeedVR2, while the SeedVR2 1280px image profile
still points instead to VAE spatial encode peak, so 0065 should not be promoted solely for that
case.

Completed
[image finalization memory peak and metadata rewrite](completed/0066_image_finalization_memory_peak_and_metadata_rewrite.md).
The current generated-image default path is now a one-pass save with zero reopen passes and zero
runtime-memory snapshots, while opt-in embedded metadata still preserves EXIF plus PNG XMP/IPTC in
one save call. The June 30, 2026 `4096x4096` save-phase probe measured peak sampled RSS
`0.394 GB -> 0.192 GB` (`-51.2316%`) and peak Darwin physical footprint `0.373 GB -> 0.171 GB`
(`-54.1496%`) versus the legacy three-pass simulation, so this no longer belongs in proposed
memory follow-up state.

8. Finish the prepared-package residue in
   [FLUX.2 Klein base source validation and contact sheets](planned/0036_flux2_klein_base_source_validation_and_contact_sheets.md).
   Source-model base `4B/9B` now have starship proof, and the exact q8 base-4B outpaint row is
   now validated through the LoRA route-completion bundle, but the broader prepared base package
   contact-sheet surface is still narrower than the source-model profile.
9. Keep proposed
   [Wan VACE video editing and control](proposed/0039_wan_vace_video_editing_and_control.md) and
   [Wan VACE conditioning expansion after plain video-to-video](proposed/0075_wan_vace_conditioning_expansion_after_plain_video_to_video.md)
   as the later richer-conditioning follow-up, not the current runtime baseline. The shipped plain
   V2V route means the remaining bar is now strictly about whether richer conditioning is good
   enough to justify expansion. The July 3 local VACE proof bundle is useful because it stops
   overclaiming: the path runs, but the bounded `1.3B` MPS results were not good enough to promote yet.
10. Keep the
   [FLUX.2-dev multi-angle LoRA support](planned/0034_flux2_dev_multi_angle_lora_support.md)
   item parked even after 0007 completion. The lovis multi-angle adapter still targets
   `black-forest-labs/FLUX.2-dev`, not FLUX.2 Klein, so there is no reason to expand the runtime
   surface until the current supported image families have exact LoRA proofs.
12. Validate and finish
   [Wan A14B boundary memory recovery and full-size validation](planned/0013_wan_a14b_boundary_memory_recovery.md)
   after the full-size I2V retry captures memory, exit-code, metadata, and output evidence across
   the high-noise to low-noise denoiser boundary. Remaining memory items 0062-0064 must provide quantitative
   evidence before this can depend on those memory claims.
13. Finish the [Wan quantization and motion parity](planned/0002_wan_quantization_motion_parity.md)
   residuals: TI2V-5B now has clean source/BF16/q8 evidence at 1280x704, 17 frames, 20 steps, but
   the TI2V-5B memory result is storage/MLX-footprint focused rather than a full-process physical
   peak reduction; full-duration validation, I2V-A14B mixed q8 quality, q4 policy, and exact-setting
   card claims still need to stay tied to passed settings.
14. Use the completed
   [edit model prepared-package capability contact sheets](completed/0026_edit_model_prepared_capability_contact_sheets.md)
   as the current release gate for image-edit quality claims: FLUX.2 Klein source/q8 and Qwen Edit
   2509 source/q8 passed the standardized sequence. Qwen Edit 2511 has newer source/q8/q4 proof in
   [item 0029](completed/0029_qwen_image_edit_2511_base_parity.md). FIBO Edit remains unsupported
   through unified `mlxgen generate`. Use the [release validation registry](completed/0028_release_validation_registry.md)
   for machine-readable package status.
15. Keep [FIBO Edit Diffusers parity](planned/0027_fibo_edit_diffusers_parity_release_quality.md)
   and [FIBO Edit unified validation](planned/0024_fibo_edit_unified_i2i_validation.md) deferred.
   FIBO Edit remains unsupported through unified `mlxgen generate`; do not schedule more work here
   ahead of outpaint/reframe, LoRA strictness, or video quality work unless a specific product need
   changes the priority.
16. Keep Bonsai binary 1-bit deferred in
   [proposed item 0004](proposed/0004_bonsai_binary_1bit_runtime_support.md) until stock MLX can
   execute the required 1-bit packed affine matmul or an ADR accepts a custom kernel path.
17. Investigate [Wan q8 performance](planned/0005_wan_q8_performance_investigation.md) only after
   integrity-gated outputs are healthy enough for timing claims; current public docs describe mixed
   q8/BF16 as model-size and measured-profile footprint focused, not speed-improving.
18. Continue the [model integration roadmap](planned/0001_model_integration_roadmap.md) in priority
   order, starting with automated publication audits, supported q4/q8 validation, and
   gated-derivative hygiene.
19. Keep the second-family video bucket explicit. Proposed
   [HunyuanVideo-1.5 second-family spike](proposed/0044_hunyuanvideo15_second_family_spike.md)
   is now the strongest concrete non-Wan candidate for Apple Silicon bounded by a public `480p`
   step-distilled path, while proposed
   [LTX family conditioning and LoRA spike](proposed/0010_ltx2_conditioning_lora_spike.md) should
   stay narrowed to `LTX-Video` first rather than broad `LTX-2.3` audio-video scope.
20. Keep the image/edit watchlist honest. Proposed
   [next-generation image/edit watchlist](proposed/0011_next_generation_image_edit_watchlist.md)
   now includes Ideogram 4, Ovis-Image, PRXPixel, and DreamLite, but those remain watchlist-only
   until license, runtime shape, or direct MLX value becomes clearer. Proposed
   [Boogu image family support](proposed/0049_boogu_image_family_support.md) is now the focused
   version of that watch state: interesting enough to preserve because of bilingual text and
   unified generation/editing, but not yet strong enough to outrank the active Qwen, Z-Image, and
   Wan items. Proposed [Krea 2 Turbo integration](proposed/0050_krea2_turbo_integration.md) is an
   adjacent low-priority watch item: technically credible, but held back mainly by its
   materially restrictive custom license.
21. MiniMax-H3 shipped as completed items [0117](completed/0117_minimax_h3_text_to_video_audio_runtime.md)
   (text-to-video with synchronized stereo audio, Turbo adapters) and
   [0118](completed/0118_minimax_h3_first_frame_conditioning_vision_tower.md) (first-frame
   image-to-video through the Qwen3-VL vision tower). The AdaLN precompute shipped with 0.40.0 in
   [0130](completed/0130_minimax_h3_staged_loading_and_reindexed_8bit.md), which also takes the
   conditioner and the VAEs out of resident memory, adds `--stream-blocks` and the 16-bit package;
   its follow-ups are [0131](proposed/0131_minimax_h3_memory_followups.md). Next: the long-sequence
   performance work
   ([0119](proposed/0119_minimax_h3_adaln_precompute_and_long_sequence_performance.md)). The
   quantized packages shipped with 0.39.0 as completed item
   [0128](completed/0128_minimax_h3_quantized_packages.md), published as gated repositories following the
   decision on the license. The joint audio-video contract ADR is still owed.
22. Run [item 0126](planned/0126_wan_q8_keep_8bit_at_runtime.md) before the full-size Wan q8 work in
   item 0013. Wan q8 packages are converted to BF16 at load since 2026-06-12 and use BF16-class
   memory; the failure behind that conversion was the MLX `quantized_matmul` fault above 32,767
   rows (MLX before 0.32.0), which item 0117 already repairs for MiniMax-H3 with row chunks.
   Validate Wan with its block linears kept 8-bit, starting with the 1280x720, 41-frame case.
23. FLUX.3 Image Klein shipped with 0.41.0 as completed item
   [0138](completed/0138_flux3_image_klein_family.md). Its follow-ups are items 0139-0155; LoRA
   adapters ([0142](completed/0142_flux3_lora_adapters.md)) completed for the same release, with
   follow-ups 0156-0160 (shared saver, shared loader options, saving with adapters, few-step
   adapters, per-layer and non-plain adapter forms). The published 8-bit, 4-bit and bfloat16
   packages of the distilled checkpoint ([0139](completed/0139_flux3_published_packages.md))
   completed for the same release, with follow-ups 0161-0165 (base-checkpoint packages, edited
   images across the packages, adapters beyond the 8-bit package, quantization fields on the capability
   rows, adapter keys checked before the weights load). The first candidates are the committed numeric fixture
   ([0143](proposed/0143_flux3_transformer_numeric_fixture.md)) before any change to the FLUX.3
   transformer, and the slow-test reference image decided together with item 0137
   ([0144](proposed/0144_flux3_slow_test_reference_image.md)). Items 0151-0155 are small
   identity, metadata, replay, preview and packaging fixes that can ride with the next change to
   those areas.

| ID | Item | Area | Priority | Status |
| --- | --- | --- | --- | --- |
| 0001 | [Model integration roadmap](planned/0001_model_integration_roadmap.md) | Models, routing, quantization, UX | P0-P3 | Planned |
| 0002 | [Wan quantization and motion parity](planned/0002_wan_quantization_motion_parity.md) | Video, quantization, Diffusers parity | P0 | Planned |
| 0005 | [Wan q8 performance investigation](planned/0005_wan_q8_performance_investigation.md) | Video, performance, quantization | P1 | Planned |
| 0013 | [Wan A14B boundary memory recovery and full-size validation](planned/0013_wan_a14b_boundary_memory_recovery.md) | Video, memory, progress, validation | P0 | Planned |
| 0015 | [Wan prompt adherence parity validation](planned/0015_wan_prompt_adherence_parity_validation.md) | Video, Diffusers parity, prompt adherence | P0 | Planned |
| 0019 | [First-class I2I modes and outpaint/reframe UX](planned/0019_first_class_i2i_modes_and_outpaint_reframe.md) | Image routing, generative reframe, outpaint capability | P0 | Planned |
| 0024 | [FIBO Edit unified I2I validation](planned/0024_fibo_edit_unified_i2i_validation.md) | Image routing, FIBO Edit, validation | P3 deferred | Planned |
| 0027 | [FIBO Edit Diffusers parity and release-quality validation](planned/0027_fibo_edit_diffusers_parity_release_quality.md) | Image edit, FIBO Edit, Diffusers parity | P3 deferred | Planned |
| 0034 | [FLUX.2-dev multi-angle LoRA support](planned/0034_flux2_dev_multi_angle_lora_support.md) | LoRA, FLUX.2-dev, validation | P0 | Planned |
| 0035 | [Wan2.2 TI2V-5B math and behavior parity](planned/0035_wan_ti2v5b_math_and_behavior_parity.md) | Video, Wan TI2V-5B, official/Diffusers parity | P0 | Planned |
| 0036 | [FLUX.2 Klein base source validation and contact sheets](planned/0036_flux2_klein_base_source_validation_and_contact_sheets.md) | FLUX.2 base, validation, docs | P0 | Planned |
| 0062 | [SeedVR2 chunk-bounded video noise](planned/memory/0062_seedvr2_chunk_bounded_noise.md) | Video restoration, SeedVR2, memory | P0 | Reopened; exact-quality memory reduction pending |
| 0063 | [Component-wise model loading memory policy](planned/memory/0063_componentwise_model_loading_memory_policy.md) | Memory, CLI, model loading | P0 | Quantitative validation pending |
| 0064 | [Generation retention cleanup](planned/memory/0064_generation_retention_cleanup.md) | Memory, hidden states, stepwise output | P0 | Quantitative validation pending |
| 0106 | [Bernini-R 1.3B full-trajectory parity and release quality](planned/0106_bernini_full_trajectory_parity_and_release_quality.md) | Bernini video, exact-input parity, cadence, visual release proof | P0 release blocker | Planned |
| 0126 | [Keep Wan q8 packages 8-bit in memory](planned/0126_wan_q8_keep_8bit_at_runtime.md) | Video, Wan, quantization, memory, MLX kernel fault | P1 | Planned |
| 0127 | [Recommend the 4-step adapters with each Wan and Qwen model](planned/0127_recommend_4step_adapters_for_wan_and_qwen.md) | LoRA, Wan, Qwen, docs, download | P2 | Planned |

## Proposed ledger

| ID | Item | Area | Promotion criteria |
| --- | --- | --- | --- |
| 0004 | [Bonsai binary 1-bit runtime support](proposed/0004_bonsai_binary_1bit_runtime_support.md) | T2I, low-bit runtime | Promote after ternary works and MLX 1-bit packed affine runtime support is proven or accepted by ADR. |
| 0006 | [Wan I2V prompt motion validation](proposed/0006_wan_i2v_prompt_motion_validation.md) | Video, I2V quality | Promote only if planned item 0015 shows an I2V-specific motion or prompt-adherence gap that needs a separate fix. |
| 0009 | [Video second-family selection](proposed/0009_video_second_family_selection.md) | Video model roadmap | Promote after Wan stabilization leaves room for the next video backend. |
| 0010 | [LTX family conditioning and LoRA spike](proposed/0010_ltx2_conditioning_lora_spike.md) | Video, LTX, LoRA | Promote if the LTX family becomes the selected second video family or a local spike proves feasibility. |
| 0011 | [Next-generation image/edit watchlist](proposed/0011_next_generation_image_edit_watchlist.md) | Image/edit roadmap | Promote when a watched model becomes locally cacheable, licensed, and useful enough for implementation. |
| 0038 | [Bonsai packed-runtime LoRA support](proposed/0038_bonsai_packed_lora_runtime_support.md) | Bonsai, LoRA, packed runtime architecture | Promote only if MLX-Gen adopts an unpacked Bonsai LoRA route, a packed-kernel LoRA path, or a real public Bonsai-compatible adapter family. |
| 0039 | [Wan VACE video editing and control](proposed/0039_wan_vace_video_editing_and_control.md) | Video editing, Wan, VACE | Promote after current Wan parity work settles and one official Wan VACE or Wan video-to-video route is selected for bounded smoke validation. |
| 0041 | [LightX2V Wan distilled-model loader support](proposed/0041_lightx2v_wan_distilled_model_loader_support.md) | Video, Wan, LightX2V, native distilled checkpoints | Promote after completed item 0040 and one exact distilled A14B file set is audited deeply enough to size the scheduler-plus-loader delta. |
| 0044 | [HunyuanVideo-1.5 second-family spike](proposed/0044_hunyuanvideo15_second_family_spike.md) | Video, HunyuanVideo, second-family selection | Promote after a bounded upstream Diffusers smoke and a license/value comparison against Wan, SeedVR2, and LTX. |
| 0045 | [Z-Image ControlNet follow-up](proposed/0045_zimage_controlnet_followup.md) | Image edit, Z-Image, ControlNet | Promote after completed item 0043 is accepted as the native-inpaint baseline and one public ControlNet weight family is audited cleanly. |
| 0048 | [SeedVR2 enlarged-video safe-profile certification](proposed/0048_seedvr2_enlarged_video_safe_profile_certification.md) | Video restoration, SeedVR2, validation | Promote after the accepted `0.18.20` proof bundle is stable, completed item 0046 is no longer the blocking follow-up, and there is a concrete reason to revisit the safe enlarged-video boundary. |
| 0049 | [Boogu image family support](proposed/0049_boogu_image_family_support.md) | Image model roadmap, Boogu, text rendering, editing | Promote only if independent evidence or repeatable local proof shows a meaningful win over current Qwen/Z-Image/FLUX routes and the non-fp8 Boogu path looks credible on Apple Silicon. |
| 0050 | [Krea 2 Turbo integration](proposed/0050_krea2_turbo_integration.md) | Image model roadmap, Krea 2, licensing, fast text-to-image | Promote only if MLX-Gen explicitly accepts the restrictive Krea license class and a bounded upstream smoke shows clear value over current fast image routes. |
| 0058 | [Model profile registry authority](proposed/0058_model_profile_registry_authority.md) | Architecture, model identity, defaults, loader policy | Promote after an ADR spike proves one lightweight registry can own model family identity/defaults without import-cycle or startup-cost regressions. |
| 0065 | [Component-wise weight streaming migration](proposed/0065_componentwise_weight_streaming_migration.md) | Memory, startup, weight loading | Promote when profiling shows startup peak remains a practical blocker after remaining item 0063, or when one specific family needs the reduction for a supported profile. |
| 0075 | [Wan VACE conditioning expansion after plain video-to-video](proposed/0075_wan_vace_conditioning_expansion_after_plain_video_to_video.md) | Video editing, Wan, richer conditioning | Promote only after the plain public `video-to-video` route is shipped or strongly proven and a new exact VACE proof beats the bounded July 3 `1.3B` MPS results. |
| 0088 | [Import-graph diet for cold CLI dispatch](proposed/0088_import_graph_diet.md) | Startup latency, packaging, embedding hosts | Promote when an embedding host measurably depends on cold-dispatch latency; capability probes keep paying today. |
| 0089 | [Wan memory defaults: streamed decode, per-item transformer release](proposed/0089_wan_memory_defaults.md) | Video, memory, defaults | Promote when A14B batch usage is real or a smaller-RAM user reports pressure; needs the AGENTS.md whole-process RSS harness. |
| 0090 | [Step-loop performance experiments (batched CFG, Wan compile, step caching)](proposed/0090_step_loop_performance_experiments.md) | Performance, step loop, quality gates | Promote per-experiment once a reproducible benchmark harness exists and quality-mode workloads are demonstrated. |
| 0092 | [Rename the Python module from `mflux` to `mlxgen`](proposed/0092_mflux_to_mlxgen_module_rename.md) | Packaging, public API naming, embedding hosts | Promote when a release window can absorb the breaking import path (with shim), an ADR fixes the deprecation policy, and the 0.25-track wave has shipped. |
| 0096 | [Outpaint capability expansion beyond Qwen edit and Klein Base](proposed/0096_outpaint_capability_expansion.md) | Image edit, outpaint, capability registry, embedding hosts | Requested 2026-07-23: survey which families can truthfully outpaint (existing mask routes + source-locked denoising math); evidence-gated per ADR 0001. |
| 0100 | [VACE identity-anchor recipe documentation](proposed/0100_wan_vace_identity_anchor_recipe.md) | Wan VACE, subject reference, draft/repair tier | Conditional: decide after 0097's A/B (supersession gate); recipe is wireable today with no code changes. |
| 0102 | [Wan A14B i2v multi-frame context head conditioning](proposed/0102_wan_context_frame_head_conditioning.md) | Wan video, storyboard continue seams, momentum carry | Implemented 2026-07-27 (EXPERIMENTAL, unreleased): `--context-frames`/`--context-noise` extend the i2v conditioned head to K in {5,9,13} frames (the 0097 non-goal, now gated per the host application's frame-consistency blueprint); zero-shot probe measured momentum carry (K=5 seam magnitude ratio 0.90 vs single-frame 1.90) with a mild boundary flare; capabilities `schema_version` 6 adds `supports_context_frames`. |
| 0103 | [Wan A14B i2v SVI 2.0 Pro conditioning](proposed/0103_wan_svi_pro_conditioning.md) | Wan video, storyboard chains, identity anchor + latent motion handover | Implemented 2026-07-27 (EXPERIMENTAL, unreleased): `--svi-anchor-image`/`--svi-motion-latent`/`--svi-lora-high`/`--svi-lora-low` port Stable Video Infinity 2.0 Pro chain conditioning (`[anchor, motion latent, zero-latents]` + error-recycling LoRA pair under a strict `unmatched_key_count == 0` contract, 800/800 verified) to the A14B i2v route per the host application's consistency-redo doctrine (mechanism 4, probe-gated); capabilities `schema_version` 7 adds `supports_svi`. |
| 0108 | [Bernini-R 1.3B selective 8-bit package](proposed/0108_bernini_selective_8bit_package.md) | Bernini, quantization, published packages | Promote after a selective q8 policy passes the step-0 tensor probe, same-seed reduced comparison, and full-profile contact-sheet gates against the BF16 baseline. |
| 0109 | [Bernini task-type and guidance-mode CLI exposure](proposed/0109_bernini_task_type_cli_exposure.md) | Bernini, CLI surface | Promote when the mv2v structure-changing recipe should be CLI-reachable; low risk, surfaces existing runtime parameters. |
| 0110 | [Bernini-R 1.3B promotion policy decision](proposed/0110_bernini_promotion_policy_decision.md) | Bernini, release policy, ADR | Promote when the team is ready to decide the tuned-recipe promotion standard; requires an ADR and reconciling backlog 0106. |
| 0111 | [Qwen image edit instruction-scope leakage](proposed/0111_qwen_image_edit_instruction_scope_leakage.md) | Image editing, quality investigation | Promote after a controlled reproduction measures off-target change and splits model behavior from implementation drift. |
| 0112 | [Preview the x0 estimate instead of the noisy latent](proposed/0112_x0_estimate_previews.md) | Previews, callback contract, early abort | Promote alongside any preview follow-up: this is what makes early-step previews readable, and it needs the in-loop callback to carry the denoiser's x0 estimate. |
| 0113 | [Realtime video previews with tiny decoders](proposed/0113_video_family_tiny_previews.md) | Previews, Wan/Qwen/FIBO, TAEHV port, application UX | Promote when applications need live video progress: a video clip decode costs ~4.4 denoising steps against ~0.9 for an image, so tiny decoders are what make continuous video preview feasible; mapping is verified by VAE lineage and the work is porting the causal TAEHV graph plus per-family validation. |
| 0114 | [SwiftVR one-step restoration as a second restore family](proposed/0114_swiftvr_streaming_restoration.md) | Video restoration, Wan2.2-TI2V-5B reuse, CLI surface | Promote only after a target-machine microbenchmark confirms the derived 0.2-0.9 FPS 1080p band is beatable and a quality read beats SeedVR2 on output, not throughput; the streaming positioning does not survive Apple Silicon and the three-mode taxonomy is rejected on ADR 0002/0003 grounds. |
| 0115 | [SeedVR2 video decode artifact at larger latent geometries](proposed/0115_seedvr2_video_decode_artifact_at_larger_geometries.md) | SeedVR2, causal VAE decode, ADR 0002 | Promote when the SeedVR2 video route must be correct above latent 48x36: one pixel frame per latent group of four is corrupted at 480x352 while 320x240 and 384x288 are clean, isolated to causal-sliced decode and reproducible with a committed command. |
| 0116 | [Version label must prefer installed metadata over ancestor repo files](proposed/0116_version_label_prefers_repo_files_over_dist_info.md) | Version identity, CLI banner | Promote when developer-layout venvs matter: a stale in-repo venv reports the checkout's version instead of the installed one, observed masquerading as a broken 0.30.0 during the release audit. |
| 0119 | [MiniMax-H3 AdaLN precompute-and-drop and long-sequence attention performance](proposed/0119_minimax_h3_adaln_precompute_and_long_sequence_performance.md) | MiniMax-H3 video, memory, step time | Promote when 768p clips need to be practical: precomputing the per-schedule AdaLN tables frees ~26 GB and may allow a bf16 transformer; head-grouped attention and per-segment modulation are measured follow-ups. |
| 0121 | [`--config-from-metadata` replay for MiniMax-H3](proposed/0121_minimax_h3_config_from_metadata_replay.md) | MiniMax-H3 CLI, metadata replay | Promote when a host or user needs to reproduce an H3 clip from its sidecar; H3 is the only video route without the flag. |
| 0122 | [Declare runtime metadata keys in `metadata_schema.py`](proposed/0122_declare_metadata_keys_in_metadata_schema.md) | Metadata contract, host integration | Promote when a consumer needs a declared metadata surface; the module is a stub today and every key lives only at its write site. |
| 0123 | [Publish the duration and sampling fields on the other families](proposed/0123_publish_duration_and_audio_fields_on_other_families.md) | Capability schema, Wan, Bernini | Promote alongside the next Wan capability work; the fields exist as of schema 13 but only MiniMax-H3 fills them, so a null reads as unknown rather than as absent. |
| 0124 | [Publish each route's accepted options, derived from its parser](proposed/0124_publish_accepted_options_per_route.md) | Capability schema, CLI routing, host integration | Promote when a host again needs per-family knowledge to withhold an option; adding one `supports_<option>` boolean per case does not scale and mis-declares routes nobody considered. |
| 0125 | [MiniMax-H3 adapter layouts, validated one real file per producer](proposed/0125_minimax_h3_lora_layouts_validation.md) | MiniMax-H3, LoRA | Promote when a kohya / musubi-tuner or DiffSynth-Studio H3 adapter is at hand; the mapping ships for the original-checkpoint layout (validated with an ai-toolkit civitai file on 2026-09-09) and refuses DiffSynth's interleaved fused QKV until a real file proves the de-interleave. |
| 0129 | [Router and docs follow-ups from the 0.39.0 documentation pass](proposed/0129_router_and_docs_followups_from_the_0_39_0_documentation_pass.md) | Router messages, local-folder routing, docs | Promote the message and routing items when the router is next touched; the documentation items can ride with any docs pass. Eleven findings from checking the agent skill against the code, none of which blocks a documented workflow. |
| 0131 | [MiniMax-H3 memory follow-ups after staged loading](proposed/0131_minimax_h3_memory_followups.md) | MiniMax-H3, memory, block streaming, quantization, preflight | Promote the re-indexing of other families' 8-bit weights when another family's 8-bit package is next rebuilt; the read-rate report, the plan-based preflight, the working-memory and load-time-quantization items can ride with the next change to the MiniMax-H3 runtime; keeping several blocks in memory while streaming needs a report of slow streaming from a user first. Nine candidates left out of item 0130, none needed for the shipped behavior. |
| 0132 | [Banded execution of the SeedVR2 video VAE](proposed/0132_seedvr2_banded_vae_execution.md) | SeedVR2, video VAE, memory, exactness | Promote when restoring frames above the 0.40.2 limit (about 1.4 megapixels on a 48 GB budget) is requested and results equal within rounding, not bitwise, are acceptable: banded execution measured 22.3 GB decode at 1280x720 (VAE only) and 57 to 61 dB against whole-frame execution. |
| 0133 | [Low-RAM mode frees the Bonsai transformer only at the next garbage collection](proposed/0133_low_ram_bonsai_transformer_released_only_at_garbage_collection.md) | Bonsai, FLUX.2 Klein, low-RAM, memory | Promote when a process stays alive after low-RAM Bonsai runs without collecting garbage, or when a FLUX.2 Klein decode is the peak of a low-RAM run: 1.07 GB (binary) and 1.53 GB (ternary) stay allocated after the transformer is released, until a collection. |
| 0134 | [A Bonsai config given or inferred from a name is not checked against the stored width](proposed/0134_bonsai_config_not_checked_against_the_stored_width.md) | Bonsai, model identity, metadata | Promote when a consumer reads `model` or `base_model` from Bonsai metadata to decide something: a folder named without a binary alias, or a name and a path that disagree, record the ternary entry for 1-bit weights; images are unaffected. |
| 0135 | [Files required by path resolution that no run reads](proposed/0135_files_required_by_path_resolution_that_no_run_reads.md) | Path resolution, Bonsai, ERNIE, SeedVR2 | Promote when a cache or package lacks one of them, or with the next change to these definitions: Bonsai `scheduler/*.json`, ERNIE `README.md` and the SeedVR2 3B prepared package's `README.md` are required and never read. |
| 0136 | [Bernini loaded with `model_path` set to a repository id is refused](proposed/0136_bernini_model_path_as_repository_id_is_refused.md) | Bernini, Wan source resolution, Python API | Promote when a host loads Bernini by repository id through `model_path`: the monolithic route requires a `model_index.json` the Bernini repositories do not publish; the catalog name and the snapshot folder both load. |
| 0137 | [The FLUX.2 Klein 4B reference-image test fails on MLX 0.32](proposed/0137_flux2_klein_4b_reference_image_test_fails_on_mlx_0_32.md) | Tests, reference images, FLUX.2 Klein, MLX version | Promote before the next release that changes FLUX.2 Klein generation: 67.0% of elements differ from the reference on an M5 Max with MLX 0.32.5, while 0.24.0 to 0.40.4 produce pixel-identical images in that environment. |
| 0140 | [Autoencoder precision for FLUX.3 Image Klein](proposed/0140_flux3_autoencoder_precision.md) | FLUX.3, autoencoder, precision, editing | Promote if edit fidelity to references is reported weak: bfloat16 decode is 50.2 / 52.3 dB from float32, and reference tokens differ by 2.2 to 3.0 % where the reference implementation differs by 0.2 %. |
| 0141 | [Low-memory autoencoder decode for the FLUX.2 latent space](proposed/0141_low_memory_autoencoder_decode.md) | FLUX.2, Bonsai, FLUX.3, memory, decode | Promote when a default-settings run at `1024x1024` or above runs out of memory: the decode sets the peak (about 32 GB against 28.6 GB while denoising, unquantized FLUX.3). |
| 0143 | [A committed numeric fixture for the FLUX.3 transformer](proposed/0143_flux3_transformer_numeric_fixture.md) | FLUX.3, tests, parity | Promote before the next change to the FLUX.3 transformer or the FLUX.2 modules it uses: the tiny random-weight comparison passes at 5.6e-7 but runs outside the fast suite. |
| 0144 | [A reference image for the slow FLUX.3 test](proposed/0144_flux3_slow_test_reference_image.md) | FLUX.3, tests, reference images | Promote with the decision on item 0137, so all slow image tests follow one rule. |
| 0145 | [FLUX.3 step speed](proposed/0145_flux3_step_speed.md) | FLUX.3, performance, compile | Promote when FLUX.3 speed is requested: the step is not compiled (2.2 to 2.5 s at `1024x1024` in bfloat16 in runs made back to back), and base recomputes step-independent streams at both passes of all 50 steps. |
| 0146 | [Single rounding of queries and keys in the shared attention helper](proposed/0146_shared_attention_single_rounding.md) | FLUX.2, FLUX.3, attention, parity | Promote if a real-weight parity gap points at it: on a random model the effect is not measurable (3.2e-3 to 4.1e-3 either way). |
| 0147 | [Bound the prompt cache by size for long captions](proposed/0147_prompt_cache_size_bound.md) | FLUX.3, FLUX.2, memory, prompt cache | Promote when a host keeps FLUX.3 loaded across many long captions: the shared `PromptCache` keeps 8 entries per model, which hold about 2.7 GB of FLUX.3 embeddings at the 8192-token cap. |
| 0148 | [A terminal progress event when the denoising loop fails](proposed/0148_terminal_progress_event_on_loop_failure.md) | Progress events, all image families | Promote when a host relies on model-level subscriptions without the wrapper: an exception in the loop ends the run with no `failed` event for direct subscribers. |
| 0149 | [RMSNorm epsilon in FLUX.2 attention](proposed/0149_flux2_attention_rmsnorm_epsilon.md) | FLUX.2, parity | Promote with the next FLUX.2 Klein parity work: `Flux2Attention` uses 1e-5 where the Klein configs declare 1e-6. |
| 0150 | [Align the `--family` choices of `generate` and `capabilities`](proposed/0150_family_option_choices.md) | Router, CLI | Promote with the next router change or new family: `generate --family` refuses `minimax-h3`, which `capabilities --family` accepts. |
| 0151 | [FLUX.3 names written with a dot need `--base-model`](proposed/0151_flux3_dotted_names_need_base_model.md) | FLUX.3, model identity, router | Promote with the next change to FLUX.3 identity or name resolution: `black-forest-labs/FLUX.3-image-klein` is routed to the FLUX.2 command and ends with a `Cannot infer base_model` traceback; it works with `--base-model flux3-image-klein`. |
| 0152 | [Image metadata records the base model as the text "None"](proposed/0152_metadata_base_model_recorded_as_none_text.md) | Metadata contract, router, replay | Promote with the next metadata change: a run without a base model records `"None"`, the router replays it as `--base-model None`, and a replay with `--model` pointed at a local package ends with `InvalidBaseModel`. |
| 0153 | [Replay from metadata on the FLUX.2 and Qwen edit commands needs `--image-paths`](proposed/0153_edit_commands_replay_needs_image_paths.md) | CLI, replay, FLUX.2, Qwen | Promote with the next change to either edit command: `--image-paths` is required by argparse before the record is read; `mlxgen generate -C` is not affected. |
| 0154 | [FLUX.3 edit step previews are written on the padded canvas](proposed/0154_flux3_edit_previews_on_padded_canvas.md) | FLUX.3, step previews | Promote when previews are used to judge FLUX.3 edits: a `500x380` edit writes `512x384` previews with reflected borders. |
| 0155 | [An early FLUX.3 license check that does not depend on downloads being allowed](proposed/0155_flux3_licence_check_independent_of_downloads.md) | FLUX.3, packaging, prepare | Promote with the next change to `mlxgen prepare` or FLUX.3 loading: outside `mlxgen prepare` the license check runs only after all weights are loaded, and inside it the refusal ends with a traceback. |
| 0156 | [A save into a folder that holds an earlier save leaves its weight shards in place](proposed/0156_saver_leaves_earlier_shards_in_place.md) | Saving, prepare, all families | Promote with the next change to `ModelSaver` or `mlxgen prepare`: the saver removes nothing before writing `0.safetensors`, `1.safetensors`, ..., and the loader reads every `*.safetensors` in a component folder, so shards of an earlier, larger save are loaded with the new ones. |
| 0157 | [Strict adapter loading and the adapter precision cast for other families](proposed/0157_strict_lora_loading_for_other_families.md) | LoRA, shared loader | Promote with the next LoRA change on another family: `strict=True` and `adapter_dtype` exist in the shared loader and only FLUX.3 uses them; validated rows must load unchanged under strict mode first. |
| 0158 | [Align how a model with adapters loaded is saved](proposed/0158_align_saving_a_model_with_adapters.md) | LoRA, saving, model card, FLUX.2, FLUX.3 | Promote with the next change to `ModelSaver` or the card: FLUX.2 Klein bakes loaded adapters into a save without stating it in the card; FLUX.3 refuses the save. |
| 0159 | [Few-step adapters with their own output heads and schedule for FLUX.3](proposed/0159_flux3_few_step_adapter_schedule.md) | FLUX.3, MiniMax-H3, LoRA, schedules | Promote when a user asks for one: measure the base checkpoint with the adapter against the distilled checkpoint at equal step counts before building a second sampling path. |
| 0160 | [Per-layer rank or alpha patterns, rsLoRA, DoRA and LoKr on FLUX.3](proposed/0160_flux3_per_layer_rank_alpha_rslora_dora_lokr.md) | FLUX.3, LoRA, shared loader | Promote when a user brings a FLUX.3 adapter in one of these forms; all are refused before any weight loads. |
| 0161 | [Published packages of the FLUX.3 Image Klein base checkpoint](proposed/0161_flux3_base_checkpoint_packages.md) | FLUX.3, quantization, packaging, Hugging Face | Promote when an application asks for the base checkpoint by package id: the `-q` widths apply to base unchanged but nothing was measured on it; measure the transformer's velocity error first. |
| 0162 | [Whole edited images compared across the FLUX.3 packages](proposed/0162_flux3_edited_images_across_packages.md) | FLUX.3, editing, quantization | Promote when edit quality of the 4-bit package is questioned: on six edits the area outside the change is 4.71 of 255 from the source at the 4-bit package's widths against 4.48 with the 8-bit package, the 4-bit package itself is not run on edits, and whole edited images are not compared; the 6-bit transformer's velocity error on edits is 0.039 against 0.016 at 8 bits. |
| 0163 | [FLUX.3 LoRA adapters beyond the 8-bit package](proposed/0163_flux3_adapters_on_real_weights.md) | FLUX.3, LoRA, validation | Promote when a user reports an outpaint adapter result or a host needs `validated` rows beyond the `flux3.text` and `flux3.edit` rows of the 8-bit package: the Outpaint adapter is not validated (kept area not preserved, in MLX-Gen as in Diffusers with PEFT; the two implementations are 19.3 dB apart at scale 1.5), the other packages and the multi-reference rows are `mapped-unvalidated`, and the torch CUDA route has not run. |
| 0164 | [`validated_quantization_bits` and `recommended_quantize` on FLUX.3 rows](proposed/0164_flux3_quantization_fields_on_capability_rows.md) | FLUX.3, capability schema, host integration | Promote when a host asks for a FLUX.3 default width: the rows publish `measured_runs` only; `validated_quantization_bits` would narrow the widths hosts accept at load. |
| 0165 | [Check adapter keys and shapes before the weights load](proposed/0165_lora_key_check_before_weights_load.md) | LoRA, FLUX.3, shared loader | Promote with item 0157 or a report of a slow refusal: kind, metadata and types are checked before the load, keys and shapes only after every weight file is read. |
| 0166 | [One tensor layout for package shards in every environment](proposed/0166_reproducible_shard_layout_across_environments.md) | packaging, quantization, reproducibility | Promote when a published package is rebuilt in another environment or with the next change to `ModelSaver`: two environments wrote the same tensors in a different order, so every weight file's SHA-256 differed. |
| 0167 | [Keep load options out of the saved tokenizer config](proposed/0167_saved_tokenizer_config_carries_load_options.md) | packaging, tokenizer | Promote before a package is prepared outside the `uv.lock` environment: transformers 5.24.1 writes `local_files_only` into `tokenizer_config.json`, 5.0.0 does not. |
| 0168 | [Read the prompt before the model loads](proposed/0168_prompt_file_read_before_the_model_loads.md) | CLI, all families | Promote with the next change to the shared command plumbing: a missing or empty `--prompt-file` is reported after the weights load, on standard output, with exit status 0. |
| 0169 | [README links that work on PyPI and on the docs home page](proposed/0169_readme_links_on_pypi_and_the_docs_home.md) | docs, packaging, release | Promote before the release after 0.41.1: the relative README links lead nowhere on pypi.org, and one home-page image is rewritten to a GitHub page. |
| 0170 | [FLUX.3 messages and help a first-time user meets](proposed/0170_flux3_first_use_messages_and_help.md) | FLUX.3, CLI | Promote on a user report or with the next FLUX.3 change: two refusals end in tracebacks, 13 are printed under another program name, and the family help describes options it refuses. |
| 0171 | [Reading pass on the FLUX.3 cards and pages](proposed/0171_flux3_cards_and_pages_reading_pass.md) | FLUX.3, docs, model cards | Promote with the next documentation pass: card examples and links, the wide Summary table, GiB and GB side by side, backlog pages in the site search. |
| 0172 | [Say so when a FLUX.3 edit reuses the seed of its reference](proposed/0172_flux3_edit_of_an_own_image_with_its_seed.md) | FLUX.3, editing, CLI | Promote on a user report or with the next FLUX.3 change: an edit of a FLUX.3 image with the seed and size that generated it returns almost the same picture, and the run gives no sign of it. |

## Completed ledger

| ID | Item | Area | Completed | Outcome |
| --- | --- | --- | --- | --- |
| 0003 | [Bonsai ternary FLUX.2 support](completed/0003_bonsai_ternary_flux2_support.md) | T2I, FLUX.2, low-bit packed MLX | 2026-05-27 | Added Bonsai ternary 2-bit routing, packed transformer loading, q4 Qwen3 text-encoder loading, binary 1-bit runtime gating, docs, and local quality/speed validation against FLUX.2 Klein 4B q8. |
| 0007 | [LoRA capability matrix and strict application](completed/0007_lora_capability_matrix_and_strict_application.md) | LoRA, routing, validation | 2026-06-22 | Finished the route-level LoRA contract, strict loader/runtime rejection path, exact validation-profile surfacing, and current production-supported Qwen/Z-Image/FLUX.2/ERNIE/Wan proof rows. |
| 0008 | [Qwen edit parity expansion](completed/0008_qwen_edit_parity_expansion.md) | Qwen edit, inpaint, structured control | 2026-06-22 | Completed the current production-grade Qwen surface: route matrix, masked edit, structured control, base control-inpaint, and exact 2511 multi-reference/reframe/outpaint route proofs. |
| 0012 | [Wan2.2 A14B T2V/I2V support](completed/0012_wan_a14b_t2v_i2v_support.md) | Video, Wan A14B, Diffusers parity | 2026-05-31 | Added T2V-A14B and I2V-A14B configs, dynamic two-transformer loading, Wan2.1-style VAE support, boundary routing, optional `--guidance-2`, fail-closed model identity checks, docs, tests, and MP4 smoke validation. |
| 0014 | [Shared progress callbacks for image and video pipelines](completed/0014_shared_progress_callbacks.md) | Callbacks, Python API, image/video progress | 2026-06-03 | Added one shared `ProgressEvent`, image progress subscriptions, Wan shared step-based progress events, CLI denoise-step progress, docs, and focused tests. |
| 0016 | [Wan video integrity release gate](completed/0016_wan_video_integrity_release_gate.md) | Video, numerical integrity, release validation | 2026-06-06 | Added fail-closed decoded-frame/video-health gates, saved-video health metadata, Wan failure diagnostics, diagnostic opt-in behavior, and targeted T2V/I2V A14B q8 release-validation artifacts. |
| 0018 | [Taskless generation routing](completed/0018_taskless_generation_routing.md) | Routing, Python API, task validation | 2026-06-04 | Added public task inference, taskless T2I/I2I/T2V/I2V routing, FLUX.2 single-image I2I behavior, Wan A14B early fixed-task validation, generated-card/doc updates, and focused validation. |
| 0020 | [Generation capability contract and route planning](completed/0020_generation_capability_contract.md) | Routing, Python API, capabilities, I2I modes | 2026-06-04 | Added typed generation capabilities, public generation plans, `mlxgen capabilities`, `--i2i-mode`, metadata-aware route planning, local-path base-model hints, early option rejection, edit/I2I progress labeling, docs, and focused validation. |
| 0021 | [Wan I2V source aspect-ratio preservation](completed/0021_wan_i2v_source_aspect_ratio.md) | Video, I2V, geometry | 2026-06-04 | Wan image-to-video now resolves output dimensions from the source image ratio and model spatial multiples before conditioning, records requested/source/resolved dimensions in metadata, and has TI2V-5B plus A14B local proof outputs. |
| 0022 | [I2I source aspect-ratio policy](completed/0022_i2i_source_aspect_ratio_policy.md) | Image routing, I2I geometry, Python API | 2026-06-04 | Ordinary latent, edit/reference, and multi-reference I2I now default to source-aspect canvas resolution, expose canvas policy in capabilities and metadata, retain explicit exact-resize, and have focused tests plus a post-fix I2I compatibility matrix. |
| 0023 | [I2I capability validation matrix](completed/0023_i2i_capability_validation_matrix.md) | Image routing, I2I validation, release gate | 2026-06-05 | Produced a historical installed-model I2I proof matrix, but a 2026-06-05 correction report marks the matrix insufficient as comparable complex-edit proof; completed items 0025 and 0026 supersede it for standardized release validation. |
| 0025 | [Standardized I2I sequence validation](completed/0025_standardized_i2i_sequence_validation.md) | Image routing, I2I validation, release proof | 2026-06-05 | Ran a fixed source/prompt/seed 30-row matrix: FLUX.2 Klein q4/q8 passed all applicable steps; Qwen Edit 2511 4-bit failed complex crash/composition; Qwen Edit 2511 8-bit passed crash but not full composition; Qwen Image 2512 latent lost spaceship identity; Z-Image Turbo and ERNIE Turbo passed latent cinematic rows. |
| 0026 | [Edit model prepared-package capability contact sheets](completed/0026_edit_model_prepared_capability_contact_sheets.md) | Image edit, q8 validation, contact sheets | 2026-06-05 | Rebuilt source-handle and per-variant proof matrices: FLUX.2 Klein 4B/9B source/q8/q4 passed; Qwen Edit 2509 source/q8 passed and q4 is partial on multi-reference; the Qwen Edit 2511 rows were superseded by completed item 0029; FIBO Edit source validation failed and remains unsupported through unified generation. |
| 0028 | [Release validation registry for I2I evidence](completed/0028_release_validation_registry.md) | Image routing, validation API, release evidence | 2026-06-05 | Added route-separated release-validation metadata, public Python lookup helpers, `mlxgen validation`, clearer capabilities wording, exact-command manifest coverage for q4 matrix rows, and regenerated the legacy summary contact sheet as the clear 5x4 matrix. |
| 0029 | [Qwen Image Edit 2511 base parity](completed/0029_qwen_image_edit_2511_base_parity.md) | Image edit, Qwen 2511, Diffusers parity | 2026-06-06 | Fixed Qwen FlowMatch dynamic-shift scheduler parity and validated Qwen Image Edit 2511 source/q8/q4 on the focused pencil, crash, and multi-reference composition profile. |
| 0030 | [SeedVR2 upscale smoke, metadata, and quality defaults](completed/0030_seedvr2_upscale_smoke_and_metadata.md) | Upscale, SeedVR2, metadata | 2026-06-07 | Validated the SeedVR2 3B q8 upscaler on a small real image, fixed non-16-multiple output metadata, defaulted SeedVR2 to untiled VAE processing for image quality, added `--vae-tiling`, and added fast regression tests for final output dimensions, source-image metadata, and CLI routing. |
| 0031 | [SeedVR2 official ByteDance checkpoint support](completed/0031_seedvr2_official_bytedance_checkpoint_support.md) | Upscale, SeedVR2, official checkpoints | 2026-06-07 | Added direct official `ByteDance-Seed/SeedVR2-3B` and `ByteDance-Seed/SeedVR2-7B` `.pth` loading, switched SeedVR2 aliases to official sources, added q8/q4 `mlxgen prepare` support, generated reusable package cards, and validated source/q8/q4 5x upscale profiles. |
| 0032 | [SeedVR2 video restoration and upscaling](completed/0032_seedvr2_video_restoration_upscaling.md) | Video restoration, upscale, SeedVR2 | 2026-06-21 | Added bounded and streamed `--video-path` restore under `mlxgen upscale`, official temporal clip handling, source-FPS preservation, explicit host-safe video guardrails, accepted June 21 five-second `1x 29/8` and `2x 29/8` proof bundles, and the release-quality visual validation surface that item 0046 then completed with audio copy-through. |
| 0046 | [SeedVR2 video audio copy-through](completed/0046_seedvr2_video_audio_copythrough.md) | Video restoration, audio, remux | 2026-06-21 | Added shared post-write audio copy-through for SeedVR2 video restore, made source-audio preservation the default saved-output contract with explicit `--drop-audio` opt-out, kept fail-closed metadata, and published a real-source Air France `25s–35s` proof bundle. |
| 0043 | [Z-Image native inpaint](completed/0043_zimage_native_inpaint.md) | Image edit, Z-Image, mask-based inpaint | 2026-06-21 | Added exact `z-image.inpaint` routing on `AbstractFramework/z-image-turbo-8bit`, fail-closed `--mask-path` validation, native latent-mask blending, and an accepted same-prompt same-seed engine-thruster proof against the old latent route. |
| 0033 | [Video LoRA support for T2V and I2V](completed/0033_video_lora_for_t2v_i2v.md) | Video, LoRA, Wan2.2 | 2026-06-11 | Added Wan-specific LoRA mapping and explicit role routing, then validated all current Wan q8 public rows with model-backed A/B artifacts: TI2V-5B text-to-video, TI2V-5B first-frame image-to-video, T2V-A14B text-to-video, and I2V-A14B first-frame image-to-video. |
| 0040 | [LightX2V Wan 4-step acceleration profiles](completed/0040_lightx2v_wan_4step_acceleration_profiles.md) | Video, Wan, LightX2V, fast-path validation | 2026-06-12 | Validated the explicit LightX2V Lightning 4-step A14B fast path on q8 T2V and I2V with same-seed no-LoRA vs paired-LoRA A/B contact sheets, route-level validation profiles, and documented exact commands using `steps=4`, `flow_shift=5.0`, `guidance=1.0`, and `guidance_2=1.0`. |
| 0042 | [GitHub Actions Node 24 migration](completed/0042_github_actions_node24_migration.md) | CI, release automation, GitHub Actions | 2026-06-14 | Finished the Node 24 cleanup by replacing `softprops/action-gh-release@v2` with a GitHub CLI release step, validating PR checks and a non-publishing release rehearsal, and preserving the final PR as a reusable migration example. |
| 0037 | [ERNIE Image Turbo LoRA runtime support](completed/0037_ernie_image_turbo_lora_runtime_support.md) | ERNIE, LoRA, routing, validation | 2026-06-11 | Added ERNIE transformer LoRA mapping, public-route LoRA support, exact q8 text-to-image validation with an anime-style adapter, and kept latent img2img plus Bonsai packed-runtime work explicitly separate. |
| 0051 | [Safe Torch checkpoint loading](completed/0051_safe_checkpoint_loading.md) | Security, weights, model loading | 2026-06-27 | Switched Torch checkpoint loading to `weights_only=True`, rejected empty/mixed non-tensor payloads, preserved official SeedVR2 tensor/state-dict loading, and preserved BF16 tensors as MLX BF16. |
| 0052 | [Fail closed on PyPI publish failures](completed/0052_release_publish_fail_closed.md) | Release, PyPI, integrity | 2026-06-27 | Made local PyPI failures fatal before tag/release creation, preserved duplicate-version idempotency, added ReleaseManager coverage, and reordered GitHub Actions so PyPI succeeds before GitHub Release publication. |
| 0053 | [Resolve prepare model class from model config](completed/0053_prepare_model_class_registry_resolution.md) | Prepare, routing, model config | 2026-06-27 | Made `mlxgen prepare` select backends from resolved `ModelConfig`, covered explicit-base custom Qwen paths, and replaced the hidden Flux fallback with an explicit `--base-model` recovery error. |
| 0054 | [Centralize inference defaults and step validation](completed/0054_inference_defaults_and_step_validation.md) | Config, CLI, Python API | 2026-06-27 | Added early CLI/common-config/scheduler step validation and introduced a shared inference-step resolver used by CLI defaults, common Config, and confirmed direct-API drift points. |
| 0055 | [Low-RAM repeat-generation safety](completed/0055_low_ram_repeat_generation_safety.md) | Memory, CLI, callbacks | 2026-06-27 | Added parser-level fail-closed guards for low-RAM repeat cases that would need released encoders, covering multi-seed prompt-file and FIBO-family multi-seed combinations. |
| 0056 | [Wan, VLM, and BF16 performance hardening](completed/0056_wan_vlm_bf16_performance_hardening.md) | Video, VLM, precision | 2026-06-27 | Added Wan lazy batched-save routing, moved Qwen3 top-p sampling to MLX, vectorized image-token replacement, preserved Torch BF16 as MLX BF16, and split full Wan VAE streaming proof into follow-up item 0059, now completed. |
| 0057 | [Package dependency and distribution hygiene](completed/0057_package_dependency_and_dist_hygiene.md) | Packaging, build, dependencies | 2026-06-27 | Fixed dist artifact cleanup/extraction for `mlx_gen-*`, moved `twine` to optional dev/release extras, refreshed the lockfile, and verified `make build` against actual artifacts. |
| 0059 | [Wan VAE streaming and memory measurement](completed/0059_wan_vae_streaming_memory_measurement.md) | Video, Wan, memory, measurement | 2026-06-27 | Completed real eager-versus-streamed Wan TI2V validation: median MLX peak fell 29.1%, metadata physical footprint fell 68.9%, saved MP4 output was exact, and startup peak remains tracked separately by 0063/0065. |
| 0060 | [Runtime memory telemetry and manifests](completed/0060_runtime_memory_telemetry_and_manifests.md) | Memory, telemetry, manifests | 2026-06-28 | Completed real Z-Image telemetry-overhead validation: exact image parity, sampled RSS overhead +0.0019%, sampled Darwin physical-footprint overhead +0.3370%, wall overhead +1.0814%, and metadata physical footprint agreed with parent sampling. |
| 0061 | [Prompt materialization for low-RAM release](completed/0061_prompt_materialization_for_low_ram_release.md) | Memory, prompt encoders, low-RAM | 2026-06-28 | Completed real Flux2 and ERNIE prompt-materialization validation with exact image parity; peak sampled RSS fell 7.25% for ERNIE and 2.17% for Flux2, while MLX peak stayed effectively flat. |
| 0066 | [Image finalization memory peak and metadata rewrite](completed/0066_image_finalization_memory_peak_and_metadata_rewrite.md) | Memory, image finalization, metadata embedding | 2026-06-30 | Completed the default-save contract rewrite: default image save is now one-pass and metadata-light, embedded metadata remains opt-in and preserves EXIF/XMP/IPTC, and the dedicated `4096x4096` save-phase probe measured peak sampled RSS `-51.2316%` and peak Darwin physical footprint `-54.1496%` versus the legacy three-pass simulation. |
| 0067 | [Progress event contract hardening](completed/0067_progress_event_contract_hardening.md) | Progress, callbacks, image/video task semantics | 2026-06-29 | Fixed task labeling and terminal progress semantics across masked image routes and SeedVR2 image/video restore so subscribers only see `complete` after artifact-ready success. |
| 0068 | [Qwen control route hardening](completed/0068_qwen_control_route_hardening.md) | Qwen, control-inpaint, prompt contract | 2026-06-29 | Fixed the public base-Qwen control and control-inpaint no-LoRA crash, preserved base-Qwen blank-negative behavior, and refreshed the one-at-a-time control-inpaint proof. |
| 0069 | [Z-Image CFG and inpaint repair](completed/0069_zimage_cfg_and_inpaint_repair.md) | Z-Image, CFG, native inpaint quality | 2026-06-29 | Corrected Z-Image CFG math, reran the native inpaint engine case on the same prompt/source/mask/seed settings, and kept the route-level quality claim tied to the documented proof row. |
| 0070 | [Canonical capability identity for variant routes](completed/0070_canonical_capability_identity_for_variant_routes.md) | Routing, capabilities, model identity | 2026-06-29 | Hardened capability and route identity so spoofed local/custom names and remote-looking prepared ids cannot unlock unsupported Qwen, Z-Image, FLUX.2 base, or FIBO variant-sensitive routes. |
| 0071 | [Python runtime serial multi-output reuse](completed/0071_python_runtime_serial_multi_output_reuse.md) | Python API, runtime loading, multi-output execution | 2026-06-30 | Added route-resolved Python runtime loading plus `generate_output(...)` / `generate_outputs(...)`, overwrite-safe save handling, and published reuse-vs-reload validation across Qwen masked edit, FLUX.2 multi-reference, Wan A14B I2V, and large Z-Image generation. |
| 0072 | [Reader-first video workflow boundary and generative video-edit contract](completed/0072_reader_first_video_workflow_boundary_and_generative_video_edit_contract.md) | CLI help, docs, ADR alignment, validation discovery | 2026-07-03 | Aligned the current video workflow boundary across CLI help, docs, ADR 0006, and backlog sequencing so future source-video editing starts from a truthful public surface instead of hidden or ambiguous terminology. |
| 0073 | [Wan VACE reference validation harness and bounded source cases](completed/0073_wan_vace_reference_validation_harness_and_bounded_source_cases.md) | Video editing, Wan VACE, reference proof, memory | 2026-07-03 | Added a repeatable upstream VACE probe with preserved artifacts and memory metrics, then proved that the bounded `Wan2.1-VACE-1.3B` MPS path runs locally but did not meet a release-quality visual bar on the portrait and ship cases. |
| 0074 | [Wan plain generative video-to-video route](completed/0074_wan_plain_generative_video_to_video_route.md) | Video editing, public task surface, Wan runtime | 2026-07-03 | Shipped the bounded public Wan `video-to-video` route on `Wan2.2-T2V-A14B`, kept non-V2V Wan rows fail-closed, required `unipc` on the public V2V surface, aligned source-video conditioning with float32 warm-start prep, and preserved a model-backed ship-edit proof bundle. |
| 0076 | [Wan masked video-to-video via latent compositing](completed/0076_wan_masked_video_to_video_latent_compositing.md) | Video editing, masked conditioning, Wan runtime, planner roles | 2026-07-04 | Shipped `--video-mask-path` masked video-to-video on the existing A14B route with per-step latent plus UniPC-state compositing, exact background preservation at the measured H.264 floor (drift 1.7 vs 14.9 unmasked), typed planner role, replayable metadata, and an in-repo conference proof bundle. |
| 0077 | [Wan V2V fps resampling and audio copy-through](completed/0077_wan_v2v_fps_resampling_and_audio_copy_through.md) | Video editing, fps timeline, audio | 2026-07-05 | Made Wan A14B video-to-video resample the source onto the requested fps timeline at real-time speed and copy source audio onto the output best-effort, with a published conference proof bundle and documented contract. |
| 0078 | [Router descriptors, Wan decomposition phase 1, MaskUtil, metadata schema version](completed/0078_router_descriptors_wan_decomposition_mask_util_schema_version.md) | Router contract, Wan structure, masks, metadata | 2026-07-05 | Replaced ad-hoc router forwarding with a descriptor table locked by round-trip tests (fixing dropped `--debug`, late strength validation, and broken completions), started Wan runtime decomposition, centralized user-mask loading in `MaskUtil`, and introduced `metadata_schema_version` 1. |
| 0079 | [Wan V2V motion-fidelity ladder and control run](completed/0079_wan_v2v_motion_fidelity_ladder.md) | Video editing, motion preservation, measured docs | 2026-07-05 | Measured the strength-vs-gesture-preservation trade-off (r 0.86-0.90 at strength 0.5-0.6 vs 0.20 at the 0.8 default) with a paired Lightning control run, published the proof mirror, and documented a motion-preserving restyle recipe. |
| 0080 | [Wan2.1-VACE-1.3B native MLX port](completed/0080_wan_vace_1_3b_native_port.md) | Video editing, VACE conditioning, Wan2.1 | 2026-07-06 | Shipped `wan-vace` reference-image object injection and learned masked source-video editing, parity-proven stage-by-stage against the diffusers reference, with controlled capability proofs and a committed validation mirror. |
| 0083 | [Bug: --failure-diagnostics advertised as common](completed/0083_bug_declared_cli_option_coverage_failure_diagnostics.md) | CLI help contract, router | 2026-07-15 (resolved pre-0.19.0) | Root-level 2026-06-30 bug report moved into the backlog; the router help now scopes the flag to Wan routes, docs state the boundary, and a focused test pins the scoped help text. |
| 0084 | [Bug: image finalization memory spike](completed/0084_bug_image_finalization_memory_contract.md) | Memory, image save path | 2026-07-15 (resolved 2026-06-30) | Root-level bug report moved into the backlog; authoritative completion record is item 0066 (one-pass metadata-light default save, measured -51%/-54% save-phase peaks). |
| 0085 | [Bug: machine-readable CLI runtime contract](completed/0085_bug_machine_readable_cli_runtime_contract.md) | CLI events, embedding apps | 2026-07-15 (resolved in 0.19.0) | Root-level bug report moved into the backlog; `--json-events` shipped the JSONL runtime stream with authoritative identity, artifact-ready terminal semantics, diagnostics paths, and documented schema. |
| 0086 | [Wan UMT5 prompt-embed residency and disk cache](completed/0086_wan_umt5_prompt_embed_cache.md) | Video, memory, prompt encoding, embedding hosts | 2026-07-23 (released in 0.24.0) | Exact on-disk prompt-embed cache (default on, LRU-bounded, torch-free hits), opt-in resident UMT5 encoder, and `model_kwargs` passthrough; smoke evidence recorded in 0091 (cache-hit runs bitwise identical, ~4 min miss vs ~27 s hit end to end). |
| 0087 | [Post-save video health-check opt-out for embedded hosts](completed/0087_video_health_check_opt_out.md) | Video, save path, embedding hosts | 2026-07-23 (released in 0.24.0) | `--no-validate-health` on Wan generation and SeedVR2 video restore plus enriched `save` events (fps/width/height/total_frames/health_check); skip marker verified live in the 0091 smoke run. |
| 0091 | [Release 0.24.0 (both 2026-07-22/23 waves)](completed/0091_release_0_24_0.md) | Release execution, smoke evidence | 2026-07-23 | v0.24.0 published to PyPI + GitHub Release from `2b496bf` (workflow 29977218806); ships 0086/0087 AND the geometry/perf wave (resize_mode, Wan canvas-policy, import diet, streamed decode, bf16 condition, RoPE cache); full smoke evidence incl. same-env bitwise output identity vs 0.23.1. |
| 0093 | [Sequential weight prefetch at model load](completed/0093_weight_prefetch_at_load.md) | Cold-start latency, weight loading, embedding hosts | 2026-07-25 (released in 0.25.0) | HF-repo weight files are sequentially prefetched into the OS page cache before first use (measured mechanism: page-cold random access ran ~12x faster after a 0.9 s sequential prefetch, bytes identical); prepared MLX-Gen packages deliberately excluded (measured cold-load regression); `mincore` residency skip, half-RAM guard, `MFLUX_NO_WEIGHT_PREFETCH=1` opt-out. |
| 0094 | [Default MLX buffer-cache limit for Python API and CLI](completed/0094_default_mlx_cache_limit.md) | Memory defaults, embedding hosts, system health | 2026-07-25 (released in 0.25.0) | When no limit is set, model load applies `total RAM / 8` clamped to `[1, 8] GiB` once per process with one stderr line (previously a bare Python-API session grew the cache unbounded to a measured 32.9 GB); host-managed `mx.set_cache_limit` is detected and preserved; `--mlx-cache-limit-gb` / `MFLUX_MLX_CACHE_LIMIT_GB` / `-1` unlimited opt-out win over the default. |
| 0095 | [flux2 prompt cache and compiled-predict reuse](completed/0095_flux2_prompt_cache_and_compile_reuse.md) | Fixed per-call costs, flux2, resident hosts | 2026-07-25 (released in 0.25.0) | The write-only flux2 `prompt_cache` is now read (bounded 8-entry LRU; identical prompts on a resident instance skip the ~1 s Qwen3 re-encode across txt2img/edit/inpaint/outpaint), and the per-call `mx.compile` of the denoise predict is cached per instance with invalidation on transformer replacement, LoRA application/bake, training preview, and low-RAM release. |
| 0097 | [Wan A14B i2v `last_image` bracket conditioning](completed/0097_wan_last_image_bracket_conditioning.md) | Wan video, chained-scene identity, embedding hosts | 2026-07-25 (released in 0.25.0, EXPERIMENTAL) | `--last-image` / `last_image_path` ports the diffusers first+last bracket exactly, fails loudly off the A14B 36-channel i2v layout, and ships the additive `supports_last_image` capability field (schema_version 4 -> 5); one measured Lightning 4-step probe pair (end-frame MAE 4.6/255 vs first-frame-only 56.1, no mid-clip exposure jumps) — broader recipes remain unverified. |
| 0098 | [Warn on silent UMT5 prompt truncation](completed/0098_wan_prompt_truncation_warning.md) | Wan video, prompt contract truthfulness | 2026-07-25 (released in 0.25.0) | Wan encoding measures real token counts, prints one stderr warning per truncated prompt naming the counts, and records `prompt_tokens`/`prompt_truncated` (plus the negative-prompt pair when CFG encodes it) in metadata; the 0101 smoke exercised the rewritten path end to end with bitwise-identical output. |
| 0099 | [Wan step-distill scheduler mode (`denoising_step_list`)](completed/0099_wan_step_distill_scheduler_mode.md) | Wan video, sampling parity, drift-vs-cost | 2026-07-25 (released in 0.25.0) | `--denoising-step-list` runs exact distill timestep grids on both unipc and euler solvers, mutually exclusive with `--steps`/`--flow-shift`, rejected on video-to-video and VACE, recorded in metadata and replayed by `--config-from-metadata`; the grid-honest Lightning-vs-base chain A/B stays open in the item (loader question stays in 0041). |
| 0101 | [Release 0.25.0 (performance + Wan consistency waves)](completed/0101_release_0_25_0.md) | Release execution, smoke evidence | 2026-07-25 | v0.25.0 published to PyPI + GitHub Release from `2452f0c` (workflow 30162410505; first attempt hit a transient PyPI-probe network reset, green on rerun); ships 0093-0095 + 0097-0099; same-seed TI2V-5B raw-YUV output bitwise identical to 0.24.0 under identical locked deps (both runs `--no-prompt-cache`). |
| 0081 | [FLUX.2 Klein masked edit / inpaint](completed/0081_flux2_klein_masked_edit.md) | Image edit, FLUX.2 Klein, mask-based inpaint | 2026-07-15 | Ported the diffusers `Flux2KleinInpaintPipeline` semantics onto the Klein family: new `flux2.inpaint` capability with per-step source compositing and clean-source conditioning tokens, torch-parity bilinear mask downsampling, optional masked-area reference images on the backend/Python surface, independent verification, and local q8 smoke proofs (published visual-QA rows remain follow-up). |
| 0082 | [Masked edit expansion: native base-Qwen and Z-Image non-turbo](completed/0082_masked_edit_expansion_qwen_zimage.md) | Image edit, Qwen base, Z-Image, mask routing | 2026-07-15 | Shipped native `qwen.base-inpaint` (diffusers `QwenImageInpaintPipeline` port, internal 0.85 warm start, `effective_steps` metadata, one masked route per row) and non-turbo `z-image.inpaint`, plan-time maskless rejection, the canonical `docs/masked-editing.md` page, and a published visual-smoke proof bundle with preservation measurements. |
| 0105 | [Bernini-R 1.3B renderer integration](completed/0105_bernini_r_1_3b_renderer_integration.md) | Video generation/editing, reference roles, factored sources, proof | 2026-08-04 | Shipped the exact BF16 renderer-only R2V/RV2V/V2V runtime and factored-source contracts. Post-completion audit withdrew the quality claim: every required visual row fails, the registry is `FAIL`, and item 0106 owns the blocking trajectory/quality work. |
| 0117 | [MiniMax-H3 text-to-video-with-audio runtime and Turbo adapters](completed/0117_minimax_h3_text_to_video_audio_runtime.md) | Video with audio, MiniMax-H3, streaming q8 loading, generated-audio contract | 2026-09-04 | Ported the diffusers modular pipeline natively (layout, schedulers, transformer, Qwen3-VL conditioner, video and audio VAEs) with component parity at fp32 noise, shipped `minimax-h3`, `minimax-h3-turbo` and `minimax-h3-turbo-544p` with lightx2v adapters, generated stereo AAC audio in the MP4, and the first model-backed clips. First-frame conditioning is item 0118. |
| 0118 | [MiniMax-H3 first-frame conditioning through the Qwen3-VL vision tower](completed/0118_minimax_h3_first_frame_conditioning_vision_tower.md) | MiniMax-H3 image-to-video, Qwen3-VL vision tower, DeepStack | 2026-09-05 | Ported the vision tower, processor, rope index and DeepStack injection (exact vs transformers, real weights 1e-5), shipped `--image-path` first-frame conditioning with the reference's keyframe canvas, presentation and condition-latent recipe, and the `minimax-h3.first-frame` capability row. |
| 0120 | [MiniMax-H3 embedding-host contract](completed/0120_minimax_h3_embedding_host_contract.md) | Capability schema 13, progress events, duration bounds, host integration | 2026-09-06 | From a host application's feature request, independently verified first. Fixed progress never reaching the callback registry, the `denoising`/duplicate-`complete` phase vocabulary, a documented maximum frame count (362) that always raised, duplicate prompt sections, the duplicate Turbo label, unvalidated Python-runtime keywords, health validation running before the audio mux, and a sidecar that could overwrite. Published the audio, duration, sampling and per-entry-default fields plus `prompt_sections` descriptors at `schema_version` 13. Follow-ups 0121-0123. |
| 0128 | [MiniMax-H3 quantized packages on Hugging Face](completed/0128_minimax_h3_quantized_packages.md) | MiniMax-H3, quantization policy, packaging, Hugging Face, release 0.39.0 | 2026-11-23 | Published `minimax-h3-8bit` (64.3 GiB) and the mixed-width `minimax-h3-4bit` (44.9 GiB: 4-bit conditioner, 6-bit transformer) as gated repositories. The policy is measured: no transformer family tolerates 4-bit better than another, the AdaLN projections quantize like any linear (the earlier failure was an input cast), and the vision tower stays unquantized. Fixed cache resolution of downloaded packages, package tokenizers, the model card, and the loader's refusal of mismatched packages. The 8-bit package runs on 96 GB and the 4-bit one on 64 GB with `--low-ram`, both tested with RAM locked away. |
| 0130 | [MiniMax-H3 staged loading, block streaming, re-indexed 8-bit weights and the 16-bit package](completed/0130_minimax_h3_staged_loading_and_reindexed_8bit.md) | MiniMax-H3, memory, block streaming, quantization, packaging, capability schema 17, release 0.40.0 | 2026-11-23 | The conditioner is read from disk for the length of an encode, the AdaLN projections become per-schedule modulation tables, the VAEs are read at first use, and `--stream-blocks` reads each transformer block for the length of its call. Peak at `960x544`, 124 frames: 37.0 GiB with the 8-bit package (26.3 GiB with `--low-ram`, 11.1 GiB streamed) and 54.4 GiB with the released 16-bit weights (44.0 GiB, 11.7 GiB), byte-identical clips in every mode. Locked-RAM runs completed at 48 / 36 / 24 GB (8-bit), 96 / 64 / 32 GB (16-bit) and 32 GB (mixed 4-bit). 8-bit levels are chosen on the stored grid; `minimax-h3-8bit` was rebuilt and `minimax-h3-bf16` (115 GiB) published. `mlxgen prepare` writes one component at a time. Follow-up 0131. |
| 0138 | [FLUX.3 Image Klein family](completed/0138_flux3_image_klein_family.md) | FLUX.3, image generation, editing, quantization, packaging, release 0.41.0 | 2026-11-30 | Family `flux3` with the distilled and base checkpoints: text-to-image, one-reference edit and 2 to 10 references, composed from FLUX.2 modules with two new transformer classes. `1024x1024` peaks at 32.6 GB in bfloat16 on an M5 Max; `--low-ram` on text-to-image and the prepared 8-bit package give pixels identical to their counterparts; 43.7 to 45.1 dB against the reference implementation (34.1 dB for two references). Packages carry `LICENSE.md`, `text_encoder/LICENSE` and `NOTICE.md`. FLUX.3 identity read from the resolved catalog entry; FLUX.3 names no longer classed as FLUX.2 or FLUX.1. Follow-ups 0139-0155. |
| 0142 | [LoRA adapters for FLUX.3 Image Klein](completed/0142_flux3_lora_adapters.md) | FLUX.3, LoRA, shared loader, release 0.41.0 | 2026-12-01 | Plain LoRA at run time on both checkpoints, at bfloat16, `-q` and on prepared packages, in the Diffusers / PEFT and Black Forest Labs / ai-toolkit / ComfyUI layouts; strict per-file checks with refusals by kind before any weight loads; rows `mapped-unvalidated`. 131 FLUX.3 LoRA tests and 63 shared-loader tests pass; real-weights validation of published adapters is tracked separately. Follow-ups 0156-0160. |
| 0139 | [Published MLX packages for FLUX.3 Image Klein](completed/0139_flux3_published_packages.md) | FLUX.3, quantization, packaging, Hugging Face, release 0.41.0 | 2026-12-02 | `AbstractFramework/flux-3-image-klein-8bit` (9.9 GB), `-4bit` (6.7 GB: 6-bit transformer, 4-bit text encoder, the shape `-q 4` gives) and `-bf16` (18.5 GB), gated, autoencoder bfloat16 in all three. Measured runs and package sizes live once in code and feed the cards and the `flux3.text` / `flux3.edit` rows. The 4-bit shape is measured: 6 bits cost 0.042 of velocity error against 0.158 at 4 bits, 4/8 mixes recover little, and the 4-bit package's widths score level with the 8-bit package's in a blind rating of 16 images per row by two vision-language models (images decoded with the autoencoder's attention projections quantized as well). Follow-ups 0161-0165. |

## Deprecated ledger

| ID | Item | Deprecated | Reason |
| --- | --- | --- | --- |
| 0047 | [SeedVR2 7B quality and safe video scale revalidation](deprecated/0047_seedvr2_7b_quality_and_safe_video_scale_revalidation.md) | 2026-06-21 | Release `0.18.20` closed the bounded 7B quality revalidation through completed item 0032; the only remaining question was split into proposed item 0048. |
| 0104 | [MiniMax H3 joint audio-video license-blocked watch](deprecated/0104_minimax_h3_joint_audio_video_watch.md) | 2026-09-04 | Superseded by the decision to port MiniMax-H3 (completed item 0117); the license analysis stays the reference for the policy decision still owed. |

## Recurrent ledger

| ID | Item | Area | Cadence |
| --- | --- | --- | --- |
| 0017 | [Backlog release-state hygiene](recurrent/0017_backlog_release_hygiene.md) | Backlog, release state, follow-up triage | After each release, large validation run, or priority-changing item move. |

## Process

- New backlog items must use a unique four-digit global prefix.
- Planned items need current code reality, scope, non-goals, validation, and ADR status.
- New model routes must follow [ADR 0001](../adr/0001_runtime_smoke_validation_for_model_routes.md):
  do not mark support as working or release-ready without a model-backed smoke command and output
  evidence, or an intentional unsupported-state failure.
- Model, backend, architecture, task, and quantization resolution must follow
  [ADR 0002](../adr/0002_no_silent_automatic_fallbacks.md): ambiguous or unsupported requests fail
  closed unless fallback behavior is explicitly requested by the caller.
- When implementation completes, move the item to `docs/backlog/completed/` and append completion
  evidence instead of deleting the planning history.
- If a backlog item establishes lasting architecture policy, create or update an ADR before
  closure.

## Planning notes

- Completed 2026-08-04 Bernini-R 1.3B after five architecture, parity, framework, model-backed,
  and closure cycles with two independent audits. The accepted claim is renderer-only BF16 at
  bounded profiles: 9.45 GB maximum measured physical footprint on the 128 GB host, 18.36 GiB cold
  selective-download preflight including headroom, and explicit retained quality limitations.
- Added 2026-08-03 MiniMax H3 license-blocked watch item after re-reading the formal license and
  MiniMax's own Q&A. The public grant excludes the EU, UK, United States, and Republic of Korea;
  public repository access does not authorize local execution in France. If amended terms or
  written permission clear that gate, start with a bounded FL2VA parity and resource spike before
  considering the separate Ref2VA route or any public generated-audio contract.
- Created the backlog system on 2026-05-25 while triaging local and online model integration
  candidates for MLX-Gen and AbstractVision.
- Refined the model roadmap on 2026-05-25 after checking Hugging Face model sizes, licenses,
  local cache state, and current T2I/I2I/T2V/I2V popularity.
- Added 2026-05-25 AbstractFramework publication audit note: checked Qwen, FLUX.2 Klein/Base,
  Z-Image, and Z-Image-Turbo q4/q8 repos are complete; future work should automate this audit.
- Added 2026-05-25 collection follow-up: several q8 and non-turbo Z-Image repos still need to be
  added to the Hugging Face `AbstractFramework / mlx-gen` collection once collection write
  permission is available.
- Added 2026-06-25 Krea watch item: `krea/Krea-2-Turbo` looks technically feasible enough for a
  future MLX spike, but its custom Krea 2 Community License is materially restrictive
  (revenue-capped, revocable, redistribution-constrained), so the item stays proposed and low
  priority.
- Added 2026-06-27 code-only audit hardening band after two independent confirmation passes confirmed the
  unsafe Torch checkpoint loader, fail-open local release path, prepare class/config split, step
  validation/default drift, low-RAM repeat-generation hazard, Wan/VLM/BF16 performance issues, and
  package hygiene follow-ups.
- Added 2026-05-25 ERNIE follow-up: ERNIE Image Turbo text-to-image support exists with BF16,
  q8, q4, and optional Prompt Enhancer validation; remaining work is parity coverage and
  non-turbo ERNIE-Image.
- Added 2026-05-26 Wan follow-up: initial Wan2.2 TI2V text-to-video and first-frame
  image-to-video support exists with MP4 output, focused tests, and opt-in full-model parity
  fixtures for the Wan transformer, VAE encoder/decoder, prompt embeddings, scheduler replay, and
  a tiny latent-only CFG denoise loop; remaining work is decoded-video quality validation,
  quantized validation, cancellation APIs, and broader full-generation Diffusers parity. Shared
  progress callbacks were completed later in item 0014.
- Added 2026-05-27 Wan focused item: fixed the q8 prepare blocker caused by unconditional LoRA
  kwargs, prepared and smoke-tested a q8 Wan folder locally, analyzed the user's three 121-frame
  videos for motion, and split remaining q8 quality/q4 policy work into planned item 0002.
- Added 2026-05-27 Wan q8 note: a same-settings 704x384, 25-frame, 12-step comparison found q8
  visually close to BF16/source but slower in that smoke run; peak runtime memory was not captured.
- Added 2026-05-27 Bonsai planning split: ternary 2-bit is planned as a FLUX.2-compatible packed
  loader; binary 1-bit is proposed/deferred because the local MLX runtime did not support the
  required 1-bit packed affine matmul probe.
- Added 2026-05-27 Wan performance item: q8 prepared output was visually close in the short
  comparison but took 217.4s versus 95.48s for source BF16, so a dedicated timing/memory
  investigation now tracks that abnormal slowdown.
- Added 2026-06-04 TI2V-5B clean memory clarification: upstream stores FP32 transformer/VAE plus a
  BF16 text encoder, while MLX-Gen loads transformer/VAE weights at BF16 runtime precision.
  Prepared BF16 reduces storage/download size but not runtime memory; mixed q8/BF16 reduces storage
  and MLX model/allocator footprint but did not reduce full-process physical peak in the 1280x704
  clean profile.
- Added 2026-06-04 Wan memory-metric cleanup: docs now distinguish storage, Wan MLX model bytes,
  MLX active-after-generation bytes, full-process physical footprint, max RSS, and MLX allocator
  peak. Low-RAM mode now requests transformer-block cache boundaries in addition to step/decode
  cleanup.
- Added 2026-06-04 Wan memory-profile correction: TI2V-5B `~103 GiB` physical peaks are historical
  1280x704 normal-cache validation rows and are not comparable to the A14B 384px-class low-RAM
  table as model-size evidence. A14B metric JSONs are now tracked under
  `docs/assets/quantization/wan-a14b-lowram/`. Runtime cleanup was tightened with explicit CFG
  prediction materialization, VAE temporal-slice cache clearing, and indexed prepared-shard loading.
- Added 2026-06-09 Wan TI2V-5B parity follow-up: M5 Max practical clips now favor A14B at
  `480x240`, 25 steps, 101 frames, and 20 fps over TI2V-5B at `832x480` and `1280x704` for the
  starship-takeoff prompt. Planned item 0035 tracks a source-model math and behavior comparison
  against official Wan plus local Diffusers/Transformers before drawing model-quality conclusions.
- Added 2026-06-10 FLUX.2 Klein base validation follow-up: source-model base `4B/9B` now have
  cropped-starship text/edit/strict-outpaint proof and a source-only validation profile. Planned
  item 0036 keeps prepared base q8/q4 starship proof separate until those package rows are
  actually generated and reviewed.
- Added 2026-06-12 Qwen and Wan expansion follow-up: promoted Qwen structured control/inpaint
  work into planned item 0008, added Wan VACE as proposed item 0039, split LightX2V fast-video
  work into planned item 0040 for LoRA-based 4-step A14B acceleration and proposed item 0041 for
  native distilled-model loader support.
- Added 2026-06-15 opportunity refresh: updated the video-roadmap proposals to track the current
  LTX family rather than only older LTX-2.3 framing, refreshed the image-edit watchlist with
  Step1X-Edit, JoyAI, OmniGen2, and current HiDream/FLUX Kontext reality, tightened Wan VACE to
  stay VACE-scoped despite newer Wan Animate/S2V releases, and added item 0043 for native
  Z-Image inpaint.
- Added 2026-06-21 post-0.18.20 SeedVR2 hygiene: promoted item 0046 to active implementation
  because the shipped restore route already had explicit accepted proof and the audio gap was the
  next concrete delivery task; deprecated mixed-scope item 0047 because the bounded 7B-quality
  revalidation was complete; and added proposed item 0048 for the narrower question of whether
  enlarged SeedVR2 video should ever become a safe documented public profile.
- Added 2026-06-21 Boogu watch follow-up: created proposed item 0049 after a focused public-source
  audit found Boogu interesting for bilingual text rendering and unified generation/editing, but
  still too early and too custom to outrank the active Qwen, Z-Image, and Wan work.
- Added 2026-06-21 audio-copy closure: completed item 0046 after the shared post-write SeedVR2
  audio copy-through path, focused automated coverage, and the published Air France `25s–35s`
  proof bundle landed.
- Added 2026-06-12 post-0.18.17 hygiene: the release succeeded, LightX2V/Wan proof assets and
  public LoRA docs were refreshed, and planned item 0042 now tracks the GitHub Actions Node 20
  deprecation warning observed in release run `27440684820` before the Node 24 default switch.
- Added 2026-07-25 storyboard consistency follow-ups (items 0097-0100) after
  the cross-scene investigation of a host application's storyboard film
  (mountains washed out, ship identity lost, tone drifting cartoonish across
  four chained Lightning i2v scenes). Source facts verified in this repo's
  code: single-VAE-frame conditioning; negatives never encoded under
  guidance==1.0 (both A14B experts) while still recorded in metadata;
  silent 512-token truncation; diffusers-layout `last_image` bracket ~30
  lines away. Fixed-seed chain A/Bs (host side) measured a 33-token
  world anchor keeping upper-band structure at 672 vs 62 Laplacian-variance
  edge energy at the critical handoff, and a sharpest-of-last-24 handoff
  frame carrying 5x sharper conditioning (149 vs 30) into the next scene.
  Full record: the host application's backlog `proposed/storyboard_consistency_2026_07/`.
- Added 2026-07-23 i2i latency audit follow-ups (items 0093-0095) after the
  host application's image-to-image audit reconciled a reported
  minutes-per-image slowdown: the flux2 path itself was healthy (no Wan-style
  per-prompt TE reload; the Klein Qwen3 TE loads once and stays resident),
  but page-cold lazy-mmap fault-in cost ~100 s of a 165 s cold q8 run
  (0093), the MLX buffer cache grew unbounded to 32.9 GB in two Python-API
  generations (0094), and flux2's prompt_cache is written but never read
  while 4-seed host clicks re-encode the same prompt 4x (0095). Measured
  verification: 54.1 s/step at the host's real 944x1680 edit geometry with
  two rank-64 LoRAs (q8, idle machine), vs the 10.5 s/step 1024x768 no-LoRA
  baseline — LoRA wrappers add runtime matmuls per step (not load-time
  fusion), bounded 1.4-2.3x pending a clean isolation run.
- Completed 2026-06-12 GitHub Actions Node 24 migration: PR `#4` upgraded the affected actions,
  release rehearsal `27443742691` passed without the earlier Node 20 deprecation warnings, and PR
  CI run `27443720109` exposed only pre-existing repository lint drift unrelated to the migration.
- Added 2026-06-13 follow-up: release `0.18.18` still emitted one Node 20 warning from
  `softprops/action-gh-release@v2`, so item 0042 was reopened and narrowed to a final GitHub
  Release publication cleanup pass using the `gh` CLI as the reusable migration strategy.
- Completed 2026-06-14 GitHub Actions Node 24 migration follow-up: PR `#6` replaced
  `softprops/action-gh-release@v2` with a `gh release create` / `gh release upload --clobber`
  step, PR checks passed, and release rehearsal `27464789730` succeeded on the branch.
- Completed 2026-05-27 Bonsai ternary 2-bit support: `mlxgen generate` can run
  `prism-ml/bonsai-image-ternary-4B-mlx-2bit` directly, binary 1-bit now fails with an explicit
  unsupported-runtime message, and a local validation panel compares Bonsai ternary with FLUX.2
  Klein 4B q8.
- Rechecked 2026-05-27 stock MLX 0.31.2 for Bonsai binary 1-bit. `bits=1, group_size=128`
  quantization still fails while 2/3/4/5/6/8 succeed, so proposed item 0004 remains deferred and
  the Bonsai ternary release can proceed.
- Added 2026-05-30 Wan A14B priority item after confirming local T2V-A14B cache and then the full
  I2V-A14B cache. A14B is tracked separately from 5B quantization because it needs two-transformer
  boundary routing, scalar timesteps, `flow_shift=3.0`, and a Wan2.1-style VAE.
- Added 2026-05-30 ADR 0001 after the A14B route exposed a validation gap: new model routes now
  require model-backed smoke proof before support or release-readiness claims. The A14B T2V route
  has source-checkpoint MP4 smoke evidence; I2V-A14B has source-conditioned MP4 smoke evidence
  from the complete local I2V snapshot.
- Added 2026-05-30 ADR 0002 after Wan model resolution exposed silent default-config fallback risk:
  model identity, backend, architecture, task, and quantization resolution now fail closed unless a
  caller explicitly opts into fallback behavior.
- Completed 2026-05-31 Wan2.2 A14B T2V/I2V initial support. Remaining Wan work is tracked in the
  quantization, motion parity, and q8 performance items rather than in the A14B wiring item.
- Added 2026-06-02 Wan A14B boundary-memory item after a full-size I2V run appeared to stop at
  `denoise step 6/20`, which maps exactly to the high-noise/low-noise denoiser boundary for
  I2V-A14B at 20 steps.
- Added 2026-06-02 Wan T2V-A14B q8 validation: full q8 collapsed to near-black/static video, so
  Wan q8 now keeps `condition_embedder.*` and `proj_out` BF16. The rebuilt
  `models/wan2.2-t2v-a14b-diffusers-8bit` folder is about 40 GiB and passes the preserved
  384x224, 17-frame contact-sheet check, but short-run peak RSS did not improve versus BF16.
- Added 2026-06-02 Wan memory/speed follow-up: component-wise prepared-q8 loading produced a
  byte-identical sample but did not materially reduce the 19.5 GiB prepared-q8 peak RSS. The video
  conversion path now builds PIL frames one at a time to avoid full-video NumPy temporaries, which
  should matter most for 81/121-frame outputs.
- Added 2026-06-02 Wan package-level memory follow-up: RSS alone under-reported source-package
  memory pressure. MLX peak memory for the same 384x224 A14B T2V sample was 32.99 GiB from the
  upstream source package, 33.11 GiB from the BF16 prepared package, and 20.84 GiB from the mixed
  q8/BF16 prepared package. The BF16 prepared output was byte-identical to source; the mixed
  package is the first measured usage-memory reduction.
- Completed 2026-06-03 shared progress callbacks: image and video generation now use one
  lightweight `ProgressEvent`, image callers can subscribe through
  `model.callbacks.subscribe_progress(...)`, Wan still supports direct `progress_callback`, and
  CLI video progress advances by denoising step. Focused validation passed with 11 progress-related
  tests.
- Added 2026-06-04 first-class I2I mode and outpaint/reframe item after reviewing current routing
  semantics and FLUX Fill support. Public tasks should remain media-direction based, while
  latent img2img, edit-conditioned I2I, multi-reference I2I, inpainting, and outpainting become
  explicit internal modes or workflow options.
- Added 2026-06-04 I2I source aspect-ratio item after the Wan I2V canvas policy exposed the same
  geometry risk for ordinary image-to-image: explicit mismatched dimensions should be size targets
  for latent/edit/multi-reference I2I, not silent source-stretch instructions.
- Added 2026-06-03 Wan prompt-adherence parity item after source review confirmed MLX-Gen's Wan
  negative-prompt and A14B guidance defaults match official Wan recommended config semantics, while
  raw Diffusers omitted-argument defaults differ. No heavy validation was run because a long Wan
  generation was active.
- Added 2026-06-03 Wan video integrity release gate after a full-size T2V-A14B mixed q8/BF16 run
  completed after about 13h15m but encoded an all-black MP4 from non-finite decoded values. The q8
  A14B card must stay validation-sized until exact full-size integrity and quality validation passes;
  early tensor-health checks, CLI completion semantics, default video-health save validation, and
  failure manifests are now implemented.
- Ran 2026-06-04 post-release backlog hygiene after `mlx-gen` 0.18.9: promoted LoRA strictness to
  planned work because loader-level best-effort behavior conflicts with ADR 0002 and public docs,
  narrowed Wan A14B boundary-memory work to the remaining full-size I2V retry evidence, kept the
  Wan video integrity gate planned for release artifacts/full-size revalidation, and added recurrent
  backlog release-state hygiene.
- Completed 2026-06-04 taskless generation routing: `mlxgen generate` now infers common T2I/I2I/T2V/I2V
  tasks from model plus image inputs, keeps `--task` as an explicit override, rejects contradictory
  task/image shapes early, exposes public Python `resolve_task`/`infer_task`, and updates normal Wan
  docs and generated model-card usage snippets to omit unnecessary `--task`.
- Added 2026-06-04 generation capability contract item after image-edit routing review showed that
  `edit` must become an internal I2I mode, `--image-strength` must be restricted to latent img2img,
  and apps need a public capability/plan API before launching expensive generations.
- Completed 2026-06-04 generation capability contract: added typed capability descriptors,
  `GenerationPlan`, public `get_model_capabilities(...)` / `resolve_generation_plan(...)`,
  `mlxgen capabilities`, `--i2i-mode`, metadata-aware latent route replay, local-path
  `--base-model` handling, early option rejection, image edit progress labeling, docs, and
  lightweight route-plan artifacts. Focused resolver/router/progress validation passed with 86
  tests, then added metadata/base-model/mask/family-conflict coverage expanded the
  focused suite to 91 passing tests.
- Updated 2026-06-04 pre-0.18.10 backlog release state: current code has the taskless/capability
  planner in completed items 0018 and 0020, with docs now explicitly distinguishing latent
  img2img, edit/reference I2I, multi-reference I2I, `--image-strength`, and Wan video size rules.
  First-class outpaint/reframe remains planned in item 0019, and full-size Wan A14B q8 readiness
  remains gated by item 0016 rather than claimed in this release.
- Added 2026-06-04 TI2V-5B clean quantization validation: source and prepared BF16 are
  byte-identical at 1280x704, 17 frames, 20 steps with `--negative-prompt ""`; the mixed q8/BF16
  package stays visually in-family with mean frame MAE 1.66. Public docs now link the MP4s, contact
  sheet, and metrics. Residual Wan work remains full-duration validation, q4 policy, A14B/I2V
  exact-setting checks, and release-gated full-size claims.
- Completed 2026-06-04 Wan I2V source aspect-ratio preservation: image-to-video dimensions now
  resolve from the input image ratio before conditioning, metadata records requested/source/resolved
  sizes, and local TI2V-5B plus A14B proof videos confirm square source images no longer stretch
  into a requested 16:9 canvas.
- Completed 2026-06-04 I2I source aspect-ratio policy and follow-up compatibility hardening:
  ordinary latent, edit/reference, and multi-reference image-to-image now use `source-aspect` by
  default with `exact-resize` as an explicit opt-in. Base FIBO no longer exposes unvalidated I2I,
  base Qwen Image requires explicit latent `--image-strength`, and local route tests plus a real
  generated I2I matrix cover runnable FLUX.2, Qwen Edit, Qwen latent, Z-Image Turbo, and ERNIE
  packages.
- Added 2026-06-05 I2I capability validation matrix after a partial validation sheet showed that
  one Qwen edit crash proof failed visually and that several advertised model/mode pairs were not
  covered in one complete evidence table. Item 0023 now gates image edit release-readiness on a
  model, capability, source, prompt, result, and visual-status table.
- Corrected 2026-06-05 I2I validation state after manual review: completed item 0023 should not be
  cited as complete complex-edit proof because Qwen hard-landing/crash behavior was not proven and
  older rows mixed source/reference assets.
- Completed 2026-06-05 standardized I2I sequence validation in item 0025: all 30 commands ran
  successfully, but visual QA found FLUX.2 Klein q4/q8 is the only tested family that passed the
  full B/C/D/E sequence; Qwen Edit 2511 remains unreliable for complex crash composition, Qwen
  Image 2512 latent I2I lost spaceship identity at the tested strength, and FIBO Edit was still
  excluded at the time of that matrix pending planned item 0024.
- Advanced 2026-06-05 FIBO Edit repair under planned item 0024: completed item 0026 and the
  follow-up Diffusers baseline showed that FIBO Edit did not produce acceptable images in the
  current validation environment. Unified capability discovery now exposes no FIBO Edit route;
  base FIBO remains text-to-image only. Planned item 0027 tracks Diffusers parity, source-route
  visual recovery, and any future re-enablement criteria.
- Completed 2026-06-06 Qwen Image Edit 2511 parity: MLX-Gen now uses the model-config FlowMatch
  dynamic-shift scheduler contract for Qwen Image/Edit, and Qwen Image Edit 2511 source/q8/q4 pass
  the focused pencil sketch, hard-landing edit, and multi-reference composition proof profile.
- Completed 2026-06-07 SeedVR2 upscaler smoke: the cached 3B q8 route produced valid
  `640x384` and `960x576` scale-factor upscales from a `320x192` source, and a `426x256`
  target-short-edge restoration smoke. SeedVR2 now records final output dimensions and source-image
  metadata correctly, wires the CLI `--metadata` flag to JSON sidecar export, defaults to untiled
  VAE processing for image quality, and exposes `--vae-tiling` as an explicit memory-saving opt-in.
- Completed 2026-06-07 SeedVR2 official package support: `seedvr2`/`seedvr2-3b` now route to the
  official `ByteDance-Seed/SeedVR2-3B` source model, `seedvr2-7b` routes to
  `ByteDance-Seed/SeedVR2-7B`, `mlxgen prepare` can write reusable SeedVR2 q8/q4 packages, and the
  source/q8/q4 5x profiles are documented with storage, timing, memory, and contact-sheet evidence.
- Ran 2026-06-07 backlog priority refinement after the 0.18.13 release: FIBO Edit parity and
  unified validation remain planned but deferred, first-class outpaint/reframe is now the top
  image-routing priority, LoRA strictness now includes task-direction capability metadata, SeedVR2
  video restoration/upscaling was added as proposed item 0032, and T2V/I2V video LoRA was split
  into item 0033.
- Refined 2026-06-07 item 0019 after the FLUX.1 support concern: initial implementation and
  validation starts with generative reframe and canvas outpaint for FLUX.2, then Qwen Image Edit
  2511, while Z-Image/ERNIE remain lower-confidence candidates and native fill/inpaint outpaint
  waits for a proven fill/mask backend.
- Ran 2026-06-08 LoRA backlog refinement after the 0.18.14 release. Item 0007 now treats LoRA as
  a task/mode capability, requires fail-closed runtime loading, requires strict scale counts,
  blocks unsupported-family LoRA before model load, and separately gates `mlxgen prepare
  --lora-paths` for q4/q8 packages. Item 0033 remains video-only work and requires explicit Wan
  target roles plus MP4 A/B proof before each exact row is promoted.
- Added 2026-06-08 FLUX.2-dev multi-angle LoRA item 0034 after checking the downloaded
  `lovis93/Flux-2-Multi-Angles-LoRA-v2` model card and local matrix shapes. The adapter targets
  `black-forest-labs/FLUX.2-dev`, so it is not valid FLUX.2 Klein proof. Current code rejects the
  adapter for Klein and keeps first-class FLUX.2-dev support as a separate planned item.
- Updated 2026-06-11 Qwen Image Edit 2509 LoRA parity under item 0007: MLX-Gen had a real 2509
  modulation-key mapping gap for `img_mod.1` / `txt_mod.1` `default.weight` tensors, which is now
  fixed in the Qwen LoRA mapping. The exact `AbstractFramework/qwen-image-edit-2509-8bit`
  `qwen.edit` row is now validated with the stacked `lightx2v/Qwen-Image-Lightning` plus
  `dx8152/Qwen-Edit-2509-Multiple-angles` path on the proper Lightning profile (`8` steps,
  `guidance 1`).
- Updated 2026-06-11 original Qwen Image Edit LoRA follow-up under item 0007:
  `AbstractFramework/qwen-image-edit-8bit` now has an accepted exact q8 single-image edit proof
  using the local `ghibli_style_qwen_v3.safetensors` adapter. The route matches `1680/1680`
  tensors, applies `840` targets, and is now treated as validated for `qwen.edit`.
- Updated 2026-06-11 Qwen Image 2512 q8 LoRA parity under item 0007: the public
  `prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA` adapter exposed a missing
  `diffusion_model.transformer_blocks.*.img_mod.1` / `txt_mod.1` mapping family. After fixing that
  Qwen modulation-key gap, `AbstractFramework/qwen-image-2512-8bit` now has an exact validated
  `qwen.text` row with a visible pixel-art A/B proof.
- Updated 2026-06-11 base Qwen Image q8 LoRA follow-up under item 0007: the local
  `AbstractFramework/qwen-image-8bit` package is now complete, and the exact-base
  `flymy-ai/qwen-image-realism-lora` adapter loads cleanly (`480/480` matched keys, `240` targets
  applied). The later June 22 route-completion pass closed the remaining adherence gap with a
  separate exact latent proof on the same public q8 package.
- Added 2026-06-22 Qwen/LoRA completion note: item 0008 now ships the first-class Qwen route
  matrix and the production-grade Qwen route family, and item 0007 closes the remaining current
  image LoRA gaps with accepted proof rows for base Qwen latent, Qwen 2511 multi-reference,
  reframe, and outpaint, FLUX.2 Klein 9B multi-reference, FLUX.2 Klein base 4B outpaint, plus the
  earlier same-day Z-Image and ERNIE latent rows. FLUX.2 latent stayed out of the public support
  set because the observed effect was still too marginal for an honest production claim.
- Ran 2026-06-11 post-release backlog refinement: promoted item 0008 from proposed to planned
  because official Qwen control/inpaint pipelines and public control weights make structured Qwen
  control a concrete next-step inside an already-supported family, added proposed item 0039 for
  Wan VACE video editing/control, and raised SeedVR2 video restoration from a distant idea to a
  near-term follow-up because the official SeedVR2 models are published as video-to-video
  restoration checkpoints.
