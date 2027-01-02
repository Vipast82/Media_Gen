"""Which model files each tool needs, where to get them, and whether a newer copy exists.

The catalog pins the exact file each built-in workflow loads (the file name in the graph), with the Hugging Face repo
and path it comes from (taken from the model lists embedded in ComfyUI's own templates, or the model's repo page).
"Compatible update" means: the same file at the same place in the same repo, changed upstream. A model with a new
file name (a new version line) is a different model and needs its graph checked first, so it is never swapped in.

Update check: Hugging Face's file list gives each file's size and sha256. A file downloaded by the console has its
sha256 on record; others are compared by size, and "Verify" hashes them once (cached by size and modification time).
Updating downloads the new copy beside the old one and swaps it in only after its checksum matches.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import logging
import threading
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import httpx

log = logging.getLogger("media-mcp.requirements")
S = None            # server module
M = None            # models module
HF = "https://huggingface.co"

# file name -> (ComfyUI models folder, Hugging Face repo, path in the repo)
SOURCES: dict[str, tuple[str, str, str]] = {
    # SkinTokens (rig_3d_model method="skintokens", 5.47.0; MIT), Aero-Ex's ComfyUI port
    "skintokens_int8_convrot.safetensors": ("checkpoints", "Aero-Ex/ComfyUI-SkinToken",
                                            "checkpoints/skintokens_int8_convrot.safetensors"),
    # ACE-Step 1.5 XL (generate_music)
    "acestep_v1.5_xl_turbo_bf16.safetensors": ("diffusion_models", "Comfy-Org/ace_step_1.5_ComfyUI_files", "split_files/diffusion_models/acestep_v1.5_xl_turbo_bf16.safetensors"),
    "acestep_v1.5_xl_sft_bf16.safetensors": ("diffusion_models", "Comfy-Org/ace_step_1.5_ComfyUI_files", "split_files/diffusion_models/acestep_v1.5_xl_sft_bf16.safetensors"),
    "qwen_0.6b_ace15.safetensors": ("text_encoders", "Comfy-Org/ace_step_1.5_ComfyUI_files", "split_files/text_encoders/qwen_0.6b_ace15.safetensors"),
    "qwen_4b_ace15.safetensors": ("text_encoders", "Comfy-Org/ace_step_1.5_ComfyUI_files", "split_files/text_encoders/qwen_4b_ace15.safetensors"),
    "ace_1.5_vae.safetensors": ("vae", "Comfy-Org/ace_step_1.5_ComfyUI_files", "split_files/vae/ace_1.5_vae.safetensors"),
    # Stable Audio 3 (generate_bgm, generate_sfx)
    "stable_audio_3_medium.safetensors": ("checkpoints", "Comfy-Org/stable-audio-3", "checkpoints/stable_audio_3_medium.safetensors"),
    "stable_audio_3_medium_base.safetensors": ("checkpoints", "Comfy-Org/stable-audio-3", "checkpoints/stable_audio_3_medium_base.safetensors"),
    "stable_audio_3_small_sfx.safetensors": ("checkpoints", "Comfy-Org/stable-audio-3", "checkpoints/stable_audio_3_small_sfx.safetensors"),
    "t5gemma_b_b_ul2.safetensors": ("text_encoders", "Comfy-Org/stable-audio-3", "text_encoders/t5gemma_b_b_ul2.safetensors"),
    "qwen3.5_2b_bf16.safetensors": ("text_encoders", "Comfy-Org/Qwen3.5", "text_encoders/qwen3.5_2b_bf16.safetensors"),
    # FLUX 3 Klein (generate_image, edit_image, scene pictures)
    "flux3-image-klein-int8-convrot.safetensors": ("diffusion_models", "black-forest-labs/flux-3-image-klein-comfy", "diffusion_models/flux3-image-klein-int8-convrot.safetensors"),
    "qwen3vl_4b_int8_convrot.safetensors": ("text_encoders", "black-forest-labs/flux-3-image-klein-comfy", "text_encoders/qwen3vl_4b_int8_convrot.safetensors"),
    "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors": ("text_encoders", "black-forest-labs/flux-3-image-klein-comfy", "text_encoders/qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors"),
    "flux2-vae.safetensors": ("vae", "black-forest-labs/flux-3-image-klein-comfy", "vae/flux2-vae.safetensors"),
    # Krea 2 Turbo (generate_image model krea, style reference)
    "krea2_turbo_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/Krea-2", "diffusion_models/krea2_turbo_int8_convrot.safetensors"),
    "qwen3vl_4b_fp8_scaled.safetensors": ("text_encoders", "Comfy-Org/Krea-2", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors"),
    "qwen_image_vae.safetensors": ("vae", "Comfy-Org/Krea-2", "vae/qwen_image_vae.safetensors"),
    "krea2_darkbrush.safetensors": ("loras", "Comfy-Org/Krea-2", "loras/krea2_darkbrush.safetensors"),
    "krea2_style_reference.safetensors": ("loras", "Comfy-Org/Krea-2", "loras/krea2_style_reference.safetensors"),
    # BiRefNet, SeedVR2, FILM
    "seedvr2_7b_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_int8_convrot.safetensors"),
    "seedvr2_3b_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/SeedVR2", "diffusion_models/seedvr2_3b_int8_convrot.safetensors"),
    "seedvr2_ema_vae_fp16.safetensors": ("vae", "Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors"),
    "relayvsr_x2_lightx2v_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/RelayVSR", "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors"),
    "relayvsr_flash_vae_x2_fp32.safetensors": ("vae", "Comfy-Org/RelayVSR", "vae/relayvsr_flash_vae_x2_fp32.safetensors"),
    "relayvsr_x4_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/RelayVSR", "diffusion_models/relayvsr_x4_int8_convrot.safetensors"),
    "relayvsr_flash_vae_x4_fp32.safetensors": ("vae", "Comfy-Org/RelayVSR", "vae/relayvsr_flash_vae_x4_fp32.safetensors"),
    "film_net_fp16.safetensors": ("frame_interpolation", "Comfy-Org/frame_interpolation", "frame_interpolation/film_net_fp16.safetensors"),
    # LTX-2.5 (video), LTX-2.3 (video, lip-sync)
    "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors": ("diffusion_models", "Lightricks/LTX-2.5", "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
    "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors": ("text_encoders", "Lightricks/LTX-2.5", "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"),
    "ltx-2.5-video-vae-bf16.safetensors": ("vae", "Lightricks/LTX-2.5", "vae/ltx-2.5-video-vae-bf16.safetensors"),
    "ltx-2.5-audio-vae-bf16.safetensors": ("vae", "Lightricks/LTX-2.5", "vae/ltx-2.5-audio-vae-bf16.safetensors"),
    "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors": ("latent_upscale_models", "Lightricks/LTX-2.5", "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
    "ltx-2.3-22b-dev-fp8.safetensors": ("checkpoints", "Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-dev-fp8.safetensors"),
    "gemma_3_12B_it_fp4_mixed.safetensors": ("text_encoders", "Comfy-Org/ltx-2", "split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors"),
    "ltx-2.3-spatial-upscaler-x2-1.1.safetensors": ("latent_upscale_models", "Lightricks/LTX-2.3", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
    "gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors": ("loras", "Comfy-Org/ltx-2", "split_files/loras/gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors"),
    "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors": ("loras", "Comfy-Org/ltx-2.3", "split_files/loras/ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"),
    # 3D (mesh3d.py): the files and their alternatives
    "trellis_2_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors"),
    "trellis_2_bf16.safetensors": ("diffusion_models", "Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_bf16.safetensors"),
    "trellis_2_shape_vae_bf16.safetensors": ("vae", "Comfy-Org/TRELLIS.2", "vae/trellis_2_shape_vae_bf16.safetensors"),
    "trellis_2_texture_vae_bf16.safetensors": ("vae", "Comfy-Org/TRELLIS.2", "vae/trellis_2_texture_vae_bf16.safetensors"),
    "dino_v3_vit_l.safetensors": ("clip_vision", "Comfy-Org/TRELLIS.2", "clip_vision/dino_v3_vit_l.safetensors"),
    "dino_v3_L_naf_fp32.safetensors": ("clip_vision", "Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors"),
    "pixal3d_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/Pixal3D", "diffusion_models/pixal3d_int8_convrot.safetensors"),
    "pixal3d_bf16.safetensors": ("diffusion_models", "Comfy-Org/Pixal3D", "diffusion_models/pixal3d_bf16.safetensors"),
    "pixal3d_multiview_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors"),
    "pixal3d_multiview_bf16.safetensors": ("diffusion_models", "Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_bf16.safetensors"),
    "moge_2_vitl_normal_fp16.safetensors": ("geometry_estimation", "Comfy-Org/MoGe", "geometry_estimation/moge_2_vitl_normal_fp16.safetensors"),
    "hi3d_v1.safetensors": ("checkpoints", "Aero-Ex/ComfyUI-Hi3D", "checkpoints/hi3d_v1.safetensors"),
    "hi3d_v1_int8.safetensors": ("checkpoints", "Aero-Ex/ComfyUI-Hi3D", "checkpoints/hi3d_v1_int8.safetensors"),
    "dinov2-large.safetensors": ("clip_vision", "Aero-Ex/ComfyUI-Hi3D", "clip_vision/dinov2-large.safetensors"),
    "clip-vit-large-patch14.safetensors": ("clip_vision", "Aero-Ex/ComfyUI-Hi3D", "clip_vision/clip-vit-large-patch14.safetensors"),
    # support files the private engines find by name (Chroma, Anima, Wan)
    "t5xxl_fp8_e4m3fn_scaled.safetensors": ("text_encoders", "comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors"),
    "ae.safetensors": ("vae", "Comfy-Org/Lumina-Image-2", "split_files/vae/ae.safetensors"),
    "qwen_3_06b_base.safetensors": ("text_encoders", "circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"),
    "umt5_xxl_fp8_e4m3fn_scaled.safetensors": ("text_encoders", "Comfy-Org/Wan-2.2", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    # Qwen-Image-Edit 2511 + Multiple-Angles LoRA (create_character_sheet; all Apache-2.0)
    "qwen_image_edit_2511_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/Qwen-Image-Edit", "split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors"),
    "qwen_2.5_vl_7b_fp8_scaled.safetensors": ("text_encoders", "Comfy-Org/Hunyuan-Video-1.5", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"),
    "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors": ("loras", "lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
    "qwen-image-edit-2511-multiple-angles-lora.safetensors": ("loras", "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA", "qwen-image-edit-2511-multiple-angles-lora.safetensors"),
    "wan_2.1_vae.safetensors": ("vae", "Comfy-Org/Wan-2.2", "split_files/vae/wan_2.1_vae.safetensors"),
    # UltraTex (generate_3d_model texture_model="ultratex", optional). FLUX Non-Commercial License: personal libraries only
    "flux-2-klein-base-9b_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/UltraTex", "diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors"),
    "flux-2-klein-base-9b_bf16.safetensors": ("diffusion_models", "Comfy-Org/UltraTex", "diffusion_models/flux-2-klein-base-9b_bf16.safetensors"),
    "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors": ("loras", "Comfy-Org/UltraTex", "loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"),
    "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors": ("loras", "Comfy-Org/UltraTex", "loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors"),
    "flux-2-klein-9b_empty_prompt.safetensors": ("embeddings", "Comfy-Org/UltraTex", "embeddings/flux-2-klein-9b_empty_prompt.safetensors"),
    # Comfy Tatami (5.64.0): learned PBR maps for generate_texture. Apache-2.0; paths read from the repo's file list
    "qwen_image_edit_2509_int8_convrot.safetensors": ("diffusion_models", "Comfy-Org/Comfy-Tatami", "diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors"),
    "comfy_tatami_ao.safetensors": ("loras", "Comfy-Org/Comfy-Tatami", "loras/comfy_tatami_ao.safetensors"),
    "comfy_tatami_basecolor.safetensors": ("loras", "Comfy-Org/Comfy-Tatami", "loras/comfy_tatami_basecolor.safetensors"),
    "comfy_tatami_height.safetensors": ("loras", "Comfy-Org/Comfy-Tatami", "loras/comfy_tatami_height.safetensors"),
    "comfy_tatami_normal.safetensors": ("loras", "Comfy-Org/Comfy-Tatami", "loras/comfy_tatami_normal.safetensors"),
    "comfy_tatami_roughness.safetensors": ("loras", "Comfy-Org/Comfy-Tatami", "loras/comfy_tatami_roughness.safetensors"),
    "marigold_v2_albedo_conditioning.safetensors": ("embeddings", "Comfy-Org/Comfy-Tatami", "embeddings/marigold_v2_albedo_conditioning.safetensors"),
    "marigold_v2_depth_conditioning.safetensors": ("embeddings", "Comfy-Org/Comfy-Tatami", "embeddings/marigold_v2_depth_conditioning.safetensors"),
    "marigold_v2_normals_conditioning.safetensors": ("embeddings", "Comfy-Org/Comfy-Tatami", "embeddings/marigold_v2_normals_conditioning.safetensors"),
    "marigold_v2_albedo_vae.safetensors": ("vae", "Comfy-Org/Comfy-Tatami", "vae/marigold_v2_albedo_vae.safetensors"),
    "marigold_v2_depth_log_stage2_vae.safetensors": ("vae", "Comfy-Org/Comfy-Tatami", "vae/marigold_v2_depth_log_stage2_vae.safetensors"),
    "marigold_v2_normals_vae.safetensors": ("vae", "Comfy-Org/Comfy-Tatami", "vae/marigold_v2_normals_vae.safetensors"),
    "ultratex_flux2_vae_fp32.safetensors": ("vae", "Comfy-Org/UltraTex", "vae/ultratex_flux2_vae_fp32.safetensors"),
}

# the file sets of the built-in engines
SETS = {
    "skintokens": ["skintokens_int8_convrot.safetensors"],
    "klein": ["flux3-image-klein-int8-convrot.safetensors", "qwen3vl_4b_int8_convrot.safetensors",
              "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors", "flux2-vae.safetensors"],
    "krea": ["krea2_turbo_int8_convrot.safetensors", "qwen3vl_4b_fp8_scaled.safetensors", "qwen_image_vae.safetensors",
             "krea2_darkbrush.safetensors"],
    "krea_style": ["krea2_turbo_int8_convrot.safetensors", "qwen3vl_4b_fp8_scaled.safetensors", "qwen_image_vae.safetensors",
                   "krea2_style_reference.safetensors"],
    "birefnet": ["birefnet_v2_dis5k_bf16.safetensors"],        # 5.49: v2 only (v1 retired; the Models page lists it as unused)
    "seedvr2_7b": ["seedvr2_7b_int8_convrot.safetensors", "seedvr2_ema_vae_fp16.safetensors"],
    "seedvr2_3b": ["seedvr2_3b_int8_convrot.safetensors", "seedvr2_ema_vae_fp16.safetensors"],
    "relayvsr_x2": ["relayvsr_x2_lightx2v_int8_convrot.safetensors", "relayvsr_flash_vae_x2_fp32.safetensors"],
    "relayvsr_x4": ["relayvsr_x4_int8_convrot.safetensors", "relayvsr_flash_vae_x4_fp32.safetensors"],
    "film": ["film_net_fp16.safetensors"],
    "ace_fast": ["acestep_v1.5_xl_turbo_bf16.safetensors", "qwen_0.6b_ace15.safetensors", "qwen_4b_ace15.safetensors",
                 "ace_1.5_vae.safetensors"],
    "ace_high": ["acestep_v1.5_xl_sft_bf16.safetensors", "qwen_0.6b_ace15.safetensors", "qwen_4b_ace15.safetensors",
                 "ace_1.5_vae.safetensors"],
    "sa3_medium": ["stable_audio_3_medium.safetensors", "t5gemma_b_b_ul2.safetensors", "qwen3.5_2b_bf16.safetensors"],
    "sa3_base": ["stable_audio_3_medium_base.safetensors", "t5gemma_b_b_ul2.safetensors", "qwen3.5_2b_bf16.safetensors"],
    "sa3_small": ["stable_audio_3_small_sfx.safetensors", "t5gemma_b_b_ul2.safetensors", "qwen3.5_2b_bf16.safetensors"],
    "ltx25": ["ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
              "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "ltx-2.5-video-vae-bf16.safetensors",
              "ltx-2.5-audio-vae-bf16.safetensors", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"],
    "ultratex": ["flux-2-klein-base-9b_int8_convrot.safetensors", "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors",
                 "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors",
                 "flux-2-klein-9b_empty_prompt.safetensors", "ultratex_flux2_vae_fp32.safetensors"],
    "tatami": ["qwen_image_edit_2509_int8_convrot.safetensors"]
              + [f"comfy_tatami_{m}.safetensors" for m in ("ao", "basecolor", "height", "normal", "roughness")]
              + [f"marigold_v2_{m}_conditioning.safetensors" for m in ("albedo", "depth", "normals")]
              + [f"marigold_v2_{m}_vae.safetensors" for m in ("albedo", "depth_log_stage2", "normals")],
    "qwen_angles": ["qwen_image_edit_2511_int8_convrot.safetensors", "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                    "qwen_image_vae.safetensors", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
                    "qwen-image-edit-2511-multiple-angles-lora.safetensors"],
    "ltx23": ["ltx-2.3-22b-dev-fp8.safetensors", "gemma_3_12B_it_fp4_mixed.safetensors",
              "ltx-2.3-spatial-upscaler-x2-1.1.safetensors", "gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors",
              "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"],
}
SET_LABELS = {"skintokens": "SkinTokens (rigging, 0.7 GB)", "klein": "FLUX 3 Klein", "krea": "Krea 2 Turbo", "krea_style": "Krea 2 style reference", "birefnet": "BiRefNet",
              "seedvr2_7b": "SeedVR2 7B", "seedvr2_3b": "SeedVR2 3B", "relayvsr_x2": "RelayVSR 2x", "relayvsr_x4": "RelayVSR 4x", "film": "FILM", "ace_fast": "ACE-Step 1.5 XL Turbo",
              "ace_high": "ACE-Step 1.5 XL (high quality)", "sa3_medium": "Stable Audio 3 Medium", "sa3_base": "Stable Audio 3 Medium Base (quality)",
              "sa3_small": "Stable Audio 3 Small SFX", "ltx25": "LTX-2.5", "ltx23": "LTX-2.3 (lip-sync)",
              "qwen_angles": "Qwen-Image-Edit 2511 + Multiple-Angles LoRA", "ultratex": "UltraTex (FLUX.2 Klein base 9B, non-commercial)",
              "tatami": "Comfy Tatami (learned PBR maps, 30 GB)"}
VOICE_NOTE = "Voice models (VoxCPM2, Breeze, Whisper) download by themselves the first time they are used."
NO_FILES = {"make_graphic", "edit_video", "add_captions", "reformat_video", "check_text", "stitch_videos",
            "add_audio_to_video", "media_check_job", "media_list_jobs", "media_cancel_job", "list_voices"}


def _b(args: dict, key: str) -> bool:
    v = args.get(key)
    return v is True or str(v).lower() in ("true", "1", "yes", "on")


def needs(tool: str, args: dict) -> Optional[dict]:
    """{required: [set names], optional: [set names], notes: [..]} for a tool and its current settings; None when
    the tool needs no model files this catalog knows (its own node packs fetch theirs, or it runs without models)."""
    a = args or {}
    req: list[str] = []
    opt: list[str] = []
    notes: list[str] = []
    nodes: list[str] = []
    packs: list[str] = []
    if tool == "generate_image":
        m = a.get("model")
        req.append("krea_style" if a.get("style_reference") else "krea" if m == "krea" else
                   "qwen21_turbo" if m == "qwen" else "qwen21" if m == "qwen_hq" else
                   "ideogram46" if m == "ideogram" else "klein")
        if _b(a, "transparent_background"):
            req.append("birefnet")
    elif tool in ("edit_image", "relight_image"):
        m = a.get("model")
        req.append("qwen21_turbo" if m == "qwen" else "qwen21" if m == "qwen_hq" else
                   "ideogram46" if m == "ideogram" else "klein")
    elif tool == "remove_background":
        req.append("rmbg3" if a.get("engine") == "rmbg3" else "birefnet")
    elif tool == "remove_video_background":
        req.append("birefnet")
    elif tool == "split_image_layers":
        req.append("qwen_layered")
    elif tool == "segment_image":
        eng = a.get("engine") or "auto"
        if eng == "auto":
            eng = S.pref("segment_engine", "wevisone") if S is not None and hasattr(S, "pref") else "wevisone"
        req.append("sam3" if eng == "sam3" else "wevisone")
        notes.append("WeVisOne-VL needs ComfyUI 0.49 or newer.")
    elif tool == "remove_object_from_video":
        req.append("obscura")
        notes.append("Object removal runs on LTX-2.3 with the Obscura Remova IC-LoRA (from Civitai); it needs ComfyUI 0.49.")
    elif tool == "upscale_image":
        req.append("seedvr2_3b" if a.get("model") == "3b" else "seedvr2_7b")
    elif tool == "interpolate_video":
        req.append("film")
    elif tool == "retake_video":
        req.append("retake")
        packs += _pack_missing(["JoyLTX_Retake"])
    elif tool == "generate_music":
        eng = a.get("engine") or "ace"
        if eng == "ace_flash":
            req.append("ace_flash")
            notes.append("ACE-Music V1 Flash needs ComfyUI 0.49 or newer.")
        elif eng == "minimax":
            req.append("minimax_music3")
        elif eng == "yue2":
            req.append("yue2_cover" if a.get("cover_of") else "yue2")
        else:
            req.append("ace_high" if a.get("quality") == "high" else "ace_fast")
    elif tool == "generate_bgm":
        req.append({"small": "sa3_small", "medium_base": "sa3_base"}.get(
            a.get("model") or ("medium_base" if a.get("quality") == "high" else None), "sa3_medium"))
    elif tool == "generate_sfx":
        req.append("sa3_small" if (a.get("model") or getattr(S, "SFX_DEFAULT_MODEL", "medium")) == "small" else "sa3_medium")
    elif tool == "generate_video":
        eng = a.get("engine") or "auto"
        if eng == "longcat":
            req.append("longcat")
            packs += _pack_missing(["LongCatAvatarVideo", "LongCatAvatarAudioEncode"])
        elif eng == "infinitetalk":
            req.append("infinitetalk")
        elif a.get("audio") or eng == "ltx2.3":
            req.append("ltx23")
        else:
            req.append("ltx25")
            if a.get("image"):
                opt.append("ltx25_dfr")
                notes.append("At the best level, image to video runs LTX-2.5 DFR when its IC-LoRA and latent upscalers "
                             "are installed (the IC-LoRA is gated: accept its licence on Hugging Face first).")
            if eng == "auto":
                opt.append("ltx23")
                notes.append("LTX-2.3 is only needed for lip-sync (a picture with a song or voice).")
    elif tool in ("create_music_video", "create_parody_music_video"):
        req += ["klein", "ltx23"]
        opt.append("ltx25")
        notes.append("LTX-2.5 renders the b-roll shots when it is installed (LTX-2.3 otherwise).")
    elif tool == "create_presenter_video":
        req += ["klein", "ltx23"]                    # Klein: the lip-sync step's keyframe of the host
        opt.append("sa3_medium")
    elif tool == "create_short_film":
        req += ["klein", "ltx23", "sa3_medium"]      # sound effects use the SFX default (Medium) when installed
        opt.append("ltx25")
    elif tool == "create_explainer_video":
        req.append("klein")
        opt.append("sa3_medium")
    elif tool == "create_tutorial_video":
        opt.append("sa3_medium")
    elif tool == "generate_texture":
        req.append("klein")
        (req if a.get("maps") == "learned" else opt).append("tatami")
    elif tool == "generate_icon_set":
        req.append("klein")
        if a.get("transparent", True) is not False and str(a.get("transparent", "true")).lower() not in ("false", "0", "no", "off"):
            req.append("birefnet")
    elif tool == "generate_sprite_sheet":
        req += ["klein", "birefnet"]
    elif tool == "create_character_sheet":
        eng = a.get("engine") or "auto"
        if eng == "qwen":
            req.append("qwen_angles")
        else:
            req.append("klein")
            if eng == "auto":
                opt.append("qwen_angles")
                notes.append("Qwen-Image-Edit 2511 with the Multiple-Angles LoRA (about 31 GB) turns characters more "
                             "reliably; it is used by itself once installed.")
    elif tool == "upscale_video":
        eng = a.get("engine") or "auto"
        try:
            ckpt = int(a.get("ckpt") or 0) or (4 if (a.get("target") == "2160p" or str(a.get("scale")) == "4") else 2)
        except (TypeError, ValueError):
            ckpt = 2
        rv = f"relayvsr_x{4 if ckpt == 4 else 2}"
        if eng == "relayvsr":
            req.append(rv)
            nodes += _relayvsr_nodes()
        elif eng == "seedvr2":
            req.append("seedvr2_3b")
        else:
            req.append("seedvr2_3b")
            opt.append(rv)
            notes.append("RelayVSR (one step, much quicker; needs a ComfyUI newer than 0.42) is used by itself once its "
                         "files are installed and ComfyUI has its nodes.")
    elif tool == "create_3d_print":
        if a.get("kind") != "shape" and not a.get("design"):
            opt.append("klein")
            notes.append("Signs, tags and other exact shapes need only the prompt LLM. A figure is drawn with FLUX Klein and "
                         "built with generate_3d_model: see that tool for its files. The slicer service (optional) adds the "
                         "printer's settings and a test slice.")
    elif tool == "create_3d_assembly":
        req.append("klein")
        segp = _pack_missing(["GeomPackLoadMeshPath", "P3SAMSegmentMesh", "XPartGenerateParts"])
        if segp:
            notes.append("Part segmentation (Hunyuan3D-Part: P3-SAM + X-Part) is not installed: parts are cut out by "
                         "their place instead (open underneath). comfyui/addons/install.sh installs it; its models "
                         "download on the first run.")
        opt.append("wevisone")
        notes.append("Needs the prompt LLM (planning, front check, joint review) and the rig service (Blender assembly); "
                     "hidden parts use FLUX Klein and generate_3d_model. With WeVisOne-VL (optional, ComfyUI 0.49) "
                     "parts segmentation misses are looked for by name before they are cut by their place.")
    elif tool == "rig_3d_model" and a.get("method") == "skintokens":
        req.append("skintokens")
        packs += _pack_missing(["SkinTokensModelLoader", "SkinTokensGenerator"])
        notes.append("SkinTokens (VAST, MIT) rigs on the GPU in ComfyUI; Blender in the rig service then makes it "
                     "game-ready.")
    elif tool == "animate_3d_model":
        if not a.get("video"):
            req.append("ltx25")
        notes.append("Puppeteer's own models (about 9.5 GB) live in the puppet service and download on its first job.")
    elif tool == "dub_video":
        notes.append("The stem split that removes the old voice uses the singer service when it is set up; otherwise "
                     "the original sound is turned down under the new voice.")
        if _b(a, "lip_sync"):
            req.append("infinitetalk")
    elif tool in ("generate_speech", "generate_dialogue") and (a.get("engine") or "voxcpm") in ("ming", "drama"):
        eng = a.get("engine")
        if eng == "ming":
            req.append("ming3_hq" if a.get("quality") == "high" else "ming3")
            packs += _pack_missing(["MingTTS", "MingReferenceVoice"])
        else:
            req.append("drama3")
            packs += _pack_missing(["Drama3Loader", "Drama3Generate", "Qwen3ASRTranscribe"])
            notes.append("Drama 3 keeps its 35B experts in system RAM (about 36 GB) and speaks slower than real time "
                         "on a 16 GB card.")
    elif tool == "generate_dance_video":
        # 5.65.1: music alone copies an LTX reference dance too; Wan Dancer only when it is asked for
        req.append("scail2" if a.get("copier") == "scail2" else
                   "wan_dancer" if a.get("engine") == "dancer" and not a.get("dance_video") else "wan_animate2")
        req.append("klein")
        notes.append("FLUX 3 Klein extends the photo to the video's shape; FILM smooths the copied dance to 32 fps.")
    elif tool == "generate_singing_video":
        req.append("wan_s2v")
        req.append("klein")
    elif tool == "create_clone_music_video":
        req += ["infinitetalk", "wan_s2v", "klein"]
        req.append("wan_dancer" if a.get("dance_engine") == "dancer" and not a.get("dance_video") else "wan_animate2")
    elif tool == "generate_foley":
        req.append("hvfoley")
        packs += _pack_missing(["HunyuanFoleySampler"])
        notes.append("Its SigLIP2 and CLAP encoders (about 1.5 GB) download into the Hugging Face cache on the first run.")
    elif tool == "paint_image":
        req.append("klein")
    elif tool == "image_to_svg":
        if _b(a, "remove_background"):
            req.append("birefnet")
        else:
            return None
    elif tool == "create_podcast":
        if a.get("music", True) is not False and str(a.get("music", "true")).lower() not in ("false", "0", "no", "off"):
            opt.append("sa3_medium")
            notes.append("Stable Audio 3 Medium makes the intro and outro music; without it the episode has none.")
    elif tool == "create_comic":
        req.append("klein")
        opt.append("sa3_medium")                     # sound effects and music of the motion comic
    else:
        return None
    if (tool.startswith("create_") and tool != "create_character_sheet") or tool in ("generate_speech", "generate_dialogue", "dub_video"):
        notes.append(VOICE_NOTE)
    return {"required": req, "optional": [o for o in opt if o not in req], "notes": notes, "nodes": nodes,
            "pack_nodes": packs}


_PACK_CACHE: dict = {}


def _pack_missing(names: list[str]) -> list[str]:
    """Which of a node pack's classes this ComfyUI lacks (cached a minute). Empty when ComfyUI isn't answering, so a
    starting ComfyUI never makes an installed pack look missing."""
    import time as _t
    key = tuple(names)
    hit = _PACK_CACHE.get(key)
    if hit and _t.monotonic() - hit[0] < 60:
        return list(hit[1])
    if S is None:
        return []
    out = []
    try:
        import httpx
        with httpx.Client(base_url=S.COMFY_URL, timeout=8) as c:
            for cls in names:
                r = c.get(f"/object_info/{cls}")
                if r.status_code != 200 or cls not in (r.json() or {}):
                    out.append(cls)
    except Exception:  # noqa: BLE001
        return []
    _PACK_CACHE[key] = (_t.monotonic(), out)
    return out


def _comfy_up() -> bool:
    if S is None:
        return False
    try:
        import httpx
        return httpx.get(f"{S.COMFY_URL}/system_stats", timeout=4).status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _relayvsr_nodes() -> list[str]:
    ga = __import__("sys").modules.get("gameassets")
    try:
        return ga.relayvsr_missing_nodes() if ga else []
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------- what is installed, downloading, newer

def _installed(folders: set) -> dict:
    """folder -> {file name: listed path} as ComfyUI sees them (falls back to the mounted models folder)."""
    out = {}
    for f in folders:
        names = S._available_models(f) if S else []
        if not names and M and M.available():
            d = M.MODELS_DIR / f
            names = [str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()] if d.is_dir() else []
        out[f] = {Path(n).name: n for n in names}
    return out


def _downloads() -> dict:
    """file dest -> newest download record."""
    out = {}
    for it in reversed(M.list_downloads() if M else []):
        out[it["dest"]] = it
    return out


_REMOTE: dict = {}            # repo -> (time, {path: {size, sha256}} or error text)
_REMOTE_TTL = 6 * 3600


def remote_files(repo: str, refresh: bool = False) -> dict:
    """Size and sha256 of every file in a Hugging Face repo (one API call, cached for 6 hours)."""
    hit = _REMOTE.get(repo)
    if hit and not refresh and time.time() - hit[0] < _REMOTE_TTL:
        if isinstance(hit[1], str):
            raise RuntimeError(hit[1])
        return hit[1]
    try:
        files: dict = {}
        url = f"{HF}/api/models/{repo}/tree/main?recursive=true"
        with httpx.Client(headers=M._hf_headers() if M else {}, timeout=30, follow_redirects=True) as c:
            for _ in range(20):                 # renamed repos redirect; long listings come in pages
                r = c.get(url)
                if r.status_code in (401, 403):
                    raise RuntimeError(f"no access to {repo} (accept its licence on Hugging Face and add a token under Tokens)")
                if r.status_code != 200:
                    raise RuntimeError(f"Hugging Face answered HTTP {r.status_code} for {repo}")
                files.update({f["path"]: {"size": f.get("size"), "sha256": ((f.get("lfs") or {}).get("oid") or "").lower() or None}
                              for f in r.json() if f.get("type") == "file"})
                nxt = r.links.get("next", {}).get("url")
                if not nxt:
                    break
                url = nxt
    except httpx.HTTPError as exc:
        _REMOTE[repo] = (time.time() - _REMOTE_TTL + 300, f"couldn't reach Hugging Face ({type(exc).__name__})")
        raise RuntimeError(_REMOTE[repo][1])
    except RuntimeError as exc:
        _REMOTE[repo] = (time.time(), str(exc))
        raise
    _REMOTE[repo] = (time.time(), files)
    return files


def file_url(name: str) -> str:
    """The download link of a catalog file. A source whose "repo" is a full https:// link (a Civitai download, 5.49)
    is used as it is."""
    folder, repo, path = SOURCES[name]
    if repo.startswith("https://"):
        return repo
    return f"{HF}/{repo}/resolve/main/{quote(path)}"


def _remote_info(repo: str, path: str) -> dict:
    """Size and sha256 of a Hugging Face file ({} for a direct link or when Hugging Face can't be reached)."""
    if repo.startswith("https://"):
        return {}
    try:
        return remote_files(repo).get(path) or {}
    except RuntimeError:
        return {}


def queue_download(name: str, replace: bool = False) -> dict:
    """Queue a catalog file with the size and sha256 from Hugging Face's file list (checked after the download)."""
    folder, repo, path = SOURCES[name]
    info = _remote_info(repo, path)
    return M.add_download(file_url(name), folder, name, sha256=info.get("sha256"), size=info.get("size"), replace=replace)


def _entry(name: str, inst: dict, dls: dict) -> dict:
    folder, repo, path = SOURCES[name]
    listed = inst.get(folder, {}).get(name)
    dest = f"{folder}/{name}"
    dl = dls.get(dest)
    e = {"file": name, "folder": folder, "repo": repo, "installed": bool(listed), "url": file_url(name)}
    e["size"] = _remote_info(repo, path).get("size")
    if dl and dl["status"] in ("queued", "downloading", "checking", "failed", "cancelled"):
        e["download"] = {k: dl.get(k) for k in ("id", "status", "done", "size", "speed", "error")}
        e["download"]["replacing"] = bool(dl.get("replace"))
    upd = (_UPDATES.get("files") or {}).get(dest)
    active = (e.get("download") or {}).get("status") in ("queued", "downloading", "checking")
    if listed and upd and upd.get("state") == "update" and not active:
        e["update"] = True
    return e


def status(tool: str, args: dict) -> dict:
    """What the console's form shows above a tool: ready, missing files with sizes, running downloads, updates."""
    if tool == "generate_3d_model" and "mesh3d" in __import__("sys").modules:
        return _status_3d(args)
    if tool in PRIVATE_TOOLS and "private" in __import__("sys").modules:
        return _status_private(tool, args)
    n = needs(tool, args)
    if n is None:
        return {"known": False}
    names_req = list(dict.fromkeys(f for s in n["required"] for f in SETS[s]))
    names_opt = [f for f in dict.fromkeys(f for s in n["optional"] for f in SETS[s]) if f not in names_req]
    inst = _installed({SOURCES[f][0] for f in names_req + names_opt})
    dls = _downloads()
    req = [_entry(f, inst, dls) for f in names_req]
    opt = [_entry(f, inst, dls) for f in names_opt]
    core = n.get("nodes") or []
    packs = n.get("pack_nodes") or []
    extra = ["Update ComfyUI: this version has no " + ", ".join(core) + " nodes (check Health > Graph check after "
             "updating)."] if core else []
    if packs:
        extra.append("Install the add-on node packs (comfyui/addons/install.sh, see the add-ons README) and restart "
                     "ComfyUI: it has no " + ", ".join(packs) + " node yet.")
    return _summary(req, opt, n["notes"], [SET_LABELS[s] for s in n["required"]], [SET_LABELS[s] for s in n["optional"]],
                    nodes=core + packs, extra_notes=extra)


def _summary(req, opt, notes, labels, opt_labels, nodes=None, extra_notes=None) -> dict:
    missing = [e for e in req if not e["installed"]]
    return {
        "known": True, "ready": not missing and not nodes, "uses": labels, "optional_uses": opt_labels,
        "files": req, "optional": opt, "missing_nodes": nodes or [],
        "download_bytes": sum(e.get("size") or 0 for e in missing if not e.get("download")),
        "optional_bytes": sum(e.get("size") or 0 for e in opt if not e["installed"] and not e.get("download")),
        "downloading": any((e.get("download") or {}).get("status") in ("queued", "downloading", "checking")
                           for e in req + opt),
        "updates": [e["file"] for e in req + opt if e.get("update")],
        "notes": list(notes) + list(extra_notes or []),
    }


def _d3d_entries(m3, detail: str, dls: dict) -> list[dict]:
    """The Direct3D-V3 model folder's files as requirement rows (they sit in subfolders, so they are queued by URL)."""
    out = []
    for f in m3.d3d_files(detail):
        rel = f["path"][len(m3.D3D_DIR) + 1:]
        repo, path, size_gb, _ = m3.D3D_FILES[rel]
        try:
            size = (remote_files(repo).get(path) or {}).get("size")
        except RuntimeError:
            size = None
        e = {"file": f["file"], "folder": f["folder"], "installed": f["installed"], "url": f["url"], "repo": repo,
             "size": size or (int(size_gb * 1e9) or None), "role": "direct3d", "gated": f["gated"]}
        dl = dls.get(f["path"])
        if dl and dl["status"] in ("queued", "downloading", "checking", "failed", "cancelled"):
            e["download"] = {k: dl.get(k) for k in ("id", "status", "done", "size", "speed", "error")}
        out.append(e)
    return out


def _status_3d(args: dict) -> dict:
    m3 = __import__("sys").modules["mesh3d"]
    model = args.get("model") if args.get("model") in ("trellis2", "pixal3d") else "trellis2"
    multi = bool(args.get("sheet") or args.get("views"))
    sf = str(args.get("shape_from") or "auto")
    anchor = multi and sf != "views" and not (sf == "auto" and str(args.get("object") or "").strip())
    if anchor:                                        # a character from a sheet: one anchor drawing, one-picture model
        model = args.get("anchor_model") if args.get("anchor_model") in ("trellis2", "pixal3d") else "trellis2"
        multi = False
    elif multi:                                       # several views: Pixal3D's multi-view model
        model = "pixal3d_mv"
    faces = args.get("game_faces")
    texture = (faces is None or str(faces) not in ("0", "")) and not (args.get("texture") is False or str(args.get("texture")).lower() == "false")
    detail = str(args.get("detail") or "1024")
    asked = args.get("refiner") if args.get("refiner") in ("hi3d", "direct3d", "direct3d_native", "none") else "auto"
    refiner = asked if asked != "auto" else ("none" if anchor else "hi3d" if not multi
                                             else m3.pick_refiner("auto", True, detail)[0])
    chosen, missing = m3.pick_files(model, texture, refiner)
    inst_names = set(chosen.values())
    dls = _downloads()
    req = []
    for role in m3.roles(model, texture, refiner):
        folder, accepted, *_ = m3.FILES[role]
        have = next((f for f in accepted if f in {Path(x).name for x in inst_names}), None)
        name = have or next(m["file"] for m in missing if m["role"] == role)
        e = _entry(name, {folder: {have: have}} if have else {}, dls) if name in SOURCES else \
            {"file": name, "folder": folder, "installed": bool(have), "url": None, "size": None}
        e["role"] = role
        req.append(e)
    extra = tuple(m3.MV_NODES) if model == "pixal3d_mv" else ()
    nodes = m3.missing_nodes(extra) if refiner == "hi3d" else m3.missing_nodes_only(m3.CORE_NODES + list(extra))
    notes = []
    if any(n in m3.HI3D_NODES for n in nodes):
        notes.append(f"Install the Hi3D custom nodes ({m3.HI3D_NODES_REPO}) and restart ComfyUI.")
    if any(n not in m3.HI3D_NODES for n in nodes):
        notes.append("Update ComfyUI: some core 3D nodes are missing.")
    labels = [m3._label(model, refiner)]
    opt, opt_labels = [], []
    d3d = None
    if refiner == "direct3d_native":                  # ComfyUI's own Direct3D-V3 nodes (engines27, 5.45)
        dn = m3.d3d_native_status(detail)
        for f in dn["files"]:
            e = _entry(f["file"], {f["folder"]: {f["file"]: f["file"]}} if f["installed"] else {}, dls) \
                if f["file"] in SOURCES else {"file": f["file"], "folder": f["folder"], "installed": f["installed"],
                                              "url": f["url"], "size": int(f["size_gb"] * 1e9)}
            e["role"] = "direct3d_native"
            req.append(e)
        nodes += dn["missing_nodes"]
        notes += [n[0].upper() + n[1:] + "." for n in dn["notes"]]
        e27 = __import__("sys").modules.get("engines27")
        if e27 is not None and dn.get("version") == "1.0" and S.pref("d3d_version", "1.1") == "1.1":
            # 5.51: 1.1 is the chosen version but not here yet: offered as optional (1.0 runs meanwhile)
            want11 = [e27.D3D_STAGES_11[r] for r in (512, 1024, 1536) if r <= max(512, int(detail or 1024))]
            inst = _installed({"diffusion_models"})
            opt += [dict(_entry(f, inst, dls), role="direct3d_native") for f in want11]
            opt_labels.append("Direct3D-V3 1.1 (finer relief; used instead of 1.0 once installed)")
    if refiner == "direct3d" or multi:
        d3d = m3.d3d_status(detail)
        rows = _d3d_entries(m3, detail, dls)
        if refiner == "direct3d":
            req += rows
            nodes += d3d["missing_nodes"]
        elif not d3d["ready"]:              # auto with views: Direct3D-V3 is the better refiner, offered as optional
            opt += rows
            opt_labels.append("Direct3D-V3 (refines the back and sides from their own drawings)")
        if not d3d["ready"]:
            notes += [n[0].upper() + n[1:] + "." for n in d3d["notes"]]
    if str(args.get("change_picture") or "").strip() or _truthy(args.get("shaded_render")):   # optional Klein picture step
        inst = _installed({SOURCES[f][0] for f in SETS["klein"]})
        req = [_entry(f, inst, dls) for f in SETS["klein"]] + req
        labels.insert(0, SET_LABELS["klein"])
    if args.get("game_mesh") == "lato2" or args.get("game_mesh") in (None, "", "auto"):     # 5.47.0
        if m3.missing_nodes_only(m3.LATO_NODES):
            if args.get("game_mesh") == "lato2":
                nodes += [n for n in m3.LATO_NODES if n not in nodes]
            notes.append("LATO.2 (the cleaner game mesh, game_mesh \"lato2\") is not installed: run "
                         "comfyui/addons/install.sh (its LATO.2 step sets up its own environment and 4.5 GB of "
                         "weights) and restart ComfyUI; until then the game mesh is decimated.")
    if str(args.get("clay") or "auto") != "off" and (args.get("refiner") in ("hi3d", "direct3d", "direct3d_native")
                                                     or args.get("clay") == "shape"):
        inst = _installed({SOURCES[f][0] for f in SETS["klein"]})
        if not all(_entry(f, inst, dls).get("installed") for f in SETS["klein"]):
            opt += [_entry(f, inst, dls) for f in SETS["klein"]]
            opt_labels.append(SET_LABELS["klein"] + " (the clay render the refiner reads)")
    if args.get("texture_model") == "ultratex":      # optional UltraTex paint stage (ultratex.py)
        ut = __import__("sys").modules.get("ultratex")
        files = ut.files(str(args.get("ultratex_variant") or "int8")) if ut else SETS["ultratex"]
        inst = _installed({SOURCES[f][0] for f in files})
        req += [dict(_entry(f, inst, dls), role="ultratex") for f in files]
        labels.append(SET_LABELS["ultratex"])
        if ut:
            nodes += [n for n in ut.missing_nodes() if n not in nodes]
            notes.append(ut.LICENCE_NOTE + ".")
            if ut.missing_nodes():
                notes.append(ut.NEWER_NOTE[0].upper() + ut.NEWER_NOTE[1:] + ".")
    return _summary(req, opt, [], labels, opt_labels, nodes=nodes, extra_notes=notes)



def _truthy(v) -> bool:
    return v is True or str(v).strip().lower() in ("true", "1", "yes", "on")


# ---------------------------------------------------------------- update check

_UPDATES: dict = {}          # {"checked": ts, "files": {dest: {state, local_size, remote_size, ...}}, "auto": bool}
_HASHES: dict = {}           # dest -> {"size", "mtime", "sha256"} for files hashed here
_check_lock = threading.Lock()
_verify = {"running": False, "file": None, "done": 0, "total": 0}


def _state_file() -> Path:
    return S.STATE_DIR / "model_updates.json"


def _load():
    try:
        d = json.loads(_state_file().read_text())
    except (OSError, ValueError):
        d = {}
    _UPDATES.update(d.get("updates") or {})
    _HASHES.update(d.get("hashes") or {})


def _save():
    tmp = _state_file().with_suffix(".tmp")
    tmp.write_text(json.dumps({"updates": _UPDATES, "hashes": _HASHES}, indent=1))
    tmp.replace(_state_file())


def auto_enabled() -> bool:
    return bool(_UPDATES.get("auto"))


def set_auto(on: bool) -> dict:
    _UPDATES["auto"] = bool(on)
    _save()
    return {"auto": auto_enabled()}


def _local_sha(dest: str, path: Path) -> Optional[str]:
    rec = (M.source_records().get(dest) or {}) if M else {}
    st = path.stat()
    if rec.get("sha256") and rec.get("size") == st.st_size:
        return rec["sha256"]
    h = _HASHES.get(dest)
    if h and h.get("size") == st.st_size and h.get("mtime") == int(st.st_mtime):
        return h["sha256"]
    return None


def _history() -> dict:
    """dest -> the newest finished download of that file (link, size, sha256), from the download list and the record."""
    out = {}
    for it in reversed(M.list_downloads()):          # oldest first, so newer ones win
        if it["status"] == "done" and it.get("url"):
            out[it["dest"]] = {"url": it["url"], "size": it.get("size"), "sha256": it.get("sha256"), "id": it["id"],
                               "missing": it.get("missing")}
    for dest, rec in M.source_records().items():
        out.setdefault(dest, {"url": rec.get("url"), "size": rec.get("size"), "sha256": rec.get("sha256")})
    return out


def _targets() -> dict:
    """Installed files the update check can follow: the catalog, and anything downloaded through the console from a
    Hugging Face file link (same repo and path) or a Civitai version (newer versions of the same model)."""
    out = {}
    for name, (folder, repo, path) in SOURCES.items():
        if repo.startswith("https://"):          # a direct (Civitai) link: followed through the download history below
            continue
        if (M.MODELS_DIR / folder / name).is_file():
            out[f"{folder}/{name}"] = {"file": name, "folder": folder, "kind": "hf", "repo": repo, "path": path,
                                       "url": file_url(name)}
    for dest, h in _history().items():
        if dest in out or not h.get("url"):
            continue
        try:
            if not M._abs(dest).is_file():
                continue
        except M.ModelError:
            continue
        name, folder = Path(dest).name, dest.rsplit("/", 1)[0] if "/" in dest else ""
        m = M.HF_FILE.match(h["url"])
        if m and m["rev"] == "main":
            out[dest] = {"file": name, "folder": folder, "kind": "hf", "repo": m["repo"], "path": m["path"], "url": h["url"]}
            continue
        c = M.CIVITAI.match(h["url"])
        if c and (c["vid"] or c["vid2"]):
            out[dest] = {"file": name, "folder": folder, "kind": "civitai", "version": c["vid"] or c["vid2"], "url": h["url"]}
    return out


_CIVITAI: dict = {}          # model id -> (time, [version dicts newest first])


def _civitai_versions(version: str) -> tuple[Optional[str], list]:
    hdr = {**M.UA, **({"Authorization": f"Bearer {M.token('civitai')}"} if M.token("civitai") else {})}
    key = f"v{version}"
    hit = _CIVITAI.get(key)
    if hit and time.time() - hit[0] < _REMOTE_TTL:
        mid = hit[1]
    else:
        r = httpx.get(f"https://civitai.com/api/v1/model-versions/{version}", headers=hdr, timeout=20)
        if r.status_code != 200:
            raise RuntimeError(f"Civitai answered HTTP {r.status_code} for version {version}")
        mid = str(r.json().get("modelId") or "")
        _CIVITAI[key] = (time.time(), mid)
    if not mid:
        return None, []
    hit = _CIVITAI.get(mid)
    if hit and time.time() - hit[0] < _REMOTE_TTL:
        return mid, hit[1]
    r = httpx.get(f"https://civitai.com/api/v1/models/{mid}", headers=hdr, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"Civitai answered HTTP {r.status_code} for model {mid}")
    vs = [{"id": str(v.get("id")), "name": v.get("name"), "base": v.get("baseModel"), "published": v.get("publishedAt")}
          for v in (r.json().get("modelVersions") or [])]
    _CIVITAI[mid] = (time.time(), vs)
    return mid, vs


def _civitai_age(v: dict) -> tuple:
    """Sort key for a Civitai version: publish date first, then the version id (ids only grow)."""
    try:
        num = int(v.get("id") or 0)
    except (TypeError, ValueError):
        num = 0
    return (str(v.get("published") or ""), num)


def check_updates(refresh: bool = True) -> dict:
    """Compare every installed file the console can follow with its source: Hugging Face files by size and sha256
    (same repo and path), Civitai files by whether the model page has a newer version."""
    if not (M and M.available()):
        raise RuntimeError("the models folder isn't connected to the console (see Models)")
    with _check_lock:
        files = {}
        for dest, t in _targets().items():
            local = M._abs(dest)
            info = {k: t.get(k) for k in ("file", "folder", "kind", "repo", "url")}
            info["local_size"] = local.stat().st_size
            if t["kind"] == "civitai":
                try:
                    mid, vs = _civitai_versions(t["version"])
                except (RuntimeError, httpx.HTTPError) as exc:
                    info.update(state="unknown", reason=str(exc)[:160])
                    files[dest] = info
                    continue
                info["repo"] = f"Civitai model {mid}" if mid else "Civitai"
                ids = [v["id"] for v in vs]
                mine = ids.index(t["version"]) if t["version"] in ids else None
                newest = max(vs, key=_civitai_age) if vs else None      # by publish date: authors reorder the list
                if newest and mine is not None and newest["id"] != vs[mine]["id"] \
                        and _civitai_age(newest) > _civitai_age(vs[mine]):
                    info.update(state="newer_version", newer={"id": newest["id"], "name": newest["name"], "base": newest["base"],
                                                              "page": f"https://civitai.com/models/{mid}?modelVersionId={newest['id']}"})
                elif mine is None and vs:
                    info.update(state="unknown", reason="this version is no longer listed on its Civitai page")
                else:
                    info["state"] = "current"
                files[dest] = info
                continue
            try:
                r = remote_files(t["repo"], refresh=refresh).get(t["path"])
            except RuntimeError as exc:
                info.update(state="unknown", reason=str(exc))
                files[dest] = info
                continue
            if not r:
                info.update(state="unknown", reason=f"no longer in {t['repo']} under this name")
                files[dest] = info
                continue
            info.update(remote_size=r["size"], remote_sha256=r["sha256"])
            sha = _local_sha(dest, local)
            if r["size"] and r["size"] != info["local_size"]:
                info["state"] = "update"
            elif sha and r["sha256"]:
                info["state"] = "current" if sha == r["sha256"] else "update"
            else:
                info["state"] = "same_size"     # very likely current; "Verify" hashes it to be sure
            files[dest] = info
        _UPDATES.update(checked=time.time(), files=files)
        _save()
    return updates_report()


def updates_report() -> dict:
    files = list((_UPDATES.get("files") or {}).values())
    for f in files:
        f["download"] = None
    dls = _downloads()
    for f in files:
        dl = dls.get(f"{f['folder']}/{f['file']}")
        if dl and dl.get("replace") and dl["status"] in ("queued", "downloading", "checking", "failed"):
            f["download"] = {k: dl.get(k) for k in ("id", "status", "done", "size", "speed", "error")}
    order = {"update": 0, "newer_version": 1}
    return {"checked": _UPDATES.get("checked"), "auto": auto_enabled(),
            "files": sorted(files, key=lambda f: (order.get(f["state"], 2), f["file"])),
            "updates": sum(1 for f in files if f["state"] == "update"),
            "newer_versions": sum(1 for f in files if f["state"] == "newer_version"), "verify": dict(_verify)}


def start_update(names: list[str]) -> dict:
    """Download the newer copy of each named file (same file, same source); it replaces the old one once its
    checksum matches."""
    queued, errors = [], []
    by_name = {f["file"]: f for f in (_UPDATES.get("files") or {}).values()}
    for name in names:
        f = by_name.get(name)
        try:
            if name in SOURCES:
                queued.append(queue_download(name, replace=True)["id"])
            elif f and f.get("kind") == "hf" and f.get("url"):
                queued.append(M.add_download(f["url"], f["folder"], name, sha256=f.get("remote_sha256"),
                                             size=f.get("remote_size"), replace=True)["id"])
            else:
                errors.append(f"{name}: no newer copy of this exact file to fetch")
        except M.ModelError as exc:
            errors.append(f"{name}: {exc}")
    return {"queued": queued, "errors": errors}


def get_newer_versions(names: list[str]) -> dict:
    """Civitai: download the newer version of each named file's model as a NEW file beside the old one (its name
    differs, so presets keep using the old file until they are changed)."""
    queued, errors = [], []
    by_name = {f["file"]: f for f in (_UPDATES.get("files") or {}).values()}
    for name in names:
        f = by_name.get(name)
        if not f or f.get("state") != "newer_version":
            errors.append(f"{name}: no newer version on record")
            continue
        try:
            queued.append(M.add_download(f"https://civitai.com/api/download/models/{f['newer']['id']}", f["folder"])["id"])
        except M.ModelError as exc:
            errors.append(f"{name}: {exc}")
    return {"queued": queued, "errors": errors}


def verify(names: Optional[list[str]] = None) -> dict:
    """Hash the installed catalog files whose sha256 isn't known yet, in the background (big files take minutes)."""
    if _verify["running"]:
        return dict(_verify)
    todo = []
    for dest, t in _targets().items():
        if t["kind"] != "hf" or (names and t["file"] not in names):
            continue
        p = M._abs(dest)
        if p.is_file() and not _local_sha(dest, p):
            todo.append((dest, p))
    _verify.update(running=bool(todo), done=0, total=len(todo), file=None)

    def run():
        try:
            for i, (dest, p) in enumerate(todo):
                _verify.update(file=p.name, done=i)
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for chunk in iter(lambda: fh.read(16 << 20), b""):
                        h.update(chunk)
                st = p.stat()
                _HASHES[dest] = {"size": st.st_size, "mtime": int(st.st_mtime), "sha256": h.hexdigest()}
                _save()
            check_updates(refresh=False)
        except Exception:  # noqa: BLE001
            log.exception("model verify failed")
        finally:
            _verify.update(running=False, file=None, done=len(todo))
    if todo:
        threading.Thread(target=run, name="model-verify", daemon=True).start()
    return dict(_verify)


def _loop():
    """Check for newer copies once a day; with automatic updates on, install them while the GPU queue is idle."""
    time.sleep(120)
    while True:
        try:
            if M and M.available() and time.time() - (_UPDATES.get("checked") or 0) > 24 * 3600:
                check_updates()
            if auto_enabled() and S._active_count() == 0:
                busy = {d["dest"] for d in M.list_downloads() if d["status"] in ("queued", "downloading", "checking")}
                todo = [f["file"] for dest, f in (_UPDATES.get("files") or {}).items()
                        if f.get("state") == "update" and dest not in busy]
                if todo:
                    log.info("automatic model updates: %s", ", ".join(todo))
                    start_update(todo)
        except Exception:  # noqa: BLE001
            log.exception("model update check failed")
        try:
            purge_old_trash()
        except Exception:  # noqa: BLE001
            log.exception("model trash purge failed")
        time.sleep(1800)


def on_replaced(dest: str) -> None:
    """A downloaded update replaced an installed file: mark it current and unload ComfyUI's copy when idle."""
    f = (_UPDATES.get("files") or {}).get(dest)
    if f:
        f.update(state="current", local_size=f.get("remote_size"))
        _save()
    if S and S._active_count() == 0:
        with httpx.Client(base_url=S.COMFY_URL, timeout=30) as c:
            S._comfy_free(c)


def init(server, models_module) -> None:
    global S, M
    S, M = server, models_module
    _load()
    threading.Thread(target=_loop, name="model-updates", daemon=True).start()


# ---------------------------------------------------------------- what uses each installed file (clean-up)

# files the private engines find by name when a preset or call leaves them empty
PRIVATE_SUPPORT = (("t5xxl", "Chroma text encoder"), ("=ae.safetensors", "Chroma VAE"), ("=ae.sft", "Chroma VAE"),
                   ("qwen_3_06b", "Anima text encoder"), ("umt5", "Wan text encoder"), ("wan_2.1_vae", "Wan VAE"))
# "=name" matches the whole file name; the others match part of it
OWN_FOLDERS = {"checkpoints", "diffusion_models", "unet", "loras"}    # where self-installed models live
STANDARD_FOLDERS = {"checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "clip_vision", "vae", "loras",
                    "latent_upscale_models", "upscale_models", "controlnet", "model_patches", "audio_encoders",
                    "style_models", "embeddings", "hypernetworks", "photomaker", "gligen", "vae_approx", "diffusers",
                    "background_removal", "geometry_estimation", "frame_interpolation"}


def _strings(obj, out: set) -> None:
    if isinstance(obj, str):
        if len(obj) < 400:
            name = Path(obj).name
            out.add(name)
            head, sep, tail = name.rpartition(":")     # presets keep LoRAs as "file.safetensors:0.8"
            if sep and head:
                out.add(head)
    elif isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _strings(v, out)


def usage_report(hide_private: bool = False) -> dict:
    """Every installed model file with what uses it: a built-in tool, a private preset, a private engine, a job
    (newest date), a node pack's own folder, or nothing. Unused files can be cleaned up. hide_private (5.63.0, a
    browser without the PIN): private presets are counted as a use but not named."""
    import sys as _sys
    inst = M.installed()
    tools_of: dict[str, set] = {}
    for set_name, files in SETS.items():
        for f in files:
            tools_of.setdefault(f, set()).add(SET_LABELS[set_name])
    m3 = _sys.modules.get("mesh3d")
    superseded: set = set()
    if m3:
        have = {f["name"] for g in inst.get("folders", []) for f in g.get("files", []) if not f.get("partial")}
        for role, (folder, accepted, *_r) in m3.FILES.items():
            # 5.51: only the name the 3D tools actually load (the first one installed) is in use; an older
            # fallback beside it (BiRefNet v1 next to v2) shows as unused, so the clean-up can take it
            chosen = next((f for f in accepted if f in have), accepted[0] if accepted else None)
            if chosen:
                tools_of.setdefault(chosen, set()).add("3D models")
                superseded.update(f for f in accepted[accepted.index(chosen) + 1:] if f != chosen)
    presets_of: dict[str, set] = {}
    pv = _sys.modules.get("private")
    if pv:
        try:
            for p in pv.presets():
                names: set = set()
                _strings({k: v for k, v in p.items() if k not in ("name", "description", "negative", "prefix", "kind")}, names)
                for n in names:
                    presets_of.setdefault(n, set()).add(p.get("name"))
        except Exception:  # noqa: BLE001
            log.exception("reading presets for the clean-up failed")
    jobs_of: dict[str, str] = {}
    with S._lock:
        jobs = list(S._jobs.values())
    for j in jobs:
        names = set()
        _strings(j.get("params") or {}, names)
        when = j.get("created") or ""
        for n in names:
            if n in superseded and n not in tools_of:
                continue                    # an older job's fallback file, replaced since (it would never age out)
            if when > jobs_of.get(n, ""):
                jobs_of[n] = when
    dls = {d["dest"] for d in M.list_downloads() if d["status"] in ("queued", "downloading", "checking")}
    out = []
    for g in inst["folders"]:
        for f in g["files"]:
            name, top = f["name"], g["folder"]
            low = name.lower()
            uses, cat = [], "unused"
            if f["partial"]:
                cat = "downloading" if f["path"][:-5] in dls else "partial"
            elif m3 and f["path"].startswith(m3.D3D_DIR + "/"):
                cat = "used"
                uses.append("built-in: 3D models (Direct3D-V3 refiner)")
            elif top not in STANDARD_FOLDERS:
                cat = "node_pack"
                uses.append(f"node pack data ({top})")
            else:
                if name in tools_of:
                    uses.append("built-in: " + ", ".join(sorted(tools_of[name])))
                if name in presets_of:
                    uses.append("private preset" + ("" if hide_private else ": " + ", ".join(sorted(presets_of[name]))))
                sup = next((label for key, label in PRIVATE_SUPPORT
                            if (low == key[1:] if key.startswith("=") else key in low)), None)
                if sup:
                    uses.append(f"private engine: {sup}")
                if name in jobs_of:
                    uses.append("last used by a job " + jobs_of[name][:10])
                if uses:
                    cat = "used"
                elif top in OWN_FOLDERS:
                    cat = "own"            # a model of the user's own choice, just not in a preset or job: never "unused"
            out.append({"path": f["path"], "name": name, "folder": top, "size": f["size"], "modified": f["modified"],
                        "category": cat, "uses": uses, "last_job": jobs_of.get(name)})
    total = lambda c: sum(x["size"] for x in out if x["category"] == c)   # noqa: E731
    return {"files": out, "disk": inst["disk"],
            "unused_bytes": total("unused"), "partial_bytes": total("partial"),
            "own_bytes": total("own"), "trash": trash_list(), "trash_keep_days": TRASH_KEEP_DAYS,
            "counts": {c: sum(1 for x in out if x["category"] == c) for c in ("used", "unused", "own", "partial", "node_pack", "downloading")}}


TRASH = ".trash"          # inside the models folder; ComfyUI and the console's lists skip dot folders


def _trash_root() -> Path:
    return M.MODELS_DIR / TRASH


def cleanup(paths: list[str]) -> dict:
    """Move the given files to the models folder's trash (restore or empty it later). Only files the usage report
    calls unused, the user's own models outside presets and jobs, or leftover partial downloads; never one in use."""
    rep = {f["path"]: f for f in usage_report()["files"]}
    moved, skipped, size = [], [], 0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for p in paths:
        f = rep.get(p)
        if not f:
            skipped.append(f"{p}: not found")
            continue
        if f["category"] not in ("unused", "own", "partial"):
            skipped.append(f"{p}: in use ({'; '.join(f['uses']) or f['category']})")
            continue
        src = M._abs(p)
        dst = _trash_root() / stamp / p
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)                     # same dataset: a rename, instant, nothing copied
            moved.append(p)
            size += f["size"]
        except OSError as exc:
            skipped.append(f"{p}: {exc.strerror or exc}")
    log.info("model clean-up: %d files moved to the trash (%.1f GB)", len(moved), size / 1e9)
    return {"moved": moved, "skipped": skipped, "bytes": size}


def trash_list() -> list[dict]:
    root = _trash_root() if M and M.available() else None
    out = []
    if root and root.is_dir():
        for stamp in sorted(root.iterdir(), reverse=True):
            if not stamp.is_dir():
                continue
            for f in stamp.rglob("*"):
                if f.is_file():
                    out.append({"id": f"{stamp.name}/{f.relative_to(stamp).as_posix()}", "path": f.relative_to(stamp).as_posix(),
                                "name": f.name, "size": f.stat().st_size, "removed": stamp.name})
    return out


def _trash_file(tid: str) -> Path:
    root = _trash_root().resolve()
    p = (root / tid).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise M.ModelError(f"{tid} is not in the trash")
    return p


def trash_restore(ids: list[str]) -> dict:
    done, errors = [], []
    for tid in ids:
        try:
            src = _trash_file(tid)
            rel = tid.split("/", 1)[1]
            dst = M._abs(rel)
            if dst.exists():
                raise M.ModelError(f"{rel} exists again (downloaded since); delete one of them first")
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)
            done.append(rel)
        except (M.ModelError, OSError, IndexError) as exc:
            errors.append(f"{tid}: {exc}")
    _tidy_trash()
    return {"restored": done, "errors": errors}


def trash_empty(ids: Optional[list[str]] = None) -> dict:
    """Delete files in the trash for good (all of them, or the given ones). This frees the space."""
    freed, n = 0, 0
    targets = [_trash_file(t) for t in ids] if ids is not None else [f for f in _trash_root().rglob("*") if f.is_file()] if _trash_root().is_dir() else []
    for f in targets:
        try:
            freed += f.stat().st_size
            f.unlink()
            n += 1
        except OSError:
            pass
    _tidy_trash()
    log.info("model trash emptied: %d files, %.1f GB", n, freed / 1e9)
    return {"deleted": n, "freed": freed}


TRASH_KEEP_DAYS = float(os.environ.get("TRASH_KEEP_DAYS", "7"))


def purge_old_trash(keep_days: float = None) -> dict:
    """5.51: the model trash empties itself. A clean-up batch older than TRASH_KEEP_DAYS (7 by default; 0 keeps
    everything until emptied by hand) is deleted for good, so the space comes back without a visit to the console."""
    keep = TRASH_KEEP_DAYS if keep_days is None else keep_days
    root = _trash_root() if M and M.available() else None
    if keep <= 0 or not root or not root.is_dir():
        return {"deleted": 0, "freed": 0}
    cutoff = time.time() - keep * 86400
    ids = []
    for stamp in root.iterdir():
        try:
            when = time.mktime(time.strptime(stamp.name, "%Y%m%d-%H%M%S"))
        except ValueError:
            continue
        if stamp.is_dir() and when < cutoff:
            ids += [f"{stamp.name}/{f.relative_to(stamp).as_posix()}" for f in stamp.rglob("*") if f.is_file()]
    if not ids:
        return {"deleted": 0, "freed": 0}
    res = trash_empty(ids)
    log.info("model trash: %d files older than %g days deleted (%.1f GB freed)", res["deleted"], keep, res["freed"] / 1e9)
    return res


def _tidy_trash() -> None:
    root = _trash_root()
    if not root.is_dir():
        return
    for d in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if d.is_dir():
            try:
                d.rmdir()
            except OSError:
                pass


# ---------------------------------------------------------------- refuse a job whose model files are missing

def job_args(tool: str, workflow: str, params: dict) -> dict:
    """The settings needs() reads, recovered from a job's checked params (what the tool call resolved)."""
    p = params or {}
    qwen = "qwen_hq" if p.get("variant") in ("hq", "base", "qwen_hq") else "qwen"
    if tool == "generate_image":
        model = {"krea_t2i": "krea", "krea_style": "krea", "qwen21_t2i": qwen, "ideogram": "ideogram"}.get(workflow, "klein")
        return {"model": model, "style_reference": workflow == "krea_style" or None,
                "transparent_background": bool(p.get("cutout"))}
    if tool == "edit_image":
        model = {"qwen21_edit": qwen, "ideogram": "ideogram"}.get(workflow, "klein")
        return {"model": model, "transparent_background": bool(p.get("cutout"))}
    if tool == "relight_image":
        return {"model": "qwen" if workflow == "qwen21_edit" else "klein"}
    if tool in ("generate_speech", "generate_dialogue"):
        return {"engine": p.get("engine"), "quality": p.get("quality")}
    if tool == "generate_foley":
        return {}
    if tool in ("generate_dance_video", "create_clone_music_video"):
        return {"dance_video": workflow == "dance_copy" or bool((p.get("inputs") or {}).get("dance")),
                "copier": p.get("copier"), "engine": "dancer" if workflow == "dance_music" else None}
    if tool == "dub_video":
        return {"lip_sync": p.get("lip_sync")}
    if tool in ("upscale_image", "generate_bgm", "generate_sfx"):
        return {"model": p.get("model")}
    if tool == "segment_image":
        return {"engine": p.get("engine") or "wevisone"}
    if tool == "remove_background":
        return {"engine": "rmbg3" if workflow == "rmbg3" else "birefnet"}
    if tool == "generate_music":
        if workflow == "ace_flash":
            return {"engine": "ace_flash"}
        if workflow in ("minimax_music", "yue2"):
            return {"engine": "minimax" if workflow == "minimax_music" else "yue2", "cover_of": p.get("cover_of")}
        return {"quality": p.get("quality")}
    if tool == "create_character_sheet":
        return {"engine": p.get("engine")}
    if tool == "generate_icon_set":
        return {"transparent": p.get("transparent")}
    if tool == "upscale_video":
        return {"engine": p.get("engine") or "seedvr2", "ckpt": p.get("ckpt")}
    if tool == "generate_video":
        try:
            eng = S.video_engine(p)
        except Exception:  # noqa: BLE001
            eng = None
        if workflow in ("it_long", "infinitetalk"):
            eng = "infinitetalk"
        return {"engine": eng, "audio": (p.get("inputs") or {}).get("audio")}
    return {}


def check_job(tool: str, workflow: str, params: dict) -> None:
    """Raise ValueError naming the missing model files, so chat gets a clear answer instead of ComfyUI's error.
    Skipped when ComfyUI can't list its models (it may be starting) or MODEL_CHECK=off."""
    if os.environ.get("MODEL_CHECK", "on").lower() in ("off", "0", "false", "no") or S is None:
        return
    n = needs(tool, job_args(tool, workflow, params))
    if not n or not n["required"]:
        return
    names = list(dict.fromkeys(f for s in n["required"] for f in SETS[s]))
    inst = _installed({SOURCES[f][0] for f in names})
    if not any(inst.values()) and not _comfy_up():   # nothing listed and ComfyUI not answering: don't guess
        return
    missing = [f for f in names if f not in inst.get(SOURCES[f][0], {})]
    if not missing:
        return
    sizes = []
    for f in missing:
        sizes.append(_remote_info(SOURCES[f][1], SOURCES[f][2]).get("size") or 0)
    uses = " + ".join(SET_LABELS[s] for s in n["required"] if any(f in missing for f in SETS[s]))
    total = sum(sizes)
    raise ValueError(
        f"{uses} is not installed on the media server: missing " + ", ".join(f"{SOURCES[f][0]}/{f}" for f in missing)
        + (f" ({total / 1e9:.1f} GB)" if total else "") + ". Tell the user to install it in the media-gen console "
        "(the tool's form has a 'Download the missing files' button, or Models). Nothing was queued.")


# ---------------------------------------------------------------- private presets: every file the chosen preset needs

PRIVATE_TOOLS = ("private_image", "private_video", "create_private_image", "create_private_video")
MODEL_FOLDERS = ("checkpoints", "diffusion_models", "unet")
# engine -> support files found by keyword when the preset leaves them empty: (folders, keyword, file to get if none)
ENGINE_SUPPORT = {
    "chroma": [(("text_encoders", "clip"), "t5", "t5xxl_fp8_e4m3fn_scaled.safetensors"), (("vae",), "=ae.safetensors", "ae.safetensors")],
    "anima": [(("text_encoders", "clip"), "qwen_3_06b", "qwen_3_06b_base.safetensors"), (("vae",), "qwen_image_vae", "qwen_image_vae.safetensors")],
    "krea": [(("text_encoders", "clip"), "qwen3vl_4b_fp8", "qwen3vl_4b_fp8_scaled.safetensors"), (("vae",), "qwen_image_vae", "qwen_image_vae.safetensors")],
    "wan": [(("text_encoders", "clip"), "umt5", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), (("vae",), "wan_2.1_vae", "wan_2.1_vae.safetensors")],
}
ENGINE_FOLDER_TE = ("text_encoders", "clip")


def _name_only(v) -> str:
    s = Path(str(v or "")).name
    head, sep, tail = s.rpartition(":")
    return head if sep and head and re.fullmatch(r"-?[\d.]+", tail or "") else s


def _entry_any(name: str, folders: tuple, inst: dict, dls: dict, hist_by_name: dict, role: str) -> dict:
    """An entry for any file: the catalog's source when it has one, else the console's own download record."""
    if name in SOURCES:
        e = _entry(name, inst, dls)
        e["role"] = role
        return e
    have = next(((f, inst.get(f, {}).get(name)) for f in folders if inst.get(f, {}).get(name)), None)
    h = hist_by_name.get(name)
    folder = have[0] if have else (h["dest"].rsplit("/", 1)[0] if h else folders[0])
    e = {"file": name, "folder": folder, "installed": bool(have), "url": h["url"] if h else None,
         "size": h.get("size") if h else None, "role": role}
    dl = dls.get(f"{folder}/{name}")
    if dl and dl["status"] in ("queued", "downloading", "checking", "failed", "cancelled"):
        e["download"] = {k: dl.get(k) for k in ("id", "status", "done", "size", "speed", "error")}
    elif h and h.get("missing") and not have:
        e["redo"] = h["id"]                 # finished once, deleted since: "download again" re-runs that download
    if not have:
        trashed = next((t["id"] for t in trash_list() if t["name"] == name), None)
        if trashed:
            e["in_trash"] = trashed          # removed by the clean-up: restoring beats downloading again
    if not have and not (h and h.get("url")) and not e.get("in_trash"):
        e["no_source"] = True
    return e


def _status_private(tool: str, args: dict) -> dict:
    import sys as _sys
    pv = _sys.modules["private"]
    kind = "video" if tool.endswith("_video") else "image"
    name = str(args.get("preset") or "").strip().lower()
    try:
        P = pv.preset(name, kind) if name else (next((p for p in pv.presets(kind) if p.get("default")), None)
                                                 or (pv.presets(kind) or [None])[0])
    except Exception:  # noqa: BLE001
        P = None
    P = dict(P or {})
    # what the form says wins over the preset, as in the tools themselves
    for k in ("model", "model_low", "vae", "text_encoder", "engine"):
        if args.get(k):
            P[k] = args[k]
    if args.get("loras"):
        P["loras"] = args["loras"] if isinstance(args["loras"], list) else [args["loras"]]
    if not P.get("model"):
        return {"known": True, "ready": False, "uses": ["a private preset"], "optional_uses": [], "files": [], "optional": [],
                "missing_nodes": [], "download_bytes": 0, "optional_bytes": 0, "downloading": False, "updates": [],
                "notes": ["Pick a preset (or a model) to check its files. Presets are on the Private page."]}
    folders_needed = set(MODEL_FOLDERS) | {"loras", "vae"} | set(ENGINE_FOLDER_TE)
    sets = [(P, kind)]
    if tool == "create_private_video" and not args.get("image") and args.get("first_frame") is not False:
        pp = str(args.get("picture_preset") or "").strip().lower()
        pic = pv.preset(pp, "image") if pp else (next((p for p in pv.presets("image") if p.get("default")), None)
                                                 or (pv.presets("image") or [None])[0])
        if pic:
            sets.append((dict(pic), "image"))
    inst = _installed(folders_needed | {"latent_upscale_models"})
    dls = _downloads()
    hist = {}
    for dest, h in _history().items():
        hist[Path(dest).name] = dict(h, dest=dest)
    req, labels, notes, seen = [], [], [], set()

    def add(n: str, folders: tuple, role: str):
        if n and n not in seen:
            seen.add(n)
            req.append(_entry_any(n, folders, inst, dls, hist, role))

    for p, k in sets:
        engine = p.get("engine") or ("checkpoint" if k == "image" else "ltx")
        labels.append(f"preset {p['name']}" if p.get("name") else f"{engine} model")
        add(_name_only(p["model"]), MODEL_FOLDERS, "model")
        if p.get("model_low"):
            add(_name_only(p["model_low"]), MODEL_FOLDERS, "low-noise model")
        for lo in p.get("loras") or []:
            add(_name_only(lo[0] if isinstance(lo, (list, tuple)) else lo), ("loras",), "LoRA")
        if p.get("vae"):
            add(_name_only(p["vae"]), ("vae",), "VAE")
        if p.get("text_encoder"):
            add(_name_only(p["text_encoder"]), ENGINE_FOLDER_TE, "text encoder")
        for folders, key, fallback in ENGINE_SUPPORT.get(engine, []):
            if (key.startswith("=") and p.get("vae")) or (not key.startswith("=") and folders == ENGINE_FOLDER_TE and p.get("text_encoder")) \
                    or (folders == ("vae",) and p.get("vae")):
                continue
            match = next((n for f in folders for n in inst.get(f, {})
                          if (n.lower() == key[1:] if key.startswith("=") else key in n.lower())), None)
            add(match or fallback, folders, f"{engine} support file")
        if engine == "ltx":                  # an LTX-2.5 fine-tune runs on the stock LTX-2.5 graph and its other files
            for f in SETS["ltx25"][1:]:
                if f.startswith("gemma4") and p.get("text_encoder"):
                    continue
                add(f, (SOURCES[f][0],), "LTX-2.5 file")
    if any(e.get("no_source") for e in req if not e["installed"]):
        notes.append("Files with no download on record have to be added once under Models > Add models (paste their "
                     "Hugging Face or Civitai link); after that the console can fetch them again and check for updates.")
    return _summary(req, [], notes, labels, [])
