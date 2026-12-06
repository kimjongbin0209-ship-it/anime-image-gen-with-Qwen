"""ComfyUI nodes for Qwen-Image-2.1 style steering and character cutouts."""

from pathlib import Path
import sys

import folder_paths
from safetensors import safe_open
import torch


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
folder_paths.add_model_folder_path("loras", str(ROOT / "style_profiles"))

from qwen_style_steering import load_profile, make_block_patch


class QwenImage21StyleSteering:
    @classmethod
    def INPUT_TYPES(cls):
        profiles = [name for name in folder_paths.get_filename_list("loras") if name.endswith(".safetensors")]
        return {"required": {
            "model": ("MODEL",), "profile": (profiles,),
            "block": ("INT", {"default": 31, "min": 0, "max": 31}),
            "strength": ("FLOAT", {"default": 0.5, "min": -2.0, "max": 2.0, "step": 0.05}),
            "use_tokens": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "attach"
    CATEGORY = "model/advanced"

    def attach(self, model, profile, block, strength, use_tokens):
        dit = model.model.diffusion_model
        if type(dit).__module__ != "comfy.ldm.qwen_image21.model":
            raise ValueError("Style steering requires Qwen-Image-2.1")
        path = folder_paths.get_full_path_or_raise("loras", profile)
        with safe_open(path, framework="pt") as artifact:
            if (artifact.metadata() or {}).get("format") != "qwen-image-2.1-style-pilot-v1":
                raise ValueError("Expected a Qwen-Image-2.1 steering profile")
        steering, tokens = load_profile(path, block, use_tokens)
        if block >= len(dit.transformer_blocks) or steering.directions.shape[-1] != dit.inner_dim:
            raise ValueError("The style profile does not match this model")
        if strength == 0:
            return (model,)
        patched = model.clone()
        patched.set_model_patch(make_block_patch(steering, block, strength, tokens), "single_block")
        return (patched,)


def alpha_coverage(alpha):
    border = torch.cat((alpha[:, 0], alpha[:, -1], alpha[:, 1:-1, 0], alpha[:, 1:-1, -1]), dim=1)
    return {
        "transparent_fraction": float((alpha < 1 / 255).float().mean((1, 2)).min()),
        "transparent_border_fraction": float((border <= 8 / 255).float().mean(1).min()),
        "foreground_fraction": float((alpha >= 0.5).float().mean((1, 2)).min()),
    }


def usable_cutout(coverage):
    return (coverage["transparent_fraction"] >= 0.02
            and coverage["transparent_border_fraction"] >= 0.95
            and coverage["foreground_fraction"] >= 0.01)


class QwenCharacterCutout:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "verify_cutout"
    CATEGORY = "image/background removal"

    def verify_cutout(self, image):
        native = alpha_coverage(image[..., 3]) if image.shape[-1] == 4 else None
        if native is not None and usable_cutout(native):
            return {"ui": {"cutout": [{"method": "native", **native}]}, "result": (image,)}

        from comfy.bg_removal_model import load

        path = folder_paths.get_full_path_or_raise("background_removal", "birefnet.safetensors")
        model = load(path)
        if model is None:
            raise ValueError("The character cutout model could not be loaded.")
        rgb = image[..., :3]
        alpha = model.encode_image(rgb).to(image)
        alpha = alpha.masked_fill(alpha < 4 / 255, 0)
        final = alpha_coverage(alpha)
        if not usable_cutout(final):
            raise ValueError(f"Character cutout lacks a clear transparent border after background removal: {final}")
        result = torch.cat((rgb, alpha.unsqueeze(-1)), dim=-1)
        return {"ui": {"cutout": [{"method": "birefnet", "native": native, **final}]}, "result": (result,)}


NODE_CLASS_MAPPINGS = {
    "QwenImage21StyleSteering": QwenImage21StyleSteering,
    "QwenCharacterCutout": QwenCharacterCutout,
}
