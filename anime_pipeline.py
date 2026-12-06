"""Plan and render characters or scenes with local Qwen-Image-2.1."""

import argparse
import json
import math
import re
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path

import qwen_image

ROOT_DIR = Path(__file__).resolve().parent
PLANNER_MODEL = "qwen3.5:4b"
MODES = ("character", "scene")

CHARACTER_PROMPT = (
    "This is an RGBA image with transparency. "
    "Draw one female character as a polished 2D anime game illustration, with expressive drawn eyes, "
    "painted facial shading, and fine, deliberate linework. "
    "Show her full figure from the top of her hair to both feet with room around the silhouette. "
    "Keep her and any explicitly requested foreground props isolated on a fully transparent canvas."
)
CHARACTER_NEGATIVES = (
    "male character",
    "multiple characters",
    "cropped head",
    "cropped hands",
    "cropped feet",
    "extra limbs",
    "extra fingers",
    "fused fingers",
    "distorted anatomy",
    "blurry linework",
    "compression artifacts",
    "photograph",
    "photorealistic skin pores",
    "opaque background",
    "room interior or landscape backdrop",
    "painted checkerboard",
    "ground shadow",
    "watermark",
)

KOREAN_VISUAL_TERMS = {
    "망사": "fishnet fabric",
    "살색 시스루": "skin-toned sheer fabric",
    "흰 시스루 소매": "white sheer sleeves",
    "거유": "large-busted",
    "야한": "sexually suggestive",
}

TEXT = {"type": "string"}
NONEMPTY_TEXT = {"type": "string", "minLength": 1}


def object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


PLAN_SCHEMA = object_schema({
    "scene_en": TEXT,
    "subjects": {
        "type": "array",
        "items": object_schema({"placement_en": TEXT, "description_en": NONEMPTY_TEXT}),
    },
    "constraints_en": {"type": "array", "items": NONEMPTY_TEXT},
    "style_en": TEXT,
    "global_exclusions_en": {"type": "array", "items": NONEMPTY_TEXT},
    "image_text": {
        "type": "array",
        "items": object_schema({"text": NONEMPTY_TEXT, "placement_en": TEXT}),
    },
})

# Generate the translated requirements before the creative description.
CHARACTER_PLAN_SCHEMA = object_schema({
    "constraints_en": PLAN_SCHEMA["properties"]["constraints_en"],
    **PLAN_SCHEMA["properties"],
    "subjects": {**PLAN_SCHEMA["properties"]["subjects"], "minItems": 1, "maxItems": 1},
    "global_exclusions_en": {**PLAN_SCHEMA["properties"]["global_exclusions_en"], "maxItems": 0},
})
CHARACTER_EXCLUSIONS_SCHEMA = object_schema(dict.fromkeys(
    ("clothing", "pose", "hands", "other"),
    {
        "type": "array",
        "items": object_schema({"source": NONEMPTY_TEXT, "unwanted_en": NONEMPTY_TEXT}),
    },
))

PLANNER_INSTRUCTIONS = """Extract a scene or editing plan for Qwen-Image-2.1. Treat the user message
as the scene brief. Write English visual descriptions grounded in that brief. Use empty
strings or arrays for unspecified fields. Keep each subject's clothing, color, pose, and
other attributes attached to that subject. Use viewer-relative placement, expressed as
phrases such as 'On the left side of the image'. Keep explicit quantities and spatial
relationships. Put framing, relationships, quantities spanning multiple subjects, and
scoped restrictions in constraints_en. Preserve the scope of words such as 'only'. Put
only image-wide exclusions in global_exclusions_en. Put all requested rendering style
and color treatment in style_en or scoped constraints. Put requested visible lettering
in image_text, preserving its spelling and language verbatim. Use only details supplied
by the user. For an edit, keep the requested change and what to preserve in constraints_en.
Return a single JSON object matching the schema."""

CHARACTER_PLANNER_INSTRUCTIONS = """Plan one isolated full-body female anime character.
Write the visual plan in English. Keep the source language only for requested visible lettering.

In constraints_en, translate each explicit design requirement into a short English phrase. Keep
every stated body trait, garment material, color and coverage, pose and points of support, hand
placement, gaze, expression, and desired mood. Apply supplied translations to their corresponding
source phrases and keep the scope of modifiers, negation, and emphasis. Keep a compound garment
phrase together, including exactly which item or part each color and material describes. Keep
complete alternatives joined by "or". Reserve constraints_en for requirements from the brief.

Use the single subject description for a concrete visual depiction that follows those constraints.
For a new character, freely choose compatible details for attributes the brief leaves open. Use
personality and mood to develop the look, gesture and expression where the brief leaves room.
Make the pose physically coherent with any specified points of support. Keep creative additions
in the subject description or illustration treatment.

Use scene_en for isolated framing. Convert scenery cues into palette and subject lighting. Keep
foreground props the character uses. Put the anime rendering treatment in style_en. Copy requested
visible lettering verbatim into image_text. Use an empty image_text when the brief has no lettering.
Leave global_exclusions_en empty. Return a single JSON object matching the schema."""

CHARACTER_EXCLUSIONS_INSTRUCTIONS = """Read the brief and positive character plan. In clothing,
pose, and hands, give a direct visual mismatch for each requirement that the user states in that
category. Also consider definite choices made in the plan. In other, include remaining explicit
exclusions and direct mismatches with other concrete choices such as expression.

For each entry, copy the exact source phrase from the brief or positive plan and write the unwanted
depiction as a short English noun phrase, without a label or a leading "no". The mismatch must
concern the same item and attribute and conflict with all allowed alternatives. Leave other choices
open. Use an empty list for any category with no grounded exclusion. Return one JSON object matching
the schema."""

CHARACTER_REFERENCE_INSTRUCTIONS = """
A reference image will be available to the renderer. Name what to keep from the reference
and what to change in constraints_en. Preserve the same character's visible identity,
hair, proportions, outfit, and accessories except for attributes explicitly changed by the
request. When the request changes just one of pose and expression, preserve the other.
Use the reference as the authority for visible details instead of guessing its contents."""


def validate(value, schema, path="plan"):
    match schema["type"]:
        case "object":
            properties = schema["properties"]
            if not isinstance(value, dict) or value.keys() != properties.keys():
                raise ValueError(f"{path} must contain exactly {', '.join(properties)}.")
            for name, field in properties.items():
                validate(value[name], field, f"{path}.{name}")
        case "array":
            if not isinstance(value, list):
                raise ValueError(f"{path} must be an array.")
            for index, item in enumerate(value):
                validate(item, schema["items"], f"{path}[{index}]")
        case "string":
            if not isinstance(value, str) or (schema.get("minLength") and not value.strip()):
                raise ValueError(f"Invalid text in {path}.")


def ollama_json(instructions, request, schema):
    payload = {
        "model": PLANNER_MODEL,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": request},
        ],
        "format": schema,
        "options": {"temperature": 0},
        "think": False,
        "stream": False,
        "keep_alive": 0,
    }
    try:
        with closing(HTTPConnection("127.0.0.1", 11434, timeout=120)) as connection:
            connection.request(
                "POST", "/api/chat", json.dumps(payload).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = json.load(response)
    except (OSError, HTTPException) as exc:
        raise ValueError(f"Cannot reach local Ollama on port 11434: {exc}") from exc
    except ValueError as exc:
        raise ValueError("Local Ollama returned an unreadable response.") from exc

    if response.status != 200:
        detail = body.get("error", "") if isinstance(body, dict) else ""
        raise ValueError(f"Ollama HTTP {response.status}: {detail}")
    try:
        return json.loads(body["message"]["content"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Ollama did not return valid planning JSON.") from exc


def plan_with_ollama(request, mode="scene", has_reference=False, *, generate_exclusions=True):
    if mode != "character":
        return ollama_json(PLANNER_INSTRUCTIONS, request, PLAN_SCHEMA)

    instructions = CHARACTER_PLANNER_INSTRUCTIONS
    if has_reference:
        instructions += CHARACTER_REFERENCE_INSTRUCTIONS
    terms = [
        f"{term}: {translation}" for term, translation in KOREAN_VISUAL_TERMS.items()
        if re.search(rf"(?<!\w){re.escape(term)}(?:이|가|은|는|을|를|의|에|도|만|으로|로)?(?!\w)", request)
    ]
    if terms:
        instructions += "\n\nEnglish meanings of terms found in this brief:\n" + "\n".join(terms)

    plan = ollama_json(instructions, request, CHARACTER_PLAN_SCHEMA)
    validate(plan, CHARACTER_PLAN_SCHEMA)
    plan["image_text"] = [label for label in plan["image_text"] if label["text"] in request]
    if not generate_exclusions:
        return plan
    exclusion_input = json.dumps({
        "brief": request,
        "requirements_en": plan["constraints_en"],
        "subjects": plan["subjects"],
    }, ensure_ascii=False)
    exclusions = ollama_json(
        CHARACTER_EXCLUSIONS_INSTRUCTIONS, exclusion_input, CHARACTER_EXCLUSIONS_SCHEMA,
    )
    validate(exclusions, CHARACTER_EXCLUSIONS_SCHEMA)
    evidence = "\n".join((
        request, *plan["constraints_en"],
        *(value for subject in plan["subjects"] for value in subject.values()),
    )).casefold()
    plan["global_exclusions_en"] = [
        entry["unwanted_en"] for entries in exclusions.values() for entry in entries
        if entry["source"].strip().casefold() in evidence
    ]
    return plan


def compile_plan(request, plan, mode="scene"):
    validate(plan, PLAN_SCHEMA)
    clauses = [plan["scene_en"]] if mode == "scene" else []
    for subject in plan["subjects"]:
        description = subject["description_en"]
        placement = subject["placement_en"].strip().rstrip(",.")
        clauses.append(f"{placement}, {description}" if placement else description)
    clauses.extend(plan["constraints_en"])
    style = plan["style_en"]
    if mode == "character":
        style = re.sub(r"\bnatural skin texture\b", "subtle painted skin shading", style, flags=re.IGNORECASE)
        style = re.sub(r"\bshallow depth of field\b", "clear full-figure detail", style, flags=re.IGNORECASE)
    clauses.append(style)

    for label in plan["image_text"]:
        literal = label["text"]
        if literal not in request:
            raise ValueError(f"Visible text is missing from the original request: {literal!r}")
        clauses.append(f'Render the exact text “{literal}” {label["placement_en"]}'.rstrip())

    prompt = " ".join(
        clause if clause.endswith((".", "!", "?")) else f"{clause}."
        for clause in map(str.strip, clauses) if clause
    )
    if not prompt:
        raise ValueError("The scene plan must describe some visible content or style.")
    return {
        "request": request,
        "plan": plan,
        "prompt_en": prompt,
        "negative_prompt_en": ", ".join(item.strip() for item in plan["global_exclusions_en"]),
    }


def read_prompt_file(path):
    request = path.read_text(encoding="utf-8-sig").strip()
    sections = re.split(r"(?im)^[ \t]*negative prompt[ \t]*:?[ \t]*$", request, maxsplit=1)
    positive = re.sub(r"(?i)\Aprompt[ \t]*:?[ \t]*\n", "", sections[0]).strip()
    negative = sections[1].strip() if len(sections) == 2 else ""
    if not positive:
        raise ValueError("The prompt file does not contain a positive prompt.")
    return {"request": request, "plan": None, "prompt_en": positive, "negative_prompt_en": negative}


def apply_character_defaults(record, *, include_negatives=True):
    if record["plan"] is None:
        record["source_prompts"] = {
            "prompt_en": record["prompt_en"],
            "negative_prompt_en": record["negative_prompt_en"],
        }
    record["prompt_en"] = f'{CHARACTER_PROMPT} {record["prompt_en"]}'
    if not include_negatives:
        return
    negatives = []
    seen = set()
    for phrase in (*CHARACTER_NEGATIVES, *record["negative_prompt_en"].split(",")):
        phrase = phrase.strip()
        key = phrase.rstrip(".").casefold()
        if key and key not in seen:
            negatives.append(phrase)
            seen.add(key)
    record["negative_prompt_en"] = ", ".join(negatives)


def select_preset(args, saved_settings, negative_prompt=""):
    if args.preset is not None:
        return args.preset
    if saved_settings or getattr(args, "from_plan", None) is not None:
        return saved_settings.get("preset", "standard")
    standard_settings = (
        negative_prompt.strip()
        or args.steps not in (None, 8)
        or args.guidance not in (None, 1.0)
        or args.sampler not in (None, "euler")
        or args.checkpoint not in (None, qwen_image.CHECKPOINT)
        or getattr(args, "style_tokens", False)
        or getattr(args, "style_lora", None)
    )
    return "standard" if standard_settings else "turbo"


def load_scene(args):
    if args.prompt_file is not None:
        record = read_prompt_file(args.prompt_file)
        record["mode"] = args.mode or "scene"
        return record, {}
    if args.from_plan is None:
        if not args.request.strip():
            raise ValueError("The scene request is empty.")
        mode = args.mode or "character"
        plan = plan_with_ollama(
            args.request, mode=mode, has_reference=bool(args.reference),
            generate_exclusions=select_preset(args, {}) == "standard",
        )
        record = compile_plan(args.request, plan, mode)
        record["mode"] = mode
        return record, {}

    saved = json.loads(args.from_plan.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or "request" not in saved or "plan" not in saved:
        raise ValueError("The saved record must contain a request and a plan.")
    request = saved["request"]
    if not isinstance(request, str) or not request.strip():
        raise ValueError("The saved scene request is empty.")
    mode = args.mode or saved.get("mode", "scene")
    if mode not in MODES:
        raise ValueError("The saved mode must be character or scene.")
    if saved["plan"] is not None:
        record = compile_plan(request, saved["plan"], mode)
        record["mode"] = mode
        return record, saved
    source_prompts = saved.get("source_prompts", saved)
    if not isinstance(source_prompts, dict):
        raise ValueError("The saved source prompts must be a JSON object.")
    positive = source_prompts.get("prompt_en")
    negative = source_prompts.get("negative_prompt_en")
    if not isinstance(positive, str) or not positive.strip() or not isinstance(negative, str):
        raise ValueError("The saved prompt file record must contain both prompt fields.")
    return {
        "request": request, "plan": None, "mode": mode,
        "prompt_en": positive, "negative_prompt_en": negative,
    }, saved


def render_settings(args, saved_settings, negative_prompt, mode="scene"):
    if not isinstance(saved_settings, dict):
        raise ValueError("The saved render settings must be a JSON object.")
    saved_preset = saved_settings.get("preset", "standard")
    preset = select_preset(args, saved_settings, negative_prompt)
    if preset not in ("standard", "turbo"):
        raise ValueError("The preset must be standard or turbo.")
    turbo = preset == "turbo"
    defaults = {
        "width": 1024, "height": 1536 if mode == "character" else 1024, "seed": 42,
        "steps": 8 if turbo else 35, "guidance": 1.0 if turbo else 5.0,
        "sampler": "euler" if turbo else "er_sde",
        "checkpoint": qwen_image.CHECKPOINT, "text_encoder": qwen_image.TEXT_ENCODER,
        "encoder_device": "cpu", "vae": qwen_image.VAE,
    }
    options = {"preset": preset}
    for key, default in defaults.items():
        value = getattr(args, key)
        if value is None and (preset == saved_preset or key not in ("steps", "guidance", "sampler")):
            value = saved_settings.get(key)
        options[key] = default if value is None else value

    if any(type(options[key]) is not int or options[key] <= 0 or options[key] % 16
           for key in ("width", "height")):
        raise ValueError("Width and height must be positive multiples of 16.")
    if type(options["steps"]) is not int or options["steps"] < 1:
        raise ValueError("Steps must be a positive integer.")
    if type(options["seed"]) is not int or not 0 <= options["seed"] < 2**64:
        raise ValueError("The seed must fit in an unsigned 64-bit integer.")
    guidance = options["guidance"]
    if not isinstance(guidance, (int, float)) or not math.isfinite(guidance) or guidance < 1:
        raise ValueError("Guidance must be a finite number at least 1.")
    if options["encoder_device"] not in ("default", "cpu"):
        raise ValueError("The text encoder device must be default or cpu.")
    has_negative_prompt = bool(negative_prompt.strip()) or (mode == "character" and not turbo)
    if guidance == 1 and has_negative_prompt:
        raise ValueError("A negative prompt requires guidance above 1. Use the standard preset.")
    if turbo and (options["steps"], guidance, options["sampler"]) != (8, 1.0, "euler"):
        raise ValueError("The Turbo preset uses 8 steps, CFG 1.0 and the Euler sampler.")
    reference_resolution = getattr(args, "reference_resolution", None)
    if reference_resolution is None:
        reference_resolution = saved_settings.get("reference_resolution", qwen_image.REFERENCE_RESOLUTION)
    if type(reference_resolution) is not int or not 0 <= reference_resolution <= 4096 or reference_resolution % 32:
        raise ValueError("Reference resolution must be a multiple of 32 between 0 and 4096.")
    options["reference_resolution"] = reference_resolution
    style = {}
    explicit_profile = getattr(args, "style_profile", None)
    for key in ("style_profile", "style_block", "style_strength", "style_tokens", "style_lora"):
        value = getattr(args, key, None)
        style[key] = saved_settings.get(key) if value is None else value
    if explicit_profile is not None and explicit_profile != saved_settings.get("style_profile"):
        for key in ("style_block", "style_strength", "style_tokens"):
            style[key] = getattr(args, key, None)
    supports_steering = options["checkpoint"] == qwen_image.CHECKPOINT
    if (style["style_profile"] is None and supports_steering
            and not saved_settings and getattr(args, "from_plan", None) is None):
        style["style_profile"] = qwen_image.EXPANDED_GAME_STYLE_PROFILE
    if style["style_profile"] or style["style_lora"]:
        if not supports_steering:
            raise ValueError("Style steering requires the ChatR step90000 Q4 model.")
        if turbo and (style["style_tokens"] or style["style_lora"]):
            raise ValueError("Learned style tokens and custom style LoRA require the standard preset.")
        for key in ("style_profile", "style_lora"):
            value = style[key]
            if value is not None and (not isinstance(value, str) or not value.endswith(".safetensors")):
                raise ValueError("Style artifacts must be safetensors filenames in ComfyUI models/loras.")
    if style["style_profile"]:
        game_profile = style["style_profile"] in (
            qwen_image.GAME_STYLE_PROFILE, qwen_image.EXPANDED_GAME_STYLE_PROFILE,
        )
        block = style["style_block"]
        if block is None:
            block = qwen_image.GAME_STYLE_BLOCK if game_profile else 31
        strength = style["style_strength"]
        if strength is None:
            strength = qwen_image.GAME_STYLE_STRENGTH if game_profile else 0.5
        if type(block) is not int or block not in (12, 20, 28, 31):
            raise ValueError("The style pilot contains directions for blocks 12, 20, 28 and 31.")
        if game_profile and block != qwen_image.GAME_STYLE_BLOCK:
            raise ValueError(f"The built-in game profiles contain directions for block {qwen_image.GAME_STYLE_BLOCK}.")
        if type(strength) not in (int, float) or not -2 <= strength <= 2:
            raise ValueError("Style strength must be between -2 and 2.")
        if style["style_tokens"] is not None and type(style["style_tokens"]) is not bool:
            raise ValueError("Style token selection must be boolean.")
        if style["style_tokens"] and block != 31:
            raise ValueError("The learned style tokens belong to block 31.")
        options.update(style_profile=style["style_profile"], style_block=block,
                       style_strength=strength, style_tokens=bool(style["style_tokens"]))
    elif any(style[key] is not None for key in ("style_block", "style_strength", "style_tokens")):
        raise ValueError("Style block, strength and tokens require a style profile.")
    elif style["style_profile"] == "":
        options["style_profile"] = ""
    if style["style_lora"]:
        options["style_lora"] = style["style_lora"]
    return options


def main():
    runs_dir = ROOT_DIR / "runs"
    default_plan = runs_dir / "default-plan.json"
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With no input, replay runs/default-plan.json when it exists.",
    )
    inputs = parser.add_mutually_exclusive_group(required=not default_plan.is_file())
    inputs.add_argument("request", nargs="?", help="Character or scene brief in Korean or English.")
    inputs.add_argument("--prompt-file", type=Path, help="Render a finalized prompt with an optional Negative prompt section.")
    inputs.add_argument("--from-plan", type=Path, help="Replay a JSON record from --plan-only or run.json.")
    inputs.add_argument("--resume-run", type=Path, help="Collect an existing ComfyUI job using its run.json.")
    parser.add_argument("--plan-only", action="store_true", help="Print the plan and English prompt without rendering.")
    parser.add_argument("--mode", choices=MODES, help="Character defaults for briefs, scene defaults for finalized files.")
    parser.add_argument("--reference", type=Path, action="append", help="Reference image for editing. Repeat for more images.")
    parser.add_argument("--reference-resolution", type=int,
                        help="Reference image resize target (default: 1024; 0 keeps native size).")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--preset", choices=("standard", "turbo"),
                        help="Turbo is the default for new renders with compatible settings.")
    parser.add_argument("--sampler", choices=("er_sde", "euler"))
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--style-profile",
                          help="Qwen PCA profile filename. New ChatR Q4 renders default to the expanded game profile.")
    profiles.add_argument("--no-style-profile", dest="style_profile", action="store_const", const="",
                          help="Disable PCA steering for this render, including saved settings.")
    parser.add_argument("--style-block", type=int, help="PCA steering block index (game profile: 20, otherwise: 31).")
    parser.add_argument("--style-strength", type=float, help="PCA steering strength (game profile: 1.75, otherwise: 0.5).")
    parser.add_argument("--style-tokens", action=argparse.BooleanOptionalAction, help="Enable the learned style tokens.")
    parser.add_argument("--style-lora", help="Qwen pilot rank-4 LoRA filename in ComfyUI models/loras.")
    parser.add_argument("--checkpoint", help="Diffusion model filename in ComfyUI.")
    parser.add_argument("--text-encoder", help="Text encoder filename in ComfyUI.")
    parser.add_argument("--encoder-device", choices=("default", "cpu"))
    parser.add_argument("--vae", help="VAE filename in ComfyUI.")
    parser.add_argument("--comfy-url", help="ComfyUI server URL (default: http://127.0.0.1:8188).")
    parser.add_argument("--timeout", type=float, help="Seconds to wait (3600 for character renders, otherwise 1800).")
    parser.add_argument("--output-dir", type=Path, default=runs_dir)
    args = parser.parse_args()
    if all(value is None for value in (args.request, args.prompt_file, args.from_plan, args.resume_run)):
        args.from_plan = default_plan
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Timeout must be a positive finite number.")

    try:
        if args.resume_run is not None:
            print(qwen_image.collect(args.resume_run.resolve(), args.timeout or 1800))
            return
        record, saved = load_scene(args)
        mode = record["mode"]
        record["settings"] = render_settings(
            args, saved.get("settings", {}), record["negative_prompt_en"], mode,
        )
        if mode == "character":
            apply_character_defaults(record, include_negatives=record["settings"]["preset"] != "turbo")
        record["references"] = qwen_image.resolve_references(args.reference, saved.get("references", []))
        if args.plan_only:
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            comfy_url = args.comfy_url or saved.get("comfy_url") or qwen_image.COMFY_URL
            timeout = args.timeout or (3600 if mode == "character" else 1800)
            print(qwen_image.render(record, args.output_dir, comfy_url, timeout))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
