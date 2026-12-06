"""Submit a reproducible Qwen-Image-2.1 workflow to a local ComfyUI server."""

import hashlib
import json
import mimetypes
import struct
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


MODEL_REPO = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"
CHECKPOINT = "qwen-image-2.1-step90000-Q4_K_M.gguf"
TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"
GAME_STYLE_PROFILE = "qwen21-game-style-cfcc140d5f81.safetensors"
EXPANDED_GAME_STYLE_PROFILE = "qwen21-game-expanded-7cf94678a2b0.safetensors"
GAME_STYLE_BLOCK = 20
GAME_STYLE_STRENGTH = 1.75
TURBO_LORA = "chatrlabs-omni-turbo-8step-fp32.safetensors"
REFERENCE_RESOLUTION = 1024
COMFY_URL = "http://127.0.0.1:8188"
OUTPUT_NODE = "10"
CUTOUT_NODE = "14"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def write_json(path, record):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        json.dump(record, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def build_workflow(record, uploaded_references, filename_prefix):
    settings = record["settings"]
    width, height = settings["width"], settings["height"]
    checkpoint = settings["checkpoint"]
    turbo = settings["preset"] == "turbo"
    if checkpoint.lower().endswith(".gguf"):
        model_loader = node("UnetLoaderGGUF", unet_name=checkpoint)
    else:
        model_loader = node("UNETLoader", unet_name=checkpoint, weight_dtype="default")

    workflow = {
        "1": model_loader,
        "2": node(
            "CLIPLoader", clip_name=settings["text_encoder"], type="qwen_image",
            device=settings["encoder_device"],
        ),
        "3": node("VAELoader", vae_name=settings["vae"]),
        "4": node(
            "TextEncodeQwenImage21", clip=["2", 0], prompt=record["prompt_en"],
            negative_prompt=record["negative_prompt_en"] or " ", resolution=REFERENCE_RESOLUTION,
        ),
        "5": node("EmptyLatentImage", width=width, height=height, batch_size=1),
        "6": node("QwenImage21Cache", model=["1", 0], device="auto", dtype="default"),
        "7": node(
            "ModelSamplingFlux", model=["6", 0], width=width, height=height,
            max_shift=0.6935483870967742, base_shift=0.5,
        ),
        "8": node(
            "KSampler", model=["7", 0], positive=["4", 0], negative=["4", 1],
            latent_image=["5", 0], seed=settings["seed"], steps=settings["steps"],
            cfg=settings["guidance"], sampler_name=settings["sampler"],
            scheduler="simple", denoise=1.0,
        ),
        "9": node("VAEDecode", samples=["8", 0], vae=["3", 0]),
        OUTPUT_NODE: node("SaveImage", images=["9", 0], filename_prefix=filename_prefix),
    }
    if turbo:
        workflow["11"] = node(
            "LoraLoaderBypassModelOnly", model=["1", 0], lora_name=TURBO_LORA,
            strength_model=1.0,
        )
        workflow["6"]["inputs"]["model"] = ["11", 0]

    if settings.get("style_profile"):
        workflow["12"] = node(
            "QwenImage21StyleSteering", model=workflow["6"]["inputs"]["model"],
            profile=settings["style_profile"], block=settings["style_block"],
            strength=settings["style_strength"], use_tokens=settings["style_tokens"],
        )
        workflow["6"]["inputs"].update(model=["12", 0], device="off")
    if settings.get("style_lora"):
        workflow["13"] = node(
            "LoraLoaderBypassModelOnly", model=workflow["6"]["inputs"]["model"],
            lora_name=settings["style_lora"], strength_model=1.0,
        )
        workflow["6"]["inputs"].update(model=["13", 0], device="off")

    if record.get("mode") == "character":
        workflow[CUTOUT_NODE] = node("QwenCharacterCutout", image=["9", 0])
        workflow[OUTPUT_NODE]["inputs"]["images"] = [CUTOUT_NODE, 0]

    if uploaded_references:
        conditioning = workflow["4"]["inputs"]
        conditioning.update(vae=["3", 0], resolution=settings.get("reference_resolution", REFERENCE_RESOLUTION))
        for index, reference in enumerate(uploaded_references, start=1):
            load_id = str(20 + (index - 1) * 2)
            alpha_id = str(int(load_id) + 1)
            workflow[load_id] = node("LoadImage", image=reference)
            workflow[alpha_id] = node(
                "JoinImageWithAlpha", image=[load_id, 0], alpha=[load_id, 1],
            )
            conditioning[f"images.image_{index}"] = [alpha_id, 0]
    return workflow


class ComfyClient:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, data=None, headers=None):
        request = Request(self.base_url + path, data=data, headers=headers or {})
        try:
            with self.opener.open(request, timeout=60) as response:
                return response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise ValueError(f"ComfyUI {path} returned HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError) as error:
            raise ValueError(f"Cannot reach ComfyUI at {self.base_url}: {error}") from error

    def json(self, path, payload=None):
        if payload is None:
            return json.loads(self.request(path))
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return json.loads(self.request(path, body, {"Content-Type": "application/json"}))

    def upload_reference(self, ref):
        path = Path(ref["path"])
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != ref["sha256"]:
            raise ValueError(f"Reference image changed before submission: {path}")
        safe_name = ref["sha256"] + path.suffix.lower()
        boundary = f"comfy-{uuid4().hex}"
        content_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{safe_name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        body = header + contents + f"\r\n--{boundary}--\r\n".encode("ascii")
        uploaded = json.loads(self.request(
            "/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        ))
        return "/".join(filter(None, (uploaded.get("subfolder"), uploaded["name"])))


def resolve_references(paths, saved_refs):
    replay = paths is None
    if paths is None:
        paths = [Path(item["path"]) for item in saved_refs]
    if len(paths) > 16:
        raise ValueError("Qwen-Image-2.1 accepts up to 16 reference images.")
    references = []
    for index, path in enumerate(paths):
        with path.open("rb") as stream:
            reference_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if replay and reference_hash != saved_refs[index]["sha256"]:
            raise ValueError(f"Reference image changed since the saved run: {path}")
        references.append({"path": str(path.resolve()), "sha256": reference_hash})
    return references


def render(record, output_dir, comfy_url, timeout):
    client = ComfyClient(comfy_url)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=output_dir.resolve()))
    record_path = run_dir / "run.json"
    prompt_id = str(uuid4())
    record.update(
        model_repo=MODEL_REPO, comfy_url=comfy_url, prompt_id=prompt_id,
        created_at=datetime.now(timezone.utc).isoformat(), status="preparing",
    )
    write_json(record_path, record)

    try:
        system = client.json("/system_stats").get("system", {})
        record["comfy_version"] = system.get("comfyui_version")
        accepted_references = [client.upload_reference(ref) for ref in record["references"]]
        workflow = build_workflow(record, accepted_references, f"qwen-pipeline/{run_dir.name}")
        write_json(run_dir / "workflow_api.json", workflow)
        record["status"] = "submitting"
        write_json(record_path, record)
        response = client.json("/prompt", {"prompt": workflow, "prompt_id": prompt_id})
        record.update(prompt_id=response["prompt_id"], status="queued")
        write_json(record_path, record)
    except (OSError, ValueError, KeyError) as error:
        record["error"] = str(error)
        write_json(record_path, record)
        raise ValueError(f"{error}\nRun record: {record_path}") from error

    print(f"Queued {record['prompt_id']} · {record_path}", file=sys.stderr, flush=True)
    return collect(record_path, timeout)


def collect(record_path, timeout):
    record = json.loads(record_path.read_text(encoding="utf-8"))
    try:
        prompt_id = record["prompt_id"]
        client = ComfyClient(record["comfy_url"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing ComfyUI job information in {record_path}") from error
    image_path = record_path.parent / "image.png"
    if record.get("status") == "complete" and image_path.is_file():
        return image_path

    started = monotonic()
    while monotonic() - started < timeout:
        run = client.json(f"/history/{quote(prompt_id, safe='')}").get(prompt_id)
        if run is not None:
            break
        sleep(2)
    else:
        raise ValueError(f"ComfyUI job {prompt_id} is still pending. Resume with --resume-run {record_path}")

    status = run.get("status", {})
    if status.get("status_str") == "error":
        detail = next((
            data.get("exception_message", "Unknown error")
            for event, data in status.get("messages", []) if event == "execution_error"
        ), "Unknown error")
        record.update(status="failed", error=detail)
        write_json(record_path, record)
        raise ValueError(f"ComfyUI job {prompt_id} failed: {detail}\nRun record: {record_path}")

    outputs = run.get("outputs", {})
    images = outputs.get(OUTPUT_NODE, {}).get("images", [])
    if len(images) != 1:
        raise ValueError(f"ComfyUI job {prompt_id} did not return exactly one image.")
    item = images[0]
    query = urlencode({key: item[key] for key in ("filename", "subfolder", "type") if key in item})
    data = client.request(f"/view?{query}")
    if len(data) < 33 or data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG returned by ComfyUI for {prompt_id}.")
    width, height, _, color_type = struct.unpack_from(">IIBB", data, 16)
    if (width, height) != (record["settings"]["width"], record["settings"]["height"]):
        raise ValueError(f"ComfyUI returned an unexpected image size: {width}×{height}.")
    cutout = outputs.get(CUTOUT_NODE, {}).get("cutout", [])
    with tempfile.NamedTemporaryFile(dir=image_path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(data)
    temporary.replace(image_path)
    completed_at = datetime.now(timezone.utc)
    record.pop("error", None)
    record.update(
        status="complete", completed_at=completed_at.isoformat(),
        elapsed_s=round((completed_at - datetime.fromisoformat(record["created_at"])).total_seconds(), 2),
        image={
            "filename": image_path.name, "width": width, "height": height,
            "has_alpha_channel": color_type in (4, 6),
        },
    )
    if cutout:
        record["image"]["cutout"] = cutout[0]
    timestamps = {event: data.get("timestamp") for event, data in status.get("messages", [])}
    start_ms = timestamps.get("execution_start")
    end_ms = timestamps.get("execution_success")
    if isinstance(start_ms, int) and isinstance(end_ms, int) and end_ms >= start_ms:
        record["comfy_execution_s"] = (end_ms - start_ms) / 1000
    write_json(record_path, record)
    return image_path
