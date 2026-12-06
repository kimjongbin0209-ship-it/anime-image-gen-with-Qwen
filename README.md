# Anime Image Generation with Qwen

A local research pipeline for anime scene generation, transparent character art, and reference-guided editing with Qwen-Image-2.1. It combines bilingual prompt planning, PCA-based style steering, and Metal weight reconstruction. The benchmarks compare portable GGUF with Metal and measure 8-step Turbo rendering on Apple Silicon.

![Turbo-generated park scene, transparent character cutout, and the edit that uses both images as references](docs/figures/generation-examples.jpg)

*Figure 1. All three images were generated with 8-step Turbo on Metal. The edit on the right uses the cutout for character identity and the park scene for composition and lighting. The checkerboard shows the cutout's alpha channel.*

## Pipeline

![Ollama prompt planning and Metal reconstruction feed separate Standard and FastGen render paths. The offline PCA calibration feeds Standard. In the Turbo outputs, arrows link the cutout to both edits and the park scene to the two-reference edit.](docs/figures/pipeline-workflow.png)

*Figure 2. Standard applies a PCA-calibrated residual during denoising. FastGen uses the Turbo LoRA. The one-reference edit reuses the Turbo cutout. The two-reference edit reuses the cutout and the Turbo park scene.*

Local Qwen3.5 in Ollama turns a Korean or English brief into an English render plan. For a new character, the planner fills in unspecified visual details such as pose and expression. The standard character preset uses a second planning pass to derive negative prompts from the brief and proposed design, then adds cutout defaults. Finalized prompt files and saved plans bypass Ollama. The encoder assigns edit images to ordered reference slots as latents.

To fit the style profile, we measure foreground-weighted activation differences between matched target and contrast images at two noise levels. We apply SVD to the normalized differences and project the mean contrast onto the top three principal directions. During standard denoising, a ComfyUI node interpolates and scales the calibrated directions by noise level, then adds a bounded residual to generated image tokens at DiT block 20. The benchmark uses strength 1.75. [PCA fit and residual](qwen_style_steering.py) · [ComfyUI node](qwen_style_comfy_node.py)

The Metal kernel reconstructs eligible Q4_K and Q6_K weights on MPS. It follows the portable decoder's FP16 rounding before writing FP16 or BF16 weights for PyTorch Linear. [Metal kernel](qwen_mps_kquant.metal)

## GGUF and Metal benchmark

The background scene and transparent character matched in all four RGBA channels. Both reference edits produced pixel differences. Metal shortened ComfyUI's measured execution time in all four pairs, with savings from **3.1% to 20.7%**.

| Generation task | Output | Portable GGUF | Metal | Time saved | RGBA pixels changed |
| --- | --- | ---: | ---: | ---: | ---: |
| Background scene | 1024 × 1024 | 19m 27s | 15m 36s | 19.8% | 0 / 1,048,576 |
| Transparent character | 1024 × 1536 | 28m 15s | 24m 50s | 12.1% | 0 / 1,572,864 |
| Edit with one reference | 1024 × 1024 | 36m 59s | 35m 49s | 3.1% | 1,037,612 / 1,048,576 (99.0%) |
| Edit with two references | 1024 × 1024 | 2h 18m 43s | 1h 49m 57s | 20.7% | 990,754 / 1,048,576 (94.5%) |

![Grouped horizontal bars compare portable GGUF and Metal execution times across four tasks, with a second panel showing percentage time saved](docs/figures/render-times.png)

*Figure 3. ComfyUI execution-event times in minutes. Each bar represents the first job in a fresh server process.*

![Two rows compare reference edits made with portable GGUF and Metal. The heatmaps show where the RGB channel values differ](docs/figures/reference-edits.jpg)

*Figure 4. The one-reference and two-reference edits preserve the broad character design and composition at this display scale. The heatmaps show the largest absolute RGB channel difference at each pixel on a scale capped at 64. The table counts a pixel when any RGBA channel differs, including by one 8-bit level.*

### Experimental protocol

The runs used an **Apple M4 Pro with 24 GB of unified memory**, PyTorch 2.14.0, and ComfyUI 0.46.0. Both paths used the ChatR Labs Q4_K_M checkpoint, the same CPU text encoder and RGBA VAE, and MPS for diffusion.

- **Sampling.** 35 steps, seed 42, CFG 5.0, `er_sde` with the `simple` scheduler, and the included game-art PCA profile at block 20 with strength 1.75. This workflow runs with the Qwen K/V cache disabled.
- **Conditioning.** Within each pair, the positive prompt, negative prompt, and ordered reference files were identical. The one-reference edit used the portable GGUF cutout to preserve the character while changing her expression and gesture. The two-reference edit added the portable GGUF park scene as a background and lighting reference.
- **Reference input size.** The one-reference pair used a reference-encoding setting of 1024. The initial two-reference Metal run stalled under memory swapping at 1024, so both paths in the completed two-reference pair used 768. Each edit still produced a 1024 × 1024 output.
- **Timing.** Each backend was run once per case in a fresh ComfyUI process, with backend order alternating by case. The table uses the time between ComfyUI's execution start and success events. For the two-reference Metal run, the server's elapsed-time counter reported 1h 41m 27s and a 26.9% reduction. Its event timestamps reported 1h 49m 57s.
- **Pixel comparison.** We decoded each PNG to 8-bit RGBA and compared all pixels. The largest channel differences in the one-reference and two-reference cases were 195 and 47, respectively, on a 0–255 scale.

The benchmark covers one character brief and one run per backend per case. The source of the pixel differences in reference edits remains undetermined.

## FastGen benchmark

Both presets ran on Metal. Each pair used the same compiled positive prompt, seed 42, output dimensions, and ordered references. The edits used the same 35-step reference images as the backend benchmark. Standard used 35 `er_sde` steps at CFG 5.0 with negative prompts and PCA style steering. Turbo used the Turbo LoRA and 8 Euler steps at CFG 1.0.

| Task | Output size | 35-step Standard (first) | 8-step Turbo (first) | 8-step Turbo (warm) |
| --- | --- | ---: | ---: | ---: |
| Background scene | 1024 × 1024 | 15m 36s | 2m 20s | **1m 57s** |
| Transparent character | 1024 × 1536 | 24m 50s | 3m 29s | — |
| Edit with one reference | 1024 × 1024 | 35m 49s | 4m 52s | — |
| Edit with two references | 1024 × 1024 | 1h 49m 57s | 5m 22s | — |

Times come from ComfyUI execution events. Each first render was the first job in a fresh server process. We measured a warm run for the scene after priming the server with a different seed. The measured job reused upstream nodes and ran all eight denoising steps. Its decoded RGBA pixels matched the first Turbo render exactly.

![One-reference and two-reference edits made with 35-step Standard and 8-step Turbo on Metal, with a maximum absolute RGB difference heatmap for each pair](docs/figures/reference-edits-standard-vs-turbo.jpg)

*Figure 5. The two presets retain the character's hair and outfit in both edits, with differences in gesture, framing, and lighting. As in Figure 4, each heatmap shows the largest absolute RGB channel difference per pixel, with values of 64 or higher sharing the top color.*

### Turbo-generated references

We also rendered both edits with Turbo-generated references. The one-reference edit uses the transparent cutout as its character reference. The two-reference edit adds the park scene as its second reference and is shown in Figure 1.

![One-reference and two-reference edits from the Standard and Turbo pipelines, each using its own preset to generate the references, with RGB difference heatmaps](docs/figures/reference-edits-end-to-end.jpg)

*Figure 6. End-to-end comparison on Metal. Standard uses 35-step sampling and 35-step references. Turbo uses 8-step sampling and Turbo references. Within each row, the positive prompt, seed, output size, and reference-encoding resolution are held fixed. The heatmaps use the same maximum absolute RGB difference metric and 0–64 display scale as Figure 5.*

## Run locally

### Install ComfyUI and the custom nodes

Use Python 3.12 for the benchmark environment. The Metal path needs an Apple Silicon Mac with MPS and a PyTorch build that exposes `torch.mps.compile_shader`. The upstream instructions cover installation on Apple Silicon. [ComfyUI on macOS](https://docs.comfy.org/installation/desktop/macos)

```bash
git clone https://github.com/kimjongbin0209-ship-it/anime-image-gen-with-Qwen.git
cd anime-image-gen-with-Qwen

git clone --branch v0.46.0 --depth 1 https://github.com/Comfy-Org/ComfyUI.git .qwen-local/ComfyUI
git clone https://github.com/molbal/ComfyUI-GGUF.git \
  .qwen-local/ComfyUI/custom_nodes/ComfyUI-GGUF-Reboot
git -C .qwen-local/ComfyUI/custom_nodes/ComfyUI-GGUF-Reboot \
  checkout 3ae2b682c5fdb77609171ceb66cc93f18b976ba1

python3.12 -m venv .qwen-local/venv
source .qwen-local/venv/bin/activate
python -m pip install \
  -r .qwen-local/ComfyUI/requirements.txt \
  -r .qwen-local/ComfyUI/custom_nodes/ComfyUI-GGUF-Reboot/requirements.txt
ln -s ../../../qwen_style_comfy_node.py \
  .qwen-local/ComfyUI/custom_nodes/qwen_style_comfy_node.py
```

### Get the model files

Place the files at the paths below, relative to `.qwen-local/ComfyUI/`. The checkpoint, encoder, and VAE are about 14.5 GB together. Their upstream cards identify the Qwen Research License. [ChatR Labs model card](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) · [Comfy-Org model card](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)

| Component | Path inside ComfyUI |
| --- | --- |
| [ChatR Labs Q4_K_M checkpoint](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/blob/main/qwen-image-2.1-step90000-Q4_K_M.gguf) | `models/diffusion_models/qwen-image-2.1-step90000-Q4_K_M.gguf` |
| [Qwen3-VL 8B INT8 text encoder](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors) | `models/text_encoders/qwen3vl_8b_int8_convrot.safetensors` |
| [Qwen-Image-2.1 RGBA VAE](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors) | `models/vae/qwen_image_2.1_vae_bf16.safetensors` |
| [BiRefNet cutout fallback](https://huggingface.co/Comfy-Org/BiRefNet/blob/main/background_removal/birefnet.safetensors) | `models/background_removal/birefnet.safetensors` |

### Start a backend

Run one server from the repository root. For a paired benchmark, stop the server between runs and start the other backend with the same options.

<details>
<summary>Portable GGUF</summary>

```bash
COMFYUI_GGUF_KQUANT_BACKEND=off \
  .qwen-local/venv/bin/python .qwen-local/ComfyUI/main.py \
  --listen 127.0.0.1 --port 8188 --disable-auto-launch --offline \
  --lowvram --disable-smart-memory
```

</details>

<details>
<summary>Metal</summary>

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" COMFYUI_GGUF_KQUANT_BACKEND=qwen_mps_kquant \
  .qwen-local/venv/bin/python .qwen-local/ComfyUI/main.py \
  --listen 127.0.0.1 --port 8188 --disable-auto-launch --offline \
  --lowvram --disable-smart-memory
```

</details>

### Generate and edit

A finalized prompt file can be rendered with the local ComfyUI server alone. The example below uses the benchmark character for a transparent cutout.

```bash
mkdir -p runs
cat > runs/character.txt <<'EOF'
Prompt:
A cheerful young adult woman with a high coral-pink ponytail and round reddish-brown eyes. She wears a pale pink zip-up hoodie over a white T-shirt, a denim skirt, and lightweight sneakers. Draw her in a relaxed full-body pose with a bright, slightly flustered smile.

Negative prompt:
extra fingers, fused fingers, watermark
EOF
python3 anime_pipeline.py --mode character --prompt-file runs/character.txt \
  --preset standard --seed 42 --timeout 21600
```

For a background scene, use `--mode scene` and add a location to the prompt. For edits, add `--reference path/to/image.png` once per image, in the order used by the prompt's `<image1>` and `<image2>` references. Set `--reference-resolution 768` to reproduce the two-reference memory setting.

Each run writes `image.png`, `run.json`, and `workflow_api.json` under `runs/`. The run record saves the prompts, settings, and reference hashes. Pass it to `--from-plan` to replay it or to `--resume-run` to collect a pending job from its server. To plan plain-language briefs, start local Ollama on port 11434 with `qwen3.5:4b` available and pass the brief directly to `anime_pipeline.py`. [Ollama CLI](https://docs.ollama.com/cli)

```bash
.qwen-local/venv/bin/python -m unittest discover -s tests
```
