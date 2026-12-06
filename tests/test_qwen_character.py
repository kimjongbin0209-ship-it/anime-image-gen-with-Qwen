from contextlib import redirect_stdout
from itertools import product
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from anime_pipeline import (
    CHARACTER_NEGATIVES, CHARACTER_PROMPT, apply_character_defaults, compile_plan, main,
    plan_with_ollama, render_settings,
)
from qwen_image import (
    EXPANDED_GAME_STYLE_PROFILE, GAME_STYLE_BLOCK, GAME_STYLE_PROFILE, GAME_STYLE_STRENGTH,
    TURBO_LORA, build_workflow,
)

RENDER_ARGUMENTS = dict.fromkeys((
    "preset", "width", "height", "seed", "steps", "guidance", "sampler",
    "checkpoint", "text_encoder", "encoder_device", "vae",
))


class CharacterModeTest(unittest.TestCase):
    def test_scene_and_character_use_the_selected_game_profile(self):
        for mode, override in product(("scene", "character"), (None, GAME_STYLE_PROFILE, EXPANDED_GAME_STYLE_PROFILE)):
            with self.subTest(mode=mode, override=override):
                args = SimpleNamespace(**RENDER_ARGUMENTS, style_profile=override)
                profile = override or EXPANDED_GAME_STYLE_PROFILE
                settings = render_settings(args, {}, "photograph", mode)
                self.assertEqual(settings["style_profile"], profile)
                self.assertEqual(settings["style_block"], GAME_STYLE_BLOCK)
                self.assertEqual(settings["style_strength"], GAME_STYLE_STRENGTH)
                record = {"settings": settings, "mode": mode, "prompt_en": "an illustrator",
                          "negative_prompt_en": "photograph"}
                nodes = build_workflow(record, [], "test")
                self.assertEqual(nodes["6"]["inputs"]["model"], ["12", 0])
                self.assertEqual(nodes["12"]["inputs"]["profile"], profile)
                self.assertEqual(nodes["4"]["inputs"]["negative_prompt"], "photograph")
                self.assertEqual(nodes["8"]["inputs"]["cfg"], 5.0)
                self.assertEqual(nodes["10"]["inputs"]["images"],
                                 ["14", 0] if mode == "character" else ["9", 0])
                if mode == "character":
                    self.assertEqual(nodes["14"]["class_type"], "QwenCharacterCutout")

                args.style_profile = ""
                record["settings"] = render_settings(args, settings, "photograph", mode)
                self.assertEqual(record["settings"]["style_profile"], "")
                self.assertNotIn("12", build_workflow(record, [], "test"))

    def test_default_style_profile_respects_replay_and_checkpoint_support(self):
        for overrides, saved, expected in (
            ({"from_plan": "legacy.json"}, {}, None),
            ({"from_plan": "legacy.json"}, {"width": 768}, None),
            ({"from_plan": "off.json"}, {"style_profile": ""}, ""),
            ({"from_plan": "pilot.json"}, {"style_profile": GAME_STYLE_PROFILE}, GAME_STYLE_PROFILE),
            ({"preset": "turbo"}, {}, EXPANDED_GAME_STYLE_PROFILE),
            ({"preset": "turbo", "style_profile": ""}, {}, ""),
            ({"from_plan": "legacy-turbo.json"}, {"preset": "turbo"}, None),
            ({"from_plan": "legacy-turbo.json", "style_profile": EXPANDED_GAME_STYLE_PROFILE},
             {"preset": "turbo"}, EXPANDED_GAME_STYLE_PROFILE),
            ({"checkpoint": "another-model.gguf"}, {}, None),
        ):
            with self.subTest(overrides=overrides, saved=saved):
                args = SimpleNamespace(**(RENDER_ARGUMENTS | overrides))
                self.assertEqual(render_settings(args, saved, "").get("style_profile"), expected)

    def test_new_renders_default_to_turbo_when_the_settings_allow_it(self):
        for overrides, negative, preset in (
            ({}, "", "turbo"),
            ({}, "watermark", "standard"),
            ({"steps": 18}, "", "standard"),
            ({"guidance": 5.0}, "", "standard"),
            ({"sampler": "er_sde"}, "", "standard"),
            ({"checkpoint": "other.gguf"}, "", "standard"),
            ({"preset": "standard"}, "", "standard"),
        ):
            with self.subTest(overrides=overrides, negative=negative):
                args = SimpleNamespace(**(RENDER_ARGUMENTS | overrides))
                self.assertEqual(render_settings(args, {}, negative)["preset"], preset)

    def test_character_plan_keeps_foreground_and_lighting(self):
        plan = {
            "scene_en": "A dark room with moonlight through the window and shallow depth of field",
            "subjects": [{"placement_en": "Centered", "description_en": "A woman seated in a velvet chair"}],
            "constraints_en": ["Cool moonlight on her shoulders"],
            "style_en": "Deep colors, natural skin texture", "global_exclusions_en": [], "image_text": [],
        }
        character = compile_plan("test", plan, "character")
        apply_character_defaults(character)
        self.assertIn("velvet chair", character["prompt_en"])
        self.assertIn("Cool moonlight on her shoulders", character["prompt_en"])
        self.assertIn("subtle painted skin shading", character["prompt_en"])
        self.assertNotIn("dark room", character["prompt_en"])
        self.assertNotIn("natural skin texture", character["prompt_en"])
        self.assertEqual(character["negative_prompt_en"], ", ".join(CHARACTER_NEGATIVES))
        self.assertIn(plan["scene_en"], compile_plan("test", plan, "scene")["prompt_en"])

    def test_character_exclusions_follow_the_positive_plan(self):
        request = "A woman kneeling in a yellow raincoat."
        positive = {
            "scene_en": "",
            "subjects": [{"placement_en": "", "description_en": request}],
            "constraints_en": ["kneeling", "yellow raincoat"],
            "style_en": "",
            "global_exclusions_en": [],
            "image_text": [{"text": "RAIN GEAR", "placement_en": "on the coat"}],
        }
        specific_exclusions = ["red raincoat", "standing pose"]
        with patch("anime_pipeline.ollama_json", side_effect=[
            positive,
            {
                "clothing": [{"source": "yellow raincoat", "unwanted_en": "red raincoat"}],
                "pose": [{"source": "kneeling", "unwanted_en": "standing pose"}],
                "hands": [],
                "other": [{"source": "looking toward the floor", "unwanted_en": "eye contact"}],
            },
        ]) as ollama:
            plan = plan_with_ollama(request, "character")

        exclusion_request = json.loads(ollama.call_args_list[1].args[1])
        self.assertEqual(exclusion_request["brief"], request)
        self.assertEqual(exclusion_request["requirements_en"], positive["constraints_en"])
        self.assertEqual(plan["image_text"], [])
        record = compile_plan(request, plan, "character")
        apply_character_defaults(record)
        self.assertEqual(record["negative_prompt_en"], ", ".join((*CHARACTER_NEGATIVES, *specific_exclusions)))

    def test_character_turbo_plans_once_and_replays_the_reference_resolution(self):
        request = "A woman in a yellow raincoat."
        plan = {
            "scene_en": "", "subjects": [{"placement_en": "", "description_en": request}],
            "constraints_en": [], "style_en": "", "global_exclusions_en": [], "image_text": [],
        }
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.png"
            reference.write_bytes(b"reference contents")
            argv = ["anime_pipeline.py", "--plan-only", "--reference", str(reference),
                    "--reference-resolution", "512", request]
            with (patch("sys.argv", argv), patch("anime_pipeline.ollama_json", return_value=plan) as ollama,
                  redirect_stdout(io.StringIO()) as output):
                main()
            ollama.assert_called_once()
            saved = Path(directory) / "plan.json"
            saved.write_text(output.getvalue(), encoding="utf-8")
            argv = ["anime_pipeline.py", "--from-plan", str(saved), "--plan-only"]
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as output:
                main()
            record = json.loads(output.getvalue())
            self.assertEqual(record, json.loads(saved.read_text(encoding="utf-8")))

        self.assertEqual(record["prompt_en"], f"{CHARACTER_PROMPT} {request}")
        self.assertEqual(record["negative_prompt_en"], "")
        nodes = build_workflow(record, ["uploaded.png"], "test")
        self.assertEqual(nodes["4"]["inputs"]["resolution"], 512)
        self.assertEqual(nodes["11"]["inputs"]["lora_name"], TURBO_LORA)
        self.assertEqual(nodes["12"]["inputs"]["model"], ["11", 0])
        self.assertEqual(nodes["12"]["inputs"]["profile"], EXPANDED_GAME_STYLE_PROFILE)
        self.assertEqual(nodes["12"]["inputs"]["block"], GAME_STYLE_BLOCK)
        self.assertEqual(nodes["12"]["inputs"]["strength"], GAME_STYLE_STRENGTH)
        self.assertEqual(nodes["6"]["inputs"]["model"], ["12", 0])
        self.assertEqual(nodes["6"]["inputs"]["device"], "off")
        self.assertEqual(nodes["8"]["inputs"]["steps"], 8)
        self.assertEqual(nodes["8"]["inputs"]["cfg"], 1.0)
        self.assertEqual(nodes["10"]["inputs"]["images"], ["14", 0])

    def test_turbo_rejects_explicit_negative_prompts(self):
        args = SimpleNamespace(**(RENDER_ARGUMENTS | {"preset": "turbo"}))
        with self.assertRaisesRegex(ValueError, "A negative prompt requires guidance above 1"):
            render_settings(args, {}, "open-mouth grin", "character")


if __name__ == "__main__":
    unittest.main()
