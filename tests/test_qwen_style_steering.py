import unittest

import torch

from qwen_image import CHECKPOINT, TEXT_ENCODER, VAE, build_workflow
from qwen_style_steering import StyleSteering, StyleTokens, make_block_patch, paired_pca


class StyleSteeringTest(unittest.TestCase):
    def test_pair_pca_sign_follows_the_target(self):
        contrasts = torch.tensor([[2.0, 1, 0], [2, -1, 0], [2, 0, 0]])
        direction, magnitude, _ = paired_pca(contrasts, rank=1)
        reverse, _, _ = paired_pca(-contrasts, rank=1)
        torch.testing.assert_close(direction, torch.tensor([1.0, 0, 0]))
        torch.testing.assert_close(direction, -reverse)
        self.assertEqual(float(magnitude), 2.0)

    def test_prefix_is_preserved_and_only_generated_tokens_are_steered(self):
        steering = StyleSteering(torch.tensor([0.35, 0.70]), torch.tensor([[1., 0], [1., 0]]), torch.ones(2))
        hidden = torch.ones(2, 7, 2)
        state = {"img": hidden, "x": torch.zeros(2, 64, 1, 3), "block_index": 31,
                 "transformer_options": {"sigmas": torch.tensor([0.35])}}
        self.assertIs(make_block_patch(steering, 31, 0)(state)["img"], hidden)
        self.assertIs(make_block_patch(steering, 28, 1)(state)["img"], hidden)
        tokens = StyleTokens(2, torch.Generator().manual_seed(12))
        pca_only = make_block_patch(steering, 31, 1)(state)["img"]
        combined = make_block_patch(steering, 31, 1, tokens)(state)["img"]
        torch.testing.assert_close(pca_only, combined)
        combined.sum().backward()
        self.assertGreater(float(tokens.values.grad.abs().sum()), 0)
        with torch.no_grad():
            tokens.values.fill_(0.5)
        combined = make_block_patch(steering, 31, 1, tokens)(state)["img"]
        torch.testing.assert_close(hidden[:, :-3], combined[:, :-3])
        torch.testing.assert_close(hidden[..., 1], combined[..., 1])
        self.assertTrue((combined[:, -3:, 0] > pca_only[:, -3:, 0]).all())
        self.assertLessEqual(float((combined.detach() - hidden).square().mean(-1).sqrt().max()), 0.08)

    def test_batched_cfg_reuses_the_noise_levels_for_both_branches(self):
        steering = StyleSteering(torch.tensor([0.35, 0.70]), torch.tensor([[1., 0], [0., 1.]]), torch.ones(2))
        hidden = torch.ones(4, 1, 2)
        steered = steering(hidden, torch.tensor([0.35, 0.70]), 1)
        torch.testing.assert_close(steered[:2], steered[2:])
        self.assertGreater(float(steered[0, 0, 0]), float(steered[0, 0, 1]))
        self.assertLess(float(steered[1, 0, 0]), float(steered[1, 0, 1]))

    def test_comfy_graph_keeps_cfg_and_negative_for_all_variants(self):
        settings = {"width": 256, "height": 384, "checkpoint": CHECKPOINT, "vae": VAE, "text_encoder": TEXT_ENCODER,
                    "encoder_device": "cpu", "preset": "standard", "seed": 42, "steps": 8, "guidance": 5.0,
                    "sampler": "euler"}
        for strength, use_tokens, use_lora in ((0, False, False), (1, False, False), (1, True, False),
                                               (1, False, True), (1, True, True)):
            style = {"style_profile": "profile.safetensors", "style_block": 31, "style_strength": strength,
                     "style_tokens": use_tokens, "style_lora": "lora.safetensors" if use_lora else None}
            graph = build_workflow({"settings": settings | style, "prompt_en": "portrait", "negative_prompt_en": "3d"},
                                   [], "test")
            self.assertEqual(graph["4"]["inputs"]["negative_prompt"], "3d")
            self.assertEqual(graph["8"]["inputs"]["cfg"], 5.0)
            self.assertEqual(graph["12"]["inputs"]["use_tokens"], use_tokens)
            self.assertEqual(graph["6"]["inputs"]["device"], "off")
            self.assertEqual("13" in graph, use_lora)


if __name__ == "__main__":
    unittest.main()
