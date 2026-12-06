import importlib.util
from pathlib import Path
import unittest

import torch

import qwen_mps_kquant as metal


class MpsKQuantTest(unittest.TestCase):
    def test_backend_requires_the_validated_format_and_decode_precision(self):
        valid = dict(qtype="Q4_K", device=torch.device("mps"), input_dtype=torch.bfloat16,
                     weight_shape=(16, 256), weight_dtype=torch.uint8)
        self.assertTrue(metal.supports(**valid))
        self.assertFalse(metal.supports(**(valid | {"device": torch.device("cpu")})))
        self.assertFalse(metal.supports(**(valid | {"qtype": "Q5_K"})))
        self.assertFalse(metal.should_use(dequant_dtype=torch.bfloat16))
        self.assertTrue(metal.should_use(dequant_dtype=torch.float16))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires a local Metal GPU")
    def test_metal_keeps_portable_fp16_rounding_for_both_output_dtypes(self):
        reference_path = (Path(__file__).resolve().parents[1] / ".qwen-local/ComfyUI/custom_nodes"
                          / "ComfyUI-GGUF-Reboot/dequant.py")
        if not reference_path.is_file() or importlib.util.find_spec("gguf") is None:
            self.skipTest("requires the local GGUF-Reboot decoder and gguf")

        spec = importlib.util.spec_from_file_location("gguf_reference", reference_path)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        generator = torch.Generator().manual_seed(21)
        scales = torch.tensor([2**-24, 2**-14, 0.002713, 0.032745], dtype=torch.float16)
        scale_bytes = scales.view(torch.uint8).reshape(-1, 2)
        for name in metal.QUANT_TYPES:
            qtype = reference.gguf.GGMLQuantizationType[name]
            block_size, type_size = reference.gguf.GGML_QUANT_SIZES[qtype]
            packed = torch.randint(0, 256, (len(scales), type_size), dtype=torch.uint8, generator=generator)
            if name == "Q4_K":
                packed[:, :2] = scale_bytes
                packed[:, 2:4] = scale_bytes.flip(0)
            else:
                packed[:, -2:] = scale_bytes
            packed = packed.to("mps")
            shape = (len(scales), block_size)
            expected = reference.dequantize(packed, qtype, shape)
            for dtype in metal.KERNEL_SUFFIXES:
                with self.subTest(qtype=name, output_dtype=dtype):
                    actual = metal.decode(packed, name, shape, dtype)
                    self.assertTrue(torch.equal(actual.cpu().view(torch.int16),
                                                expected.to(dtype).cpu().view(torch.int16)))


if __name__ == "__main__":
    unittest.main()
