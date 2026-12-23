"""CPU checks for the SwiGLU variant; no data download or GPU required."""

from dataclasses import asdict
import gc
import io
import os
from pathlib import Path
import subprocess
import unittest

import torch
import torch.nn.functional as F

from miniple.model import MiniPLE, MiniPLEConfig, SwiGLUMLP
from miniple.train import resolve_d_ff, validate_resume_model_config


def tiny_config(ffn_type="swiglu", d_ff=32):
    return MiniPLEConfig(
        vocab_size=64, max_seq_len=16, n_layers=2, d_model=16, d_ff=d_ff,
        ffn_type=ffn_type, n_heads=2, n_kv_heads=1, head_dim=8,
        local_window=8, attention_pattern="GL", ple_dim=4,
        attn_backend="sdpa", loss_backend="chunked",
    )


class SwiGLUTests(unittest.TestCase):
    def test_equal_actual_parameter_counts(self):
        for kind, width in (("relu2", 3072), ("swiglu", 2048)):
            with self.subTest(kind=kind):
                model = MiniPLE(MiniPLEConfig(ffn_type=kind, d_ff=width))
                self.assertEqual(sum(p.numel() for p in model.parameters()), 146_496_016)
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 146_496_016)
                del model
                gc.collect()

    def test_swiglu_formula_and_gate_gradients(self):
        torch.manual_seed(7)
        layer = SwiGLUMLP(tiny_config())
        x = torch.randn(2, 4, 16, requires_grad=True)
        h = layer.norm(x)
        expected = layer.w_down(F.silu(layer.w_gate(h)) * layer.w_up(h))
        torch.testing.assert_close(layer(x), expected)
        layer(x).square().sum().backward()
        for weight in (layer.w_gate.weight, layer.w_up.weight, layer.w_down.weight):
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_causality_and_checkpoint_roundtrip(self):
        torch.manual_seed(8)
        model = MiniPLE(tiny_config()).eval()
        with torch.no_grad():
            for block in model.blocks:
                block.attn.out_proj.weight.normal_(std=0.02)
                block.mlp.w_down.weight.normal_(std=0.02)
        tokens = torch.randint(0, 64, (1, 8))
        changed = tokens.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % 64
        with torch.no_grad():
            first = model(tokens, return_logits=True)["logits"]
            second = model(changed, return_logits=True)["logits"]
        torch.testing.assert_close(first[:, :5], second[:, :5], atol=1e-6, rtol=1e-6)
        buffer = io.BytesIO()
        torch.save({"model_config": asdict(model.cfg), "model": model.state_dict()}, buffer)
        buffer.seek(0)
        state = torch.load(buffer, map_location="cpu", weights_only=True)
        restored = MiniPLE(MiniPLEConfig.from_checkpoint(state["model_config"])).eval()
        restored.load_state_dict(state["model"], strict=True)
        with torch.no_grad():
            torch.testing.assert_close(first, restored(tokens, return_logits=True)["logits"])

    def test_defaults_and_resume_guards(self):
        self.assertEqual(resolve_d_ff("relu2", None), 3072)
        self.assertEqual(resolve_d_ff("swiglu", None), 2048)
        with self.assertRaises(ValueError):
            resolve_d_ff("swiglu", 0)
        cfg = tiny_config()
        validate_resume_model_config(cfg, vocab_size=64, seq_len=16, ffn_type="swiglu", d_ff=32)
        with self.assertRaisesRegex(ValueError, "ffn_type mismatch"):
            validate_resume_model_config(cfg, vocab_size=64, seq_len=16, ffn_type="relu2", d_ff=32)
        with self.assertRaisesRegex(ValueError, "d_ff mismatch"):
            validate_resume_model_config(cfg, vocab_size=64, seq_len=16, ffn_type="swiglu", d_ff=48)
        legacy = asdict(MiniPLEConfig())
        del legacy["ffn_type"]
        self.assertEqual(MiniPLEConfig.from_checkpoint(legacy).ffn_type, "relu2")

    @unittest.skipUnless(os.name == "posix", "bash launcher requires POSIX")
    def test_launcher_rejects_bad_ffn_before_training(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "train.sh"
        for name, value in (("FFN_TYPE", "invalid"), ("D_FF", "0")):
            env = dict(os.environ, FFN_TYPE="relu2", D_FF="3072")
            env[name] = value
            result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Invalid " + name, result.stderr)

    def test_historical_checkpoint_config(self):
        historical = asdict(tiny_config())
        historical.update({
            "global_rope_fraction": 0.0,
            "ple_static_scale": "none",
            "ple_pre_norm": False,
        })

        original = dict(historical)

        # The recorded default settings can be reconstructed.
        cfg = MiniPLEConfig.from_checkpoint(historical)

        self.assertEqual(cfg.ffn_type, "swiglu")
        self.assertEqual(cfg.d_ff, 32)
        self.assertTrue(cfg.global_nope)

        # Loading must not alter the recorded dictionary.
        self.assertEqual(historical, original)

        # Non-default historical features are not implemented by this branch.
        for field, value in (
            ("global_rope_fraction", 0.5),
            ("ple_static_scale", "d_model"),
            ("ple_pre_norm", True),
        ):
            with self.subTest(field=field):
                unsupported = dict(historical)
                unsupported[field] = value

                with self.assertRaises(ValueError):
                    MiniPLEConfig.from_checkpoint(unsupported)

        inconsistent = dict(historical)
        inconsistent["global_nope"] = False

        with self.assertRaises(ValueError):
            MiniPLEConfig.from_checkpoint(inconsistent)

if __name__ == "__main__":
    unittest.main()
