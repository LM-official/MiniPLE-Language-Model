"""CPU correctness tests for static PLE scaling. No GPU or training corpus is required."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniple.model import MiniPLE, MiniPLEConfig
from miniple.muon import MuonAdamW
from miniple import train


def tiny_config(scale: str = "none") -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=64, max_seq_len=16, n_layers=2, d_model=24, d_ff=48,
        n_heads=3, n_kv_heads=1, head_dim=8, local_window=4,
        attention_pattern="GL", ple_dim=3, ple_static_scale=scale,
        attn_backend="sdpa", loss_backend="chunked",
    )


class PLEStaticScaleTests(unittest.TestCase):
    def test_config_legacy_and_resume_guards(self):
        for mode in ("none", "d_model", "ple_dim"):
            cfg = tiny_config(mode)
            cfg.validate()
            train.validate_resume_model_config(
                cfg, vocab_size=64, seq_len=16, ple_static_scale=mode,
            )
            loaded = MiniPLEConfig.from_checkpoint(asdict(cfg))
            self.assertEqual(loaded.ple_static_scale, mode)
            with self.assertRaisesRegex(ValueError, "ple_static_scale mismatch"):
                train.validate_resume_model_config(
                    cfg, vocab_size=64, seq_len=16,
                    ple_static_scale="none" if mode != "none" else "d_model",
                )
        for bad in ("invalid", "", "NONE"):
            with self.assertRaisesRegex(ValueError, "ple_static_scale"):
                tiny_config(bad).validate()
        legacy = asdict(tiny_config())
        legacy.pop("ple_static_scale")
        self.assertEqual(MiniPLEConfig.from_checkpoint(legacy).ple_static_scale, "none")
        historical = dict(legacy, ffn_type="relu2", global_rope_fraction=0.0,
                          ple_pre_norm=False, ple_static_scale="ple_dim")
        original = dict(historical)
        self.assertEqual(MiniPLEConfig.from_checkpoint(historical).ple_static_scale, "ple_dim")
        self.assertEqual(historical, original)
        for key, value in (("ffn_type", "swiglu"), ("global_rope_fraction", 0.5),
                           ("ple_pre_norm", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                MiniPLEConfig.from_checkpoint(dict(historical, **{key: value}))

    def test_parameter_counts_and_optimizer_groups(self):
        expected_groups = None
        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(mode=mode), torch.device("meta"):
                model = MiniPLE(MiniPLEConfig(ple_static_scale=mode))
                self.assertEqual(sum(p.numel() for p in model.parameters()), 146_496_016)
                optimizer = MuonAdamW(model, lr=6e-4, muon_lr=8e-4,
                                      weight_decay=0.1, betas=(0.9, 0.95))
                groups = [sum(p.numel() for p in group["params"]) for group in optimizer.param_groups]
                if expected_groups is None:
                    expected_groups = groups
                self.assertEqual(groups, expected_groups)

    def test_none_is_bit_exact_and_scales_before_cast(self):
        torch.manual_seed(11)
        x = torch.randint(0, 64, (2, 8))
        for mode, factor in (("none", 1.0), ("ple_dim", math.sqrt(3)),
                             ("d_model", math.sqrt(24))):
            with self.subTest(mode=mode):
                model = MiniPLE(tiny_config(mode)).eval()
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                    token_emb = model.token_embedding(x).to(torch.bfloat16)
                    static = model.ple_embedding(x)
                    self.assertEqual(static.dtype, torch.float32)
                    expected_static = (static if mode == "none" else static * factor)
                    expected_static = expected_static.to(token_emb.dtype).view(2, 8, 2, 3)
                    context = model.ple_context_proj(model.ple_context_norm(token_emb)).view(2, 8, 2, 3)
                    expected = (expected_static + context) * (1.0 / math.sqrt(2.0))
                    actual = model._build_ple(x, token_emb)
                self.assertTrue(torch.equal(actual, expected))
                if mode != "none":
                    after_cast = static.to(torch.bfloat16) * factor
                    self.assertTrue(torch.any(expected_static.flatten() != after_cast.flatten()))

    def test_causality_and_finite_gradients(self):
        torch.manual_seed(13)
        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(mode=mode):
                model = MiniPLE(tiny_config(mode)).eval()
                with torch.no_grad():
                    for block in model.blocks:
                        block.attn.out_proj.weight.normal_(std=0.05)
                        block.mlp.fc2.weight.normal_(std=0.05)
                x = torch.randint(0, 64, (1, 10))
                changed = x.clone()
                changed[:, 6:] = (changed[:, 6:] + 1) % 64
                with torch.no_grad():
                    a = model(x, return_logits=True)["logits"]
                    b = model(changed, return_logits=True)["logits"]
                torch.testing.assert_close(a[:, :6], b[:, :6], atol=1e-6, rtol=0.0)
                self.assertFalse(torch.allclose(a[:, 6:], b[:, 6:]))
                model.train()
                loss = model(x, torch.randint(0, 64, x.shape))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for param in (model.ple_embedding.weight, model.ple_context_proj.weight):
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(param.grad.abs().max().item(), 0.0)

    def test_checkpoint_roundtrip_and_resume_equivalence(self):
        torch.manual_seed(21)
        model = MiniPLE(tiny_config("ple_dim"))
        optimizer = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        x1, y1 = torch.randint(0, 64, (2, 8)), torch.randint(0, 64, (2, 8))
        x2, y2 = torch.randint(0, 64, (2, 8)), torch.randint(0, 64, (2, 8))
        model(x1, y1).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        buffer = io.BytesIO()
        torch.save({"model_config": asdict(model.cfg), "model": model.state_dict(),
                    "optimizer": optimizer.state_dict()}, buffer)
        buffer.seek(0)
        model(x2, y2).backward()
        optimizer.step()
        state = torch.load(buffer, map_location="cpu", weights_only=False)
        restored = MiniPLE(MiniPLEConfig.from_checkpoint(state["model_config"]))
        restored.load_state_dict(state["model"], strict=True)
        restored_optimizer = MuonAdamW(restored, lr=6e-4, muon_lr=8e-4,
                                       weight_decay=0.1, betas=(0.9, 0.95))
        restored_optimizer.load_state_dict(state["optimizer"])
        restored(x2, y2).backward()
        restored_optimizer.step()
        for (name, p), (other_name, other) in zip(model.named_parameters(), restored.named_parameters()):
            self.assertEqual(name, other_name)
            torch.testing.assert_close(p, other, atol=1e-6, rtol=1e-6)

    def test_trainer_parser(self):
        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(mode=mode), patch.object(sys, "argv", [
                "train.py", "--data-dir", "unused", "--ple-static-scale", mode,
            ]):
                self.assertEqual(train.parse_args().ple_static_scale, mode)
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            self.assertEqual(train.parse_args().ple_static_scale, "none")

    @unittest.skipUnless(os.name == "posix", "bash launcher requires POSIX")
    def test_launcher_forwarding_and_rejection(self):
        with tempfile.TemporaryDirectory(prefix="miniple-scale-") as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/train.sh", root / "scripts/train.sh")
            bindir = root / ".venv/bin"
            bindir.mkdir(parents=True)
            (bindir / "python").write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            )
            (bindir / "nvidia-smi").write_text(
                '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n'
            )
            (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
            for f in bindir.iterdir():
                f.chmod(0o755)
            ref = root / "baselines/validation"
            ref.mkdir(parents=True)
            (ref / "val_l2.bin").touch()
            (ref / "tokenizer.json").touch()
            data = root / "data/ultrafineweb_3b"
            data.mkdir(parents=True)
            (data / "metadata.json").write_text("{}")
            log = root / "calls.jsonl"
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"], CALL_LOG=str(log))
            for key in ("PYTHON", "OUT_DIR", "DATA_DIR", "PLE_STATIC_SCALE"):
                env.pop(key, None)
            for index, mode in enumerate(("none", "ple_dim", "d_model")):
                selected = {} if mode == "none" else {"PLE_STATIC_SCALE": mode}
                subprocess.run(["bash", str(root / "scripts/train.sh")],
                               env=dict(env, OUT_DIR=f"runs/r{index}", **selected),
                               check=True, capture_output=True, text=True)
                cmd = json.loads(log.read_text().splitlines()[-1])
                self.assertEqual(cmd[cmd.index("--ple-static-scale") + 1], mode)
            result = subprocess.run(["bash", str(root / "scripts/train.sh")],
                                    env=dict(env, PLE_STATIC_SCALE="invalid", OUT_DIR="runs/bad"),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Invalid PLE_STATIC_SCALE", result.stderr)


if __name__ == "__main__":
    unittest.main()
