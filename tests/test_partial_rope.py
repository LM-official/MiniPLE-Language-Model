"""CPU correctness checks for Experiment 2: Partial RoPE on Global Layers (50% Rotated, 50% NoPE)."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniple.model import GQAAttention, MiniPLE, MiniPLEConfig, RotaryEmbedding
from miniple.muon import MuonAdamW
from evaluation import position_bucket_ce
from miniple import train


def tiny_config(global_rope_fraction: float = 0.5, head_dim: int = 16) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=64,
        max_seq_len=64,
        n_layers=4,
        d_model=32,
        d_ff=64,
        n_heads=2,
        n_kv_heads=1,
        head_dim=head_dim,
        local_window=8,
        attention_pattern="GLLG",
        ple_dim=4,
        global_rope_fraction=global_rope_fraction,
        attn_backend="sdpa",
        loss_backend="chunked",
    )


class PartialRoPETests(unittest.TestCase):
    def test_exact_parameter_count_unchanged(self) -> None:
        base = MiniPLE(MiniPLEConfig(global_rope_fraction=0.0, attn_backend="sdpa", loss_backend="chunked"))
        opt_base = MuonAdamW(base, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        base_group_counts = [sum(p.numel() for p in g["params"]) for g in opt_base.param_groups]

        for frac, expected_rotary in ((0.0, 0), (0.5, 32), (1.0, 64)):
            with self.subTest(global_rope_fraction=frac):
                cfg = MiniPLEConfig(global_rope_fraction=frac, attn_backend="sdpa", loss_backend="chunked")
                self.assertEqual(cfg.global_rotary_dim(), expected_rotary)
                self.assertEqual(cfg.global_nope, frac == 0.0)
                model = MiniPLE(cfg)
                self.assertEqual(model.num_parameters(), 146_496_016)
                opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
                self.assertEqual(
                    [sum(p.numel() for p in g["params"]) for g in opt.param_groups],
                    base_group_counts,
                )

    def test_partial_rope_rotates_first_half_and_preserves_second_half(self) -> None:
        torch.manual_seed(0)
        head_dim = 64
        rotary_dim = 32
        rope = RotaryEmbedding(rotary_dim=rotary_dim, max_seq_len=128, base=10_000.0)
        x = torch.randn(2, 32, 4, head_dim)
        y = rope(x)

        # Last 32 dims must be bit-identical (NoPE).
        self.assertTrue(torch.equal(y[..., rotary_dim:], x[..., rotary_dim:]))
        # Position 0 has angle 0 -> first 32 dims unchanged at t=0.
        self.assertTrue(torch.allclose(y[:, 0, :, :rotary_dim], x[:, 0, :, :rotary_dim], atol=1e-6))
        # Positions > 0 must have rotated first 32 dims while preserving per-token L2 norm.
        self.assertFalse(torch.allclose(y[:, 1:, :, :rotary_dim], x[:, 1:, :, :rotary_dim], atol=1e-3))
        self.assertTrue(torch.allclose(y[..., :rotary_dim].norm(dim=-1), x[..., :rotary_dim].norm(dim=-1), atol=1e-5))

        # Verify global vs local layer rope setup in MiniPLE.
        cfg = MiniPLEConfig(
            vocab_size=64, max_seq_len=32, n_layers=2, d_model=128, d_ff=128,
            n_heads=2, n_kv_heads=1, head_dim=64, local_window=8,
            attention_pattern="GL", ple_dim=4, global_rope_fraction=0.5,
            attn_backend="sdpa", loss_backend="chunked",
        )
        model = MiniPLE(cfg)
        self.assertIsNotNone(model.blocks[0].attn.rope)  # Global layer
        self.assertEqual(model.blocks[0].attn.rope.rotary_dim, 32)
        self.assertEqual(model.blocks[0].attn.rope.cos.shape, (32, 16))
        self.assertIsNotNone(model.blocks[1].attn.rope)  # Local layer
        self.assertEqual(model.blocks[1].attn.rope.rotary_dim, 64)
        self.assertEqual(model.blocks[1].attn.rope.cos.shape, (32, 32))

        # Verify 0.0 gives rope=None on global layer (exact baseline NoPE).
        cfg_nope = MiniPLEConfig(
            vocab_size=64, max_seq_len=32, n_layers=2, d_model=128, d_ff=128,
            n_heads=2, n_kv_heads=1, head_dim=64, local_window=8,
            attention_pattern="GL", ple_dim=4, global_rope_fraction=0.0,
            attn_backend="sdpa", loss_backend="chunked",
        )
        model_nope = MiniPLE(cfg_nope)
        self.assertIsNone(model_nope.blocks[0].attn.rope)
        self.assertEqual(model_nope.blocks[1].attn.rope.rotary_dim, 64)

    def test_causality_with_global_partial_rope(self) -> None:
        torch.manual_seed(1)
        cfg = tiny_config(global_rope_fraction=0.5, head_dim=16)
        model = MiniPLE(cfg).eval()
        with torch.no_grad():
            for block in model.blocks:
                torch.nn.init.normal_(block.attn.out_proj.weight, std=0.05)
                torch.nn.init.normal_(block.mlp.fc2.weight, std=0.05)

        seq_len, cutoff = 40, 20
        x1 = torch.randint(0, cfg.vocab_size, (1, seq_len))
        x2 = x1.clone()
        x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 1) % cfg.vocab_size

        with torch.no_grad():
            logits1 = model(x1, return_logits=True)["logits"]
            logits2 = model(x2, return_logits=True)["logits"]

        self.assertTrue(
            torch.allclose(logits1[:, : cutoff + 1], logits2[:, : cutoff + 1], atol=1e-6, rtol=0.0),
            "Changing future tokens altered past predictions",
        )
        self.assertFalse(
            torch.allclose(logits1[:, cutoff + 1 :], logits2[:, cutoff + 1 :], atol=1e-4),
            "Future logits did not change when future tokens changed",
        )

    def test_decoder_matches_forward_cached_numerically(self) -> None:
        for frac in (0.0, 0.5, 1.0):
            with self.subTest(global_rope_fraction=frac):
                torch.manual_seed(2)
                cfg = tiny_config(global_rope_fraction=frac, head_dim=16)
                model = MiniPLE(cfg).eval()
                with torch.no_grad():
                    for block in model.blocks:
                        torch.nn.init.normal_(block.attn.out_proj.weight, std=0.05)
                        torch.nn.init.normal_(block.mlp.fc2.weight, std=0.05)

                b, t = 2, 20
                x = torch.randint(0, cfg.vocab_size, (b, t))
                with torch.no_grad():
                    full_logits = model(x, return_logits=True)["logits"]

                    # Allocate CPU KV caches and run chunked prefill (12 tokens) + 8 decode steps.
                    shape = (b, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
                    kv_cache = [(torch.zeros(shape), torch.zeros(shape)) for _ in model.blocks]
                    lengths = torch.zeros(b, dtype=torch.int32)

                    prefill_len = 12
                    prefill_last_logits = model.forward_cached(x[:, :prefill_len], kv_cache, lengths)
                    self.assertTrue(
                        torch.allclose(prefill_last_logits, full_logits[:, prefill_len - 1], atol=1e-5, rtol=1e-4),
                        f"Prefill mismatch for global_rope_fraction={frac}",
                    )
                    for pos in range(prefill_len, t):
                        step_logits = model.forward_cached(x[:, pos : pos + 1], kv_cache, lengths)
                        self.assertTrue(
                            torch.allclose(step_logits, full_logits[:, pos], atol=1e-5, rtol=1e-4),
                            f"Decode mismatch at pos={pos} for global_rope_fraction={frac}",
                        )

    def test_gradients_and_accumulation_equivalence(self) -> None:
        torch.manual_seed(3)
        cfg = tiny_config(global_rope_fraction=0.5, head_dim=16)
        model = MiniPLE(cfg)
        opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))

        x = torch.randint(0, cfg.vocab_size, (4, 24))
        y = torch.randint(0, cfg.vocab_size, (4, 24))

        loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        full_grads = {name: p.grad.clone() for name, p in model.named_parameters()}
        for name, g in full_grads.items():
            self.assertTrue(torch.isfinite(g).all(), f"Non-finite gradient on {name}")

        opt.zero_grad(set_to_none=True)
        for start in (0, 2):
            (model(x[start : start + 2], y[start : start + 2]) / 2.0).backward()
        for name, p in model.named_parameters():
            self.assertTrue(
                torch.allclose(p.grad, full_grads[name], atol=1e-5, rtol=1e-4),
                f"Grad accumulation mismatch on {name}",
            )

    def test_checkpoint_roundtrip_legacy_compat_and_resume_equivalence(self) -> None:
        # Legacy checkpoints without global_rope_fraction must preserve global_nope semantics.
        legacy_nope = asdict(MiniPLEConfig())
        legacy_nope.pop("global_rope_fraction")
        cfg_nope = MiniPLEConfig.from_checkpoint(legacy_nope)
        self.assertEqual(cfg_nope.global_rope_fraction, 0.0)
        self.assertTrue(cfg_nope.global_nope)

        legacy_full = asdict(MiniPLEConfig())
        legacy_full.pop("global_rope_fraction")
        legacy_full["global_nope"] = False
        cfg_full = MiniPLEConfig.from_checkpoint(legacy_full)
        self.assertEqual(cfg_full.global_rope_fraction, 1.0)
        self.assertFalse(cfg_full.global_nope)

        # Partial RoPE 2-step MuonAdamW checkpoint round-trip equivalence.
        torch.manual_seed(4)
        cfg = tiny_config(global_rope_fraction=0.5, head_dim=16)
        m_uninterrupted = MiniPLE(cfg)
        opt_uninterrupted = MuonAdamW(
            m_uninterrupted, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95),
        )
        x1 = torch.randint(0, cfg.vocab_size, (2, 20))
        y1 = torch.randint(0, cfg.vocab_size, (2, 20))
        x2 = torch.randint(0, cfg.vocab_size, (2, 20))
        y2 = torch.randint(0, cfg.vocab_size, (2, 20))

        m_uninterrupted(x1, y1).backward()
        opt_uninterrupted.step()
        opt_uninterrupted.zero_grad(set_to_none=True)

        buf = io.BytesIO()
        torch.save(
            {
                "model_config": asdict(m_uninterrupted.cfg),
                "model": m_uninterrupted.state_dict(),
                "optimizer": opt_uninterrupted.state_dict(),
            },
            buf,
        )
        buf.seek(0)

        m_uninterrupted(x2, y2).backward()
        opt_uninterrupted.step()
        opt_uninterrupted.zero_grad(set_to_none=True)

        loaded = torch.load(buf, map_location="cpu", weights_only=False)
        restored_cfg = MiniPLEConfig.from_checkpoint(loaded["model_config"])
        self.assertEqual(restored_cfg.global_rope_fraction, 0.5)
        self.assertEqual(restored_cfg.global_rotary_dim(), 8)
        m_resumed = MiniPLE(restored_cfg)
        m_resumed.load_state_dict(loaded["model"], strict=True)
        opt_resumed = MuonAdamW(
            m_resumed, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95),
        )
        opt_resumed.load_state_dict(loaded["optimizer"])
        m_resumed(x2, y2).backward()
        opt_resumed.step()
        opt_resumed.zero_grad(set_to_none=True)

        for (n1, p1), (n2, p2) in zip(
            m_uninterrupted.named_parameters(), m_resumed.named_parameters()
        ):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"Resume mismatch on {n1}")

    def test_validation_and_resume_mismatch_guards(self) -> None:
        for bad in (-0.1, 1.5, float("nan"), 0.33):
            with self.subTest(bad=bad):
                cfg = MiniPLEConfig(global_rope_fraction=bad)
                with self.assertRaises(ValueError):
                    cfg.validate()

        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            self.assertEqual(train.parse_args().global_rope_fraction, 0.0)
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused", "--global-rope-fraction", "0.5"]):
            self.assertEqual(train.parse_args().global_rope_fraction, 0.5)

        base_cfg = MiniPLEConfig(global_rope_fraction=0.0)
        train.validate_resume_model_config(
            base_cfg,
            vocab_size=32_768,
            seq_len=2048,
            global_rope_fraction=0.0,
        )
        with self.assertRaisesRegex(ValueError, "Resume global_rope_fraction mismatch"):
            train.validate_resume_model_config(
                base_cfg,
                vocab_size=32_768,
                seq_len=2048,
                global_rope_fraction=0.5,
            )

    def test_position_bucket_ce_matches_overall_evaluate(self) -> None:
        torch.manual_seed(5)
        cfg = tiny_config(global_rope_fraction=0.5, head_dim=16)
        model = MiniPLE(cfg).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.bin"
            tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, size=4 * 64 + 1, dtype=np.uint16)
            tokens.tofile(path)
            loader = train.MemmapTokenLoader(path, batch_size=2, seq_len=64, device=torch.device("cpu"), seed=1337)
            overall = train.evaluate(model, loader, sequences=4, device=torch.device("cpu"), dtype=torch.float32)
            custom_buckets = (("0-15", 0, 16), ("16-31", 16, 32), ("32-63", 32, 64))
            bucket_res = position_bucket_ce.compute_position_bucket_ce(
                model, loader, sequences=4, device=torch.device("cpu"),
                dtype=torch.float32, buckets=custom_buckets, pos_chunk_size=16,
            )
            self.assertAlmostEqual(bucket_res["overall_loss"], overall, places=5)
            weighted = sum(
                b["loss"] * b["positions"] for k, b in bucket_res["buckets"].items() if k in {"0-15", "16-31", "32-63"}
            ) / 64.0
            self.assertAlmostEqual(weighted, overall, places=5)

    @unittest.skipUnless(os.name == "posix", "scripts/train.sh shell launch test requires POSIX bash")
    def test_train_sh_global_rope_fraction_forwarding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="miniple-prope-sh-") as directory:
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
            for k in ("PYTHON", "OUT_DIR", "DATA_DIR", "GLOBAL_ROPE_FRACTION"):
                env.pop(k, None)

            subprocess.run(
                ["bash", str(root / "scripts/train.sh")],
                env=dict(env, OUT_DIR="runs/r1", GLOBAL_ROPE_FRACTION="0.5"),
                check=True,
                capture_output=True,
                text=True,
            )
            cmd1 = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(cmd1[cmd1.index("--global-rope-fraction") + 1], "0.5")

            subprocess.run(
                ["bash", str(root / "scripts/train.sh")],
                env=dict(env, OUT_DIR="runs/r2"), check=True, capture_output=True, text=True,
            )
            cmd2 = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(cmd2[cmd2.index("--global-rope-fraction") + 1], "0.0")

            bad = subprocess.run(
                ["bash", str(root / "scripts/train.sh")],
                env=dict(env, OUT_DIR="runs/r3", GLOBAL_ROPE_FRACTION="1.5"),
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn("Invalid GLOBAL_ROPE_FRACTION", bad.stderr)


if __name__ == "__main__":
    unittest.main()
