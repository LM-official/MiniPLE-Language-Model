import math
import unittest

from miniple.train import wsd_lr

TOTAL, STAGE1, WARMUP = 18310, 12817, 62


def original_wsd_lr(step, total_steps, stage1_steps, base_lr, warmup_steps):
    """Copia della funzione originale, per confronto."""
    warmup_steps = max(1, int(warmup_steps))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step < stage1_steps:
        return base_lr
    decay_steps = max(1, total_steps - stage1_steps)
    decay_index = step - stage1_steps
    if decay_steps == 1:
        return 0.0
    frac = min(1.0, decay_index / (decay_steps - 1))
    return base_lr * (1.0 - frac)


class DecayShapeTest(unittest.TestCase):
    def test_linear_identical_to_original(self):
        for s in range(TOTAL):
            self.assertEqual(
                wsd_lr(s, TOTAL, STAGE1, 1.0, WARMUP),
                original_wsd_lr(s, TOTAL, STAGE1, 1.0, WARMUP),
            )

    def test_boundaries_and_monotonic(self):
        for shape in ("linear", "cosine", "sqrt"):
            f = lambda s: wsd_lr(s, TOTAL, STAGE1, 1.0, WARMUP, decay_shape=shape)
            self.assertEqual(f(STAGE1 - 1), 1.0)
            self.assertEqual(f(STAGE1), 1.0)
            self.assertAlmostEqual(f(TOTAL - 1), 0.0, places=12)
            vals = [f(s) for s in range(STAGE1, TOTAL)]
            self.assertTrue(all(a >= b for a, b in zip(vals, vals[1:])))
            self.assertTrue(all(0.0 <= v <= 1.0 for v in vals))

    def test_before_cooldown_same_for_all_shapes(self):
        for s in range(STAGE1):
            ref = wsd_lr(s, TOTAL, STAGE1, 1.0, WARMUP)
            for shape in ("cosine", "sqrt"):
                self.assertEqual(ref, wsd_lr(s, TOTAL, STAGE1, 1.0, WARMUP, decay_shape=shape))


if __name__ == "__main__":
    unittest.main()
