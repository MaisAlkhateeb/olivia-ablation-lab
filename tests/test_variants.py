"""CPU checks on a reduced configuration of the actual upstream model."""
import math
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from olivia_lab.variants import VARIANTS, _gradient_rule, configure

try:
    import torch
except ImportError:
    torch = None


class Rules(unittest.TestCase):
    def test_single_change(self):
        for name, spec in VARIANTS.items():
            if name == "baseline":
                self.assertIsNone(spec.parent)
                continue
            initial = asdict(VARIANTS[spec.parent])
            changes = [k for k, v in asdict(spec).items()
                       if k not in ("parent", "description") and initial[k] != v]
            self.assertEqual(len(changes), 1, name)
            self.assertLess(list(VARIANTS).index(spec.parent), list(VARIANTS).index(name))

    def test_conflict_guarantees_raw_slope_only(self):
        for norm_sq in (0.01, 1, 100):
            for dot in (-100, -0.01, 0, 100):
                for mode, fraction in (("clip", 0.5), ("project", 1)):
                    weight, extra = _gradient_rule(norm_sq, dot, mode)
                    self.assertTrue(0 <= weight <= 1)
                    self.assertGreaterEqual(norm_sq * (1 + extra) + dot * weight + 1e-12,
                                            norm_sq * fraction)
        self.assertEqual(_gradient_rule(0, 0, "clip"), (1., 0.))


@unittest.skipIf(torch is None, "PyTorch required for model tests")
class VariantModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream"))
        from models.Olivia import Model
        cls.Model = Model
        cls.config = SimpleNamespace(head_type="prediction", data="CI", c_in=1, seq_len=128,
                                     pred_len=8, label_len=8, patch_len=32, stride=32,
                                     d_model=256, e_layers=1, d_layers=1,
                                     domain_len=32, horizon_lengths=[1, 8, 16])
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(221)
        cls.x = torch.randn(3, 128, 1)
        cls.y = torch.randn(3, 8, 1)
        cls.original = Model(cls.config).eval()
        with torch.no_grad():
            cls.ref = cls.original(cls.x, None, None, None)[0][1]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        sys.path.pop(0)

    def fresh(self):
        model = self.Model(self.config)
        model.load_state_dict(self.original.state_dict(), strict=True)
        return model

    def losses(self, model):
        pred, rec = model(self.x, None, None, None)
        return (pred[1] - self.y).square().mean(), (rec - self.x).square().mean()

    def test_all_arms_forward_backward_and_restore(self):
        sizes = {}
        for name in VARIANTS:
            with self.subTest(name=name):
                model = self.fresh().eval()
                rng = torch.random.get_rng_state()
                ctl = configure(model, 8, name, seed=777)
                self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                sizes[name] = sum(p.numel() for p in model.parameters() if p.requires_grad)
                with torch.no_grad():
                    actual = model(self.x, None, None, None)[0][1]
                    torch.testing.assert_close(actual, self.ref, atol=1e-6, rtol=1e-6)
                model.train()
                opt = ctl.optimizer()
                opt.zero_grad(set_to_none=True)
                logs = ctl.backward(*self.losses(model))
                self.assertTrue(all(math.isfinite(v) for v in logs.values()))
                for key, p in model.named_parameters():
                    self.assertEqual(p.grad is not None, p.requires_grad, key)
                    if p.requires_grad:
                        self.assertTrue(torch.isfinite(p.grad).all(), key)
                opt.step()
                if name in ("anchor_q", "protect_low"):
                    self.assertEqual(logs["drift"], 0.)
                    self.assertGreater(ctl.penalty().item(), 0.)
                if name.startswith("pool_"):
                    self.assertGreater(model.revin_layer_x.pool_gain.abs().sum().item(), 0)
                if name.startswith("query_"):
                    layer = model.encoder.layers[0].self_attn
                    offset = layer.query_code * layer.query_delta
                    self.assertGreater(offset.abs().sum().item(), 0)
                    self.assertEqual(torch.equal(offset[0], offset[1]), name == "query_shared")
                restored = self.fresh().eval()
                configure(restored, 8, name, seed=1)
                restored.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    new = model.eval()(self.x, None, None, None)[0][1]
                    torch.testing.assert_close(restored(self.x, None, None, None)[0][1], new)
                with self.assertRaises(ValueError):
                    configure(restored, 8, name)
        self.assertEqual(sizes["pool_64"], sizes["pool_multiscale"])
        self.assertEqual(sizes["query_shared"], sizes["query_distinct"])
        self.assertGreater(sizes["query_free"], sizes["query_distinct"])

    def test_baseline_matches_upstream_gradient_and_adamw(self):
        stock, arm = self.fresh().train(), self.fresh().train()
        ctl = configure(arm, 8, "baseline")
        ours = ctl.optimizer()
        # No upstream trainable LayerNorm in this configuration.
        groups = [dict(params=[p for n, p in stock.named_parameters()
                              if p.requires_grad and ("bias" in n) == no_decay],
                       weight_decay=(0 if no_decay else 0.1)) for no_decay in (False, True)]
        native = torch.optim.AdamW(groups, lr=8e-4, betas=(0.9, 0.95), eps=1e-8)
        torch.manual_seed(42)
        sum(self.losses(stock)).backward()
        native.step()
        torch.manual_seed(42)
        ctl.backward(*self.losses(arm))
        ours.step()
        for k, v in stock.state_dict().items():
            torch.testing.assert_close(v, arm.state_dict()[k], atol=0, rtol=0)

    def test_projection_keeps_private_gradients(self):
        from olivia_lab.variants import _conflict_gradients
        a = torch.tensor([1., 0.], requires_grad=True)
        b = torch.tensor([2.], requires_grad=True)
        info = _conflict_gradients(a[0] + 4*b[0], -2*a[0] + a[1], [a], [b], "project")
        self.assertEqual(info["projection"], 2.)
        torch.testing.assert_close(a.grad, torch.tensor([1., 1.]))
        torch.testing.assert_close(b.grad, torch.tensor([4.]))
