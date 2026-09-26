"""Tiny CPU mathematical checks for the one shared training objective."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch.nn import functional as F
    from fureton.train.core import (ContrastiveProjector, ProjectionHead,
        make_optimizer_and_scheduler, symmetric_infonce_loss)


@unittest.skipUnless(HAS_TORCH, "optional PyTorch dependency")
class TrainingCoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ContrastiveProjector(ProjectionHead(4, hidden_dim=5, out_dim=3)).double()

    def test_projection_architecture_and_normalization_match_explicit_operations(self):
        head = self.model.head
        x = torch.tensor([[1., 2., 3., 4.], [-1., 2., 0., 1.]], dtype=torch.float64)
        hidden = F.linear(x, head.net[0].weight, head.net[0].bias)
        hidden = F.gelu(hidden)
        hidden = F.layer_norm(hidden, (5,), head.net[2].weight, head.net[2].bias)
        projected = F.linear(hidden, head.net[3].weight, head.net[3].bias)
        expected = projected / torch.linalg.vector_norm(projected, dim=1, keepdim=True)
        torch.testing.assert_close(head(x), expected)
        torch.testing.assert_close(torch.linalg.vector_norm(head(x), dim=1), torch.ones(2, dtype=x.dtype))
        self.assertEqual(set(head.state_dict()), {f"net.{layer}.{kind}" for layer in (0, 2, 3) for kind in ("weight", "bias")})
        paper_head = ProjectionHead(4)
        self.assertEqual((paper_head.net[0].out_features, paper_head.net[3].out_features), (512, 128))

    def test_shared_head_detaches_backbone_features_and_temperature_is_inverse(self):
        q = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        c = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        q_emb, c_emb, scale = self.model.forward_features(q, c)
        self.assertAlmostEqual(scale.item(), 1 / .07, places=5)
        torch.testing.assert_close(q_emb, self.model.head(q.detach()))
        torch.testing.assert_close(c_emb, self.model.head(c.detach()))
        symmetric_infonce_loss(q_emb, c_emb, scale).backward()
        self.assertIsNone(q.grad)
        self.assertIsNone(c.grad)
        self.assertIsNotNone(self.model.log_temp.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in self.model.head.parameters()))
        before = self.model.embed_features(q).detach()
        with torch.no_grad():
            self.model.log_temp.add_(3.)
        torch.testing.assert_close(self.model.embed_features(q), before)

    def test_symmetric_loss_matches_independent_diagonal_logsumexp_formula(self):
        q = torch.tensor([[1., 0.], [.6, .8], [0., 1.]], dtype=torch.float64)
        c = torch.tensor([[.8, .6], [0., 1.], [-1., 0.]], dtype=torch.float64)
        scale = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
        logits = q @ c.T * scale
        manual = sum((torch.logsumexp(logits[i], dim=0) - logits[i, i]
                     + torch.logsumexp(logits[:, i], dim=0) - logits[i, i]) / 6 for i in range(3))
        actual = symmetric_infonce_loss(q, c, scale)
        torch.testing.assert_close(actual, manual)
        torch.testing.assert_close(actual, symmetric_infonce_loss(c, q, scale))
        actual.backward()
        epsilon = 1e-5
        finite_difference = (symmetric_infonce_loss(q, c, scale.detach() + epsilon)
                             - symmetric_infonce_loss(q, c, scale.detach() - epsilon)) / (2 * epsilon)
        torch.testing.assert_close(scale.grad, finite_difference)

    def test_all_off_diagonal_entries_remain_negatives(self):
        # Identical representations may be other positives; no mask removes them.
        embeddings = torch.tensor([[1., 0.], [1., 0.], [1., 0.]], dtype=torch.float64)
        self.assertAlmostEqual(symmetric_infonce_loss(embeddings, embeddings, 9.).item(), math.log(3), places=12)

    def test_optimizer_groups_weight_decay_and_each_step_cosine(self):
        optimizer, scheduler = make_optimizer_and_scheduler(self.model, total_steps=4)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(len(optimizer.param_groups), 2)
        self.assertEqual([id(p) for p in optimizer.param_groups[0]["params"]], [id(p) for p in self.model.head.parameters()])
        self.assertEqual([id(p) for p in optimizer.param_groups[1]["params"]], [id(self.model.log_temp)])
        self.assertEqual([group["weight_decay"] for group in optimizer.param_groups], [1e-4, 1e-4])
        self.assertEqual(scheduler.T_max, 4)
        self.assertEqual(scheduler.get_last_lr(), [1e-3, 1e-4])
        for step in range(1, 5):
            optimizer.step(); scheduler.step()
            factor = (1 + math.cos(math.pi * step / 4)) / 2
            for got, initial in zip(scheduler.get_last_lr(), (1e-3, 1e-4)):
                self.assertAlmostEqual(got, initial * factor, places=15)

    def test_tiny_update_changes_only_head_and_scale_and_is_reproducible(self):
        def step():
            torch.manual_seed(123)
            model = ContrastiveProjector(ProjectionHead(4, 5, 3))
            optimizer, scheduler = make_optimizer_and_scheduler(model, 2)
            before = {key: value.clone() for key, value in model.state_dict().items()}
            q, c, scale = model(torch.randn(3, 4), torch.randn(3, 4))
            optimizer.zero_grad()
            loss = symmetric_infonce_loss(q, c, scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); scheduler.step()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(set(model.state_dict()), {"log_temp"} | {"head." + key for key in model.head.state_dict()})
            self.assertTrue(any(not torch.equal(before[key], value) for key, value in model.state_dict().items()))
            return model.state_dict()
        first, second = step(), step()
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)

    def test_invalid_shapes_sizes_temperature_and_optimizer_settings_are_rejected(self):
        for kwargs in ({"in_dim": 0}, {"in_dim": True}, {"in_dim": 4, "hidden_dim": 0}, {"in_dim": 4, "out_dim": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ProjectionHead(**kwargs)
        for temperature in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                ContrastiveProjector(ProjectionHead(4), temperature)
        for q, c in ((torch.ones(1, 2), torch.ones(1, 2)), (torch.ones(2), torch.ones(2)),
                     (torch.ones(2, 3), torch.ones(3, 3)), (torch.ones(2, 0), torch.ones(2, 0))):
            with self.assertRaises(ValueError):
                symmetric_infonce_loss(q, c, 1.)
        for scale in (-1., 0., float("nan"), torch.tensor(-1.), torch.tensor(float("inf")), torch.ones(2)):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                symmetric_infonce_loss(torch.eye(2), torch.eye(2), scale)
        for kwargs in ({"total_steps": 0}, {"total_steps": True}, {"total_steps": 2, "head_lr": -1},
                       {"total_steps": 2, "temperature_lr": float("nan")}, {"total_steps": 2, "weight_decay": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_optimizer_and_scheduler(self.model, **kwargs)


if __name__ == "__main__":
    unittest.main()
