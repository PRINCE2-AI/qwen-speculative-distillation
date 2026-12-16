"""CPU correctness checks for the sampler and distillation objectives."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import experiment
from experiment import divergence, generate


class Cache:
    def __init__(self, length=0):
        self.length = length

    def crop(self, length):
        assert 0 <= length <= self.length
        self.length = length


class ScriptedModel:
    """Predict exactly one scripted token for each absolute prefix length."""
    def __init__(self, tokens):
        self.tokens = tokens

    def __call__(self, tokens, past_key_values, use_cache):
        start = past_key_values.length if past_key_values else 0
        logits = torch.full((1, tokens.shape[1], 6), -1000.0)
        for index in range(tokens.shape[1]):
            position = start + index
            logits[0, index, self.tokens[position % len(self.tokens)]] = 0
        return SimpleNamespace(logits=logits, past_key_values=Cache(start + tokens.shape[1]))


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.prompt = torch.tensor([[5]])
        self.target = ScriptedModel([1, 2, 3, 4, 0])
        self.rng = torch.Generator().manual_seed(42)

    def test_total_acceptance_and_bonus(self):
        result = generate(self.target, self.prompt, 7, set(), 0.7, self.rng, self.target, 3)
        self.assertEqual(result, ([1, 2, 3, 4, 0, 1, 2], 6, 6, 2))

    def test_partial_rejection_and_cache_rollback(self):
        draft = ScriptedModel([1, 5, 3, 5, 0])
        expected, *_ = generate(self.target, self.prompt, 12, set(), 0.7, self.rng)
        actual, drafted, accepted, rounds = generate(
            self.target, self.prompt, 12, set(), 0.7, self.rng, draft, 3)
        self.assertEqual(actual, expected)
        self.assertGreater(accepted, 0)
        self.assertLess(accepted, drafted)
        self.assertGreater(rounds, 1)

    def test_eos_accepted(self):
        self.assertEqual(generate(self.target, self.prompt, 10, {2}, 0.7,
                                  self.rng, self.target, 5), ([1, 2], 2, 2, 1))

    def test_eos_replacement(self):
        draft = ScriptedModel([5])
        self.assertEqual(generate(self.target, self.prompt, 10, {1}, 0.7,
                                  self.rng, draft, 3), ([1], 3, 0, 1))

    def test_deferred_draft_matches_reference_and_reduces_calls(self):
        cases = (
            ([1, 2, 3, 4, 0], set(), 13, 3),  # Full blocks and bonus tokens.
            ([1, 2, 5, 4, 0], set(), 13, 3),  # Reject the uncached last proposal.
            ([1, 5, 3, 4, 0], set(), 13, 3),  # Reject before the last proposal.
            ([1, 2, 3, 4, 0], {2}, 13, 3),   # Accepted EOS.
            ([5], {1}, 13, 3),               # EOS emitted by a correction.
            ([1, 2, 3, 4, 0], {4}, 13, 3),   # EOS emitted as a bonus.
            ([1, 2, 3, 4, 0], set(), 1, 1),   # Stop at the token limit.
        )
        for script, stop, limit, gamma in cases:
            with self.subTest(script=script, stop=stop, limit=limit, gamma=gamma):
                draft = ScriptedModel(script)
                outputs, calls = [], []
                for deferred in (False, True):
                    with patch.object(experiment, "advance", wraps=experiment.advance) as advance:
                        outputs.append(generate(self.target, self.prompt, limit, stop, 0.7,
                                                torch.Generator().manual_seed(42), draft, gamma,
                                                defer_last_draft=deferred))
                    calls.append(sum(call.args[0] is draft for call in advance.call_args_list))
                self.assertEqual(outputs[0], outputs[1])
                self.assertLessEqual(calls[1], calls[0])
                if not stop:
                    self.assertLess(calls[1], calls[0])

    def test_sampling_marginal(self):
        class SoftModel:
            def __init__(self, probs):
                self.logits = torch.tensor(probs).log()

            def __call__(self, tokens, past_key_values, use_cache):
                return SimpleNamespace(logits=self.logits.expand(1, tokens.shape[1], -1),
                                       past_key_values=Cache(tokens.shape[1]))

        target = SoftModel([0.15, 0.30, 0.55])
        draft = SoftModel([0.55, 0.30, 0.15])
        counts = torch.zeros(3)
        for _ in range(2400):
            output, *_ = generate(target, self.prompt, 1, set(), 1.0, self.rng, draft, 1)
            counts[output[0]] += 1
        torch.testing.assert_close(counts / counts.sum(), torch.tensor([0.15, 0.30, 0.55]),
                                   atol=0.035, rtol=0)


class LossTests(unittest.TestCase):
    def test_exact_divergences_and_gradients(self):
        p = torch.tensor([[0.2, 0.8]], dtype=torch.float32)
        q = torch.tensor([[0.65, 0.35]], dtype=torch.float32)
        midpoint = (p + q) / 2
        expected = {
            "forward_kl": (p * (p / q).log()).sum(),
            "reverse_kl": (q * (q / p).log()).sum(),
            "jsd": ((p * (p / midpoint).log()) + (q * (q / midpoint).log())).sum() / 2,
        }
        for objective, expected_loss in expected.items():
            with self.subTest(objective=objective):
                student = q.log().requires_grad_()
                value = divergence(student, p.log(), objective, 1)
                torch.testing.assert_close(value, expected_loss)
                torch.testing.assert_close(divergence(p.log(), p.log(), objective, 1),
                                           torch.zeros(()))
                value.backward()
                self.assertTrue(torch.isfinite(student.grad).all())
                self.assertGreater(student.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
