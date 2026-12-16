import math
import unittest

import torch

from scripts.decoder_model import DecoderOnlyTransformer
from scripts.model_math import (
    dense_transformer_training_flops,
    estimate_model_parameters,
    estimate_training_memory,
    generalization_gap,
    perplexity_from_loss,
    training_tokens,
)


class ModelMathTests(unittest.TestCase):
    def test_initial_config_actual_parameter_count_is_reported(self):
        model = DecoderOnlyTransformer(
            vocab_size=8192,
            context_length=256,
            layers=4,
            hidden_size=256,
            attention_heads=4,
        )
        actual = model.trainable_parameter_count()
        formula = estimate_model_parameters(
            vocab_size=8192,
            context_length=256,
            layers=4,
            hidden_size=256,
            attention_heads=4,
        )["trainable"]

        self.assertEqual(actual, formula)
        self.assertGreater(actual, 1_000_000)
        self.assertLess(actual, 20_000_000)
        self.assertEqual(model.config["initialization"], "random")
        self.assertTrue(model.config["tie_embeddings"])

    def test_causal_forward_and_cross_entropy_shapes(self):
        torch.manual_seed(1729)
        model = DecoderOnlyTransformer(
            vocab_size=128,
            context_length=16,
            layers=2,
            hidden_size=64,
            attention_heads=4,
            intermediate_size=128,
        )
        input_ids = torch.randint(0, 128, (2, 12))
        labels = torch.randint(0, 128, (2, 12))

        logits, loss = model(input_ids, labels)

        self.assertEqual(tuple(logits.shape), (2, 12, 128))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0)

    def test_formula_helpers(self):
        self.assertEqual(training_tokens(10, 1, 16, 256), 40960)
        self.assertEqual(
            dense_transformer_training_flops(1_000_000, 40960),
            245760000000,
        )
        self.assertAlmostEqual(perplexity_from_loss(math.log(10)), 10.0)
        self.assertAlmostEqual(generalization_gap(2.0, 2.5), 0.5)

    def test_fp32_adamw_persistent_memory_is_16_bytes_per_parameter(self):
        memory = estimate_training_memory(
            parameter_count=1_000_000,
            batch_size=1,
            sequence_length=256,
            hidden_size=256,
            attention_heads=4,
            layers=4,
        )

        self.assertEqual(memory["persistent_fp32_bytes"], 16_000_000)
        self.assertEqual(
            memory["persistent_fp32_bytes"],
            memory["weights_bytes"]
            + memory["gradients_bytes"]
            + memory["adamw_states_bytes"],
        )

    def test_prompt_masked_loss_can_ignore_all_prompt_tokens(self):
        model = DecoderOnlyTransformer(
            vocab_size=64,
            context_length=16,
            layers=1,
            hidden_size=32,
            attention_heads=4,
            intermediate_size=64,
        )
        input_ids = torch.randint(0, 64, (1, 8))
        labels = torch.full((1, 8), -100)

        logits, loss = model(input_ids, labels)

        self.assertEqual(tuple(logits.shape), (1, 8, 64))
        self.assertEqual(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
