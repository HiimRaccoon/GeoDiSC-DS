import math
import random
import unittest
from pathlib import Path

import torch

from diffii.common import read_csv, read_json
from diffii.model import LoRALinear, circle, decode_pixels, restore_embeddings
from diffii.classification import groups_for
from diffii.metrics import compute_metrics


class Tokenizer:
    def __init__(self):
        self.vocabulary = {'the': 0, 'scene': 1}

    def get_vocab(self):
        return self.vocabulary

    def add_tokens(self, tokens):
        for token in tokens:
            self.vocabulary[token] = len(self.vocabulary)
        return len(tokens)

    def __len__(self):
        return len(self.vocabulary)

    def convert_tokens_to_ids(self, token):
        return self.vocabulary[token]


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(2, 768)

    def get_input_embeddings(self):
        return self.embedding

    def resize_token_embeddings(self, size, mean_resizing=False):
        original = self.embedding
        self.embedding = torch.nn.Embedding(size, 768, device=original.weight.device)
        with torch.no_grad():
            self.embedding.weight[:len(original.weight)].copy_(original.weight)
        return self.embedding


class CoreTests(unittest.TestCase):
    def test_singleton_and_circle_budgets(self):
        rows = read_csv(Path(__file__).resolve().parents[1] / 'classes.csv')
        gaussian = [r for r in rows if int(r['n_train']) == 1]
        circles = [r for r in rows if 2 <= int(r['n_train']) < 20]
        self.assertEqual(len(gaussian), 19)
        self.assertEqual(len(circles), 21)
        self.assertEqual(sum(int(r['diff_ii_budget']) for r in gaussian), 76)
        self.assertEqual(sum(int(r['diff_ii_budget']) for r in circles), 840)
        self.assertEqual(sum(int(r['diff_ii_budget']) for r in rows), 916)
        self.assertEqual(sum(int(r['n_train']) for r in rows) + 1513 + 916, 42407)

    def test_embedding_load_preserves_old_rows_and_handles_checkpoint_row_shape(self):
        encoder, tokenizer = Encoder(), Tokenizer()
        before = encoder.embedding.weight.detach().clone()
        checkpoint = {'name2placeholder': {'Aland': '<a>', 'Vietnam': '<v>'},
                      'learned_embeds_dict': {'<a>': torch.full((1, 768), .25),
                                             '<v>': torch.full((768,), -.5)}}
        mapping = restore_embeddings(encoder, tokenizer, checkpoint)
        self.assertEqual(mapping['Vietnam'], '<v>')
        self.assertTrue(torch.equal(before, encoder.embedding.weight[:2]))
        self.assertTrue(torch.equal(encoder.embedding.weight[2], torch.full((768,), .25)))
        self.assertTrue(torch.equal(encoder.embedding.weight[3], torch.full((768,), -.5)))
        with self.assertRaises(ValueError):
            restore_embeddings(encoder, tokenizer, checkpoint)

    def test_invalid_embedding_is_rejected(self):
        with self.assertRaises(ValueError):
            restore_embeddings(Encoder(), Tokenizer(),
                {'name2placeholder': {'X': '<x>'}, 'learned_embeds_dict': {'<x>': torch.zeros(767)}})

    def test_pixel_postprocessing_scales_once(self):
        decoded = torch.tensor([-1., 0., 1.]).reshape(1, 1, 1, 3).expand(1, 3, 1, 3)
        image = decode_pixels(decoded, [0, 0, 3, 1])
        self.assertEqual(list(image.getdata()), [(0, 0, 0), (128, 128, 128), (255, 255, 255)])

    def test_circle_covers_more_than_short_arc(self):
        a, b = torch.tensor([1., 0.]), torch.tensor([0., 1.])
        z, metadata = circle(a, b, random.Random(42))
        theta, lam = metadata['theta'], metadata['lambda']
        reference = (math.sin((1 + lam) * theta) * a - math.sin(lam * theta) * b) / math.sin(theta)
        self.assertTrue(torch.allclose(z, reference, atol=1e-6))
        self.assertAlmostEqual(float(z.norm()), 1, places=5)
        self.assertGreater(lam, 1)
        with self.assertRaises(ValueError):
            circle(a, a, random.Random(0))

    def test_lora_zero_initialization_and_base_freeze(self):
        layer = torch.nn.Linear(5, 7)
        value = torch.randn(3, 5)
        expected = layer(value).detach()
        lora = LoRALinear(layer, 2)
        self.assertTrue(torch.equal(lora(value), expected))
        lora(value).sum().backward()
        self.assertIsNone(layer.weight.grad)
        self.assertIsNotNone(lora.up.weight.grad)

    def test_group_metric_retains_false_positives_from_other_groups(self):
        logits = torch.full((3, 124), -5.)
        logits[0, 0], logits[1, 0], logits[2, 1] = 5, 5, 5
        result = compute_metrics(torch.tensor([0, 1, 1]), logits, {'tail': [0]})
        self.assertAlmostEqual(result['groups']['tail']['macro_f1'], 2 / 3)

    def test_group_membership_uses_train_counts(self):
        rows = read_csv(Path(__file__).resolve().parents[1] / 'classes.csv')
        groups = groups_for(rows)
        self.assertEqual(len(groups['n_train_1']), 19)
        self.assertEqual(len(groups['tail_ge_2']), 21)
        self.assertFalse(set(groups['tail_ge_2']) & set(groups['n_train_1']))


if __name__ == '__main__':
    unittest.main()
