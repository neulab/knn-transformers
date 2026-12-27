import tempfile
import unittest
from types import SimpleNamespace

import faiss
import numpy as np
import torch

from knnlm import DIST
from retomaton import RetomatonWrapper


class SequenceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.wrapper = RetomatonWrapper(
            dstore_size=6, dstore_dir=directory.name, dimension=1,
            knn_sim_func=DIST.l2, knn_gpu=False, k=1,
        )
        self.wrapper.device = torch.device("cpu")
        self.wrapper.is_encoder_decoder = True
        self.wrapper.vocab_size = 8
        self.wrapper.vals = torch.tensor([[1], [2], [7], [3], [4], [6]])
        # Continuing after the first sequence would predict 7, not 3.
        index = faiss.IndexFlatL2(1)
        index.add(np.array([[0], [1], [20], [9], [10], [30]], dtype=np.float32))
        self.wrapper.index = self.wrapper.reconstruct_index = index

    def score(self, queries, labels):
        self.wrapper.activation_capturer = SimpleNamespace(
            captured=torch.tensor(queries, dtype=torch.float32).unsqueeze(-1)
        )
        self.wrapper.labels = torch.tensor(labels)
        logits = torch.zeros(*self.wrapper.labels.shape, self.wrapper.vocab_size)
        return self.wrapper.post_forward_hook(None, (), logits)

    def test_examples_are_independent(self):
        alone = self.score([[9, 10]], [[3, 4]])
        together = self.score([[0, 1], [9, 10]], [[1, 2], [3, 4]])
        torch.testing.assert_close(together[1], alone[0])
        self.assertEqual(together.argmax(-1).tolist(), [[1, 2], [3, 4]])

    def test_causal_shift_and_ignored_targets_break_pointer_chains(self):
        self.wrapper.is_encoder_decoder = False
        scores = self.score([[0, 1, 9, 10, 0], [9, 10, 0, 0, 0]],
                            [[-100, 1, -100, 3, 4], [-100, 3, 4, -100, -100]])
        self.assertEqual(scores.argmax(-1).tolist(), [[1, 0, 3, 4, 0], [3, 4, 0, 0, 0]])
        self.assertEqual(self.wrapper.get_metrics()["lookups_saved"], 2 / 5)

    def test_savings_include_trailing_pointer_steps(self):
        self.score([[0, 1]], [[1, 2]])
        self.assertEqual(self.wrapper.get_metrics()["lookups_saved"], 1 / 2)
        self.score([[9]], [[3]])
        self.assertEqual(self.wrapper.get_metrics()["lookups_saved"], 1 / 3)

    def test_fully_ignored_batch(self):
        self.assertFalse(self.score([[9, 10]], [[-100, -100]]).any())
        self.assertEqual(self.wrapper.get_metrics()["lookups_saved"], 0)
