from types import SimpleNamespace

import faiss
import numpy as np
import pytest
import torch

from knnlm import DIST, KNNWrapper
from retomaton import RetomatonWrapper


def wrapper(cls, metric, recompute, k=3):
    w = cls(dstore_size=3, dstore_dir="", dimension=2, k=k, knn_gpu=False,
            knn_sim_func=metric, recompute_dists=recompute, knn_temp=1., lmbda=.5)
    w.device = torch.device("cpu")
    w.vocab_size = 3
    w.keys = np.array([[1., 0.], [3., 0.], [-1., 1.]], dtype=np.float32)
    w.vals = torch.tensor([[0], [1], [0]])
    w.index = faiss.IndexFlatL2(2)
    w.index.add(w.keys)
    w.reconstruct_index = w.index
    w.labels = None
    w.is_encoder_decoder = False
    return w


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("metric", [DIST.l2, DIST.dot])
def test_neighbor_weights(metric, recompute):
    w = wrapper(KNNWrapper, metric, recompute)
    query = torch.tensor([[1., 0.], [-1., 1.]])
    w.activation_capturer = SimpleNamespace(captured=query[:, None, :])
    output = w.post_forward_hook(None, (), torch.zeros(2, 1, 3))
    keys = torch.from_numpy(w.keys)
    scores = query @ keys.T if metric == DIST.dot else -torch.cdist(query, keys).square()
    expected = torch.zeros(2, 3).scatter_add(1, w.vals.T.expand(2, -1), scores.softmax(-1))
    assert torch.allclose(output[:, 0].exp(), .5 * expected + .5 / 3)


@pytest.mark.parametrize("search", [False, True])
def test_retomaton_scores_pointers_and_hits_together(search):
    w = wrapper(RetomatonWrapper, DIST.dot, False, k=1)
    query = torch.tensor([1., 0.])
    pointers = torch.tensor([1, 2])
    log_probs, ids, scores, _ = w.get_knn_log_prob(query, pointers, search)
    assert ids.tolist() == ([0, 1, 2] if search else [1, 2])
    expected = torch.from_numpy(w.keys)[ids] @ query
    assert torch.allclose(scores, expected)
    assert torch.allclose(log_probs[1].exp(), expected.softmax(0)[ids == 1].sum())


def test_dot_needs_keys():
    with pytest.raises(ValueError, match="no_load_keys"):
        KNNWrapper(dstore_size=3, dstore_dir="", dimension=2, knn_sim_func=DIST.dot,
                   no_load_keys=True)


@pytest.mark.parametrize("cls", [KNNWrapper, RetomatonWrapper])
@pytest.mark.parametrize("empty", [False, True])
def test_missing_hits_do_not_vote(cls, empty):
    w = wrapper(cls, DIST.dot, True, k=5)
    if empty:
        w.index.reset()
    w.is_encoder_decoder = True
    w.labels = torch.tensor([[0]])
    w.activation_capturer = SimpleNamespace(captured=torch.tensor([[[1., 0.]]]))
    logits = torch.tensor([[[0., 1., -1.]]])
    expected = logits.softmax(-1)[0, 0]
    if not empty:
        scores = torch.tensor([1., 3., -1.]).softmax(0)
        expected = .5 * expected + .5 * torch.tensor([scores[0] + scores[2], scores[1], 0.])
    output = w.post_forward_hook(None, (), logits)
    assert torch.allclose(output.exp()[0, 0], expected)


@pytest.mark.parametrize("cls", [KNNWrapper, RetomatonWrapper])
def test_half_precision_dot_scores(cls):
    w = wrapper(cls, DIST.dot, False)
    w.keys = w.keys.astype(np.float16)
    w.is_encoder_decoder = True
    w.labels = torch.tensor([[0]])
    w.activation_capturer = SimpleNamespace(captured=torch.tensor([[[1., 0.]]], dtype=torch.float16))
    logits = torch.zeros((1, 1, 3), dtype=torch.float16)
    scores = torch.tensor([1., 3., -1.]).softmax(0)
    expected = .5 * torch.tensor([scores[0] + scores[2], scores[1], 0.]) + .5 / 3
    output = w.post_forward_hook(None, (), logits)
    assert output.dtype == torch.float16
    assert torch.allclose(output.float().exp()[0, 0], expected, atol=5e-4)
