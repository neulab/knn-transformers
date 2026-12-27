from types import SimpleNamespace

import numpy as np
import pytest
import torch

from knnlm import DIST, KNNWrapper


def test_default_similarity():
    wrapper = KNNWrapper(4, "", 2)
    assert wrapper.knn_sim_func == DIST.l2
    assert wrapper.dist_func is KNNWrapper.l2


@pytest.mark.parametrize("shape", [(1,), (1, 1), (2, 3)])
def test_mapped_values_match_loaded_values(tmp_path, shape):
    path = tmp_path / "values"
    values = np.array([[3], [2], [2], [0]], dtype=np.int32)
    values.tofile(path)
    wrapper = KNNWrapper(len(values), str(tmp_path), 2, knn_sim_func=DIST.l2)
    wrapper.vocab_size = 4
    neighbors = torch.arange(np.prod(shape), device=wrapper.device).view(shape) % len(values)
    scores = -neighbors.float()

    wrapper.vals = torch.tensor(values, dtype=torch.long, device=wrapper.device)
    expected = wrapper.knns_to_log_prob(neighbors, scores)
    wrapper.vals = np.memmap(path, dtype=np.int32, mode="r", shape=values.shape)
    actual = wrapper.knns_to_log_prob(neighbors, scores)
    assert isinstance(wrapper.vals, np.memmap)
    for result, target in zip(actual, expected):
        torch.testing.assert_close(result, target)
    assert actual[1].shape == neighbors.shape


def test_recompute_single_mapped_neighbor(tmp_path):
    data = np.array([[1, 2], [3, 4]], dtype=np.float16)
    path = tmp_path / "keys"
    data.tofile(path)
    wrapper = KNNWrapper(2, str(tmp_path), 2, knn_sim_func=DIST.l2, recompute_dists=True, k=1)
    wrapper.keys = np.memmap(path, dtype=np.float16, mode="r", shape=data.shape)
    wrapper.vals = torch.tensor([[0], [1]], device=wrapper.device)
    wrapper.vocab_size = 2
    wrapper.labels = None
    wrapper.is_encoder_decoder = False
    wrapper.activation_capturer = SimpleNamespace(captured=torch.ones(1, 1, 2, device=wrapper.device))
    wrapper.get_knns = lambda queries: (None, torch.ones((1, 1), dtype=torch.long, device=queries.device))
    result = wrapper.post_forward_hook(None, (), torch.zeros(1, 1, 2, device=wrapper.device))
    torch.testing.assert_close(result.exp(), torch.tensor([[[0.375, 0.625]]], device=wrapper.device))


def test_retomaton_recomputes_single_neighbor(tmp_path):
    from retomaton import RetomatonWrapper

    wrapper = RetomatonWrapper(dstore_size=2, dstore_dir=str(tmp_path), dimension=2,
                               knn_sim_func=DIST.l2, recompute_dists=True, k=1)
    wrapper.keys = np.array([[1, 2], [3, 4]], dtype=np.float16)
    wrapper.vals = torch.tensor([[0], [1]], device=wrapper.device)
    wrapper.vocab_size = 2
    neighbors = torch.tensor([1], device=wrapper.device)
    query = torch.ones(2, device=wrapper.device)
    _, _, scores, values = wrapper.get_knn_log_prob(query, neighbors, perform_search=False)
    torch.testing.assert_close(scores, torch.tensor([-13.0], device=wrapper.device))
    torch.testing.assert_close(values, neighbors)
