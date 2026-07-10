"""Phase 3 — index contract (FAISS default). Version guard is a hard requirement."""

import numpy as np
import pytest

from faceid.index import FaissIndex, VersionMismatch, get_index

V = "buffalo_l/w600k_r50"


def _unit(rows):
    x = np.asarray(rows, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_add_and_len():
    idx = FaissIndex(dim=4)
    idx.add(1, _unit([[1, 0, 0, 0], [0.9, 0.1, 0, 0]]), version=V)
    idx.add(2, _unit([[0, 1, 0, 0]]), version=V)
    assert len(idx) == 3


def test_search_returns_nearest_identity():
    idx = FaissIndex(dim=4)
    idx.add(1, _unit([[1, 0, 0, 0]]), version=V)
    idx.add(2, _unit([[0, 1, 0, 0]]), version=V)
    q = _unit([[0.95, 0.05, 0, 0]])[0]
    results = idx.search(q, k=2, query_version=V)
    assert results[0][0] == 1  # (identity_id, score)
    assert results[0][1] > results[1][1]


def test_version_mismatch_refused():
    idx = FaissIndex(dim=4)
    idx.add(1, _unit([[1, 0, 0, 0]]), version=V)
    with pytest.raises(VersionMismatch):
        idx.search(_unit([[1, 0, 0, 0]])[0], k=1, query_version="other/model")


def test_mixed_gallery_versions_rejected():
    idx = FaissIndex(dim=4)
    idx.add(1, _unit([[1, 0, 0, 0]]), version=V)
    with pytest.raises(VersionMismatch):
        idx.add(2, _unit([[0, 1, 0, 0]]), version="other/model")


def test_empty_search_returns_empty():
    idx = FaissIndex(dim=4)
    assert idx.search(_unit([[1, 0, 0, 0]])[0], k=1, query_version=V) == []


def test_factory_default_is_faiss():
    assert isinstance(get_index(dim=4), FaissIndex)
