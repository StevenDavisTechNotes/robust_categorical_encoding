from pathlib import Path

import pytest
import torch
from helpers import COLUMNS, make_rows
from legacy_reference import LegacyNetwork

from robust_categorical_encoding import BundleError, CategoricalEncoding, load_bundle, save_bundle


@pytest.fixture
def encoding() -> CategoricalEncoding:
    return CategoricalEncoding.infer(make_rows(), columns=COLUMNS, boolean_columns=["is_fragile"])


def test_round_trip(tmp_path, encoding):
    net, path = LegacyNetwork(encoding.width), tmp_path / "model.pt"
    fingerprint = save_bundle(path, encoding, net.state_dict(), {"embedding_size": 6}, notes={"reason": "test"})
    bundle = load_bundle(path)
    assert (bundle.encoding, bundle.model_config, bundle.fingerprint) == (encoding, {"embedding_size": 6}, fingerprint)
    assert bundle.metadata["notes"] == {"reason": "test"}
    other = LegacyNetwork(bundle.encoding.width, **bundle.model_config)
    other.load_state_dict(bundle.state_dict)
    x = encoding.to_one_hot(encoding.encode(make_rows()))
    assert torch.equal(net(x), other(x))


def test_fingerprint_covers_everything(tmp_path, encoding):
    state, path = {"w": torch.zeros(3), "n": torch.tensor(1)}, tmp_path / "model.pt"
    first = save_bundle(path, encoding, state, {"a": 1})
    assert save_bundle(path, encoding, state, {"a": 1}, notes={"x": 1}) == first
    assert save_bundle(path, encoding, state, {"a": 2}) != first
    assert save_bundle(path, encoding, {**state, "n": torch.tensor(2)}, {"a": 1}) != first
    other = CategoricalEncoding.infer(make_rows(), columns=COLUMNS[::-1], boolean_columns=["is_fragile"])
    assert save_bundle(path, other, state, {"a": 1}) != first


def test_failed_save_keeps_the_old_file(tmp_path, encoding, monkeypatch):
    path = tmp_path / "model.pt"
    first = save_bundle(path, encoding, {}, {})

    def fail(*_args):
        raise OSError("disk full")
    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        save_bundle(path, encoding, {}, {"changed": True})
    assert load_bundle(path).fingerprint == first
    assert [p.name for p in tmp_path.iterdir()] == ["model.pt"]


@pytest.mark.parametrize("content", [{"model_state_dict": {}}, {"format_version": 2}, [1]])
def test_other_formats_are_rejected(tmp_path, content):
    torch.save(content, tmp_path / "model.pt")
    with pytest.raises(BundleError, match="Retrain"):
        load_bundle(tmp_path / "model.pt")


def test_unreadable_and_missing_files(tmp_path):
    (tmp_path / "junk.pt").write_text("junk")
    with pytest.raises(BundleError):
        load_bundle(tmp_path / "junk.pt")
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "missing.pt")


@pytest.mark.parametrize("changes", [
    {"encoding": None},
    {"encoding": "junk"},
    {"model_config": "junk"},
    {"state_dict": None},
    {"state_dict": {"w": 1}},
    {"fingerprint": None},
    {"metadata": "junk"},
])
def test_damaged_bundles_are_rejected(tmp_path: Path, encoding: CategoricalEncoding, changes: dict[str, object]) -> None:
    """A change to None removes the key."""
    path = tmp_path / "model.pt"
    save_bundle(path, encoding, {"w": torch.zeros(3)}, {})
    payload = {k: v for k, v in {**torch.load(path, weights_only=True), **changes}.items() if v is not None}
    torch.save(payload, path)
    with pytest.raises(BundleError):
        load_bundle(path)
