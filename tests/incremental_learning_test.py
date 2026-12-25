"""The main promise: a saved model learns new values, if their rows are oversampled."""
import copy

import polars as pl
import torch
from legacy_reference import LegacyNetwork

from robust_categorical_encoding import CategoricalEncoding

NUM_KNOWN, OTHER_SIZES = 30, [25, 20, 15, 12, 10, 8, 3]
COLUMNS = ["target", *(f"c{i}" for i in range(len(OTHER_SIZES)))]


def make_rows(targets: torch.Tensor, typical: list[torch.Tensor], rng: torch.Generator) -> pl.DataFrame:
    """Each target value has a typical value in every other column, replaced by noise 35% of the time."""
    data = {"target": [f"t{v:02d}" for v in targets.tolist()]}
    for i, size in enumerate(OTHER_SIZES):
        noise = torch.randint(0, size, (len(targets),), generator=rng)
        values = torch.where(torch.rand(len(targets), generator=rng) < 0.35, noise, typical[i][targets])
        data[f"c{i}"] = [f"v{v:02d}" for v in values.tolist()]
    return pl.DataFrame(data)


def train(net, encoding, codes, epochs, rng, weights=None):
    adam = torch.optim.Adam(net.parameters(), 1e-3)
    weights = torch.ones(len(codes)) if weights is None else weights
    for _ in range(epochs):
        for batch in torch.multinomial(weights, len(codes), replacement=True, generator=rng).split(1024):
            hidden = torch.rand(len(batch), len(COLUMNS), generator=rng) < 0.2
            adam.zero_grad()
            encoding.loss(net(encoding.to_one_hot(encoding.hide(codes[batch], hidden))), codes[batch]).backward()
            adam.step()


def test_oversampling_teaches_new_values():
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    typical = [torch.randint(0, size, (NUM_KNOWN + 2,), generator=rng) for size in OTHER_SIZES]
    old_df = make_rows(torch.randint(0, NUM_KNOWN, (20_000,), generator=rng), typical, rng)
    encoding = CategoricalEncoding.infer(old_df, columns=COLUMNS)
    net = LegacyNetwork(encoding.width)
    with torch.no_grad():
        net.encoder[0].get_parameter("weight")[:, encoding.unused_slots()] = 0
    train(net, encoding, encoding.encode(old_df), 60, rng)

    new_targets = torch.tensor([NUM_KNOWN] * 40 + [NUM_KNOWN + 1] * 150)
    all_df = pl.concat([old_df, make_rows(new_targets, typical, rng)])
    encoding = encoding.absorb(all_df)

    def accuracy(model, targets):
        test_df = make_rows(targets, typical, rng)
        hidden = torch.zeros(len(targets), len(COLUMNS), dtype=torch.bool)
        hidden[:, 0] = True
        with torch.no_grad():
            decoded = encoding.decode(model(encoding.to_one_hot(encoding.encode(test_df, hidden=hidden))))
        return (decoded.values["target"] == test_df["target"]).mean()

    results = {}
    for name, weights in (("plain", None), ("oversampled", encoding.row_weights(all_df))):
        model = copy.deepcopy(net)
        train(model, encoding, encoding.encode(all_df), 10, rng, weights)
        results[name] = [accuracy(model, torch.full((500,), NUM_KNOWN + i)) for i in range(2)]
        results[name].append(accuracy(model, torch.randint(0, NUM_KNOWN, (2000,), generator=rng)))
    print(results)
    assert results["plain"][0] < 0.3
    assert results["oversampled"][0] > 0.6 and results["oversampled"][1] > 0.6
    assert results["oversampled"][2] > 0.8
