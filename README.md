# robust-categorical-encoding

Turns a table of categorical columns into tensors, learns the categories from the data, and
leaves room for values that appear later. Bring your own PyTorch network.

## Use

```python
import random
from pathlib import Path

import polars as pl
import torch
from torch import nn

from robust_categorical_encoding import CategoricalEncoding, augment_by_hiding, load_bundle, save_bundle

rows_df = pl.DataFrame({
    "color": ["red", "blue", "NULL", "red"],
    "is_fragile": [True, False, False, True],
    "weight": [0.5, 4.0, None, 5.0],
})


def make_network(width: int, embedding_size: int) -> nn.Module:
    return nn.Sequential(nn.Linear(width, embedding_size), nn.ReLU(), nn.Linear(embedding_size, width))


# First run: learn the encoding and train.
encoding = CategoricalEncoding.infer(
    rows_df, columns=rows_df.columns, boolean_columns=["is_fragile"], ordinal_thresholds={"weight": [1, 3, 5]})
config = {"embedding_size": 6}
network = make_network(encoding.width, **config)
with torch.no_grad():
    network[0].weight[:, encoding.unused_slots()] = 0

augmented = augment_by_hiding(num_rows=rows_df.height, columns=encoding.column_names, max_hidden_columns=2, rng=random.Random(0))
target_codes = encoding.encode(rows_df)[augmented.row_index]
input_codes = encoding.hide(target_codes, augmented.hidden)
adam = torch.optim.Adam(network.parameters())
for _ in range(10):
    adam.zero_grad()
    encoding.loss(network(encoding.to_one_hot(input_codes)), target_codes).backward()
    adam.step()
save_bundle(Path("model.pt"), encoding.mark_trained(), network.state_dict(), config)

# Later: new values take placeholders, then training continues.
bundle = load_bundle(Path("model.pt"))
rows_df = pl.concat([rows_df, pl.DataFrame({"color": ["teal"], "is_fragile": [True], "weight": [2.0]})])
encoding = bundle.encoding.absorb(rows_df)
network = make_network(encoding.width, **bundle.model_config)
network.load_state_dict(bundle.state_dict)
row_weights = encoding.row_weights(rows_df)  # give these to the training sampler

# Predict one column by hiding it.
hidden = torch.zeros(rows_df.height, len(encoding.columns), dtype=torch.bool)
hidden[:, encoding.column_names.index("color")] = True
decoded = encoding.decode(network(encoding.to_one_hot(encoding.encode(rows_df, hidden=hidden))))
print(decoded.values, decoded.scores)
```

## Develop

```bash
uv sync
uv run pre-commit install
uv run pytest
```
