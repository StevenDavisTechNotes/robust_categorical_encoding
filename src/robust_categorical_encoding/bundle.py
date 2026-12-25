import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from .encoding import CategoricalEncoding
from .errors import BundleError

FORMAT_VERSION = 1


@dataclass(frozen=True)
class Bundle:
    encoding: CategoricalEncoding
    model_config: dict[str, Any]
    state_dict: dict[str, torch.Tensor]
    fingerprint: str
    metadata: dict[str, Any]


def _fingerprint(encoding: CategoricalEncoding, model_config: dict[str, Any], state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([encoding.model_dump(mode="json"), model_config], sort_keys=True, allow_nan=False).encode())
    for name in sorted(state_dict):
        t = state_dict[name].detach().cpu().contiguous()
        h.update(json.dumps([name, str(t.dtype), list(t.shape)]).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_bundle(path: Path, encoding: CategoricalEncoding, state_dict: Mapping[str, torch.Tensor], model_config: Mapping[str, Any],
                *, notes: Mapping[str, Any] | None = None) -> str:
    config, state = dict(model_config), {k: v.detach().cpu().clone() for k, v in state_dict.items()}
    digest = _fingerprint(encoding, config, state)
    meta = dict(package_version=version("robust-categorical-encoding"), created_at=datetime.now(UTC).isoformat(), notes=dict(notes or {}))
    payload = dict(format_version=FORMAT_VERSION, encoding=encoding.model_dump_json(), model_config=json.dumps(config, allow_nan=False),
                   state_dict=state, fingerprint=digest, metadata=json.dumps(meta, allow_nan=False))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(payload, f)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return digest


def load_bundle(path: Path) -> Bundle:
    if not Path(path).exists():
        raise FileNotFoundError(path)
    try:
        p = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise BundleError(f"{path} is not a readable bundle") from error
    found = p.get("format_version") if isinstance(p, dict) else None
    if found != FORMAT_VERSION:
        raise BundleError(f"{path} has format version {found}, but this package reads {FORMAT_VERSION}. Retrain the model.")
    try:
        encoding, config = CategoricalEncoding.model_validate_json(p["encoding"]), json.loads(p["model_config"])
        bundle = Bundle(encoding, config, p["state_dict"], p["fingerprint"], json.loads(p["metadata"]))
        digest = _fingerprint(encoding, config, bundle.state_dict)
    except Exception as error:
        raise BundleError(f"{path} has missing or damaged contents") from error
    if digest != bundle.fingerprint:
        raise BundleError(f"{path} does not match its fingerprint")
    return bundle
