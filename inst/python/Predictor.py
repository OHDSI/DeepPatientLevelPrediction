# Copyright 2026 Observational Health Data Sciences and Informatics
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib
import json
import pathlib
import sys
import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler
from tqdm import tqdm

from CustomEmbeddings import CustomEmbeddings, PoincareEmbeddings
from Dataset import FeatureInfo

FORMAT_VERSION = 1
METADATA_FILENAME = "metadata.json"
WEIGHTS_FILENAME = "weights.pt"
LEGACY_FILENAME = "DeepEstimatorModel.pt"
TEMPORAL_SETTING_KEYS = ("max_sequence_length", "truncation", "time_tokens")
CUSTOM_EMBEDDING_CLASSES = {
    "CustomEmbeddings": CustomEmbeddings,
    "PoincareEmbeddings": PoincareEmbeddings,
}


@contextlib.contextmanager
def _python_path_context(python_dir: pathlib.Path):
    """Temporarily place the package's Python directory at sys.path[0]."""
    python_dir_str = str(python_dir)
    added = python_dir_str not in sys.path
    if added:
        sys.path.insert(0, python_dir_str)
    try:
        yield
    finally:
        if added:
            try:
                sys.path.remove(python_dir_str)
            except ValueError:
                pass


def resolve_model_class(model_class: str) -> type[nn.Module]:
    """Resolve a built-in model class from ``inst/python/<model_class>.py``."""
    if not isinstance(model_class, str) or not model_class.isidentifier():
        raise ValueError(f"Invalid model class name: {model_class!r}")
    python_dir = pathlib.Path(__file__).resolve().parent
    module_path = python_dir / f"{model_class}.py"
    if not module_path.is_file():
        raise ValueError(f"Unknown model class {model_class!r}: no {module_path.name} found")
    with _python_path_context(python_dir):
        module = importlib.import_module(model_class)
    cls = getattr(module, model_class, None)
    if not isinstance(cls, type) or not issubclass(cls, nn.Module) or cls is nn.Module:
        raise ValueError(
            f"Module {model_class!r} does not define an nn.Module subclass named {model_class!r}"
        )
    return cls


def resolve_device(device) -> torch.device:
    """Resolve a target device, falling back to CPU with a warning if unavailable."""
    if callable(device):
        device = device()
    if device is None:
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda":
        cuda_ok = torch.cuda.is_available() and (
            dev.index is None or (0 <= dev.index < torch.cuda.device_count())
        )
        if not cuda_ok:
            warnings.warn(
                f"Requested device '{dev}' is not available; falling back to 'cpu'."
            )
            return torch.device("cpu")
    elif dev.type == "mps":
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if not mps_ok:
            warnings.warn(
                f"Requested device '{dev}' is not available; falling back to 'cpu'."
            )
            return torch.device("cpu")
    return dev


def batch_to_device(batch, device="cpu"):
    if torch.is_tensor(batch):
        batch = batch.to(device=device, non_blocking=True)
    else:
        for ix, b in enumerate(batch):
            if isinstance(b, str):
                key = b
                b = batch[b]
            else:
                key = None
            if b is None:
                continue
            if torch.is_tensor(b):
                b_out = b.to(device=device, non_blocking=True)
            else:
                b_out = batch_to_device(b, device)
            if b_out is not None:
                if key is not None:
                    batch[key] = b_out
                else:
                    batch[ix] = b_out
    return batch


def predict_proba(
    model: nn.Module,
    dataset,
    batch_size: int,
    device,
    verbose: bool = True,
) -> np.ndarray:
    """Run batched inference and return a 1-D numpy array of probabilities."""
    dev = torch.device(device)
    if len(dataset) == 0:
        return np.empty(0, dtype=np.float32)

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=None,
        sampler=BatchSampler(
            sampler=SequentialSampler(dataset),
            batch_size=max(1, int(batch_size)),
            drop_last=False,
        ),
        pin_memory=(dev.type == "cuda"),
    )
    has_custom_proba = hasattr(model, "predict_proba_from_output")
    with torch.no_grad():
        predictions = []
        model.eval()
        for batch in tqdm(dataloader, disable=not verbose):
            batch = batch_to_device(batch, device=dev)
            pred = model(batch[0])
            if has_custom_proba:
                proba = model.predict_proba_from_output(pred)
            else:
                proba = torch.sigmoid(pred.squeeze())
            predictions.append(proba.reshape(-1))
        return torch.concat(predictions).cpu().numpy()


def normalize_temporal_settings(temporal_settings) -> dict | None:
    if not isinstance(temporal_settings, dict):
        return None
    kept = {
        key: temporal_settings[key]
        for key in TEMPORAL_SETTING_KEYS
        if key in temporal_settings and temporal_settings[key] is not None
    }
    return kept or None


def build_model_spec(
    model_class: str,
    model_parameters: dict,
    model_instance: nn.Module,
    temporal_settings=None,
) -> dict:
    """Capture the plain-data architectural specification needed to rebuild ``model_instance``."""
    feature_info = model_parameters.get("feature_info")
    model_kwargs = {
        key: value
        for key, value in model_parameters.items()
        if key not in ("feature_info", "model_type", "pe_module", "model_path")
    }
    embedding = getattr(model_instance, "embedding", None)
    custom_embedding = (
        embedding.get_config() if isinstance(embedding, CustomEmbeddings) else None
    )
    return {
        "model_class": model_class,
        "model_kwargs": model_kwargs,
        "feature_info": None if feature_info is None else feature_info.to_dict(),
        "custom_embedding": custom_embedding,
        "temporal_settings": normalize_temporal_settings(temporal_settings),
    }


def save_model(
    path,
    model: nn.Module,
    model_spec: dict,
    device,
    batch_size: int,
) -> pathlib.Path:
    """Save a model in the versioned plain-data format (``metadata.json`` + ``weights.pt``)."""
    model_dir = pathlib.Path(path)
    model_dir.mkdir(parents=True, exist_ok=True)

    raw_model = getattr(model, "_orig_mod", model)
    metadata = {
        "format_version": FORMAT_VERSION,
        "model_class": model_spec["model_class"],
        "model_kwargs": model_spec["model_kwargs"],
        "feature_info": model_spec["feature_info"],
        "custom_embedding": model_spec["custom_embedding"],
        "temporal_settings": normalize_temporal_settings(
            model_spec.get("temporal_settings")
        ),
        "device": str(device),
        "batch_size": int(batch_size),
    }
    # Validate strict JSON serializability before writing any files
    metadata_text = json.dumps(metadata, indent=2, allow_nan=False) + "\n"

    cpu_state = {
        key: value.detach().cpu() if torch.is_tensor(value) else value
        for key, value in raw_model.state_dict().items()
    }
    torch.save(cpu_state, model_dir / WEIGHTS_FILENAME)
    (model_dir / METADATA_FILENAME).write_text(metadata_text, encoding="utf-8")

    # Remove stale legacy checkpoint so the directory never holds mixed formats
    stale_legacy = model_dir / LEGACY_FILENAME
    if stale_legacy.exists():
        stale_legacy.unlink()
    return model_dir


def _instantiate_model(
    model_class: str,
    model_kwargs: dict,
    feature_info: FeatureInfo | None,
    custom_embedding: dict | None = None,
    legacy_pe_module=None,
) -> nn.Module:
    cls = resolve_model_class(model_class)
    kwargs = dict(model_kwargs)
    if feature_info is not None:
        kwargs["feature_info"] = feature_info
    if legacy_pe_module is not None and "positional_encoding" not in kwargs:
        kwargs["pe_module"] = legacy_pe_module
    model = cls(**kwargs)
    if custom_embedding is not None:
        emb_class_name = custom_embedding["class"]
        if emb_class_name not in CUSTOM_EMBEDDING_CLASSES:
            raise ValueError(
                f"Unknown custom embedding class {emb_class_name!r}; "
                f"known are {', '.join(CUSTOM_EMBEDDING_CLASSES)}"
            )
        emb_cls = CUSTOM_EMBEDDING_CLASSES[emb_class_name]
        extra = {}
        if emb_cls is PoincareEmbeddings:
            extra["curvature"] = float(custom_embedding.get("curvature", 1.0))
        model.embedding = emb_cls.from_config(
            num_custom=int(custom_embedding["num_custom"]),
            custom_dim=int(custom_embedding["custom_dim"]),
            embedding_dim=int(custom_embedding["embedding_dim"]),
            feature_info=feature_info,
            freeze=bool(custom_embedding.get("freeze", True)),
            **extra,
        )
    return model


def _validate_loaded_model(model: nn.Module) -> None:
    embedding = getattr(model, "embedding", None)
    if isinstance(embedding, PoincareEmbeddings):
        embedding.validate_loaded_weights()


def _strip_compiled_prefix(state_dict: dict) -> dict:
    if state_dict and all(k.startswith("_orig_mod.") for k in state_dict):
        return {k[len("_orig_mod.") :]: v for k, v in state_dict.items()}
    return state_dict


def _load_v1(model_dir: pathlib.Path) -> tuple[nn.Module, dict]:
    metadata_path = model_dir / METADATA_FILENAME
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read {metadata_path}: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid metadata in {metadata_path}: expected a JSON object")
    version = metadata.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported saved-model format_version {version!r} in {metadata_path} "
            f"(supported: {FORMAT_VERSION})"
        )
    required = ("model_class", "model_kwargs", "feature_info")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(
            f"Metadata in {metadata_path} is missing required field(s): {', '.join(missing)}"
        )

    weights_path = model_dir / WEIGHTS_FILENAME
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Model directory {model_dir} has {METADATA_FILENAME} but is missing {WEIGHTS_FILENAME}"
        )

    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    feature_info = (
        None
        if metadata["feature_info"] is None
        else FeatureInfo.from_dict(metadata["feature_info"])
    )
    model = _instantiate_model(
        model_class=metadata["model_class"],
        model_kwargs=metadata["model_kwargs"],
        feature_info=feature_info,
        custom_embedding=metadata.get("custom_embedding"),
    )
    model.load_state_dict(state_dict, strict=True)
    _validate_loaded_model(model)
    spec = {
        "model_class": metadata["model_class"],
        "model_kwargs": metadata["model_kwargs"],
        "feature_info": metadata["feature_info"],
        "custom_embedding": metadata.get("custom_embedding"),
        "temporal_settings": normalize_temporal_settings(
            metadata.get("temporal_settings")
        ),
        "device": metadata.get("device", "cpu"),
        "batch_size": int(metadata.get("batch_size", 1024)),
        "_is_legacy": False,
    }
    return model, spec


def _is_finetune_strategy(init_strategy) -> bool:
    if isinstance(init_strategy, dict):
        return init_strategy.get("name") == "finetune"
    return type(init_strategy).__name__ == "FinetuneInitStrategy"


def _infer_legacy_custom_embedding(
    state_dict: dict, init_strategy, default_embedding_dim: int
) -> dict | None:
    if "embedding.custom_embeddings.weight" not in state_dict:
        return None
    weight = state_dict["embedding.custom_embeddings.weight"]
    num_custom = int(weight.shape[0] - 1)
    custom_dim = int(weight.shape[1])
    reg_weight = state_dict.get("embedding.regular_embeddings.embedding.weight")
    embedding_dim = (
        int(reg_weight.shape[1]) if reg_weight is not None else int(default_embedding_dim)
    )
    emb_class = "CustomEmbeddings"
    freeze = True
    curvature = 1.0
    if isinstance(init_strategy, dict) and init_strategy.get("name") == "customEmbedding":
        emb_class = init_strategy.get("embedding_class", emb_class)
        freeze = bool(init_strategy.get("freeze", True))
        curvature = float(init_strategy.get("curvature", 1.0))
    elif type(init_strategy).__name__ == "CustomEmbeddingInitStrategy":
        emb_class = getattr(init_strategy, "embedding_class", emb_class)
        freeze = bool(getattr(init_strategy, "freeze", True))
        curvature = float(getattr(init_strategy, "curvature", 1.0))

    config = {
        "class": emb_class,
        "num_custom": num_custom,
        "custom_dim": custom_dim,
        "embedding_dim": embedding_dim,
        "freeze": freeze,
    }
    if emb_class == "PoincareEmbeddings":
        config["curvature"] = curvature
    return config


def _legacy_device_and_batch_size(est_settings: dict) -> tuple[str, int]:
    raw_device = est_settings.get("device", "cpu")
    if callable(raw_device):
        raw_device = raw_device()
    device = str(raw_device or "cpu")
    batch_size = int(est_settings.get("batch_size", 1024))
    acc_steps = est_settings.get("accumulation_steps")
    if acc_steps:
        batch_size = max(1, batch_size // int(acc_steps))
    return device, batch_size


def _load_legacy(
    checkpoint_path: pathlib.Path,
    fallback_model_type: str | None = None,
    _seen: set[pathlib.Path] | None = None,
) -> tuple[nn.Module, dict]:
    resolved = checkpoint_path.resolve()
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        raise ValueError(f"Cycle detected while loading legacy fine-tuned model at {resolved}")
    seen.add(resolved)

    warnings.warn(
        f"Loading legacy pre-3.0 checkpoint '{checkpoint_path.name}' with "
        "weights_only=False (pickle deserialization). Only load legacy "
        "checkpoints from trusted sources. Retrain the model to save it in "
        "the versioned weights_only=True format.",
        UserWarning,
        stacklevel=2,
    )
    with _python_path_context(pathlib.Path(__file__).resolve().parent):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = _strip_compiled_prefix(checkpoint["model_state_dict"])
    est_settings = checkpoint.get("estimator_settings") or {}
    init_strategy = est_settings.get("init_strategy")
    device, batch_size = _legacy_device_and_batch_size(est_settings)

    if _is_finetune_strategy(init_strategy):
        source_path = est_settings.get("finetune_model_path")
        if not source_path:
            raise ValueError(
                f"Legacy fine-tuned checkpoint {checkpoint_path} has no finetune_model_path"
            )
        model, source_spec = load_model(
            source_path, fallback_model_type=fallback_model_type, _seen=seen
        )
        model.load_state_dict(state_dict, strict=True)
        _validate_loaded_model(model)
        spec = {
            **source_spec,
            "device": device,
            "batch_size": batch_size,
            "_is_legacy": True,
        }
        return model, spec

    model_params = dict(checkpoint["model_parameters"])
    model_class = model_params.pop("model_type", None)
    if not model_class and fallback_model_type not in (None, "binary", "Finetuner"):
        model_class = fallback_model_type
    if not model_class:
        raise ValueError(
            f"Legacy checkpoint {checkpoint_path} does not specify model_type"
        )
    feature_info = model_params.pop("feature_info", None)
    legacy_pe_module = model_params.pop("pe_module", None)
    model_params.pop("model_path", None)

    base_model = _instantiate_model(
        model_class=model_class,
        model_kwargs=model_params,
        feature_info=feature_info,
        legacy_pe_module=legacy_pe_module,
    )
    default_emb_dim = getattr(getattr(base_model, "embedding", None), "embedding_dim", 0)
    custom_embedding = _infer_legacy_custom_embedding(
        state_dict, init_strategy, default_embedding_dim=default_emb_dim
    )
    if custom_embedding is not None:
        emb_cls = CUSTOM_EMBEDDING_CLASSES[custom_embedding["class"]]
        extra = (
            {"curvature": custom_embedding["curvature"]}
            if emb_cls is PoincareEmbeddings
            else {}
        )
        base_model.embedding = emb_cls.from_config(
            num_custom=custom_embedding["num_custom"],
            custom_dim=custom_embedding["custom_dim"],
            embedding_dim=custom_embedding["embedding_dim"],
            feature_info=feature_info,
            freeze=custom_embedding["freeze"],
            **extra,
        )
    base_model.load_state_dict(state_dict, strict=True)
    _validate_loaded_model(base_model)
    spec = {
        "model_class": model_class,
        "model_kwargs": model_params,
        "feature_info": None if feature_info is None else feature_info.to_dict(),
        "custom_embedding": custom_embedding,
        "temporal_settings": None,
        "device": device,
        "batch_size": batch_size,
        "_is_legacy": True,
    }
    return base_model, spec


def load_model(
    path,
    fallback_model_type: str | None = None,
    _seen: set[pathlib.Path] | None = None,
) -> tuple[nn.Module, dict]:
    """Load a saved model (v1 directory or legacy 2.x checkpoint) without Estimator setup."""
    model_path = pathlib.Path(path)
    if model_path.is_dir():
        if (model_path / METADATA_FILENAME).exists():
            return _load_v1(model_path)
        legacy_path = model_path / LEGACY_FILENAME
        if legacy_path.is_file():
            return _load_legacy(
                legacy_path, fallback_model_type=fallback_model_type, _seen=_seen
            )
        raise FileNotFoundError(
            f"Model directory {model_path} contains neither {METADATA_FILENAME} nor {LEGACY_FILENAME}"
        )
    if model_path.is_file():
        return _load_legacy(
            model_path, fallback_model_type=fallback_model_type, _seen=_seen
        )
    raise FileNotFoundError(f"Saved model path does not exist: {model_path}")


class Predictor:
    """Lightweight inference wrapper built without training setup."""

    def __init__(
        self,
        model: nn.Module,
        device="cpu",
        batch_size: int = 1024,
        temporal_settings: dict | None = None,
        is_legacy: bool = False,
    ):
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.batch_size = int(batch_size)
        self.temporal_settings = temporal_settings
        self.is_legacy = bool(is_legacy)

    @classmethod
    def load(
        cls,
        path,
        device=None,
        fallback_model_type: str | None = None,
    ) -> "Predictor":
        model, spec = load_model(path, fallback_model_type=fallback_model_type)
        target_device = spec.get("device", "cpu") if device is None else device
        return cls(
            model=model,
            device=target_device,
            batch_size=spec.get("batch_size", 1024),
            temporal_settings=spec.get("temporal_settings"),
            is_legacy=spec.get("_is_legacy", False),
        )

    def predict_proba(self, dataset, verbose: bool = True) -> np.ndarray:
        return predict_proba(
            self.model,
            dataset,
            batch_size=self.batch_size,
            device=self.device,
            verbose=verbose,
        )
