"""Strict local loaders for DeepSeek-V41 bundled `mtp.0..2` sidecars and checkpoints."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from safetensors import safe_open

from deepspec.modeling.dspark.deepseek_v41 import (
    DeepSeekV41DSparkConfig,
    DeepSeekV41DSparkModel,
)
from deepspec.modeling.dspark.deepseek_v41.modeling import InterleavedRotaryEmbedding

TARGET_REVISION_LOCK = "deepseek-v4.1-flash-1214"
_FORBIDDEN_1017 = ("1017", "20261017", "v4.1-flash-1017", "v41-flash-1017")
_PLACEHOLDER_KEYS = ("embed_tokens.weight", "lm_head.weight")
_SKIP_META_SCAN = ("schema_fingerprint", "extracted_tensor_count")


def is_f32_mtp_key(key: str) -> bool:
    return (
        ".hc_attn." in key or ".hc_ffn." in key or key.endswith((".attn_sink", ".gate.bias", ".gate.bias_vl"))
    )


def should_preserve_fp32(key: str) -> bool:
    return is_f32_mtp_key(key) or key.startswith("rotary_emb.")


def _iter_strings(obj: Any, *, skip_keys: tuple[str, ...] = ()):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in skip_keys:
                continue
            yield from _iter_strings(v, skip_keys=skip_keys)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_strings(v, skip_keys=skip_keys)


def _check_revision_lock(
    *,
    path: str,
    metadata: dict | None = None,
    config: dict | None = None,
    require_lock: bool = False,
) -> None:
    texts = [str(path)]
    for container in (metadata or {}, config or {}):
        texts.extend(_iter_strings(container, skip_keys=_SKIP_META_SCAN))
    for text in texts:
        low = text.lower()
        for bad in _FORBIDDEN_1017:
            if bad in low:
                raise ValueError(
                    f"Revision lock violation: sidecar metadata from DeepSeek-V4.1-Flash-1017 is forbidden ({bad!r} in {text!r})."
                )
    locked = False
    for container in (metadata or {}, config or {}):
        lock = container.get("target_revision_lock")
        if lock is None:
            continue
        if str(lock) != TARGET_REVISION_LOCK:
            raise ValueError(
                f"Unsupported sidecar target_revision_lock={lock!r}; expected {TARGET_REVISION_LOCK!r}."
            )
        locked = True
    if require_lock and not locked:
        raise ValueError(
            "Strict sidecar metadata/config must explicitly declare "
            f"target_revision_lock={TARGET_REVISION_LOCK!r}; none found for {path!r}."
        )


_HORIZON_KEYS = ("block_size", "dspark_block_size")


def _parse_horizon(key: str, value: Any) -> int:
    """Parse a declared horizon, rejecting malformed (non-integer / non-positive) values."""
    if isinstance(value, bool):
        raise ValueError(f"Malformed sidecar horizon {key}={value!r}: expected a positive integer.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not float(value).is_integer():
            raise ValueError(f"Malformed sidecar horizon {key}={value!r}: expected a positive integer.")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        body = text[1:] if text[:1] in ("+", "-") else text
        if not body or not body.isdigit():
            raise ValueError(f"Malformed sidecar horizon {key}={value!r}: expected a positive integer.")
        parsed = int(text)
    else:
        raise ValueError(f"Malformed sidecar horizon {key}={value!r}: expected a positive integer.")
    if parsed <= 0:
        raise ValueError(f"Malformed sidecar horizon {key}={value!r}: must be positive.")
    return parsed


def _collect_horizons(obj: Any, out: list[tuple[str, int]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in _HORIZON_KEYS:
                out.append((str(k), _parse_horizon(str(k), v)))
            else:
                _collect_horizons(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_horizons(v, out)


def _validate_config_metadata(
    *,
    path: str,
    metadata: dict | None,
    config: dict | None,
    block_size: int,
    tensor_count: int | None,
) -> None:
    # Strict sidecar (not the regular trainer resume path): the revision lock is mandatory.
    _check_revision_lock(path=path, metadata=metadata, config=config, require_lock=True)
    if config:
        arch = config.get("architectures")
        if arch is not None and "DeepSeekV41DSparkModel" not in [str(x) for x in arch]:
            raise ValueError(f"Unexpected sidecar architectures: {arch!r}")
        model_type = config.get("model_type")
        if model_type is not None and str(model_type) != "deepseek_v41_dspark":
            raise ValueError(f"Unexpected sidecar model_type: {model_type!r}")
        count = config.get("extracted_tensor_count")
        if count is not None and tensor_count is not None and int(count) != int(tensor_count):
            raise ValueError(
                f"Sidecar extracted_tensor_count={count} does not match tensor count {tensor_count}."
            )
    horizons: list[tuple[str, int]] = []
    _collect_horizons(metadata or {}, horizons)
    _collect_horizons(config or {}, horizons)
    if not horizons:
        raise ValueError(
            "Strict sidecar metadata/config must explicitly declare a horizon "
            f"(`block_size` or `dspark_block_size`); none found in {path!r} "
            f"(requested block_size={block_size})."
        )
    for key, value in horizons:
        if int(value) != int(block_size):
            raise ValueError(f"Wrong horizon: sidecar {key}={value} != requested block_size={block_size}.")


def _read_sidecar(
    pretrained_path: str,
    *,
    metadata: dict | None = None,
    config: dict | None = None,
):
    """Read a single/ sharded safetensors directory without remote fallback."""
    path = os.fspath(pretrained_path)
    if os.path.isfile(path):
        weights_path = path
        directory = os.path.dirname(path) or "."
        single = True
    else:
        if not os.path.isdir(path):
            raise FileNotFoundError(f"pretrained_draft_path does not exist locally: {path!r}")
        directory = path
        weights_path = os.path.join(directory, "model.safetensors")
        single = True

    if single and os.path.isfile(weights_path):
        with safe_open(weights_path, framework="pt", device="cpu") as sf:
            metadata = dict(sf.metadata() or {})
            tensors = {k: sf.get_tensor(k) for k in sf.keys()}
        return directory, metadata, tensors

    index_path = os.path.join(directory, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = dict(json.load(f)["weight_map"])
        metadata = {}
        tensors = {}
        by_shard: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            by_shard.setdefault(str(shard), []).append(str(key))
        for shard, keys in by_shard.items():
            shard_path = os.path.join(directory, shard)
            if not os.path.isfile(shard_path):
                raise FileNotFoundError(f"Missing checkpoint shard {shard_path!r}")
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                metadata.update(dict(sf.metadata() or {}))
                present = set(sf.keys())
                missing = [k for k in keys if k not in present]
                if missing:
                    raise ValueError(f"Missing tensors in shard {shard}: {missing[:5]}")
                for k in keys:
                    tensors[k] = sf.get_tensor(k)
        return directory, metadata, tensors

    raise FileNotFoundError(f"Missing model.safetensors / index in {directory!r}")


def _read_config(directory: str) -> dict | None:
    cfg_path = os.path.join(directory, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid sidecar config.json at {cfg_path!r}")
    return cfg


def _set_attr_path(module: torch.nn.Module, dotted: str, value: torch.Tensor) -> None:
    parts = dotted.split(".")
    parent = module
    for p in parts[:-1]:
        parent = parent._modules[p] if p in parent._modules else getattr(parent, p)
    attr = parts[-1]
    if attr in parent._parameters:
        parent._parameters[attr] = torch.nn.Parameter(
            value, requires_grad=parent._parameters[attr].requires_grad
        )
    elif attr in parent._buffers:
        parent._buffers[attr] = value


def _materialize_persistent_buffers(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    for mod_name, mod in model.named_modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is None or not buf.is_meta:
                continue
            full = f"{mod_name}.{bname}" if mod_name else bname
            if full in state:
                mod._buffers[bname] = state[full].clone()


def _ensure_no_meta(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    for name, param in list(model.named_parameters()):
        if param.is_meta:
            _set_attr_path(model, name, state[name])
    for name, buf in list(model.named_buffers()):
        if buf.is_meta:
            _set_attr_path(model, name, state[name])


def _load_strict_state_into_model(
    config: DeepSeekV41DSparkConfig,
    tensors: dict[str, torch.Tensor],
    *,
    precision_dtype: torch.dtype | None,
    reject_placeholder_keys: bool,
    placeholder_values: dict[str, torch.Tensor] | None = None,
) -> DeepSeekV41DSparkModel:
    with torch.device("meta"):
        model = DeepSeekV41DSparkModel(config)
    ref_sd = model.state_dict()
    expected = set(ref_sd.keys())
    required = expected - set(_PLACEHOLDER_KEYS)
    source_keys = set(tensors.keys())

    missing = sorted(required - source_keys)
    if missing:
        raise ValueError(f"Missing {len(missing)} required sidecar tensors: {missing[:8]}")
    if reject_placeholder_keys:
        unexpected = sorted(source_keys - required)
    else:
        unexpected = sorted(source_keys - expected)
    if unexpected:
        raise ValueError(f"Unexpected {len(unexpected)} sidecar tensors: {unexpected[:8]}")

    state: dict[str, torch.Tensor] = {}
    for key in sorted(source_keys):
        t = tensors[key]
        exp_shape = tuple(ref_sd[key].shape)
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"Sidecar entry `{key}` is not a tensor.")
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"Shape mismatch on `{key}`: got {tuple(t.shape)}, expected {exp_shape}")
        if not t.is_floating_point():
            raise ValueError(f"Sidecar tensor `{key}` has non-floating dtype {t.dtype}")
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"Non-finite values in sidecar tensor `{key}`")
        if should_preserve_fp32(key):
            state[key] = t.to(torch.float32).contiguous()
        elif precision_dtype is not None and t.dtype != precision_dtype:
            state[key] = t.to(precision_dtype).contiguous()
        else:
            state[key] = t.contiguous()

    for key in _PLACEHOLDER_KEYS:
        if key in state:
            continue
        exp_shape = tuple(ref_sd[key].shape)
        if placeholder_values is not None and key in placeholder_values:
            val = placeholder_values[key].detach().to(device="cpu", dtype=precision_dtype or torch.float32)
            if tuple(val.shape) != exp_shape:
                raise ValueError(
                    f"Placeholder shape mismatch on `{key}`: got {tuple(val.shape)}, expected {exp_shape}"
                )
            state[key] = val.contiguous()
        else:
            state[key] = torch.zeros(exp_shape, dtype=precision_dtype or torch.float32, device="cpu")

    # Materialize persistent meta buffers first so assign=True never copies into meta storage.
    _materialize_persistent_buffers(model, state)
    model.load_state_dict(state, strict=True, assign=True)
    # Rebuild non-persistent derived rotary inv_freq buffer in FP32 on CPU.
    model.rotary_emb = InterleavedRotaryEmbedding(
        int(config.qk_rope_head_dim), theta=float(config.rope_theta)
    )
    _ensure_no_meta(model, state)
    for name, param in model.named_parameters():
        if should_preserve_fp32(name):
            param.data = param.data.to(device="cpu", dtype=torch.float32)
            param.requires_grad_(not name.startswith(("embed_tokens.", "lm_head.")))
        else:
            param.requires_grad_(not name.startswith(("embed_tokens.", "lm_head.")))
    for name, buf in model.named_buffers():
        if should_preserve_fp32(name):
            buf.data = buf.data.to(device="cpu", dtype=torch.float32)
    return model


def load_mtp_sidecar(
    pretrained_path: str,
    draft_config: DeepSeekV41DSparkConfig,
    *,
    precision_dtype: torch.dtype | None = None,
) -> DeepSeekV41DSparkModel:
    """Strictly load an extracted local `.../model.safetensors` sidecar into a meta model."""
    path = os.fspath(pretrained_path)
    if not path or (not os.path.isdir(path) and not os.path.isfile(path)):
        raise FileNotFoundError(f"pretrained_draft_path must be a local extracted sidecar: {path!r}")
    directory = os.path.dirname(path) if os.path.isfile(path) else path
    weights_path = path if os.path.isfile(path) else os.path.join(directory, "model.safetensors")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Strict MTP mode requires extracted `{os.path.join(directory, 'model.safetensors')}` (missing)."
        )
    cfg = _read_config(directory)
    _, metadata, tensors = _read_sidecar(path)
    _validate_config_metadata(
        path=path,
        metadata=metadata,
        config=cfg,
        block_size=int(draft_config.block_size),
        tensor_count=len(tensors),
    )
    return _load_strict_state_into_model(
        draft_config,
        tensors,
        precision_dtype=precision_dtype,
        reject_placeholder_keys=True,
    )


load_deepseek_v41_mtp_sidecar = load_mtp_sidecar


def load_resume_checkpoint(
    resume_checkpoint_dir: str,
    *,
    precision_dtype: torch.dtype | None = None,
    fallback_config: DeepSeekV41DSparkConfig | None = None,
    fallback_embed_head: tuple[torch.Tensor, torch.Tensor] | None = None,
    requested_block_size: int | None = None,
) -> DeepSeekV41DSparkModel:
    """Strictly resume a DeepSeek-V41 draft checkpoint without losing FP32 precision."""
    directory = os.fspath(resume_checkpoint_dir)
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Resume checkpoint directory does not exist: {directory!r}")
    cfg_dict = _read_config(directory)
    if cfg_dict is not None:
        config = DeepSeekV41DSparkConfig.from_pretrained(directory)
    elif fallback_config is not None:
        config = fallback_config
    else:
        raise FileNotFoundError(f"Missing config.json in resume checkpoint {directory!r}")
    if fallback_config is not None and hasattr(fallback_config, "_attn_implementation"):
        config._attn_implementation = fallback_config._attn_implementation
    _check_revision_lock(path=directory, config=cfg_dict)
    if requested_block_size is not None and int(config.block_size) != int(requested_block_size):
        raise ValueError(
            f"Wrong horizon: checkpoint block_size={config.block_size} != requested block_size={requested_block_size}."
        )
    _, metadata, tensors = _read_sidecar(directory)
    _check_revision_lock(path=directory, metadata=metadata)
    if not tensors:
        raise ValueError(f"Empty resume checkpoint in {directory!r}")

    normalized: dict[str, torch.Tensor] = {}
    for key, val in tensors.items():
        k = key[len("_orig_mod.") :] if key.startswith("_orig_mod.") else key
        if k in normalized:
            raise ValueError(f"Duplicate checkpoint tensor `{k}`")
        normalized[k] = val

    placeholder_values = None
    if fallback_embed_head is not None:
        placeholder_values = {
            "embed_tokens.weight": fallback_embed_head[0],
            "lm_head.weight": fallback_embed_head[1],
        }
    return _load_strict_state_into_model(
        config,
        normalized,
        precision_dtype=precision_dtype,
        reject_placeholder_keys=False,
        placeholder_values=placeholder_values,
    )


def move_model_preserving_fp32(model, device, precision_dtype: torch.dtype):
    """Move to device and cast non-FP32 keys to precision_dtype without casting FP32 params/buffers."""
    model.to(device=device)
    for name, param in model.named_parameters():
        if should_preserve_fp32(name):
            if param.dtype != torch.float32:
                param.data = param.data.float()
        elif param.is_floating_point() and param.dtype != precision_dtype:
            param.data = param.data.to(dtype=precision_dtype)
    for name, buf in model.named_buffers():
        if should_preserve_fp32(name):
            if buf.dtype != torch.float32:
                buf.data = buf.data.float()
        elif buf.is_floating_point() and buf.dtype != precision_dtype:
            buf.data = buf.data.to(dtype=precision_dtype)
    return model


__all__ = [
    "TARGET_REVISION_LOCK",
    "is_f32_mtp_key",
    "should_preserve_fp32",
    "load_mtp_sidecar",
    "load_deepseek_v41_mtp_sidecar",
    "load_resume_checkpoint",
    "move_model_preserving_fp32",
]
