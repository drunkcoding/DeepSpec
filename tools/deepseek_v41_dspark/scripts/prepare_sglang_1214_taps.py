#!/usr/bin/env python3
"""Generate a throwaway patched copy of SGLang v1.0.0 model source with CPU board taps.

Generates a throwaway copy for the pinned SGLang v1.0.0 (the installed model source is
NOT edited in place). Refuses to write when source and output are the same file (including
a samefile symlink).

Usage: prepare_sglang_1214_taps.py INPUT_PY OUTPUT_PY
"""

import os
import sys


LOOP_ANCHOR = '''                if _is_cuda:
                    hidden_states = self.layers[i](
                        positions=positions,
                        hidden_states=hidden_states,
                        input_ids=input_ids,
                        forward_batch=forward_batch,
                        input_ids_global=input_ids_global,
                    )
                else:
                    if _is_hip and self.layers[i].hc_boundary_fused:
'''

LOOP_TAIL = '''                else:
                    if _is_hip and self.layers[i].hc_boundary_fused:
'''

# Inserted AFTER the CUDA layer call, inside the ``if _is_cuda:`` branch,
# before ``else: / if _is_hip and self.layers[i].hc_boundary_fused:``.
# Indented to match the layer-call statement (legacy LOOP_INSERT + 4 spaces).
LOOP_INSERT = '''                    if _is_cuda and i in (36, 37, 38):
                        _board_layer = hc_boundary.materialize(
                            hidden_states, forward_batch, consume=False
                        )
                        try:
                            import os as _board_os
                            import torch as _board_torch

                            if (
                                _board_torch.distributed.is_available()
                                and _board_torch.distributed.is_initialized()
                                and _board_torch.distributed.get_rank() == 0
                            ):
                                _board_state_map = globals().setdefault("_board_ds_state_map", {})
                                _board_key = id(forward_batch)
                                if i == 36:
                                    _board_active = False
                                    _board_req_ids = None
                                    _board_request_path = "/output/request.pt"
                                    if (
                                        not capture_dspark
                                        and locals().get("tail", None) is None
                                        and _board_os.path.isfile(_board_request_path)
                                    ):
                                        _board_mode = getattr(forward_batch, "forward_mode", None)
                                        _board_is_extend = False
                                        if _board_mode is not None:
                                            _board_mode_is_extend = getattr(_board_mode, "is_extend", None)
                                            if callable(_board_mode_is_extend):
                                                _board_is_extend = bool(_board_mode_is_extend())
                                            elif isinstance(_board_mode_is_extend, bool):
                                                _board_is_extend = _board_mode_is_extend
                                            else:
                                                _board_mode_name = str(
                                                    getattr(_board_mode, "name", _board_mode)
                                                ).upper()
                                                _board_is_extend = "EXTEND" in _board_mode_name
                                        if _board_is_extend:
                                            _board_payload = _board_torch.load(
                                                _board_request_path,
                                                map_location="cpu",
                                                weights_only=True,
                                            )
                                            if isinstance(_board_payload, dict):
                                                _board_req = _board_payload.get(
                                                    "ids", _board_payload.get("input_ids")
                                                )
                                            else:
                                                _board_req = _board_payload
                                            if _board_req is not None:
                                                _board_req_ids = (
                                                    _board_torch.as_tensor(_board_req)
                                                    .reshape(-1)
                                                    .to(dtype=_board_torch.int64, device="cpu")
                                                    .contiguous()
                                                )
                                                _board_active = bool(_board_req_ids.numel() > 0)
                                    if _board_active:
                                        _board_state_map[_board_key] = {
                                            "request_ids": _board_req_ids,
                                            "th": [],
                                        }
                                    else:
                                        _board_state_map.pop(_board_key, None)
                                _board_state = _board_state_map.get(_board_key)
                                if _board_state is not None:
                                    if hasattr(_board_layer, "residual"):
                                        _board_layer = _board_layer.residual
                                    _board_layer = _board_layer.float().mean(1).bfloat16().cpu()
                                    _board_state["th"].append(_board_layer)
                        except Exception:
                            raise
                        finally:
                            del _board_layer
'''


NORM_ANCHOR = '''        if self.hc_pre_from_prev_sublayer:
            from sglang.kernels.ops.layernorm.mhc import mhc_combine

            # The kernel widens each element to fp32 as it loads it.
            hidden_states = mhc_combine(
                pre_hc_head, last_pre, self.hc_mult, hidden_states.dtype
            )
        else:
            hidden_states = self.hc_head(
                hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base
            )
        hidden_states = self.norm(hidden_states)

        # DSpark's model-boundary hook gathers compact tail rows. Other CP
'''

NORM_LINE = '''        hidden_states = self.norm(hidden_states)
'''

NORM_INSERT = '''        _board_ds_state = globals().get("_board_ds_state_map", {}).pop(id(forward_batch), None)
        if _board_ds_state is not None:
            try:
                import os as _board_os
                import torch as _board_torch

                _board_req_ids = _board_ds_state["request_ids"]
                _board_th_parts = _board_ds_state["th"]
                _board_req_len = int(_board_req_ids.numel())
                _board_flat_ids = (
                    input_ids.detach().reshape(-1).to(device="cpu", dtype=_board_torch.int64)
                )
                if _board_flat_ids.numel() < _board_req_len:
                    raise RuntimeError("input_ids shorter than request")
                if not _board_torch.equal(_board_flat_ids[:_board_req_len], _board_req_ids):
                    raise RuntimeError("input_ids does not match current request")
                _board_extra_ids = _board_flat_ids[_board_req_len:]
                if _board_extra_ids.numel() > 0:
                    _board_known_pad = {0}
                    for _board_cfg_obj in (
                        self,
                        getattr(self, "config", None),
                        getattr(self, "model_config", None),
                    ):
                        _board_pad_id = getattr(_board_cfg_obj, "pad_token_id", None)
                        if isinstance(_board_pad_id, int) and _board_pad_id >= 0:
                            _board_known_pad.add(_board_pad_id)
                    _board_extra_list = _board_extra_ids.tolist()
                    _board_known_ok = all(
                        int(_board_v) in _board_known_pad for _board_v in _board_extra_list
                    )
                    if not _board_known_ok:
                        raise RuntimeError("trailing input_ids are not padding")
                if len(_board_th_parts) != 3:
                    raise RuntimeError("missing layer captures")
                _board_th = _board_torch.cat(_board_th_parts, dim=-1)
                _board_tl = hidden_states.detach()
                if _board_th.ndim != 2 or _board_tl.ndim != 2:
                    raise RuntimeError("unexpected captured tensor rank")
                if (
                    _board_th.shape[0] < _board_req_len
                    or _board_tl.shape[0] < _board_req_len
                ):
                    raise RuntimeError("captured tensor shorter than request")
                _board_th = _board_th[:_board_req_len].contiguous().to(device="cpu")
                _board_tl = _board_tl[:_board_req_len].contiguous().to(device="cpu")
                _board_ids = (
                    _board_req_ids.detach()
                    .reshape(-1)
                    .to(device="cpu", dtype=_board_torch.int64)
                    .contiguous()
                )
                _board_out_path = "/output/current.pt"
                _board_tmp_path = "/output/.current.pt.tmp." + str(_board_os.getpid())
                _board_save = {
                    "ids": _board_ids,
                    "th": _board_th,
                    "tl": _board_tl,
                }
                try:
                    with open(_board_tmp_path, "wb") as _board_file:
                        _board_torch.save(_board_save, _board_file)
                        _board_file.flush()
                        _board_os.fsync(_board_file.fileno())
                    _board_os.replace(_board_tmp_path, _board_out_path)
                finally:
                    if _board_os.path.exists(_board_tmp_path):
                        _board_os.unlink(_board_tmp_path)
            except Exception:
                raise
'''


def _replace_once(src, old, new, label):
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected exactly one anchor, found {count}")
    return src.replace(old, new, 1)


def main():
    if len(sys.argv) != 3:
        print("usage: prepare_sglang_1214_taps.py INPUT OUTPUT", file=sys.stderr)
        return 2
    in_path, out_path = sys.argv[1], sys.argv[2]
    if os.path.realpath(in_path) == os.path.realpath(out_path) or (
        os.path.exists(in_path) and os.path.exists(out_path) and os.path.samefile(in_path, out_path)
    ):
        raise RuntimeError(
            f"refusing to overwrite source in place: INPUT and OUTPUT are the same file "
            f"({in_path!r} -> {out_path!r})"
        )
    if LOOP_ANCHOR.count(LOOP_TAIL) != 1:
        raise RuntimeError("internal loop anchor tail is not unique")
    if NORM_ANCHOR.count(NORM_LINE) != 1:
        raise RuntimeError("internal norm anchor line is not unique")
    loop_new = LOOP_ANCHOR.replace(LOOP_TAIL, LOOP_INSERT + LOOP_TAIL, 1)
    norm_new = NORM_ANCHOR.replace(NORM_LINE, NORM_LINE + NORM_INSERT, 1)

    with open(in_path, "r", encoding="utf-8") as f:
        src = f.read()
    patched = _replace_once(src, LOOP_ANCHOR, loop_new, "cuda-loop")
    patched = _replace_once(patched, NORM_ANCHOR, norm_new, "post-norm")

    tmp_path = out_path + ".tmp." + str(os.getpid())
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(patched)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"prepare_sglang_1214_taps.py failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
