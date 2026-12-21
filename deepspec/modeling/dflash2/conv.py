"""Block-isolated 2-tap Grouped Dynamic Causal Convolution for DFlash2."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Apply grouped causal convolution `(base[offset] + dynamic[:, :, offset]) * x_{t - offset}`."""
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.view(batch, length, groups, group_size)
    dynamic = dynamic.view(batch, length, base.shape[0], groups, 1)
    output = torch.zeros_like(blocks)
    for offset in range(min(base.shape[0], length)):
        if offset == 0:
            values = blocks
        else:
            values = F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
        kernel = base[offset].view(1, 1, groups, group_size).to(hidden.dtype)
        output = output + kernel * values
        output = torch.addcmul(output, dynamic[:, :, offset], values)
    return output.view_as(hidden)


class GroupedDynamicCausalConv(nn.Module):
    """
    Wraps both input (`prepare`) and output (`finish`) of a Transformer sublayer (Attention / MLP).

    Tensor names and shapes strictly match `RadixArk/Qwen4-35B-A3B-Dflash2`:
      - `base_kernel`              : `(2, kernel_size, hidden_size)`
      - `kernel_projection.weight` : `(2 * kernel_size * (hidden_size // group_size), hidden_size)`

    Initialization:
      `base_kernel[:, 0, :] = 1`, `base_kernel[:, 1:, :] = 0`, and `kernel_projection.weight = 0`
      so the module starts training as an exact identity no-op.

    Multi-anchor packing boundary isolation:
      When `block_size` is passed during training (`length == num_anchors * block_size`),
      `hidden` is reshaped into `[batch * num_anchors, block_size, hidden_size]` before
      convolving so causal tap `t - 1` never leaks across anchor-block boundaries.
    """

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16) -> None:
        super().__init__()
        if hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by conv_group_size ({group_size})."
            )
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        self.groups = self.hidden_size // self.group_size

        self.base_kernel = nn.Parameter(
            torch.empty(2, self.kernel_size, self.hidden_size)
        )
        self.kernel_projection = nn.Linear(
            self.hidden_size,
            2 * self.kernel_size * self.groups,
            bias=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.base_kernel.zero_()
            self.base_kernel[:, 0, :] = 1.0
            self.kernel_projection.weight.zero_()

    def _reshape_to_blocks(
        self,
        hidden: torch.Tensor,
        block_size: int | None,
    ) -> tuple[torch.Tensor, tuple[int, int, int] | None]:
        bsz, length, h_dim = hidden.shape
        if block_size is not None and length > block_size and length % block_size == 0:
            num_blocks = length // block_size
            return hidden.reshape(bsz * num_blocks, block_size, h_dim), (bsz, length, h_dim)
        return hidden, None

    def prepare(
        self,
        hidden: torch.Tensor,
        *,
        block_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        blocked_hidden, orig_shape = self._reshape_to_blocks(hidden, block_size)
        dynamic = self.kernel_projection(blocked_hidden).view(
            *blocked_hidden.shape[:-1],
            2,
            self.kernel_size,
            self.groups,
        )
        convolved = grouped_dynamic_convolve(
            blocked_hidden,
            dynamic[..., 0, :, :],
            self.base_kernel[0],
            self.group_size,
        )
        if orig_shape is not None:
            convolved = convolved.reshape(*orig_shape)
        return convolved, dynamic[..., 1, :, :]

    def finish(
        self,
        hidden: torch.Tensor,
        dynamic_out: torch.Tensor,
        *,
        block_size: int | None = None,
    ) -> torch.Tensor:
        blocked_hidden, orig_shape = self._reshape_to_blocks(hidden, block_size)
        convolved = grouped_dynamic_convolve(
            blocked_hidden,
            dynamic_out,
            self.base_kernel[1],
            self.group_size,
        )
        if orig_shape is not None:
            convolved = convolved.reshape(*orig_shape)
        return convolved


__all__ = [
    "GroupedDynamicCausalConv",
    "grouped_dynamic_convolve",
]
