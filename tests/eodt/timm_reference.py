# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""The backbone of EoDT before D5/D6 (audit of 07/12/2026): timm's DINOv2, for the tests only.

It is the code of ``EoDTBackbone`` up to commit 563efa0a, with the same interface as the current backbone, so that
``EoDT`` can be built on it: the old checkpoints were trained with it, and the tests compare it with RF-DETR's class
(features, conversion of the checkpoints). ``forward_l2`` also takes ``query_pos``, as the current backbone after D1:
the same computation as ``L2Block`` on the fused ``qkv`` of timm, so that the conversion is checked with the current
code of ``EoDT``.
"""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class TimmEoDTBackbone(nn.Module):
    """DINOv2 from timm with global attention, re-patched at load time and split into L1 and L2 blocks.

    Args:
        backbone_name: timm model name, e.g. ``vit_small_patch14_reg4_dinov2``.
        resolution: Side of the square input image, in pixels.
        patch_size: Patch size the pretrained weights are resampled to.
        num_l2_blocks: Number of final blocks that also process the queries.
        pretrained: Whether to load the pretrained DINOv2 weights.
    """

    def __init__(
        self, backbone_name: str, resolution: int, patch_size: int, num_l2_blocks: int, pretrained: bool
    ) -> None:
        super().__init__()
        self.vit = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            img_size=(resolution, resolution),
            patch_size=patch_size,
            num_classes=0,
        )
        self.num_l2_blocks = num_l2_blocks
        self.num_l1_blocks = len(self.vit.blocks) - num_l2_blocks

    @property
    def embed_dim(self) -> int:
        """Hidden dimension of the ViT."""
        return self.vit.embed_dim

    @property
    def num_prefix_tokens(self) -> int:
        """Number of tokens before the patches (CLS and registers)."""
        return self.vit.num_prefix_tokens

    @property
    def grid_size(self) -> tuple[int, int]:
        """Patch grid as (height, width)."""
        return tuple(self.vit.patch_embed.grid_size)

    def norm(self, x: Tensor) -> Tensor:
        """The final LayerNorm of the ViT."""
        return self.vit.norm(x)

    def forward(self, x: Tensor) -> Tensor:
        """All the blocks without queries, then the final norm."""
        return self.norm(self.forward_l2(self.forward_l1(x), x.new_zeros(x.shape[0], 0, self.embed_dim))[1])

    def forward_l1(self, x: Tensor) -> Tensor:
        """Embed the images and run the L1 blocks on the ViT tokens only."""
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)  # adds pos embed to patches, prepends CLS and registers
        x = self.vit.norm_pre(x)
        for block in self.vit.blocks[: self.num_l1_blocks]:
            x = block(x)
        return x

    def forward_l2(
        self, tokens: Tensor, queries: Tensor, query_pos: Tensor | None = None
    ) -> tuple[list[Tensor], Tensor]:
        """Prepend the queries to the ViT tokens and run the L2 blocks with full attention."""
        num_queries = queries.shape[1]
        x = torch.cat((queries, tokens), dim=1)
        query_states = []
        for block in self.vit.blocks[self.num_l1_blocks :]:
            x = block(x) if query_pos is None else _block_with_query_pos(block, x, query_pos)
            query_states.append(x[:, :num_queries])
        return query_states, x[:, num_queries:]


def _block_with_query_pos(block: nn.Module, x: Tensor, query_pos: Tensor) -> Tensor:
    """A block of timm with ``query_pos`` on the inputs of Q and K of the query tokens, as ``L2Block`` (D1)."""
    batch_size, num_tokens, dim = x.shape
    attention = block.attn
    normed = block.norm1(x)
    with_pos = torch.cat((normed[:, : query_pos.shape[1]] + query_pos, normed[:, query_pos.shape[1] :]), dim=1)

    def qkv(t: Tensor) -> Tensor:
        shape = (batch_size, num_tokens, 3, attention.num_heads, attention.head_dim)
        return attention.qkv(t).reshape(shape).permute(2, 0, 3, 1, 4)

    query, key, _ = qkv(with_pos).unbind(0)
    value = qkv(normed)[2]
    context = F.scaled_dot_product_attention(query, key, value)
    x = x + block.ls1(attention.proj(context.transpose(1, 2).reshape(batch_size, num_tokens, dim)))
    return x + block.ls2(block.mlp(block.norm2(x)))
