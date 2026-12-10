# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
"""The backbone of EoDT before D5/D6 (audit of 07/12/2026): timm's DINOv2, for the tests only.

It is the code of ``EoDTBackbone`` up to commit 563efa0a, with the same interface as the current backbone, so that
``EoDT`` can be built on it: the old checkpoints were trained with it, and the tests compare it with RF-DETR's class
(features, conversion of the checkpoints).
"""

from __future__ import annotations

import timm
import torch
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

    def forward_l2(self, tokens: Tensor, queries: Tensor) -> tuple[list[Tensor], Tensor]:
        """Prepend the queries to the ViT tokens and run the L2 blocks with full attention."""
        num_queries = queries.shape[1]
        x = torch.cat((queries, tokens), dim=1)
        query_states = []
        for block in self.vit.blocks[self.num_l1_blocks :]:
            x = block(x)
            query_states.append(x[:, :num_queries])
        return query_states, x[:, num_queries:]
