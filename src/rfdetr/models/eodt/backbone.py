# ------------------------------------------------------------------------
# EoDT: encoder-only detection on top of RF-DETR
# ------------------------------------------------------------------------
# Query concatenation adapted from EoMT (https://github.com/tue-mps/eomt), models/eomt.py
# Copyright (c) 2025 Mobile Perception Systems Lab at TU/e. Licensed under the MIT License.
# ------------------------------------------------------------------------
"""DINOv2 backbone of EoDT: RF-DETR's DINOv2 class of the baselines, split into L1 and L2 blocks."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rfdetr.models.backbone.dinov2 import get_config
from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
    WindowedDinov2WithRegistersLayer,
)
from rfdetr.models.eodt.dinov2_weights import load_pretrained_dinov2

#: DINOv2 checkpoints of EoDT, by the name written in the YAML files (timm's, kept as the name of the checkpoint):
#: their size in RF-DETR's DINOv2 class. All with 4 registers (EODT_SPEC.md §3.1).
DINOV2_SIZES = {
    "vit_small_patch14_reg4_dinov2": "small",
    "vit_base_patch14_reg4_dinov2": "base",
    "vit_large_patch14_reg4_dinov2": "large",
}


class L2Block(WindowedDinov2WithRegistersLayer):
    """Block of RF-DETR's DINOv2 class for L2: ``query_pos`` on the inputs of Q and K of the queries (D1).

    As ``with_pos_embed`` in the decoder layer of RF-DETR (``q = k = tgt + query_pos``, ``v = tgt``), the position of
    the queries is added to the tensor that the Q and K projections read: in this pre-norm block, the output of
    ``norm1``. V reads ``norm1`` without it, and the residual stream never gets it; the other tokens are unchanged
    (D1 of the audit of 07/12/2026). Same parameters as the DINOv2 block: the attention is written out only to give Q
    and K an input different from V, with the SDPA call of ``Dinov2WithRegistersSdpaSelfAttention``.
    """

    def forward(
        self,
        hidden_states: Tensor,
        output_attentions: bool = False,
        run_full_attention: bool = False,
        *,
        query_pos: Tensor | None = None,
    ) -> Any:
        """Run the block on ``[queries, CLS, registers, patches]``.

        Args:
            hidden_states: Tokens of shape ``[B, Q + T, D]``, the queries first.
            output_attentions: As the DINOv2 block; used only without ``query_pos``.
            run_full_attention: As the DINOv2 block; used only without ``query_pos`` (EoDT has one window).
            query_pos: Position of the queries ``[B, Q, D]``. ``None`` runs the DINOv2 block as it is: the ViT
                without queries and the ``learned`` queries.

        Returns:
            A tuple with the tokens ``[B, Q + T, D]`` first, as the DINOv2 block.
        """
        if query_pos is None:
            return super().forward(hidden_states, output_attentions, run_full_attention)
        num_queries = query_pos.shape[1]
        normed = self.norm1(hidden_states)
        with_pos = torch.cat((normed[:, :num_queries] + query_pos, normed[:, num_queries:]), dim=1)
        attention = self.attention.attention
        query = attention.transpose_for_scores(attention.query(with_pos))
        key = attention.transpose_for_scores(attention.key(with_pos))
        value = attention.transpose_for_scores(attention.value(normed))
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            None,
            attention.attention_probs_dropout_prob if attention.training else 0.0,
            is_causal=False,
            scale=None,
        )
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(context.size()[:-2] + (attention.all_head_size,))
        attention_output = self.layer_scale1(self.attention.output(context, normed))
        hidden_states = self.drop_path(attention_output) + hidden_states  # first residual, without query_pos
        layer_output = self.layer_scale2(self.mlp(self.norm2(hidden_states)))
        return (self.drop_path(layer_output) + hidden_states,)


class EoDTBackbone(nn.Module):
    """DINOv2 with 4 registers in RF-DETR's class, with global attention and a configurable patch size.

    The ViT is the class of the baselines (``WindowedDinov2WithRegistersBackbone``) with one window, and the pretrained
    weights are loaded by the loader of the baselines (``load_pretrained_dinov2``): the patch embedding and the
    positional embedding are resampled onto the patch size and the ``resolution / patch_size`` grid with the functions
    of timm. Images are expected to be already normalized by the dataloader.

    The blocks are split into L1 (ViT tokens only) and the last L2 blocks, where the queries are prepended to the ViT
    tokens and share their full attention. The L2 blocks are :class:`L2Block`: with ``selection`` they add the
    position of the queries to the inputs of Q and K.

    Args:
        backbone_name: Name of the DINOv2 checkpoint, a key of :data:`DINOV2_SIZES`.
        resolution: Side of the square input image, in pixels.
        patch_size: Patch size the pretrained weights are resampled to.
        num_l2_blocks: Number of final blocks that also process the queries.
        pretrained: Whether to load the pretrained DINOv2 weights.
    """

    def __init__(
        self,
        backbone_name: str,
        resolution: int,
        patch_size: int,
        num_l2_blocks: int,
        pretrained: bool,
    ) -> None:
        super().__init__()
        if backbone_name not in DINOV2_SIZES:
            raise ValueError(f"backbone_name must be one of {sorted(DINOV2_SIZES)}, got {backbone_name!r}")
        if resolution % patch_size != 0:
            raise ValueError(f"resolution ({resolution}) must be divisible by patch_size ({patch_size})")
        size = DINOV2_SIZES[backbone_name]
        config = get_config(size, use_registers=True)
        depth = config["num_hidden_layers"]
        if not 1 <= num_l2_blocks <= depth:
            raise ValueError(f"num_l2_blocks ({num_l2_blocks}) must be between 1 and the ViT depth ({depth})")
        # as DinoV2.__init__: the JSON file pins out_indices, which out_features replaces
        config.pop("out_indices", None)
        config.update(
            image_size=resolution,
            patch_size=patch_size,
            num_windows=1,  # global attention in every block
            window_block_indexes=[],
            out_features=[f"stage{depth}"],  # the last block, as the baseline without projector
        )
        self.vit = WindowedDinov2WithRegistersBackbone(WindowedDinov2WithRegistersConfig(**config))
        self.num_l2_blocks = num_l2_blocks
        self.num_l1_blocks = depth - num_l2_blocks
        # The L2 blocks become L2Block by changing the class of the blocks already built, instead of building new
        # modules: L2Block adds a forward and no parameter, so the module and its parameters stay the same. The names
        # in the state dict (checkpoints, optimizer groups), the initialization and the random generator do not
        # change; new modules would draw an init of their own and shift every init after them, also with learned
        # queries. And each block stays a module call, so count_macs still credits its MACs to vit_l2.
        for layer in self.vit.encoder.layer[self.num_l1_blocks :]:
            layer.__class__ = L2Block
        if pretrained:
            load_pretrained_dinov2(self.vit, size)

    @property
    def embed_dim(self) -> int:
        """Hidden dimension of the ViT."""
        return self.vit.config.hidden_size

    @property
    def num_prefix_tokens(self) -> int:
        """Number of tokens before the patches (CLS and registers)."""
        return 1 + self.vit.config.num_register_tokens

    @property
    def grid_size(self) -> tuple[int, int]:
        """Patch grid as (height, width)."""
        image_size = self.vit.embeddings.patch_embeddings.image_size
        patch_size = self.vit.embeddings.patch_embeddings.patch_size
        return image_size[0] // patch_size[0], image_size[1] // patch_size[1]

    def embed(self, x: Tensor) -> Tensor:
        """Embed the images as ``embeddings.forward`` of RF-DETR's class does with one window and its own grid.

        The positional embedding is added to CLS and patches, then the registers are inserted after CLS (D6 of the
        audit of 07/12/2026). ``interpolate_pos_encoding`` is not called: the positional embedding is already on the
        patch grid, and the method is ``@torch.compiler.disable``, so it would break the compiled graph.

        Args:
            x: Normalized images of shape ``[B, 3, resolution, resolution]``.

        Returns:
            Tokens ``[B, num_prefix_tokens + H * W, embed_dim]``: CLS, registers, patches.
        """
        embeddings = self.vit.embeddings
        batch_size = x.shape[0]
        x = embeddings.patch_embeddings(x)
        x = torch.cat((embeddings.cls_token.expand(batch_size, -1, -1), x), dim=1) + embeddings.position_embeddings
        registers = embeddings.register_tokens.expand(batch_size, -1, -1)
        return torch.cat((x[:, :1], registers, x[:, 1:]), dim=1)

    def norm(self, x: Tensor) -> Tensor:
        """Apply the final LayerNorm of the ViT, pretrained with DINOv2."""
        return self.vit.layernorm(x)

    def forward(self, x: Tensor) -> Tensor:
        """Run the ViT and return all tokens after the final norm.

        Args:
            x: Normalized images of shape ``[B, 3, resolution, resolution]``.

        Returns:
            Tokens of shape ``[B, num_prefix_tokens + H * W, embed_dim]``, prefix tokens first.
        """
        x = self.embed(x)
        for layer in self.vit.encoder.layer:
            x = layer(x)[0]
        return self.norm(x)

    def forward_l1(self, x: Tensor) -> Tensor:
        """Embed the images and run the L1 blocks on the ViT tokens only.

        Args:
            x: Normalized images of shape ``[B, 3, resolution, resolution]``.

        Returns:
            Tokens of shape ``[B, num_prefix_tokens + H * W, embed_dim]``, before the final norm.
        """
        x = self.embed(x)
        for layer in self.vit.encoder.layer[: self.num_l1_blocks]:
            x = layer(x)[0]  # a block returns a tuple, the tokens first
        return x

    def forward_l2(
        self, tokens: Tensor, queries: Tensor, query_pos: Tensor | None = None
    ) -> tuple[list[Tensor], Tensor]:
        """Prepend the queries to the ViT tokens and run the L2 blocks with full attention.

        Inside L2 the sequence is ``[queries, CLS, registers, patches]``, as in EoMT.

        Args:
            tokens: Output of :meth:`forward_l1`, shape ``[B, num_prefix_tokens + H * W, embed_dim]``.
            queries: Query tokens of shape ``[B, Q, embed_dim]``; ``Q`` may be 0.
            query_pos: Position of the queries ``[B, Q, embed_dim]``, the same in every L2 block, which adds it to the
                inputs of Q and K of the queries (:class:`L2Block`); ``None`` with ``learned`` queries.

        Returns:
            The query states after each L2 block (``num_l2_blocks`` tensors of shape
            ``[B, Q, embed_dim]``) and the ViT tokens after the last block, both before the final norm.
        """
        num_queries = queries.shape[1]
        x = torch.cat((queries, tokens), dim=1)
        query_states = []
        for layer in self.vit.encoder.layer[self.num_l1_blocks :]:
            x = layer(x, query_pos=query_pos)[0]
            query_states.append(x[:, :num_queries])
        return query_states, x[:, num_queries:]
