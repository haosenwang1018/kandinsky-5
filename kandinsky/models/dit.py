import torch
from torch import nn

from .nn import (
    TimeEmbeddings,
    TextEmbeddings,
    VisualEmbeddings,
    RoPE1D,
    RoPE3D,
    Modulation,
    MultiheadSelfAttentionEnc,
    MultiheadSelfAttentionDec,
    MultiheadCrossAttention,
    FeedForward,
    OutLayer,
    apply_scale_shift_norm,
    apply_gate_sum,
)
from .utils import fractal_flatten, fractal_unflatten


class TransformerEncoderBlock(nn.Module):
    def __init__(
            self, model_dim, time_dim, ff_dim, head_dim, 
            attention_engine="auto", text_token_padding=False,
            chunking=False,
        ):
        super().__init__()
        self.text_modulation = Modulation(time_dim, model_dim, 6)

        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = MultiheadSelfAttentionEnc(
            model_dim, head_dim, attention_engine, text_token_padding,
            chunking=chunking
        )

        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim, chunking=chunking)

    def forward(self, x, time_embed, rope, attention_mask=None):
        self_attn_params, ff_params = torch.chunk(self.text_modulation(time_embed), 2, dim=-1)
        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = apply_scale_shift_norm(self.self_attention_norm, x, scale, shift)
        out = self.self_attention(out, rope, attention_mask)
        x = apply_gate_sum(x, out, gate)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = apply_scale_shift_norm(self.feed_forward_norm, x, scale, shift)
        out = self.feed_forward(out)
        x = apply_gate_sum(x, out, gate)
        return x


class TransformerDecoderBlock(nn.Module):
    def __init__(
            self, model_dim, time_dim, ff_dim, head_dim, 
            attention_engine="auto", text_token_padding=False,
            chunking=False,
        ):
        super().__init__()
        self.visual_modulation = Modulation(time_dim, model_dim, 9)

        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = MultiheadSelfAttentionDec(
            model_dim, head_dim, attention_engine,
            chunking=chunking
        )

        self.cross_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.cross_attention = MultiheadCrossAttention(model_dim, head_dim, attention_engine,text_token_padding)

        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim, chunking=chunking)

    def forward(self, visual_embed, text_embed, time_embed, rope, sparse_params, attention_mask=None):
        self_attn_params, cross_attn_params, ff_params = torch.chunk(
            self.visual_modulation(time_embed), 3, dim=-1
        )
        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = apply_scale_shift_norm(self.self_attention_norm, visual_embed, scale, shift)
        visual_out = self.self_attention(visual_out, rope, sparse_params)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate)

        shift, scale, gate = torch.chunk(cross_attn_params, 3, dim=-1)
        visual_out = apply_scale_shift_norm(self.cross_attention_norm, visual_embed, scale, shift)
        visual_out = self.cross_attention(visual_out, text_embed, attention_mask)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = apply_scale_shift_norm(self.feed_forward_norm, visual_embed, scale, shift)
        visual_out = self.feed_forward(visual_out)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate)
        return visual_embed


class DiffusionTransformer3D(nn.Module):
    def __init__(
        self,
        in_visual_dim=4,
        in_text_dim=3584,
        in_text_dim2=768,
        time_dim=512,
        out_visual_dim=4,
        patch_size=(1, 2, 2),
        model_dim=2048,
        ff_dim=5120,
        num_text_blocks=2,
        num_visual_blocks=32,
        axes_dims=(16, 24, 24),
        visual_cond=False,
        attention_engine="auto",
        instruct_type=None,
        text_token_padding=False,
        blocks_in_memory=4,  # Number of visual blocks to keep in GPU memory
        enable_block_swap=False, # Enable block swapping
        enable_chunking=False, # Enale chunking
    ):
        super().__init__()
        self.instruct_type = instruct_type
        head_dim = sum(axes_dims)
        self.in_visual_dim = in_visual_dim
        self.model_dim = model_dim
        self.patch_size = patch_size
        self.visual_cond = visual_cond
        self.text_token_padding = text_token_padding

        visual_embed_dim = 2 * in_visual_dim + 1 if visual_cond or instruct_type=='channel' else in_visual_dim
        self.time_embeddings = TimeEmbeddings(model_dim, time_dim)
        self.text_embeddings = TextEmbeddings(in_text_dim, model_dim)
        self.pooled_text_embeddings = TextEmbeddings(in_text_dim2, time_dim)
        self.visual_embeddings = VisualEmbeddings(visual_embed_dim, model_dim, patch_size)

        self.text_rope_embeddings = RoPE1D(head_dim)
        self.text_transformer_blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    model_dim, time_dim, ff_dim, head_dim, attention_engine, text_token_padding,
                    chunking=enable_chunking,
                )
                for _ in range(num_text_blocks)
            ]
        )

        self.visual_rope_embeddings = RoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                TransformerDecoderBlock(
                    model_dim, time_dim, ff_dim, head_dim, attention_engine, text_token_padding,
                    chunking=enable_chunking,
                )
                for _ in range(num_visual_blocks)
            ]
        )

        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, patch_size)

        # block swap
        self.blocks_in_memory = blocks_in_memory
        self.enable_block_swap = enable_block_swap
        self.num_visual_blocks = num_visual_blocks

        # Track which blocks are currently in GPU memory
        self._blocks_on_gpu = set()
        self._device = None

    def _ensure_block_on_gpu(self, block_idx, device):
        """Ensure a specific visual transformer block is on GPU"""
        if not self.enable_block_swap:
            return

        if block_idx in self._blocks_on_gpu:
            return

        # If we're at capacity, offload the oldest block
        if len(self._blocks_on_gpu) >= self.blocks_in_memory:
            # Offload the block that's furthest from current index
            # This is a simple FIFO-like strategy
            blocks_to_offload = sorted(self._blocks_on_gpu)[:1]
            for idx in blocks_to_offload:
                self.visual_transformer_blocks[idx].to('cpu', non_blocking=True)
                self._blocks_on_gpu.remove(idx)

        # Load the block to GPU
        self.visual_transformer_blocks[block_idx].to(device, non_blocking=True)
        self._blocks_on_gpu.add(block_idx)

    def _prefetch_blocks(self, start_idx, device, num_blocks=None):
        """Prefetch multiple blocks to GPU"""
        if num_blocks is None:
            num_blocks = self.blocks_in_memory

        for i in range(start_idx, min(start_idx + num_blocks, self.num_visual_blocks)):
            self._ensure_block_on_gpu(i, device)

    def offload_all_blocks(self):
        """Offload all visual transformer blocks from GPU to CPU"""
        if not self.enable_block_swap:
            return

        # Offload all blocks that are currently on GPU
        for idx in list(self._blocks_on_gpu):
            self.visual_transformer_blocks[idx].to('cpu', non_blocking=True)
        self._blocks_on_gpu.clear()

    def _apply(self, fn, recurse=True):
        if self.enable_block_swap and recurse:
            self.time_embeddings = self.time_embeddings._apply(fn)
            self.text_embeddings = self.text_embeddings._apply(fn)
            self.pooled_text_embeddings = self.pooled_text_embeddings._apply(fn)
            self.visual_embeddings = self.visual_embeddings._apply(fn)
            self.text_rope_embeddings = self.text_rope_embeddings._apply(fn)
            self.visual_rope_embeddings = self.visual_rope_embeddings._apply(fn)
            self.out_layer = self.out_layer._apply(fn)

            for i, block in enumerate(self.text_transformer_blocks):
                self.text_transformer_blocks[i] = block._apply(fn)

            return self
        else:
            return super()._apply(fn, recurse=recurse)

    def to(self, device, **kwargs):
        if isinstance(device, str):
            device = torch.device(device)

        self._device = device

        if self.enable_block_swap and device.type != 'cpu':
            super().to(device, **kwargs)

            for i in range(self.num_visual_blocks):
                self.visual_transformer_blocks[i].to('cpu', **kwargs)

            self._blocks_on_gpu.clear()
            self._prefetch_blocks(0, device)

        else:
            return super().to(device, **kwargs)

        return self

    #@torch.compile()
    def before_text_transformer_blocks(self, text_embed, time, pooled_text_embed, x,
                                       text_rope_pos):
        text_embed = self.text_embeddings(text_embed)
        time_embed = self.time_embeddings(time)
        time_embed = time_embed + self.pooled_text_embeddings(pooled_text_embed)
        visual_embed = self.visual_embeddings(x)
        text_rope = self.text_rope_embeddings(text_rope_pos)
        return text_embed, time_embed, text_rope, visual_embed

    @torch.compile()
    def before_visual_transformer_blocks(self, visual_embed, visual_rope_pos, scale_factor,
                                         sparse_params):
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(visual_shape, visual_rope_pos, scale_factor)
        to_fractal = sparse_params["to_fractal"] if sparse_params is not None else False
        visual_embed, visual_rope = fractal_flatten(visual_embed, visual_rope, visual_shape,
                                                    block_mask=to_fractal)
        return visual_embed.unsqueeze(0), visual_shape, to_fractal, visual_rope

    def after_blocks(self, visual_embed, visual_shape, to_fractal, text_embed, time_embed):
        visual_embed = fractal_unflatten(visual_embed, visual_shape, block_mask=to_fractal)
        x = self.out_layer(visual_embed, text_embed, time_embed)
        return x

    def forward(
        self,
        x,
        text_embed,
        pooled_text_embed,
        time,
        visual_rope_pos,
        text_rope_pos,
        scale_factor=(1.0, 1.0, 1.0),
        sparse_params=None,
        attention_mask=None
    ):
        device = x.device

        text_embed, time_embed, text_rope, visual_embed = self.before_text_transformer_blocks(
            text_embed, time, pooled_text_embed, x, text_rope_pos)

        for text_transformer_block in self.text_transformer_blocks:
            text_embed = text_transformer_block(text_embed, time_embed, text_rope, attention_mask)

        visual_embed, visual_shape, to_fractal, visual_rope = self.before_visual_transformer_blocks(
            visual_embed, visual_rope_pos, scale_factor, sparse_params)

        if self.enable_block_swap:
            for i, visual_transformer_block in enumerate(self.visual_transformer_blocks):
                # Prefetch next block while processing current one
                if i + 1 < self.num_visual_blocks:
                    self._ensure_block_on_gpu(i + 1, device)

                # Ensure current block is on GPU
                self._ensure_block_on_gpu(i, device)

                # Process block 
                visual_embed = visual_transformer_block(
                    visual_embed, text_embed, time_embed,
                    visual_rope, sparse_params, attention_mask,
                )

        else:
            # Normal forward pass without swapping
            for visual_transformer_block in self.visual_transformer_blocks:
                visual_embed = visual_transformer_block(
                    visual_embed, text_embed, time_embed,
                    visual_rope, sparse_params, attention_mask,
                )

        x = self.after_blocks(visual_embed, visual_shape, to_fractal, text_embed, time_embed)
        return x


def get_dit(conf, text_token_padding=False):
    dit = DiffusionTransformer3D(**conf, text_token_padding=text_token_padding)
    return dit
