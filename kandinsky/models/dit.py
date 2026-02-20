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
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, attention_engine="auto", text_token_padding=False):
        super().__init__()
        self.text_modulation = Modulation(time_dim, model_dim, 6)

        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = MultiheadSelfAttentionEnc(model_dim, head_dim, attention_engine, text_token_padding)

        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def forward(self, x, time_embed, rope, attention_mask=None, text_cu_seqlens=None, name=None):
        self_attn_params, ff_params = torch.chunk(self.text_modulation(time_embed), 2, dim=-1)
        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = apply_scale_shift_norm(self.self_attention_norm, x, scale, shift, text_cu_seqlens)
        out = self.self_attention(out, rope, attention_mask, text_cu_seqlens)
        # torch.save(out, f'/home/jovyan/aigkargapoltseva/kandinsky-5/out/base/out_11_{name}.pt')
        x = apply_gate_sum(x, out, gate, text_cu_seqlens)
        # torch.save(x, f'/home/jovyan/aigkargapoltseva/kandinsky-5/out/base/x_1.pt')

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = apply_scale_shift_norm(self.feed_forward_norm, x, scale, shift, text_cu_seqlens)
        # torch.save(out, f'/home/jovyan/aigkargapoltseva/kandinsky-5/out/base/out_2.pt')
        out = self.feed_forward(out)
        x = apply_gate_sum(x, out, gate, text_cu_seqlens)
        # torch.save(x, f'/home/jovyan/aigkargapoltseva/kandinsky-5/out/base/x_2.pt')
        return x


class TransformerDecoderBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, attention_engine="auto", text_token_padding=False):
        super().__init__()
        self.visual_modulation = Modulation(time_dim, model_dim, 9)

        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = MultiheadSelfAttentionDec(model_dim, head_dim, attention_engine)

        self.cross_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.cross_attention = MultiheadCrossAttention(model_dim, head_dim, attention_engine,text_token_padding)

        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def forward(
        self, visual_embed, text_embed, time_embed, rope, sparse_params, 
        attention_mask=None, visual_cu_seqlens=None, text_cu_seqlens=None,
    ):
        self_attn_params, cross_attn_params, ff_params = torch.chunk(
            self.visual_modulation(time_embed), 3, dim=-1
        )
        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = apply_scale_shift_norm(
            self.self_attention_norm, visual_embed, scale, shift, visual_cu_seqlens
        )
        visual_out = self.self_attention(visual_out, rope, sparse_params, visual_cu_seqlens)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate, visual_cu_seqlens)

        shift, scale, gate = torch.chunk(cross_attn_params, 3, dim=-1)
        visual_out = apply_scale_shift_norm(
            self.cross_attention_norm, visual_embed, scale, shift, visual_cu_seqlens
        )
        visual_out = self.cross_attention(visual_out, text_embed, attention_mask, visual_cu_seqlens, text_cu_seqlens)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate, visual_cu_seqlens)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = apply_scale_shift_norm(
            self.feed_forward_norm, visual_embed, scale, shift, visual_cu_seqlens
        )
        visual_out = self.feed_forward(visual_out)
        visual_embed = apply_gate_sum(visual_embed, visual_out, gate, visual_cu_seqlens)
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
        text_token_padding=False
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
                TransformerEncoderBlock(model_dim, time_dim, ff_dim, head_dim, attention_engine, text_token_padding)
                for _ in range(num_text_blocks)
            ]
        )

        self.visual_rope_embeddings = RoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                TransformerDecoderBlock(model_dim, time_dim, ff_dim, head_dim, attention_engine, text_token_padding)
                for _ in range(num_visual_blocks)
            ]
        )

        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, patch_size)

    #@torch.compile()
    def before_text_transformer_blocks(
        self, text_embed, time, pooled_text_embed, x, text_rope_pos, 
    ):
        text_embed = self.text_embeddings(text_embed)
        time_embed = self.time_embeddings(time)
        time_embed = time_embed + self.pooled_text_embeddings(pooled_text_embed)
        visual_embed = self.visual_embeddings(x)
        text_rope = self.text_rope_embeddings(text_rope_pos)
        return text_embed, time_embed, text_rope, visual_embed

    @torch.compile()
    def before_visual_transformer_blocks(
        self, visual_embed, visual_rope_pos, scale_factor, sparse_params, 
    ):
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(visual_shape, visual_rope_pos, scale_factor)
        to_fractal = sparse_params["to_fractal"] if sparse_params is not None else False
        visual_embed, visual_rope = fractal_flatten(visual_embed, visual_rope, visual_shape,
                                                    block_mask=to_fractal)
        return visual_embed.unsqueeze(0), visual_shape, to_fractal, visual_rope

    def after_blocks(
        self, visual_embed, visual_shape, to_fractal, text_embed, time_embed, duration_cu_seqlens
    ):
        visual_embed = fractal_unflatten(visual_embed, visual_shape, block_mask=to_fractal)
        x = self.out_layer(visual_embed, text_embed, time_embed, duration_cu_seqlens)
        return x

    def forward(
        self,
        x,
        text_embed,
        pooled_text_embed,
        time,
        visual_rope_pos,
        text_rope_pos,
        text_cu_seqlens=None,
        visual_cu_seqlens=None,
        duration_cu_seqlens=None,
        scale_factor=(1.0, 1.0, 1.0),
        sparse_params=None,
        attention_mask=None,
        name=None,
    ):
        text_embed, time_embed, text_rope, visual_embed = self.before_text_transformer_blocks(
            text_embed, time, pooled_text_embed, x, text_rope_pos,
        )

        for i, text_transformer_block in enumerate(self.text_transformer_blocks):
            text_embed = text_transformer_block(
                text_embed, time_embed, text_rope, attention_mask, text_cu_seqlens, name
            )
            # return 0
            #torch.save(text_embed, f'/home/jovyan/aigkargapoltseva/kandinsky-5/out/base/text_embed_{i}_{name}.pt')

        visual_embed, visual_shape, to_fractal, visual_rope = self.before_visual_transformer_blocks(
            visual_embed, visual_rope_pos, scale_factor, sparse_params)

        if visual_cu_seqlens is not None:
            visual_embed = torch.cat([visual_embed, visual_embed], dim=1)
            visual_rope = torch.cat([visual_rope, visual_rope], dim=0)
            visual_shape = torch.Size([visual_shape[0] * 2, visual_shape[1], visual_shape[2]])

        for i, visual_transformer_block in enumerate(self.visual_transformer_blocks):
            visual_embed = visual_transformer_block(
                visual_embed, text_embed, time_embed, visual_rope, sparse_params, 
                attention_mask, visual_cu_seqlens, text_cu_seqlens,
            )
            #torch.save(visual_embed, f'/home/jovyan/aigkargapoltseva/kandinsky-5/out/base/visual_embed_{i}_{name}.pt')

        x = self.after_blocks(
            visual_embed, visual_shape, to_fractal, text_embed, time_embed, duration_cu_seqlens
        )
        return x


def get_dit(conf, text_token_padding=False):
    dit = DiffusionTransformer3D(**conf, text_token_padding=text_token_padding)
    return dit
