import mlx.core as mx
from mlx import nn

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux.model.flux_transformer.ada_layer_norm_continuous import AdaLayerNormContinuous
from mflux.models.flux2.model.flux2_transformer.modulation import Flux2Modulation
from mflux.models.flux2.model.flux2_transformer.pos_embed import Flux2PosEmbed
from mflux.models.flux2.model.flux2_transformer.timestep_guidance_embeddings import Flux2TimestepGuidanceEmbeddings
from mflux.models.flux3.model.flux3_transformer.flux3_block import Flux3Block


class Flux3Transformer(nn.Module):
    IMAGE_MODES = ("image", "image_cond")
    MODES = ("image", "image_cond", "txt")
    TIMESTEP_SCALE = 1000.0

    def __init__(
        self,
        in_channels: int = 128,
        cond_in_channels: int = 128,
        num_layers: int = 5,
        num_single_layers: int = 28,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 20480,
        timestep_channels: int = 256,
        mlp_ratio: float = 3.0,
        axes_dims_rope: tuple[int, ...] = (32, 32, 32, 32),
        rope_theta: int = 10000,
        flow_map: bool = True,
    ):
        super().__init__()
        self.flow_map = flow_map
        inner_dim = num_attention_heads * attention_head_dim

        self.pos_embed = Flux2PosEmbed(theta=rope_theta, axes_dim=axes_dims_rope)
        self.timestep_embedder = Flux3Transformer._timestep_embedder(timestep_channels, inner_dim)
        # Only a flow map (the distilled checkpoint) embeds the time each step jumps to.
        self.target_timestep_embedder = (
            Flux3Transformer._timestep_embedder(timestep_channels, inner_dim) if flow_map else None
        )
        self.early_stream_modulations = {mode: Flux2Modulation(inner_dim, 1) for mode in Flux3Transformer.MODES}
        self.single_stream_modulations = {mode: Flux2Modulation(inner_dim, 1) for mode in Flux3Transformer.MODES}

        self.x_embedders = {
            "image": nn.Linear(in_channels, inner_dim, bias=False),
            "image_cond": nn.Linear(cond_in_channels, inner_dim, bias=False),
        }
        self.context_embedder = nn.Linear(joint_attention_dim, inner_dim, bias=False)

        block_args = (inner_dim, num_attention_heads, attention_head_dim, mlp_ratio)
        self.mode_blocks = {
            mode: [Flux3Block(*block_args) for _ in range(num_layers)] for mode in Flux3Transformer.IMAGE_MODES
        }
        self.txt_mode_blocks = [Flux3Block(*block_args) for _ in range(num_layers)]
        self.single_transformer_blocks = [Flux3Block(*block_args) for _ in range(num_single_layers)]

        self.norm_out = AdaLayerNormContinuous(inner_dim, inner_dim, bias=False)
        self.proj_out = nn.Linear(inner_dim, in_channels, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        img_ids: mx.array,
        encoder_hidden_states: mx.array,
        txt_ids: mx.array,
        timestep: mx.array,
        target_timestep: mx.array | None = None,
        cond_hidden_states: mx.array | None = None,
        cond_ids: mx.array | None = None,
    ) -> mx.array:
        if (target_timestep is not None) != self.flow_map:
            raise ValueError("target_timestep is required by, and only by, a flow-map transformer")
        if (cond_hidden_states is None) != (cond_ids is None):
            raise ValueError("cond_hidden_states and cond_ids must be given together")
        dtype = ModelConfig.precision
        image_embedding, context_embedding = self._time_embeddings(timestep, target_timestep, dtype)
        # Image tokens are modulated by the current time; text and reference tokens by time 0.
        embeddings = {"image": image_embedding, "image_cond": context_embedding, "txt": context_embedding}

        # The joint sequence is [text, image, references]; the dict order below sets it.
        streams = {
            "txt": self.context_embedder(encoder_hidden_states.astype(dtype)),
            "image": self.x_embedders["image"](hidden_states.astype(dtype)),
        }
        ids = {"txt": txt_ids, "image": img_ids}
        if cond_hidden_states is not None and cond_hidden_states.shape[1] > 0:
            streams["image_cond"] = self.x_embedders["image_cond"](cond_hidden_states.astype(dtype))
            ids["image_cond"] = cond_ids
        modes = tuple(streams)
        rotary = {mode: self.pos_embed(ids[mode]) for mode in modes}

        # Per-mode stage: each mode attends only to itself.
        for mode in modes:
            blocks = self.txt_mode_blocks if mode == "txt" else self.mode_blocks[mode]
            (modulation,) = self.early_stream_modulations[mode](embeddings[mode])
            for block in blocks:
                streams[mode] = block(streams[mode], rotary[mode], modulation)

        lengths = [streams[mode].shape[1] for mode in modes]
        x = mx.concatenate([streams[mode] for mode in modes], axis=1)
        joint_rotary = (
            mx.concatenate([rotary[mode][0] for mode in modes], axis=0),
            mx.concatenate([rotary[mode][1] for mode in modes], axis=0),
        )
        joint_modulation = Flux3Transformer._per_token_modulation(
            [self.single_stream_modulations[mode](embeddings[mode])[0] for mode in modes], lengths
        )
        for block in self.single_transformer_blocks:
            x = block(x, joint_rotary, joint_modulation)

        # Only the image tokens produce output.
        x = x[:, lengths[0] : lengths[0] + lengths[1]]
        return self.proj_out(self.norm_out(x, image_embedding))

    def _time_embeddings(
        self,
        timestep: mx.array,
        target_timestep: mx.array | None,
        dtype: mx.Dtype,
    ) -> tuple[mx.array, mx.array]:
        timestep = timestep.reshape(-1)
        image_embedding = Flux3Transformer._embed_time(self.timestep_embedder, timestep, dtype)
        context_embedding = Flux3Transformer._embed_time(self.timestep_embedder, mx.zeros_like(timestep), dtype)
        if target_timestep is not None:
            # The target embedding reaches every mode, the joint blocks and the output norm.
            target = Flux3Transformer._embed_time(self.target_timestep_embedder, target_timestep.reshape(-1), dtype)
            image_embedding = image_embedding + target
            context_embedding = context_embedding + target
        return image_embedding, context_embedding

    @staticmethod
    def _timestep_embedder(timestep_channels: int, inner_dim: int) -> Flux2TimestepGuidanceEmbeddings:
        return Flux2TimestepGuidanceEmbeddings(timestep_channels, inner_dim, guidance_embeds=False)

    @staticmethod
    def _embed_time(embedder: Flux2TimestepGuidanceEmbeddings, timestep: mx.array, dtype: mx.Dtype) -> mx.array:
        # The time in [0, 1] is rounded to the stream dtype before scaling; the float32 embedding is cast back.
        scaled = timestep.astype(dtype) * Flux3Transformer.TIMESTEP_SCALE
        return embedder(scaled, None).astype(dtype)

    @staticmethod
    def _per_token_modulation(
        modulations: list[tuple[mx.array, mx.array, mx.array]],
        lengths: list[int],
    ) -> tuple[mx.array, mx.array, mx.array]:
        # Each mode's (B, 1, dim) shift, scale and gate, repeated over that mode's tokens.
        return tuple(
            mx.concatenate(
                [
                    mx.broadcast_to(mod[i], (mod[i].shape[0], length, mod[i].shape[-1]))
                    for mod, length in zip(modulations, lengths)
                ],
                axis=1,
            )
            for i in range(3)
        )
