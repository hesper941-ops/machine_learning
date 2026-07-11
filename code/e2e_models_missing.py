from __future__ import annotations

"""V1 显式缺失表示模型：在 baseline E2EMultitaskPerceiver 基础上加入

1. 每模态 learnable missing token：缺失模态（presence=0）的 proj 输出整块被替换为
   一个可学习的 missing token，再加上 time/modality embedding（带模态/时间身份）。
   missing token 照常进 anchor 注意力（风格 2，不做 key_padding_mask）。
2. support 门控用 presence 硬归零：缺失的 support 模态残差精确为 0，不依赖模型学。
3. 关闭训练期随机 drop（不使用 _sample_keep_masks）：缺失信号完全来自静态 cache 协议。
4. audio_in_anchor flag（默认 False，V1 不启用）：V2 时把 audio 移入 anchor、退出 support。

未改动的子模块（PerceiverEncoder / CrossReadoutBlock / CrossAttentionBlock / ScalarGate）
直接从 e2e_models 复用，避免重复定义。
"""

from typing import Any, Dict, List

import torch
import torch.nn as nn

from e2e_config import E2EConfig, FEATURE_DIMS, MODALITY_KEYS, SCENE_ID_TO_NAME, INTENT_NAMES
from e2e_models import (
    CrossAttentionBlock,
    CrossReadoutBlock,
    FeedForward,
    PerceiverEncoder,
    ScalarGate,
    SelfAttentionBlock,
    model_config_dict,
)


class MaskedCrossAttentionBlock(nn.Module):
    """与 e2e_models.CrossAttentionBlock 参数结构逐字一致，仅 forward 多接受 key_padding_mask。

    参数名（query_norm/context_norm/attn/ff）保持相同，使两者 state_dict 互相可加载——
    mask 是纯运行时行为，不改任何参数，因此 mask 版与非 mask 版 checkpoint 可互换。
    """

    def __init__(self, query_dim: int, context_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(query_dim)
        self.context_norm = nn.LayerNorm(context_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=num_heads,
            kdim=context_dim,
            vdim=context_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.ff = FeedForward(query_dim, dropout=dropout)

    def forward(self, query: torch.Tensor, context: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        attn_out, _ = self.attn(
            self.query_norm(query),
            self.context_norm(context),
            self.context_norm(context),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = query + attn_out
        return x + self.ff(x)


class MaskedPerceiverEncoder(nn.Module):
    """与 e2e_models.PerceiverEncoder 参数结构逐字一致（latents/cross_attn/blocks），

    仅把 cross-attention 换成可接 key_padding_mask 的版本。self-attention 作用于 latents、
    无 padding，无需 mask。
    """

    def __init__(self, latent_dim: int, num_latents: int, depth: int, num_heads: int, dropout: float):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, latent_dim) * 0.02)
        self.cross_attn = MaskedCrossAttentionBlock(latent_dim, latent_dim, num_heads, dropout)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(latent_dim, num_heads, dropout) for _ in range(depth)]
        )

    def forward(self, tokens: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size = tokens.shape[0]
        latents = self.latents.unsqueeze(0).expand(batch_size, -1, -1)
        latents = self.cross_attn(latents, tokens, key_padding_mask)
        for block in self.blocks:
            latents = block(latents)
        return latents


class E2EMultitaskPerceiverMissing(nn.Module):
    def __init__(
        self,
        num_joint_classes: int,
        num_intent_classes: int,
        num_scene_classes: int,
        joint_class_names: List[str],
        model_dim: int,
        num_latents: int,
        depth: int,
        num_heads: int,
        dropout: float,
        min_gate: float = 0.02,
        imu_max_scale: float = 0.15,
        audio_max_scale: float = 0.10,
        intent_refine_scale: float = 0.35,
        gesture_logit_blend: float = 0.30,
        missing_token_init_std: float = 0.02,
        audio_in_anchor: bool = False,
        mask_missing_anchor: bool = False,
        audio_refine: bool = False,
        audio_logit_blend: float = 0.30,
        use_missing_token: bool = True,
    ):
        super().__init__()
        self.min_gate = min_gate
        self.intent_refine_scale = intent_refine_scale
        self.gesture_logit_blend = gesture_logit_blend
        self.audio_in_anchor = audio_in_anchor
        # 消融开关：False 时关闭显式缺失表示——缺失模态退回零填充（不替换 missing token）、
        # support 门控不再用 presence 硬归零（无缺失感知，等价 V0 处理）。默认 True。
        self.use_missing_token = use_missing_token
        # A1 纯 mask：缺失的 anchor 模态用 key_padding_mask 屏蔽，不进 Perceiver 注意力
        # （避免 missing token 稀释在场模态的表示）。默认 False = V2 行为（missing token 参与注意力）。
        self.mask_missing_anchor = mask_missing_anchor
        # V2-full：给 audio 一条类比 gesture 的专属强化通路（readout + intent 头 + logit blend + aux loss）。
        # 仅在 True 时创建相关模块——保证旧 V2 checkpoint（audio_refine=False）结构不变、仍可加载（可退回）。
        self.audio_refine = audio_refine
        self.audio_logit_blend = audio_logit_blend

        # V2: audio 进 anchor 时退出 support；V1 默认 support=imu+audio。
        self.support_keys = ("imu",) if audio_in_anchor else ("imu", "audio")
        all_support_scales = {"imu": imu_max_scale, "audio": audio_max_scale}
        self.support_scales = {key: all_support_scales[key] for key in self.support_keys}

        self.imu_proj = nn.Sequential(nn.Linear(FEATURE_DIMS["imu"], model_dim), nn.LayerNorm(model_dim))
        self.gesture_proj = nn.Sequential(nn.Linear(FEATURE_DIMS["gesture"], model_dim), nn.LayerNorm(model_dim))
        self.audio_proj = nn.Sequential(nn.Linear(FEATURE_DIMS["audio"], model_dim), nn.LayerNorm(model_dim))
        self.text_proj = nn.Sequential(nn.Linear(FEATURE_DIMS["text"], model_dim), nn.LayerNorm(model_dim))
        self.scene_proj = nn.Sequential(nn.Linear(FEATURE_DIMS["scene"], model_dim), nn.LayerNorm(model_dim))

        self.time_embedding = nn.Parameter(torch.randn(1, 10, model_dim) * 0.02)
        self.modality_embedding = nn.Parameter(torch.randn(len(MODALITY_KEYS), 1, model_dim) * 0.02)
        # 每模态一个可学习 missing token，参与梯度训练。
        self.missing_tokens = nn.ParameterDict(
            {key: nn.Parameter(torch.randn(1, 1, model_dim) * missing_token_init_std) for key in MODALITY_KEYS}
        )
        self.input_dropout = nn.Dropout(dropout)

        self.anchor_encoder = MaskedPerceiverEncoder(model_dim, num_latents, depth, num_heads, dropout)
        self.output_query = nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)
        self.anchor_decoder = CrossAttentionBlock(model_dim, model_dim, num_heads, dropout)
        self.support_readers = nn.ModuleDict(
            {key: CrossReadoutBlock(model_dim, model_dim, num_heads, dropout) for key in self.support_keys}
        )
        self.gates = nn.ModuleDict({key: ScalarGate(model_dim, dropout) for key in self.support_keys})
        self.gesture_readout = CrossReadoutBlock(model_dim, model_dim, num_heads, dropout)

        self.fusion_norm = nn.LayerNorm(model_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, num_intent_classes),
        )
        self.intent_refine_gate = ScalarGate(model_dim, dropout)
        self.intent_refine_head = nn.Sequential(
            nn.LayerNorm(model_dim * 4),
            nn.Linear(model_dim * 4, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, num_intent_classes),
        )
        self.scene_classifier = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, num_scene_classes),
        )
        self.gesture_intent_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, num_intent_classes),
        )
        # V2-full：audio 专属强化通路，结构与 gesture 完全对称（仅 audio_refine=True 时创建）。
        if self.audio_refine:
            self.audio_readout = CrossReadoutBlock(model_dim, model_dim, num_heads, dropout)
            self.audio_intent_head = nn.Sequential(
                nn.LayerNorm(model_dim),
                nn.Linear(model_dim, model_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(model_dim, num_intent_classes),
            )
            # audio 独立门控：不与 gesture 共用 intent_refine_gate，避免两条强化通路争抢同一个门。
            self.audio_refine_gate = ScalarGate(model_dim, dropout)

        scene_name_to_idx = {SCENE_ID_TO_NAME[i]: i for i in range(num_scene_classes)}
        intent_name_to_idx = {INTENT_NAMES[i]: i for i in range(num_intent_classes)}
        joint_scene_index = []
        joint_intent_index = []
        for joint_name in joint_class_names:
            scene_name, intent_name = joint_name.split("_", 1)
            joint_scene_index.append(scene_name_to_idx[scene_name])
            joint_intent_index.append(intent_name_to_idx[intent_name])
        self.register_buffer("joint_scene_index", torch.tensor(joint_scene_index, dtype=torch.long))
        self.register_buffer("joint_intent_index", torch.tensor(joint_intent_index, dtype=torch.long))

    def _inject(
        self,
        proj_tokens: torch.Tensor,
        key: str,
        modality_index: int,
        presence: torch.Tensor,
        is_scene: bool = False,
    ) -> torch.Tensor:
        """缺失模态的 token 整块替换为 missing token，再加身份 embedding。

        proj_tokens: [B, T, D]（scene 已 unsqueeze 成 [B, 1, D]）。
        presence:    [B, len(MODALITY_KEYS)]。
        """
        batch_size, time_steps = proj_tokens.shape[0], proj_tokens.shape[1]
        if self.use_missing_token:
            col = MODALITY_KEYS.index(key)
            keep = presence[:, col].view(batch_size, 1, 1)  # [B,1,1] 广播到 [B,T,D]
            miss = self.missing_tokens[key].expand(batch_size, time_steps, -1)
            tokens = keep * proj_tokens + (1.0 - keep) * miss
        else:
            # 消融：不替换，缺失模态保持零填充经 proj 的结果（无显式缺失表示）。
            tokens = proj_tokens
        if is_scene:
            return tokens + self.modality_embedding[modality_index]
        return tokens + self.time_embedding + self.modality_embedding[modality_index]

    def _gate_value(self, key: str, modality_summary: torch.Tensor, anchor_summary: torch.Tensor) -> torch.Tensor:
        gate = self.gates[key](modality_summary, anchor_summary)
        return self.min_gate + (1.0 - self.min_gate) * gate

    def _build_anchor_mask(self, anchor_members: list, presence: torch.Tensor) -> torch.Tensor:
        """构造 anchor 序列的 key_padding_mask（True=屏蔽）。

        anchor_members: [(key, tokens), ...]，顺序与 anchor_tokens 的 cat 顺序一致。
        缺失模态（presence=0）的所有 token 标 True，使其不被 Perceiver cross-attention attend，
        从而不稀释在场模态的表示（A1 纯 mask）。
        """
        batch_size = presence.shape[0]
        device = presence.device
        columns = []  # 每个模态贡献 [B, T] 的 mask 块
        for key, tokens in anchor_members:
            time_steps = tokens.shape[1]
            col = MODALITY_KEYS.index(key)
            missing = (presence[:, col] < 0.5).view(batch_size, 1)  # [B,1] True=缺失
            columns.append(missing.expand(batch_size, time_steps))
        mask = torch.cat(columns, dim=1)  # [B, total_anchor_tokens]
        # 兜底：若某行所有 anchor token 都被屏蔽，softmax 会得到全 -inf -> NaN。
        # 此时回退为该行全部可见（当前 2-mod 协议下不会触发，仅防御未来更激进的缺失）。
        all_masked = mask.all(dim=1, keepdim=True)
        mask = mask & (~all_masked)
        return mask.to(device)

    def forward(
        self,
        imu: torch.Tensor,
        gesture: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        scene: torch.Tensor,
        presence: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        imu_tokens = self._inject(self.imu_proj(imu), "imu", 0, presence)
        gesture_tokens = self._inject(self.gesture_proj(gesture), "gesture", 1, presence)
        audio_tokens = self._inject(self.audio_proj(audio), "audio", 2, presence)
        text_tokens = self._inject(self.text_proj(text), "text", 3, presence)
        scene_token = self._inject(self.scene_proj(scene).unsqueeze(1), "scene", 4, presence, is_scene=True)

        # V1 关闭训练期随机 drop（不使用 _sample_keep_masks）。

        # anchor 模态按 (key, tokens) 配对，保证 mask 与 cat 顺序严格一致。
        anchor_members = [("gesture", gesture_tokens)]
        if self.audio_in_anchor:
            anchor_members.append(("audio", audio_tokens))  # audio 进 anchor，与 text 平权
        anchor_members.append(("text", text_tokens))
        anchor_members.append(("scene", scene_token))
        support_tokens = {"imu": imu_tokens, "audio": audio_tokens}

        anchor_tokens = torch.cat([tokens for _, tokens in anchor_members], dim=1)
        anchor_tokens = self.input_dropout(anchor_tokens)

        key_padding_mask = self._build_anchor_mask(anchor_members, presence) if self.mask_missing_anchor else None
        latents = self.anchor_encoder(anchor_tokens, key_padding_mask)
        query = self.output_query.expand(anchor_tokens.shape[0], -1, -1)
        anchor_repr = self.anchor_decoder(query, latents).squeeze(1)
        gesture_support_feature = self.gesture_readout(anchor_repr.unsqueeze(1), gesture_tokens).squeeze(1)

        residual = torch.zeros_like(anchor_repr)
        gate_values: Dict[str, torch.Tensor] = {}
        for key in self.support_keys:
            tokens = support_tokens[key]
            col = MODALITY_KEYS.index(key)
            presence_col = presence[:, col].view(-1, 1)  # [B,1]
            summary = tokens.mean(dim=1)
            support_feature = self.support_readers[key](anchor_repr.unsqueeze(1), tokens).squeeze(1)
            # presence 硬归零：缺失 support 模态（presence=0）残差精确为 0。
            # 消融 use_missing_token=False 时不做 presence 归零（无缺失感知，等价 V0）。
            gate = self._gate_value(key, summary, anchor_repr)
            if self.use_missing_token:
                gate = gate * presence_col
            residual = residual + self.support_scales[key] * gate * support_feature
            gate_values[key] = gate

        fused = self.fusion_norm(anchor_repr + residual)
        base_intent_logits = self.classifier(fused)
        scene_logits = self.scene_classifier(anchor_repr)
        gesture_intent_logits = self.gesture_intent_head(gesture_support_feature)
        intent_refine_input = torch.cat(
            [anchor_repr, fused, gesture_support_feature, fused - gesture_support_feature],
            dim=-1,
        )
        intent_refine_logits = self.intent_refine_head(intent_refine_input)
        intent_refine_gate = self.intent_refine_gate(gesture_support_feature, fused)
        intent_logits = base_intent_logits + intent_refine_gate * (
            self.intent_refine_scale * intent_refine_logits
            + self.gesture_logit_blend * gesture_intent_logits
        )
        # V2-full：audio 专属强化通路，类比 gesture 把语音信号强驱动 intent。
        # 在 text 缺席、audio 在场时提供同源替代的 intent 信号。
        audio_intent_logits = None
        if self.audio_refine:
            audio_support_feature = self.audio_readout(anchor_repr.unsqueeze(1), audio_tokens).squeeze(1)
            audio_intent_logits = self.audio_intent_head(audio_support_feature)
            # audio 用自己的门控（不复用 gesture 的 intent_refine_gate），与 gesture 通路解耦。
            audio_refine_gate = self.audio_refine_gate(audio_support_feature, fused)
            intent_logits = intent_logits + audio_refine_gate * (self.audio_logit_blend * audio_intent_logits)
        joint_logits = scene_logits.index_select(1, self.joint_scene_index) + intent_logits.index_select(1, self.joint_intent_index)

        # modality_gates: 按 MODALITY_KEYS 顺序，anchor 模态恒为 1，support 模态用其 gate。
        ones = torch.ones_like(intent_refine_gate)
        gate_columns = []
        for key in MODALITY_KEYS:
            if key in gate_values:
                gate_columns.append(gate_values[key])
            else:
                gate_columns.append(ones)
        modality_gates = torch.cat(gate_columns, dim=1)
        return {
            "joint_logits": joint_logits,
            "intent_logits": intent_logits,
            "base_intent_logits": base_intent_logits,
            "scene_logits": scene_logits,
            "gesture_intent_logits": gesture_intent_logits,
            "audio_intent_logits": audio_intent_logits,
            "intent_refine_logits": intent_refine_logits,
            "intent_refine_gate": intent_refine_gate,
            "modality_gates": modality_gates,
        }


def build_model_missing(
    config: E2EConfig,
    num_classes: int,
    num_intent_classes: int = 6,
    num_scene_classes: int = 2,
    joint_class_names: List[str] | None = None,
    audio_in_anchor: bool = False,
    mask_missing_anchor: bool = False,
    audio_refine: bool = False,
    audio_logit_blend: float = 0.30,
    use_missing_token: bool = True,
) -> nn.Module:
    if config.model != "baseline":
        raise NotImplementedError("--model improved is reserved; missing-token variant trains --model baseline only")
    if joint_class_names is None:
        raise ValueError("joint_class_names is required for the multitask joint head mapping")
    return E2EMultitaskPerceiverMissing(
        num_joint_classes=num_classes,
        num_intent_classes=num_intent_classes,
        num_scene_classes=num_scene_classes,
        joint_class_names=joint_class_names,
        model_dim=config.model_dim,
        num_latents=config.num_latents,
        depth=config.depth,
        num_heads=config.num_heads,
        dropout=config.dropout,
        min_gate=config.min_gate,
        imu_max_scale=config.imu_max_scale,
        audio_max_scale=config.audio_max_scale,
        intent_refine_scale=config.intent_refine_scale,
        gesture_logit_blend=config.gesture_logit_blend,
        audio_in_anchor=audio_in_anchor,
        mask_missing_anchor=mask_missing_anchor,
        audio_refine=audio_refine,
        audio_logit_blend=audio_logit_blend,
        use_missing_token=use_missing_token,
    )


def model_config_dict_missing(
    config: E2EConfig,
    num_classes: int,
    audio_in_anchor: bool,
    mask_missing_anchor: bool = False,
    audio_refine: bool = False,
    audio_logit_blend: float = 0.30,
    use_missing_token: bool = True,
) -> Dict[str, Any]:
    base = model_config_dict(config, num_classes)
    base.update(
        {
            "use_missing_token": bool(use_missing_token),
            "audio_in_anchor": bool(audio_in_anchor),
            "mask_missing_anchor": bool(mask_missing_anchor),
            "audio_refine": bool(audio_refine),
            "audio_logit_blend": float(audio_logit_blend),
            "missing_token_init_std": 0.02,
            "disable_random_drop": True,
        }
    )
    return base
