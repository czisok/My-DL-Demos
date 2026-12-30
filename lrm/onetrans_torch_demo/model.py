"""短视频推荐 OneTrans 的 PyTorch 教学实现。

模块命名与 v98/论文概念保持一一对应：

- ``TokenTower``：把一组原始特征压缩成一个全局 token；
- ``TargetAwareGAU`` / ``GAUBlock``：用目标 Query 把普通历史序列聚合成 token；
- ``PerTokenSparseMoE``：对应 v98 的 ``SparsePerTokensAFFN``，每个 token 位置
  拥有独立 router 和专家组，路由规则与 v98 一致（3 选 1 动态专家 + 1 个常驻专家）；
- ``MLPMixer``：对应 v98 的 ``MLPMixer``，先按 channel-head 重排完成跨 token
  混合，再作用一个 ``PerTokenSparseMoE``，最后恢复 token 布局；
- ``QueryDecoding`` / ``QueryBoosting`` / ``OneTransBlock``：论文中的两个子层
  与完整 block；
- ``OrderedLogitHead``：观看时长的 CORAL 序数回归头。
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig

TensorDict = Dict[str, torch.Tensor]


# --------------------------------------------------------------------------- #
# 基础组件
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """与 v98 Query Boosting 一致的 RMSNorm（作用在最后一维）。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class TokenTower(nn.Module):
    """把不同来源、不同宽度的 ``[B, D_i]`` 特征组压缩成一个 ``[B, token_dim]`` token。"""

    def __init__(self, input_dim: int, token_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# 普通历史序列的目标感知 GAU 聚合
# --------------------------------------------------------------------------- #
class GAUBlock(nn.Module):
    """论文 *Gated Attention Unit* 的单头实现。

    ``query_only=False``：所有位置都产生 Q/K/V/G，输出长度不变并带残差，
    对应 v98 两层 GAU 中的第一层全位置交互。

    ``query_only=True``：只有第 0 个目标位置产生 Q/G，完整序列产生 K/V，
    最终只输出第 0 个位置，对应第二层的单 Query 汇聚。
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        max_seq_len: int,
        query_only: bool,
        dropout: float,
        expansion_factor: int = 2,
    ):
        super().__init__()
        self.query_only = query_only
        self.qk_dim = dim // 2
        self.hidden_dim = expansion_factor * dim

        self.norm = RMSNorm(dim)
        if query_only:
            self.qg_proj = nn.Linear(dim, self.qk_dim + self.hidden_dim)
            self.kv_proj = nn.Linear(dim, self.qk_dim + self.hidden_dim)
            self.position_bias = nn.Parameter(torch.zeros(1, 1, max_seq_len))
        else:
            self.qkvg_proj = nn.Linear(
                dim, self.qk_dim * 2 + self.hidden_dim * 2
            )
            self.position_bias = nn.Parameter(
                torch.zeros(1, max_seq_len, max_seq_len)
            )

        self.output_proj = nn.Linear(self.hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        # softplus 保证温度为正，初始化后约为 1。
        self.raw_temperature = nn.Parameter(torch.tensor(0.5413))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]；valid_mask: [B, L]，True 为有效位置。
        seq_len = x.size(1)
        x_norm = self.norm(x)

        if self.query_only:
            q, gate = self.qg_proj(x_norm[:, :1]).split(
                [self.qk_dim, self.hidden_dim], dim=-1
            )
            k, value = self.kv_proj(x_norm).split(
                [self.qk_dim, self.hidden_dim], dim=-1
            )
            query_mask = valid_mask[:, :1]
        else:
            q, k, value, gate = self.qkvg_proj(x_norm).split(
                [self.qk_dim, self.qk_dim, self.hidden_dim, self.hidden_dim],
                dim=-1,
            )
            query_mask = valid_mask

        # [B, Lq, qk] x [B, qk, L] -> [B, Lq, L]
        score = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.qk_dim)
        score = score + self.position_bias[:, : q.size(1), :seq_len]
        temperature = F.softplus(self.raw_temperature) + 1e-4
        score = score.clamp(-100.0, 100.0) / temperature

        # -1e4 而非 -inf，保证整行被 mask 时 softmax 仍有限；
        # 随后用 pair_mask 把无效 Query/Key 位置的权重清零。
        pair_mask = query_mask.unsqueeze(-1) & valid_mask.unsqueeze(1)
        score = score.masked_fill(~pair_mask, -1e4)
        attention = torch.softmax(score, dim=-1)
        attention = attention * pair_mask.to(attention.dtype)

        retrieved = torch.matmul(attention, F.silu(value))
        gated = retrieved * F.silu(gate)
        output = self.dropout(self.output_proj(gated))

        if not self.query_only:
            output = output + x
            output = output * query_mask.unsqueeze(-1).to(output.dtype)
        return output


class TargetAwareGAU(nn.Module):
    """把一条普通历史序列压缩成一个目标感知的 ``[B, output_dim]`` token。"""

    def __init__(
        self,
        query_dim: int,
        seq_input_dim: int,
        gau_dim: int,
        output_dim: int,
        max_seq_len: int,
        dropout: float,
    ):
        super().__init__()
        self.query_proj = nn.Linear(query_dim, gau_dim)
        self.sequence_proj = nn.Linear(seq_input_dim, gau_dim)

        total_len = max_seq_len + 1  # 序列前拼接 1 个目标 Query
        self.full_interaction = GAUBlock(
            gau_dim, gau_dim, total_len, query_only=False, dropout=dropout
        )
        self.query_pooling = GAUBlock(
            gau_dim, output_dim, total_len, query_only=True, dropout=dropout
        )

    def forward(
        self,
        query: torch.Tensor,
        sequence: torch.Tensor,
        sequence_mask: torch.Tensor,
    ) -> torch.Tensor:
        query = self.query_proj(query).unsqueeze(1)       # [B,1,G]
        sequence = self.sequence_proj(sequence)           # [B,T,G]
        x = torch.cat([query, sequence], dim=1)           # [B,T+1,G]

        query_mask = torch.ones(
            sequence_mask.size(0), 1, dtype=torch.bool, device=sequence_mask.device
        )
        valid_mask = torch.cat([query_mask, sequence_mask], dim=1)

        x = self.full_interaction(x, valid_mask)
        x = self.query_pooling(x, valid_mask)
        return x.squeeze(1)


# --------------------------------------------------------------------------- #
# Query Boosting：token 级稀疏 MoE 与 MLP Mixer
# --------------------------------------------------------------------------- #
class SwiGLUExpertBank(nn.Module):
    """``num_tokens × num_experts`` 个 SwiGLU 专家的参数银行。

    与 v98 中 ``AllExpertsSwiGLUFeedForward`` 持有全部专家权重相对应；教学实现
    用分组张量 + einsum 一次并行算出所有位置/专家的输出，避免嵌套 Python 循环。
    """

    def __init__(self, num_tokens: int, num_experts: int, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Parameter(torch.empty(num_tokens, num_experts, dim, hidden_dim))
        self.w_up = nn.Parameter(torch.empty(num_tokens, num_experts, dim, hidden_dim))
        self.w_down = nn.Parameter(torch.empty(num_tokens, num_experts, hidden_dim, dim))
        for weight in (self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D] -> 每个位置的全部专家输出 [B,T,E,D]
        gate = F.silu(torch.einsum("btd,tedh->bteh", x, self.w_gate))
        up = torch.einsum("btd,tedh->bteh", x, self.w_up)
        hidden = gate * up
        return torch.einsum("bteh,tehd->bted", hidden, self.w_down)


class PerTokenSparseMoE(nn.Module):
    """v98 ``SparsePerTokensAFFN`` 的 PyTorch 对应。

    路由规则严格对齐生产代码：

    - 每个 token 位置有独立 Router，只对 ``num_experts - 1`` 个动态专家打 3 维分数；
    - Softmax 后用 argmax 选择 1 个动态专家，其融合权重为 ``2 * p``；
    - 最后一个专家是每个样本都执行的常驻专家，融合权重固定为 1；
    - 因此每次前向实际激活 2 个专家。

    模块会额外返回一个教学用的专家均衡 loss（``balance_loss``），但它是否进入
    总损失由 ``losses.compute_multitask_loss`` 中的权重控制；该权重显式置为 0，
    从而与 v98 当前不把 gate loss 加入训练保持一致。

    输入为 ``[B, T, D]``，``T`` 在两种使用场景下分别是：

    - ``MLPMixer`` 内：channel-head pseudo-token 数；
    - ``QueryBoosting`` 第二阶段：原始语义 token 数。
    """

    def __init__(
        self,
        num_tokens: int,
        dim: int,
        num_experts: int = 4,
        hidden_ratio: float = 0.5,
    ):
        super().__init__()
        if num_experts < 2:
            raise ValueError("num_experts 至少为 2：1 个动态专家 + 1 个常驻专家。")
        self.num_tokens = num_tokens
        self.num_experts = num_experts
        self.num_dynamic_experts = num_experts - 1
        self.always_expert_index = num_experts - 1

        # v98 Router use_bias=False，kernel 形状 [T, D, E_dynamic]。
        self.router_weight = nn.Parameter(
            torch.empty(num_tokens, dim, self.num_dynamic_experts)
        )
        nn.init.xavier_uniform_(self.router_weight)

        hidden_dim = max(int(dim * hidden_ratio), 16)
        self.expert_bank = SwiGLUExpertBank(
            num_tokens, num_experts, dim, hidden_dim
        )

    def router_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """3 个动态专家上的 Softmax 概率，形状 ``[B,T,K]``。"""
        router_logits = torch.einsum("btd,tdk->btk", x, self.router_weight)
        return torch.softmax(router_logits, dim=-1)

    def routing_gates(self, x: torch.Tensor) -> torch.Tensor:
        """返回 ``[B,T,E]`` 融合权重：1 个动态专家（``2*p``）+ 常驻专家（权重 1）。"""
        return self.gates_from_prob(self.router_probabilities(x))

    def gates_from_prob(self, router_prob: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = router_prob.shape
        dynamic_prob, dynamic_index = router_prob.max(dim=-1)  # [B,T]

        gates = router_prob.new_zeros(batch_size, num_tokens, self.num_experts)
        gates.scatter_(
            dim=-1,
            index=dynamic_index.unsqueeze(-1),
            src=(2.0 * dynamic_prob).unsqueeze(-1),
        )
        gates[..., self.always_expert_index] = 1.0
        return gates

    def balance_loss(self, router_prob: torch.Tensor) -> torch.Tensor:
        """教学用专家均衡 loss。

        对每个 token 位置，计算 batch 内平均路由概率 ``importance[t,k]``，
        鼓励它接近动态专家上的均匀分布 ``1/K``；常驻专家由规则固定激活，
        不参与路由，因此不纳入该均衡项。
        """
        importance = router_prob.mean(dim=0)              # [T,K]
        uniform = 1.0 / self.num_dynamic_experts
        return (importance - uniform).pow(2).mean()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_prob = self.router_probabilities(x)        # [B,T,K]
        gates = self.gates_from_prob(router_prob)        # [B,T,E]
        expert_outputs = self.expert_bank(x)             # [B,T,E,D]
        # 未被选中的专家 gate 为 0，等价于只执行 1 个动态专家 + 1 个常驻专家。
        output = (expert_outputs * gates.unsqueeze(-1)).sum(dim=2)
        return output, self.balance_loss(router_prob)


class MLPMixer(nn.Module):
    """对应 v98 ``MLPMixer``：按 channel-head 重排完成跨 token 混合。

    维度变化（以 T=6、D=128、H=8 为例）::

        [B,T,D] -> [B,T,H,D/H] -> [B,H,T,D/H]
                 -> [B,H,T*D/H] = [B,H,96]     # H 个 pseudo-token
                 -> PerTokenSparseMoE
                 -> [B,H,96] -> 逆重排 -> [B,T,D]
    """

    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        mixer_heads: int,
        num_experts: int,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.mixer_heads = mixer_heads
        self.head_dim = token_dim // mixer_heads
        self.pseudo_token_dim = num_tokens * self.head_dim

        self.moe = PerTokenSparseMoE(
            num_tokens=mixer_heads,
            dim=self.pseudo_token_dim,
            num_experts=num_experts,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        mixed = (
            x.reshape(batch_size, self.num_tokens, self.mixer_heads, self.head_dim)
            .permute(0, 2, 1, 3)
            .reshape(batch_size, self.mixer_heads, self.pseudo_token_dim)
        )
        mixed, balance_loss = self.moe(mixed)
        mixed = (
            mixed.reshape(
                batch_size, self.mixer_heads, self.num_tokens, self.head_dim
            )
            .permute(0, 2, 1, 3)
            .reshape(batch_size, self.num_tokens, self.token_dim)
        )
        return mixed, balance_loss


# --------------------------------------------------------------------------- #
# OneTrans：Query Decoding + Query Boosting
# --------------------------------------------------------------------------- #
class QueryDecoding(nn.Module):
    """让前 ``num_query_tokens`` 个普通 token 从 1K 长序列读取信息。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.query_norm = nn.LayerNorm(config.token_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=config.token_dim,
            num_heads=config.cross_attention_heads,
            dropout=config.dropout,
            kdim=config.long_seq_dim,
            vdim=config.long_seq_dim,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(config.token_dim)
        # 每个 Query token 一套独立的 3 倍扩展 FFN 参数（对应 v98 PerTokensFFN）。
        self.per_token_ffn = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config.token_dim, config.token_dim * 3),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.token_dim * 3, config.token_dim),
                )
                for _ in range(config.num_query_tokens)
            ]
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        query_tokens: torch.Tensor,
        long_sequence: torch.Tensor,
        long_mask: torch.Tensor,
    ) -> torch.Tensor:
        query_norm = self.query_norm(query_tokens)
        attention_out, _ = self.cross_attention(
            query=query_norm,
            key=long_sequence,
            value=long_sequence,
            # PyTorch 约定 key_padding_mask=True 表示该位置不可见。
            key_padding_mask=~long_mask,
            need_weights=False,
        )
        x = query_tokens + self.dropout(attention_out)

        normalized = self.ffn_norm(x)
        ffn_out = torch.stack(
            [
                ffn(normalized[:, token_idx, :])
                for token_idx, ffn in enumerate(self.per_token_ffn)
            ],
            dim=1,
        )
        return x + self.dropout(ffn_out)


class QueryBoosting(nn.Module):
    """Mixer 跨 token 混合 + 语义 token 级 MoE，两段均为 PreNorm + 残差。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.mixer_norm = RMSNorm(config.token_dim)
        self.mixer = MLPMixer(
            num_tokens=config.num_global_tokens,
            token_dim=config.token_dim,
            mixer_heads=config.mixer_heads,
            num_experts=config.num_experts,
        )

        self.token_moe_norm = RMSNorm(config.token_dim)
        self.token_moe = PerTokenSparseMoE(
            num_tokens=config.num_global_tokens,
            dim=config.token_dim,
            num_experts=config.num_experts,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mixer_out, mixer_balance = self.mixer(self.mixer_norm(x))
        x = x + self.dropout(mixer_out)

        token_out, token_balance = self.token_moe(self.token_moe_norm(x))
        x = x + self.dropout(token_out)

        # 一个 Query Boosting 内含两处 PerTokenSparseMoE，均衡 loss 直接相加。
        return x, mixer_balance + token_balance


class OneTransBlock(nn.Module):
    """一个完整 block：先 Query Decoding，再 Query Boosting。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_query_tokens = config.num_query_tokens
        self.query_decoding = QueryDecoding(config)
        self.query_boosting = QueryBoosting(config)

    def forward(
        self,
        global_tokens: torch.Tensor,
        long_sequence: torch.Tensor,
        long_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_tokens = global_tokens[:, : self.num_query_tokens, :]
        decoded_tokens = self.query_decoding(
            query_tokens, long_sequence, long_mask
        )
        # 更新后的 Query 放回原位置，其余 token 本轮不直接查询长序列。
        global_tokens = torch.cat(
            [decoded_tokens, global_tokens[:, self.num_query_tokens:, :]], dim=1
        )
        return self.query_boosting(global_tokens)


# --------------------------------------------------------------------------- #
# 多任务输出头
# --------------------------------------------------------------------------- #
class OrderedLogitHead(nn.Module):
    """单调阈值的 CORAL 序数回归头，输出 ``[B, num_thresholds]`` 累积 logit。"""

    def __init__(self, input_dim: int, num_thresholds: int):
        super().__init__()
        self.score = nn.Linear(input_dim, 1)
        initial_gap = 6.0 / max(num_thresholds - 1, 1)
        raw_gap = math.log(math.expm1(initial_gap))
        self.raw_gaps = nn.Parameter(torch.full((num_thresholds,), raw_gap))
        self.center = nn.Parameter(torch.tensor(0.0))

    def thresholds(self) -> torch.Tensor:
        # 正间隔累加后居中，保证 threshold_0 < ... < threshold_{K-1}。
        gaps = F.softplus(self.raw_gaps) + 1e-4
        thresholds = torch.cumsum(gaps, dim=0)
        return thresholds - thresholds.mean() + self.center

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.score(x) - self.thresholds().unsqueeze(0)


# --------------------------------------------------------------------------- #
# 顶层模型
# --------------------------------------------------------------------------- #
class ShortVideoOneTrans(nn.Module):
    """短视频多任务 OneTrans：点击/点赞/关注二分类 + 观看时长序数回归。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        self.config = config

        # ----------------------------- 离散特征 Embedding -----------------------------
        self.user_embedding = nn.Embedding(
            config.num_users, config.id_embedding_dim, padding_idx=0
        )
        self.item_embedding = nn.Embedding(
            config.num_items, config.id_embedding_dim, padding_idx=0
        )
        self.author_embedding = nn.Embedding(
            config.num_authors, config.id_embedding_dim, padding_idx=0
        )
        self.category_embedding = nn.Embedding(
            config.num_categories, config.side_embedding_dim, padding_idx=0
        )
        self.tag_embedding = nn.Embedding(
            config.num_tags, config.side_embedding_dim, padding_idx=0
        )
        self.age_embedding = nn.Embedding(
            config.num_age_buckets, config.side_embedding_dim, padding_idx=0
        )
        self.gender_embedding = nn.Embedding(3, config.side_embedding_dim)
        self.activity_embedding = nn.Embedding(
            config.num_activity_levels, config.side_embedding_dim, padding_idx=0
        )
        self.device_embedding = nn.Embedding(
            config.num_devices, config.side_embedding_dim, padding_idx=0
        )
        self.author_level_embedding = nn.Embedding(
            config.num_author_levels, config.side_embedding_dim, padding_idx=0
        )
        self.hour_embedding = nn.Embedding(24, config.side_embedding_dim)
        self.scene_embedding = nn.Embedding(
            config.num_scenes, config.side_embedding_dim, padding_idx=0
        )
        self.network_embedding = nn.Embedding(
            config.num_networks, config.side_embedding_dim, padding_idx=0
        )
        self.action_embedding = nn.Embedding(
            config.num_action_types, config.side_embedding_dim, padding_idx=0
        )
        self.duration_embedding = nn.Embedding(
            config.num_duration_buckets, config.side_embedding_dim, padding_idx=0
        )

        # ----------------------------- 特征组 -> Token -----------------------------
        user_raw_dim = config.id_embedding_dim + config.side_embedding_dim * 4
        item_raw_dim = config.id_embedding_dim + config.side_embedding_dim * 2 + 1
        author_raw_dim = config.id_embedding_dim + config.side_embedding_dim
        context_raw_dim = config.side_embedding_dim * 3
        watch_seq_raw_dim = config.id_embedding_dim + config.side_embedding_dim * 2
        interact_seq_raw_dim = config.id_embedding_dim * 2 + config.side_embedding_dim
        long_seq_raw_dim = config.id_embedding_dim * 2 + config.side_embedding_dim * 3

        self.user_tower = TokenTower(user_raw_dim, config.token_dim, config.dropout)
        self.item_tower = TokenTower(item_raw_dim, config.token_dim, config.dropout)
        self.author_tower = TokenTower(author_raw_dim, config.token_dim, config.dropout)
        self.context_tower = TokenTower(context_raw_dim, config.token_dim, config.dropout)

        self.watch_gau = TargetAwareGAU(
            query_dim=config.token_dim,
            seq_input_dim=watch_seq_raw_dim,
            gau_dim=config.gau_dim,
            output_dim=config.token_dim,
            max_seq_len=config.watch_seq_len,
            dropout=config.dropout,
        )
        self.interact_gau = TargetAwareGAU(
            query_dim=config.token_dim,
            seq_input_dim=interact_seq_raw_dim,
            gau_dim=config.gau_dim,
            output_dim=config.token_dim,
            max_seq_len=config.interact_seq_len,
            dropout=config.dropout,
        )

        # ----------------------------- 1K 长序列投影 -----------------------------
        # 与 v98 一致：先 Dense 投影，再加绝对位置编码，最后 LayerNorm。
        self.long_input_proj = nn.Linear(long_seq_raw_dim, config.long_seq_dim)
        self.long_position_embedding = nn.Embedding(
            config.long_seq_len, config.long_seq_dim
        )
        self.long_input_norm = nn.LayerNorm(config.long_seq_dim)

        # ----------------------------- OneTrans 主干 -----------------------------
        self.blocks = nn.ModuleList(
            [OneTransBlock(config) for _ in range(config.num_blocks)]
        )
        self.final_norm = nn.LayerNorm(config.token_dim)

        # ----------------------------- 多任务塔与头 -----------------------------
        self.task_towers = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(config.token_dim, config.token_dim),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.token_dim, config.token_dim // 2),
                    nn.GELU(),
                )
                for name in ("click", "like", "follow", "watch")
            }
        )
        tower_out_dim = config.token_dim // 2
        self.binary_heads = nn.ModuleDict(
            {name: nn.Linear(tower_out_dim, 1) for name in ("click", "like", "follow")}
        )
        self.watch_head = OrderedLogitHead(
            tower_out_dim, config.watch_num_thresholds
        )

    # ------------------------------------------------------------------ #
    def _encode_global_tokens(self, features: TensorDict) -> torch.Tensor:
        """构造 4 个普通特征 token + 2 个 GAU 序列 token，返回 ``[B,6,D]``。"""
        user_raw = torch.cat(
            [
                self.user_embedding(features["user_id"]),
                self.age_embedding(features["age_bucket"]),
                self.gender_embedding(features["gender"]),
                self.activity_embedding(features["activity_level"]),
                self.device_embedding(features["device"]),
            ],
            dim=-1,
        )

        normalized_duration = (
            features["item_duration"].float() / self.config.max_watch_seconds
        ).unsqueeze(-1)
        item_raw = torch.cat(
            [
                self.item_embedding(features["item_id"]),
                self.category_embedding(features["item_category"]),
                self.tag_embedding(features["item_tag"]),
                normalized_duration,
            ],
            dim=-1,
        )

        author_raw = torch.cat(
            [
                self.author_embedding(features["author_id"]),
                self.author_level_embedding(features["author_level"]),
            ],
            dim=-1,
        )

        context_raw = torch.cat(
            [
                self.hour_embedding(features["hour"]),
                self.scene_embedding(features["scene"]),
                self.network_embedding(features["network"]),
            ],
            dim=-1,
        )

        user_token = self.user_tower(user_raw)
        item_token = self.item_tower(item_raw)
        author_token = self.author_tower(author_raw)
        context_token = self.context_tower(context_raw)

        # 普通序列 1：看播序列，以当前 item token 为 Query。
        watch_sequence = torch.cat(
            [
                self.item_embedding(features["watch_item_ids"]),
                self.category_embedding(features["watch_categories"]),
                self.duration_embedding(features["watch_durations"]),
            ],
            dim=-1,
        )
        watch_token = self.watch_gau(
            item_token, watch_sequence, features["watch_mask"]
        )

        # 普通序列 2：互动序列，以 item + author 的均值为 Query。
        interact_sequence = torch.cat(
            [
                self.item_embedding(features["interact_item_ids"]),
                self.author_embedding(features["interact_author_ids"]),
                self.action_embedding(features["interact_actions"]),
            ],
            dim=-1,
        )
        interact_query = 0.5 * (item_token + author_token)
        interact_token = self.interact_gau(
            interact_query, interact_sequence, features["interact_mask"]
        )

        return torch.stack(
            [
                user_token,
                item_token,
                author_token,
                context_token,
                watch_token,
                interact_token,
            ],
            dim=1,
        )

    def _encode_long_sequence(self, features: TensorDict) -> torch.Tensor:
        """构造 1K 长行为序列 K/V 输入 ``[B,1000,long_seq_dim]``。"""
        long_raw = torch.cat(
            [
                self.item_embedding(features["long_item_ids"]),
                self.author_embedding(features["long_author_ids"]),
                self.category_embedding(features["long_categories"]),
                self.action_embedding(features["long_actions"]),
                self.duration_embedding(features["long_watch_buckets"]),
            ],
            dim=-1,
        )
        projected = self.long_input_proj(long_raw)
        positions = torch.arange(
            self.config.long_seq_len, device=long_raw.device
        )
        projected = projected + self.long_position_embedding(positions).unsqueeze(0)
        return self.long_input_norm(projected)

    # ------------------------------------------------------------------ #
    def forward(self, features: TensorDict) -> Dict[str, torch.Tensor]:
        global_tokens = self._encode_global_tokens(features)
        long_sequence = self._encode_long_sequence(features)

        # 长序列张量在 block 间保持同一份；每个 block 的 CrossAttention 拥有
        # 独立 K/V 投影参数，因此实际参与注意力的 K/V 并不相同。
        moe_balance_loss = global_tokens.new_zeros(())
        for block in self.blocks:
            global_tokens, block_balance_loss = block(
                global_tokens, long_sequence, features["long_mask"]
            )
            moe_balance_loss = moe_balance_loss + block_balance_loss
        # 每个 block 的均衡 loss 是其内部两处 MoE 之和，这里对 block 数取平均，
        # 使标量尺度不随 num_blocks 线性增长；是否参与训练由 losses.py 的权重决定。
        moe_balance_loss = moe_balance_loss / max(len(self.blocks), 1)

        global_tokens = self.final_norm(global_tokens)
        shared_representation = global_tokens.mean(dim=1)  # [B,D]

        task_representation = {
            name: tower(shared_representation)
            for name, tower in self.task_towers.items()
        }

        output: Dict[str, torch.Tensor] = {
            f"{name}_logit": self.binary_heads[name](
                task_representation[name]
            ).squeeze(-1)
            for name in ("click", "like", "follow")
        }
        output["watch_ordinal_logits"] = self.watch_head(
            task_representation["watch"]
        )
        # 原始专家均衡 loss 始终计算并暴露，供学习与日志观察；它在总损失中的
        # 权重由 losses.compute_multitask_loss 控制（当前显式为 0）。
        output["moe_balance_loss"] = moe_balance_loss
        # 暴露主干张量便于单元测试核对形状与梯度。
        output["global_tokens"] = global_tokens
        output["long_sequence"] = long_sequence
        return output
