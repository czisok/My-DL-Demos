from dataclasses import dataclass


@dataclass
class ModelConfig:
    """集中维护模型结构、特征词表和训练目标配置。"""

    # ------------------------- 特征词表大小 -------------------------
    num_users: int = 10_000
    num_items: int = 20_000
    num_authors: int = 3_000
    num_categories: int = 64
    num_tags: int = 256
    num_age_buckets: int = 8
    num_activity_levels: int = 6
    num_devices: int = 5
    num_author_levels: int = 8
    num_scenes: int = 5
    num_networks: int = 4
    num_action_types: int = 5
    num_duration_buckets: int = 61

    # --------------------------- 序列长度 ----------------------------
    watch_seq_len: int = 50
    interact_seq_len: int = 30
    long_seq_len: int = 1_000

    # --------------------------- 网络宽度 ----------------------------
    id_embedding_dim: int = 32
    side_embedding_dim: int = 8
    token_dim: int = 128
    gau_dim: int = 64
    long_seq_dim: int = 64

    # ------------------------ OneTrans 配置 -------------------------
    num_global_tokens: int = 6
    num_query_tokens: int = 4
    num_blocks: int = 2
    cross_attention_heads: int = 4
    mixer_heads: int = 8
    # 每个 token 位置的专家总数：num_experts-1 个动态候选 + 1 个常驻专家，
    # 与 v98 的 1A1R 路由一致（动态候选 argmax 选 1，常驻专家恒激活）。
    num_experts: int = 4
    dropout: float = 0.1

    # -------------------------- 序数回归 -----------------------------
    # 观看时长被截断到 10 分钟。每 10 秒一个等级，共 0...60 共 61 个等级；
    # CORAL 需要 60 个有序阈值，分别预测 P(y > 0), ..., P(y > 59)。
    max_watch_seconds: int = 600
    watch_bucket_seconds: int = 10

    @property
    def watch_num_classes(self) -> int:
        return self.max_watch_seconds // self.watch_bucket_seconds + 1

    @property
    def watch_num_thresholds(self) -> int:
        return self.watch_num_classes - 1

    def validate(self) -> None:
        # 仅保留会改变切片/Reshape 语义的结构性约束。
        if not 0 < self.num_query_tokens <= self.num_global_tokens:
            raise ValueError("num_query_tokens 必须位于 [1, num_global_tokens]。")
        if self.token_dim % self.cross_attention_heads != 0:
            raise ValueError("token_dim 必须能被 cross_attention_heads 整除。")
        if self.token_dim % self.mixer_heads != 0:
            raise ValueError("token_dim 必须能被 mixer_heads 整除。")
        if self.num_experts < 2:
            raise ValueError("num_experts 至少为 2（动态专家 + 常驻专家）。")
