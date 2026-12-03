
import tensorflow as tf

# 下面为构造
from tensorflow import initializers
import tensorflow as S
from tensorflow import Dense, MultiHeadAttention, Swish
from tensorflow import Layer


def _require_static_dim(shape, axis, tensor_name):
    """读取建图期静态维度，并兼容不同 Sail 版本传入的 shape 类型。

    Sail 2.3 的 ``Layer.check_build`` 通过 ``S.int_shape`` 传入普通 tuple；
    部分较新版本则可能直接传入 ``tf.TensorShape``。这里不能假设 shape
    一定提供 ``as_list()``。
    """
    shape_list = shape.as_list() if hasattr(shape, "as_list") else list(shape)
    dim = shape_list[axis]
    # 兼容 TF1 中可能出现的 ``tensor_shape.Dimension``。
    if hasattr(dim, "value"):
        dim = dim.value
    if dim is None:
        raise ValueError(
            "{} axis {} must be statically known, got {}".format(
                tensor_name, axis, shape
            )
        )
    return int(dim)


def _as_single_query(query):
    """将 `[B,D]` 统一转换为单 query 形式 `[B,1,D]`。"""
    rank = len(query.shape.as_list())
    if rank == 2:
        return tf.expand_dims(query, axis=1)
    if rank == 3:
        query_len = query.shape.as_list()[1]
        if query_len not in (None, 1):
            raise ValueError(
                "Candidate attention expects one query token, got query_len={}".format(
                    query_len
                )
            )
        return query
    raise ValueError("query rank must be 2 or 3, got rank={}".format(rank))



class RMSNorm(Layer):
    """标准 RMSNorm，只学习逐通道缩放参数 gamma。"""

    def __init__(self, name, epsilon=1.0e-6, **kwargs):
        super(RMSNorm, self).__init__(name=name, **kwargs)
        self.epsilon = epsilon
        self.gamma = None

    def build(self, input_shape):
        hidden_dim = _require_static_dim(input_shape, -1, "RMSNorm input")
        self.gamma = self.add_weight(
            name="gamma",
            initial_value=initializers.Ones()([hidden_dim]),
        )
        self._snapshot_for_serving(self.gamma, "gamma")

    def call(self, inputs):
        input_fp32 = tf.cast(inputs, tf.float32)
        inv_rms = tf.math.rsqrt(
            tf.reduce_mean(tf.square(input_fp32), axis=-1, keepdims=True)
            + self.epsilon
        )
        output = input_fp32 * inv_rms
        output = output * tf.cast(self.gamma, output.dtype)
        return tf.cast(output, inputs.dtype)



class GatedAttentionUnitBlock(Layer):
    """单层 Gated Attention Unit。

    `query_tokens=0` 表示对完整序列做 self-attention，并使用残差连接；
    `query_tokens=1` 表示只让首个候选 token 查询完整序列，不使用残差。
    """

    def __init__(
        self,
        name,
        d_model,
        out_dim,
        max_seq_len,
        expansion_factor=2.0,
        qk_dim=None,
        query_tokens=0,
        dropout=0.0,
        pre_norm=True,
        enable_adaptive_temperature=True,
        kernel_initializer=None,
        **kwargs
    ):
        super(GatedAttentionUnitBlock, self).__init__(name=name, **kwargs)
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.max_seq_len = int(max_seq_len)
        self.hidden_dim = int(expansion_factor * self.d_model)
        self.qk_dim = (
            int(qk_dim) if qk_dim is not None else max(1, self.d_model // 2)
        )
        self.query_tokens = int(query_tokens)
        self.dropout = float(dropout)
        self.pre_norm = pre_norm
        self.enable_adaptive_temperature = enable_adaptive_temperature
        self.kernel_initializer = (
            kernel_initializer
            if kernel_initializer is not None
            else initializers.GlorotNormal(mode="fan_in")
        )

        if self.query_tokens not in (0, 1):
            raise ValueError("query_tokens must be 0 or 1")
        if self.query_tokens == 0 and self.out_dim != self.d_model:
            raise ValueError("Self-attention GAU requires out_dim == d_model for residual")

        self.norm = None
        self.fused_dense = None
        self.query_gate_dense = None
        self.key_value_dense = None
        self.output_dense = None
        self.temperature = None
        self.position_bias = None

    def build(self, input_shape, attention_mask_shape):
        del input_shape, attention_mask_shape
        self.norm = RMSNorm(name="rms_norm")

        if self.query_tokens == 0:
            self.fused_dense = Dense(
                self.qk_dim * 2 + self.hidden_dim * 2,
                name="qkvg_dense",
                kernel_initializer=self.kernel_initializer,
            )
            position_shape = [1, self.max_seq_len, self.max_seq_len]
        else:
            self.query_gate_dense = Dense(
                self.qk_dim + self.hidden_dim,
                name="query_gate_dense",
                kernel_initializer=self.kernel_initializer,
            )
            self.key_value_dense = Dense(
                self.qk_dim + self.hidden_dim,
                name="key_value_dense",
                kernel_initializer=self.kernel_initializer,
            )
            position_shape = [1, 1, self.max_seq_len]

        self.output_dense = Dense(
            self.out_dim,
            name="output_dense",
            kernel_initializer=self.kernel_initializer,
        )
        self.position_bias = self.add_weight(
            name="position_bias",
            initial_value=initializers.RandomNormal()(position_shape),
        )
        self._snapshot_for_serving(self.position_bias, "position_bias")

        if self.enable_adaptive_temperature:
            self.temperature = self.add_weight(
                name="temperature",
                initial_value=initializers.Ones()([1]),
            )
            self._snapshot_for_serving(self.temperature, "temperature")

    def _masked_softmax(self, logits, attention_mask):
        mask = tf.cast(
            tf.greater(attention_mask, tf.zeros_like(attention_mask)),
            logits.dtype,
        )
        masked_logits = logits + (1.0 - mask) * tf.cast(-10000.0, logits.dtype)
        weights = tf.nn.softmax(masked_logits, axis=-1)

        # softmax 后再次置零并归一化，保证全 mask 行严格输出0。
        weights = weights * mask
        normalizer = tf.reduce_sum(weights, axis=-1, keepdims=True)
        weights = weights / tf.maximum(
            normalizer, tf.cast(1.0e-8, normalizer.dtype)
        )
        return weights

    def call(self, inputs, attention_mask):
        residual = (
            inputs
            if self.query_tokens == 0
            else inputs[:, : self.query_tokens, :]
        )
        normalized = self.norm(inputs) if self.pre_norm else inputs

        if self.query_tokens == 0:
            qkvg = self.fused_dense(normalized)
            query, key, value, gate = tf.split(
                qkvg,
                [self.qk_dim, self.qk_dim, self.hidden_dim, self.hidden_dim],
                axis=-1,
            )
        else:
            query_input = normalized[:, : self.query_tokens, :]
            query_gate = self.query_gate_dense(query_input)
            query, gate = tf.split(
                query_gate, [self.qk_dim, self.hidden_dim], axis=-1
            )
            key_value = self.key_value_dense(normalized)
            key, value = tf.split(
                key_value, [self.qk_dim, self.hidden_dim], axis=-1
            )
        
        value = Swish()(value)
        gate = Swish()(gate)

        scale = tf.cast(tf.math.sqrt(float(self.qk_dim)), query.dtype)
        logits = tf.matmul(query / scale, key, transpose_b=True) 
        logits = logits + tf.cast(self.position_bias, logits.dtype)

        if self.enable_adaptive_temperature:
            # 防止无约束温度训练到0或负数，造成除零或注意力方向翻转。
            temperature = tf.maximum(
                tf.cast(self.temperature, logits.dtype),
                tf.cast(1.0e-4, logits.dtype),
            )
            logits = logits / temperature

        logits = tf.clip_by_value(logits, -100.0, 100.0)
        weights = self._masked_softmax(logits, attention_mask)
        if self.dropout > 0.0 and S.is_training():
            weights = tf.nn.dropout(weights, rate=self.dropout)

        output = tf.matmul(weights, value)
        output = output * gate
        output = self.output_dense(output)
        if self.dropout > 0.0 and S.is_training():
            output = tf.nn.dropout(output, rate=self.dropout)

        if self.query_tokens == 0:
            output = output + residual
        if not self.pre_norm:
            output = self.norm(output)
        return output


class CandidateGAU(Layer):
    """候选 token 与历史序列的多层 GAU 编码器。

    默认使用与 V507 相同的两层结构：
      1. 第一层在 `[candidate; sequence]` 上做完整 GAU self-attention；
      2. 最后一层仅保留 candidate 作为 query，读取整个增强序列；
      3. 返回 `[B, output_dim]`，可直接作为 RankMixer 的序列 token。
    """

    def __init__(
        self,
        name,
        num_layers=2,
        output_dim=512,
        expansion_factor=2.0,
        qk_dim=None,
        dropout=0.0,
        pre_norm=True,
        enable_adaptive_temperature=True,
        kernel_initializer=None,
        **kwargs
    ):
        super(CandidateGAU, self).__init__(name=name, **kwargs)
        self.num_layers = int(num_layers)
        self.output_dim = int(output_dim)
        self.expansion_factor = float(expansion_factor)
        self.qk_dim = qk_dim
        self.dropout = float(dropout)
        self.pre_norm = pre_norm
        self.enable_adaptive_temperature = enable_adaptive_temperature
        self.kernel_initializer = (
            kernel_initializer
            if kernel_initializer is not None
            else initializers.GlorotNormal(mode="fan_in")
        )
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.sequence_dim = None
        self.sequence_len = None
        self.query_projection = None
        self.blocks = []

    def build(self, query_shape, sequence_shape, mask_shape):
        del query_shape, mask_shape
        self.sequence_len = _require_static_dim(sequence_shape, 1, "CandidateGAU sequence")
        self.sequence_dim = _require_static_dim(sequence_shape, 2, "CandidateGAU sequence")
        max_seq_len = self.sequence_len + 1

        self.query_projection = Dense(
            self.sequence_dim,
            name="query_projection",
            kernel_initializer=self.kernel_initializer,
        )
        self.blocks = []
        for index in range(self.num_layers):
            is_last = index == self.num_layers - 1
            block = GatedAttentionUnitBlock(
                name="block_{}".format(index),
                d_model=self.sequence_dim,
                out_dim=self.output_dim if is_last else self.sequence_dim,
                max_seq_len=max_seq_len,
                expansion_factor=self.expansion_factor,
                qk_dim=self.qk_dim,
                query_tokens=1 if is_last else 0,
                dropout=self.dropout,
                pre_norm=self.pre_norm,
                enable_adaptive_temperature=self.enable_adaptive_temperature,
                kernel_initializer=self.kernel_initializer,
            )
            self.blocks.append(block)

    def call(self, query, sequence, sequence_mask):
        query = _as_single_query(query)
        query = self.query_projection(query)  # [B,1,D_s]

        valid_sequence = tf.cast(
            tf.greater(sequence_mask, tf.zeros_like(sequence_mask)),
            sequence.dtype,
        )
        query_mask = tf.ones_like(valid_sequence[:, :1])
        valid_with_query = tf.concat([query_mask, valid_sequence], axis=1)  # [B,T+1]

        row_mask = tf.expand_dims(valid_with_query, axis=2)
        column_mask = tf.expand_dims(valid_with_query, axis=1)
        full_attention_mask = row_mask * column_mask
        query_attention_mask = tf.expand_dims(query_mask, axis=2) * column_mask

        encoded = tf.concat([query, sequence], axis=1)
        for index, block in enumerate(self.blocks):
            is_last = index == self.num_layers - 1
            encoded = block(
                encoded,
                query_attention_mask if is_last else full_attention_mask,
            )

        # 最后一层只输出候选 token：[B,1,D_out] -> [B,D_out]。
        return tf.squeeze(encoded, axis=1)

# 调用
gau = CandidateGAU(
    name="gau_{}".format("grp_name"),
    num_layers=2,
    output_dim=512,
    expansion_factor=2.0,
    pre_norm=True,
)
token_vec = gau(
    query_token,        # [B,540] 或 [B,1,540]
    seq_vec,            # [B, L, D]
    seq_mask,           # [B, L]
)  