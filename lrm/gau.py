# -*- coding: utf-8 -*-
"""纯 TensorFlow 实现的候选感知 Gated Attention Unit。

该实现参考 ``V667/models/sequence_attention.py`` 中的 ``CandidateGAU``，
但不依赖 Sail。目标运行环境为 TensorFlow 1.15，同时也使用
``tf.keras.layers.Layer`` 保持标准的 TensorFlow Layer 语义。

输入约定：
    query:
        ``[B, D_q]`` 或 ``[B, 1, D_q]``，表示当前候选。
    sequence:
        ``[B, L, D]``，表示历史行为序列。``L`` 和 ``D`` 必须在建图时已知。
    sequence_mask:
        ``[B, L]``，大于 0 的位置有效，其余位置无效。

调用示例：
    gau = CandidateGAU(
        num_layers=2,
        output_dim=512,
        name="candidate_gau",
    )
    output = gau([query, sequence, sequence_mask], training=True)

输出：
    ``[B, output_dim]``。
"""

from __future__ import absolute_import, division, print_function

import tensorflow as tf


def _static_dim(shape, axis, tensor_name):
    """读取静态维度；位置偏置参数要求序列长度在建图期可知。"""
    shape = tf.TensorShape(shape)
    dim = shape.as_list()[axis]
    if dim is None:
        raise ValueError(
            "{} axis {} must be statically known, got {}".format(
                tensor_name, axis, shape
            )
        )
    return int(dim)


def _as_single_query(query):
    """将候选统一转换为 ``[B, 1, D_q]``。"""
    rank = query.shape.ndims
    if rank == 2:
        return tf.expand_dims(query, axis=1)
    if rank == 3:
        query_len = query.shape.as_list()[1]
        if query_len not in (None, 1):
            raise ValueError(
                "CandidateGAU expects one query token, got query_len={}".format(
                    query_len
                )
            )
        return query
    raise ValueError("query rank must be 2 or 3, got rank={}".format(rank))


def _swish(inputs):
    """使用基础 TensorFlow 算子实现 Swish，避免依赖 Sail 激活层。"""
    return inputs * tf.nn.sigmoid(inputs)


class RMSNorm(tf.keras.layers.Layer):
    """RMSNorm：仅按最后一维学习缩放参数 gamma，不减均值。"""

    def __init__(self, epsilon=1.0e-6, **kwargs):
        super(RMSNorm, self).__init__(**kwargs)
        self.epsilon = float(epsilon)
        self.gamma = None

    def build(self, input_shape):
        hidden_dim = _static_dim(input_shape, -1, "RMSNorm input")
        self.gamma = self.add_weight(
            name="gamma",
            shape=[hidden_dim],
            initializer=tf.ones_initializer(),
            trainable=True,
        )
        super(RMSNorm, self).build(input_shape)

    def call(self, inputs):
        # 归一化统计始终在 float32 中计算，避免低精度平方和开方不稳定。
        input_fp32 = tf.cast(inputs, tf.float32)
        inv_rms = tf.math.rsqrt(
            tf.reduce_mean(
                tf.square(input_fp32),
                axis=-1,
                keepdims=True,
            )
            + self.epsilon
        )
        output = input_fp32 * inv_rms
        output = output * tf.cast(self.gamma, output.dtype)
        return tf.cast(output, inputs.dtype)

    def get_config(self):
        config = super(RMSNorm, self).get_config()
        config.update({"epsilon": self.epsilon})
        return config


class GatedAttentionUnitBlock(tf.keras.layers.Layer):
    """单层 Gated Attention Unit。

    ``query_tokens=0``：
        对全部 token 做 self-attention，输出 ``[B, N, D]`` 并加残差。

    ``query_tokens=1``：
        仅让首个候选 token 产生 Query 和 Gate，全部 token 产生 Key 和
        Value；输出 ``[B, 1, out_dim]``，不加残差。
    """

    def __init__(
        self,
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
        super(GatedAttentionUnitBlock, self).__init__(**kwargs)
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.max_seq_len = int(max_seq_len)
        self.expansion_factor = float(expansion_factor)
        self.hidden_dim = int(self.expansion_factor * self.d_model)
        self.qk_dim = (
            int(qk_dim) if qk_dim is not None else max(1, self.d_model // 2)
        )
        self.query_tokens = int(query_tokens)
        self.dropout = float(dropout)
        self.pre_norm = bool(pre_norm)
        self.enable_adaptive_temperature = bool(
            enable_adaptive_temperature
        )
        self.kernel_initializer = (
            tf.keras.initializers.get(kernel_initializer)
            if kernel_initializer is not None
            else tf.keras.initializers.VarianceScaling(
                scale=1.0,
                mode="fan_in",
                distribution="normal",
            )
        )

        if self.query_tokens not in (0, 1):
            raise ValueError("query_tokens must be 0 or 1")
        if self.query_tokens == 0 and self.out_dim != self.d_model:
            raise ValueError(
                "Self-attention GAU requires out_dim == d_model for residual"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.norm = RMSNorm(name="rms_norm")
        self.fused_dense = None
        self.query_gate_dense = None
        self.key_value_dense = None
        self.output_dense = None
        self.attention_dropout = tf.keras.layers.Dropout(self.dropout)
        self.output_dropout = tf.keras.layers.Dropout(self.dropout)
        self.temperature = None
        self.position_bias = None

    def build(self, input_shape):
        token_shape, mask_shape = input_shape
        token_len = _static_dim(token_shape, 1, "GAU token input")
        token_dim = _static_dim(token_shape, 2, "GAU token input")
        if token_len != self.max_seq_len:
            raise ValueError(
                "GAU token length {} does not match max_seq_len {}".format(
                    token_len, self.max_seq_len
                )
            )
        if token_dim != self.d_model:
            raise ValueError(
                "GAU input dim {} does not match d_model {}".format(
                    token_dim, self.d_model
                )
            )

        expected_query_len = (
            self.max_seq_len if self.query_tokens == 0 else self.query_tokens
        )
        mask_dims = tf.TensorShape(mask_shape).as_list()
        if len(mask_dims) != 3:
            raise ValueError(
                "attention_mask rank must be 3, got {}".format(mask_shape)
            )
        if mask_dims[1] not in (None, expected_query_len):
            raise ValueError(
                "attention_mask query length must be {}, got {}".format(
                    expected_query_len, mask_dims[1]
                )
            )
        if mask_dims[2] not in (None, self.max_seq_len):
            raise ValueError(
                "attention_mask key length must be {}, got {}".format(
                    self.max_seq_len, mask_dims[2]
                )
            )

        if self.query_tokens == 0:
            # 一次投影同时生成 Q、K、V、G：
            # [B,N,D] -> [B,N,2*d_k+2*d_h]。
            self.fused_dense = tf.keras.layers.Dense(
                self.qk_dim * 2 + self.hidden_dim * 2,
                kernel_initializer=self.kernel_initializer,
                name="qkvg_dense",
            )
            position_shape = [1, self.max_seq_len, self.max_seq_len]
        else:
            # Query/Gate 只来自候选首 token，Key/Value 来自完整序列。
            self.query_gate_dense = tf.keras.layers.Dense(
                self.qk_dim + self.hidden_dim,
                kernel_initializer=self.kernel_initializer,
                name="query_gate_dense",
            )
            self.key_value_dense = tf.keras.layers.Dense(
                self.qk_dim + self.hidden_dim,
                kernel_initializer=self.kernel_initializer,
                name="key_value_dense",
            )
            position_shape = [1, 1, self.max_seq_len]

        self.output_dense = tf.keras.layers.Dense(
            self.out_dim,
            kernel_initializer=self.kernel_initializer,
            name="output_dense",
        )
        self.position_bias = self.add_weight(
            name="position_bias",
            shape=position_shape,
            initializer=tf.random_normal_initializer(),
            trainable=True,
        )
        if self.enable_adaptive_temperature:
            self.temperature = self.add_weight(
                name="temperature",
                shape=[1],
                initializer=tf.ones_initializer(),
                trainable=True,
            )
        super(GatedAttentionUnitBlock, self).build(input_shape)

    @staticmethod
    def _masked_softmax(logits, attention_mask):
        """计算严格 mask 的 softmax。

        softmax 前加大负数只能压低无效位置；当整行均无效时，softmax 仍会
        产生均匀分布。因此 softmax 后必须再次乘 mask 并重新归一化，才能
        保证全无效行的注意力权重严格为 0。
        """
        mask = tf.cast(
            tf.greater(attention_mask, tf.zeros_like(attention_mask)),
            logits.dtype,
        )
        masked_logits = logits + (1.0 - mask) * tf.cast(
            -10000.0, logits.dtype
        )
        weights = tf.nn.softmax(masked_logits, axis=-1)
        weights = weights * mask
        normalizer = tf.reduce_sum(weights, axis=-1, keepdims=True)
        return weights / tf.maximum(
            normalizer,
            tf.cast(1.0e-8, normalizer.dtype),
        )

    def call(self, inputs, training=None):
        tokens, attention_mask = inputs
        residual = (
            tokens
            if self.query_tokens == 0
            else tokens[:, : self.query_tokens, :]
        )
        normalized = self.norm(tokens) if self.pre_norm else tokens

        if self.query_tokens == 0:
            qkvg = self.fused_dense(normalized)
            query, key, value, gate = tf.split(
                qkvg,
                [
                    self.qk_dim,
                    self.qk_dim,
                    self.hidden_dim,
                    self.hidden_dim,
                ],
                axis=-1,
            )
        else:
            query_input = normalized[:, : self.query_tokens, :]
            query_gate = self.query_gate_dense(query_input)
            query, gate = tf.split(
                query_gate,
                [self.qk_dim, self.hidden_dim],
                axis=-1,
            )
            key_value = self.key_value_dense(normalized)
            key, value = tf.split(
                key_value,
                [self.qk_dim, self.hidden_dim],
                axis=-1,
            )

        value = _swish(value)
        gate = _swish(gate)

        # QK^T / sqrt(d_k)：[B,Q,d_k] x [B,N,d_k] -> [B,Q,N]。
        scale = tf.cast(tf.math.sqrt(float(self.qk_dim)), query.dtype)
        logits = tf.matmul(query / scale, key, transpose_b=True)
        logits = logits + tf.cast(self.position_bias, logits.dtype)

        if self.enable_adaptive_temperature:
            # 下限避免温度训练到 0 或负数后造成除零或注意力方向翻转。
            temperature = tf.maximum(
                tf.cast(self.temperature, logits.dtype),
                tf.cast(1.0e-4, logits.dtype),
            )
            logits = logits / temperature

        logits = tf.clip_by_value(logits, -100.0, 100.0)
        weights = self._masked_softmax(logits, attention_mask)
        weights = self.attention_dropout(weights, training=training)

        # [B,Q,N] x [B,N,d_h] -> [B,Q,d_h]，再与候选门控逐元素相乘。
        output = tf.matmul(weights, value)
        output = output * gate
        output = self.output_dense(output)
        output = self.output_dropout(output, training=training)

        if self.query_tokens == 0:
            output = output + residual
        if not self.pre_norm:
            output = self.norm(output)
        return output

    def get_config(self):
        config = super(GatedAttentionUnitBlock, self).get_config()
        config.update(
            {
                "d_model": self.d_model,
                "out_dim": self.out_dim,
                "max_seq_len": self.max_seq_len,
                "expansion_factor": self.expansion_factor,
                "qk_dim": self.qk_dim,
                "query_tokens": self.query_tokens,
                "dropout": self.dropout,
                "pre_norm": self.pre_norm,
                "enable_adaptive_temperature": (
                    self.enable_adaptive_temperature
                ),
                "kernel_initializer": tf.keras.initializers.serialize(
                    self.kernel_initializer
                ),
            }
        )
        return config


class CandidateGAU(tf.keras.layers.Layer):
    """候选 token 与历史序列的多层 GAU 编码器。

    默认两层路径：
      1. 将投影后的候选放在历史序列首位，形成 ``[B, L+1, D]``；
      2. Block 0 对候选和历史做完整 self-GAU，并保留残差；
      3. Block 1 仅让候选查询完整增强序列，不使用残差；
      4. 去掉长度为 1 的 query 维，返回 ``[B, output_dim]``。

    ``sequence_mask`` 只描述历史 token。候选 token 始终有效。
    """

    def __init__(
        self,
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
        super(CandidateGAU, self).__init__(**kwargs)
        self.num_layers = int(num_layers)
        self.output_dim = int(output_dim)
        self.expansion_factor = float(expansion_factor)
        self.qk_dim = int(qk_dim) if qk_dim is not None else None
        self.dropout = float(dropout)
        self.pre_norm = bool(pre_norm)
        self.enable_adaptive_temperature = bool(
            enable_adaptive_temperature
        )
        self.kernel_initializer = (
            tf.keras.initializers.get(kernel_initializer)
            if kernel_initializer is not None
            else tf.keras.initializers.VarianceScaling(
                scale=1.0,
                mode="fan_in",
                distribution="normal",
            )
        )
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.sequence_len = None
        self.sequence_dim = None
        self.query_projection = None
        self.blocks = []

    def build(self, input_shape):
        if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 3:
            raise ValueError(
                "CandidateGAU expects [query, sequence, sequence_mask]"
            )
        query_shape, sequence_shape, mask_shape = input_shape
        query_rank = tf.TensorShape(query_shape).ndims
        sequence_rank = tf.TensorShape(sequence_shape).ndims
        mask_rank = tf.TensorShape(mask_shape).ndims
        if query_rank not in (2, 3):
            raise ValueError("query rank must be 2 or 3")
        if sequence_rank != 3:
            raise ValueError("sequence rank must be 3")
        if mask_rank != 2:
            raise ValueError("sequence_mask rank must be 2")

        self.sequence_len = _static_dim(
            sequence_shape, 1, "CandidateGAU sequence"
        )
        self.sequence_dim = _static_dim(
            sequence_shape, 2, "CandidateGAU sequence"
        )
        mask_len = _static_dim(
            mask_shape, 1, "CandidateGAU sequence_mask"
        )
        if mask_len != self.sequence_len:
            raise ValueError(
                "sequence_mask length {} does not match sequence length {}".format(
                    mask_len, self.sequence_len
                )
            )

        self.query_projection = tf.keras.layers.Dense(
            self.sequence_dim,
            kernel_initializer=self.kernel_initializer,
            name="query_projection",
        )

        max_seq_len = self.sequence_len + 1
        self.blocks = []
        for index in range(self.num_layers):
            is_last = index == self.num_layers - 1
            self.blocks.append(
                GatedAttentionUnitBlock(
                    d_model=self.sequence_dim,
                    out_dim=self.output_dim if is_last else self.sequence_dim,
                    max_seq_len=max_seq_len,
                    expansion_factor=self.expansion_factor,
                    qk_dim=self.qk_dim,
                    query_tokens=1 if is_last else 0,
                    dropout=self.dropout,
                    pre_norm=self.pre_norm,
                    enable_adaptive_temperature=(
                        self.enable_adaptive_temperature
                    ),
                    kernel_initializer=self.kernel_initializer,
                    name="block_{}".format(index),
                )
            )
        super(CandidateGAU, self).build(input_shape)

    def call(self, inputs, training=None):
        query, sequence, sequence_mask = inputs
        query = _as_single_query(query)
        query = self.query_projection(query)  # [B,1,D_q] -> [B,1,D]

        valid_sequence = tf.cast(
            tf.greater(sequence_mask, tf.zeros_like(sequence_mask)),
            sequence.dtype,
        )
        query_mask = tf.ones_like(valid_sequence[:, :1])
        valid_with_query = tf.concat(
            [query_mask, valid_sequence],
            axis=1,
        )  # [B,L+1]

        # 非最终层做完整 self-attention，只有行、列都有效时 mask 才为 1。
        row_mask = tf.expand_dims(valid_with_query, axis=2)       # [B,N,1]
        column_mask = tf.expand_dims(valid_with_query, axis=1)    # [B,1,N]
        full_attention_mask = row_mask * column_mask              # [B,N,N]

        # 最终层只有候选这一行作为 Query，候选自身和有效历史可作为 K/V。
        query_attention_mask = (
            tf.expand_dims(query_mask, axis=2) * column_mask
        )  # [B,1,N]

        encoded = tf.concat([query, sequence], axis=1)  # [B,L+1,D]
        for index, block in enumerate(self.blocks):
            is_last = index == self.num_layers - 1
            encoded = block(
                [
                    encoded,
                    (
                        query_attention_mask
                        if is_last
                        else full_attention_mask
                    ),
                ],
                training=training,
            )

        # 最终 query-only Block 输出 [B,1,output_dim]。
        return tf.squeeze(encoded, axis=1)

    def get_config(self):
        config = super(CandidateGAU, self).get_config()
        config.update(
            {
                "num_layers": self.num_layers,
                "output_dim": self.output_dim,
                "expansion_factor": self.expansion_factor,
                "qk_dim": self.qk_dim,
                "dropout": self.dropout,
                "pre_norm": self.pre_norm,
                "enable_adaptive_temperature": (
                    self.enable_adaptive_temperature
                ),
                "kernel_initializer": tf.keras.initializers.serialize(
                    self.kernel_initializer
                ),
            }
        )
        return config


def build_example_graph():
    """构造一组示例输入，并调用 CandidateGAU。

    该函数只展示建图方式，不会自动创建 Session 或执行前向计算。

    Returns:
        sequence_emb: [B, T, D]，历史序列 embedding。
        query_emb: [B, 1, D]，当前候选 embedding。
        sequence_mask: [B, T]，历史序列有效位置 mask。
        candidate_output: [B, output_dim]，CandidateGAU 输出。
    """
    batch_size = 4
    sequence_length = 20
    embedding_dim = 128
    output_dim = 512

    # 历史序列 embedding：[B, T, D]。
    sequence_emb = tf.random_normal(
        shape=[batch_size, sequence_length, embedding_dim],
        mean=0.0,
        stddev=1.0,
        dtype=tf.float32,
        name="example_sequence_emb",
    )

    # 当前候选 query：[B, 1, D]。
    query_emb = tf.random_normal(
        shape=[batch_size, 1, embedding_dim],
        mean=0.0,
        stddev=1.0,
        dtype=tf.float32,
        name="example_query_emb",
    )

    # 示例中所有历史位置都有效；真实业务中无效位置应填 0。
    sequence_mask = tf.ones(
        shape=[batch_size, sequence_length],
        dtype=tf.float32,
        name="example_sequence_mask",
    )

    candidate_gau = CandidateGAU(
        num_layers=2,
        output_dim=output_dim,
        expansion_factor=2.0,
        dropout=0.0,
        pre_norm=True,
        enable_adaptive_temperature=True,
        name="example_candidate_gau",
    )

    # 标准 Keras Layer 三输入调用方式：
    #   query_emb      [B,1,D]
    #   sequence_emb   [B,T,D]
    #   sequence_mask  [B,T]
    #              ->  [B,output_dim]
    candidate_output = candidate_gau(
        [query_emb, sequence_emb, sequence_mask],
        training=False,
    )

    return sequence_emb, query_emb, sequence_mask, candidate_output
