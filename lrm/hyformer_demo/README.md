# HyFormer 论文分析与短视频推荐 PyTorch 实现

本项目分析论文 **HyFormer: Revisiting the Roles of Sequence Modeling and
Feature Interaction in CTR Prediction**，并将论文结构映射成一个可运行的
短视频推荐二分类示例。[论文 PDF](https://arxiv.org/pdf/2601.12681v2)、
[arXiv HTML](https://arxiv.org/html/2601.12681v2)。

> 本项目使用教学用合成曝光日志，只用于验证特征处理、张量形状、模型前向
> 和训练闭环。论文使用的是未公开的工业数据、特征字典和训练系统，因此本
> 项目不是论文离线 AUC 或线上收益的数值复现。

## 1. 论文要解决的问题

传统工业大推荐模型常采用两阶段结构：

1. 长序列模型先把用户历史压缩成少量向量；
2. RankMixer、Transformer 或 DCN 类模块再将压缩结果与 user、item、
   context 等非序列特征融合。

该结构的问题是序列压缩发生得太早。候选 item、用户画像和场景上下文无法
逐层影响“应该从历史中读取什么”，而序列信息与非序列信息通常只在模型后段
发生浅层交互。

HyFormer 将这两步改成一个重复堆叠的交替过程：

$$
\text{Query Decoding}
\rightarrow
\text{Query Boosting}
\rightarrow
\text{Query Decoding}
\rightarrow \cdots
$$

- **Query Decoding**：Global Token 作为 query，从长行为序列的 K/V 中读取
  与当前用户、候选和上下文相关的信息。
- **Query Boosting**：将已吸收序列信息的 Global Token 与非序列 token
  做 MLP-Mixer 式交互，生成语义更强的下一层 query。
- **多序列独立建模**：不同序列分别编码和解码，随后只在 Global Token
  层面交互，避免强行对齐不同序列的特征空间。

论文在 70 天、30 亿样本的抖音搜索 CTR 数据上使用三类序列：最长 3000
的长期搜索点击序列、Top-50 搜索序列和 Top-50 Feed 序列。论文实验中的
Mixer 固定为 16 个输入 token，即 13 个非序列 token 和 3 个序列 Global
Token。[实验设置](https://arxiv.org/html/2601.12681v2#S4.SS1)。

## 2. 输入与目标

论文将一个样本写为 $(S,u,v,y)$：

- $S=[i_1,\ldots,i_K]$：用户行为序列；
- $u$：用户画像、上下文和交叉特征等非序列描述；
- $v$：候选 item；
- $y\in\{0,1\}$：是否发生目标行为。

模型输出：

$$
\hat y=f_\theta(S,u,v)=P(y=1\mid S,u,v)
$$

训练使用标准二元交叉熵：

$$
\mathcal L =
-\frac{1}{|\mathcal D|}
\sum_{(S,u,v,y)\in\mathcal D}
\left[
y\log\hat y + (1-y)\log(1-\hat y)
\right].
$$

代码使用 `BCEWithLogitsLoss`，直接接收未经过 sigmoid 的 logit，从而获得
更稳定的数值计算。

## 3. 特征处理

### 3.1 非序列特征

论文支持语义分组和自动切分两种 tokenization，并在其工业配置中采用语义
分组。本实现构造 13 个语义 token：

| 序号 | 维度 | 原始特征 | 处理方式 |
|---:|---|---|---|
| 1 | User | `user_id` | ID Embedding |
| 2 | User | `age_bucket` | Bucket Embedding |
| 3 | User | `gender` | Category Embedding |
| 4 | User | `activity_level` | Bucket Embedding |
| 5 | Item | `item_id` | ID Embedding |
| 6 | Item | `category_id` | Category Embedding |
| 7 | Item | `author_id` | ID Embedding |
| 8 | Item | `duration_bucket` | Bucket Embedding |
| 9 | Context | `hour` | Hour Embedding |
| 10 | Context | `device` | Category Embedding |
| 11 | Context | `network` | Category Embedding |
| 12 | Cross | `category_match` | Binary Embedding |
| 13 | Dense | 用户平均观看率、候选质量、视频新鲜度 | Linear + LN + SiLU |

12 个离散向量与 1 个连续统计向量均被转换为 $D$ 维 token，得到：

$$
F_{\mathrm{NS}}\in\mathbb R^{B\times13\times D}.
$$

### 3.2 序列特征

短视频示例使用三条语义不同的序列：

| 序列 | 业务含义 | 最大长度 |
|---|---|---:|
| `watch` | 用户观看过的视频 | 40 |
| `like` | 用户点赞过的视频 | 20 |
| `skip` | 用户快速跳过的视频 | 20 |

每个事件包含：

- 离散侧信息：`item_id`、`category_id`、`author_id`、`action_id`；
- 连续侧信息：`watch_ratio`、`time_gap`；
- 结构信息：序列类型 embedding 和位置 embedding；
- `mask`：区分真实事件与 padding。

事件 token 采用 embedding 求和：

$$
e_t =
e_{\mathrm{item}}+
e_{\mathrm{category}}+
e_{\mathrm{author}}+
e_{\mathrm{action}}+
e_{\mathrm{position}}+
e_{\mathrm{seqtype}}+
W_d x_{\mathrm{dense}}.
$$

三条序列不会直接拼接。每条序列拥有独立的逐层编码器、mask 和 Global
Token，符合论文多序列建模中“序列内独立、query 层交互”的设计。

## 4. 模型建模过程

### 4.1 Query Generation

首先对每条序列做 masked mean pooling，再与 13 个非序列 token 展平后
拼接：

$$
\mathrm{GlobalInfo}=
\mathrm{Concat}
\left(
F_1,\ldots,F_{13},
\mathrm{MeanPool}(S_{\mathrm{watch}}),
\mathrm{MeanPool}(S_{\mathrm{like}}),
\mathrm{MeanPool}(S_{\mathrm{skip}})
\right).
$$

三个独立 MLP 分别生成三条序列的初始 Global Token：

$$
Q^{(0)}=
\left[
\mathrm{FFN}_{\mathrm{watch}}(\mathrm{GlobalInfo}),
\mathrm{FFN}_{\mathrm{like}}(\mathrm{GlobalInfo}),
\mathrm{FFN}_{\mathrm{skip}}(\mathrm{GlobalInfo})
\right]
\in\mathbb R^{B\times3\times D}.
$$

只有第 1 层从原始特征生成 query；更深层直接复用上一层增强后的 Global
Token。

### 4.2 Sequence K/V Encoding

论文给出三种序列编码器：

1. Full Transformer：表达能力最高，复杂度为 $O(L_S^2)$；
2. LONGER 风格：短序列向长序列做 cross-attention，复杂度降为
   $O(L_HL_S)$；
3. SwiGLU：不做 attention，适合延迟敏感场景。

本实现提供 `transformer` 和 `swiglu` 两种模式。默认使用小型 Full
Transformer，便于教学样本显式建模行为间依赖；`--sequence-encoder
swiglu` 可切换到论文的轻量模式。每个 HyFormer block 都会重新编码序列，
因此 K/V 随深度演化，而不是一次编码后被所有层静态复用。

### 4.3 Query Decoding

第 $l$ 层中，每条序列的 Global Token 只读取对应序列：

$$
\widehat Q_s^{(l)}
=
\mathrm{CrossAttn}
\left(
Q_s^{(l-1)},K_s^{(l)},V_s^{(l)}
\right),
\quad
s\in\{\mathrm{watch},\mathrm{like},\mathrm{skip}\}.
$$

以默认配置为例：

- query：`[B, 1, 64]`；
- sequence K/V：观看序列为 `[B, 40, 64]`；
- decoded query：`[B, 1, 64]`。

三个 decoded query 合并后为 `[B, 3, 64]`。

### 4.4 Query Boosting

将 3 个 decoded Global Token 与 13 个非序列 token 拼接：

$$
Q=
[\widehat Q_{\mathrm{watch}},
\widehat Q_{\mathrm{like}},
\widehat Q_{\mathrm{skip}},
F_1,\ldots,F_{13}]
\in\mathbb R^{B\times16\times D}.
$$

论文中的 Mixer 不是普通的“沿 token 维做一个 MLP”。它先把每个 token
切成 $T$ 个通道子空间：

$$
q_t=
[q_t^{(1)}\|\cdots\|q_t^{(T)}],
\qquad
q_t^{(h)}\in\mathbb R^{D/T}.
$$

再按相同子空间索引收集所有 token：

$$
\tilde q_h=
\mathrm{Concat}
\left(
q_1^{(h)},q_2^{(h)},\ldots,q_T^{(h)}
\right)
\in\mathbb R^D.
$$

因此必须满足 $D\bmod T=0$。项目默认 $T=16,D=64$，每个子空间宽度为
4。代码中的核心重排为：

```python
# [B, source_token, subspace, channel]
partitioned = tokens.reshape(B, T, T, D // T)

# [B, subspace, source_token, channel] -> [B, T, D]
mixed = partitioned.permute(0, 2, 1, 3).reshape(B, T, D)
```

随后每个输出 token 使用独立 FFN，并通过残差得到：

$$
Q_{\mathrm{boost}}=
Q+\mathrm{PerTokenFFN}(\widehat Q).
$$

Mixer 输出再次拆成前 3 个 Global Token 和后 13 个非序列 token，送入
下一层。这个“拆分后再进入下一 block”的处理来自论文多序列结构图。

### 4.5 Prediction

最后一层的 16 个 token 被展平后送入 MLP：

$$
\mathrm{logit}=
\mathrm{MLP}
\left(
\mathrm{Flatten}
[
Q_{\mathrm{global}}^{(L)};
F_{\mathrm{NS}}^{(L)}
]
\right).
$$

## 5. 张量流

默认 `B=128, D=64, T=16`：

| 阶段 | 张量形状 |
|---|---|
| 13 个非序列 token | `[B, 13, 64]` |
| watch / like / skip 序列 | `[B, 40/20/20, 64]` |
| Query Generation 输出 | `[B, 3, 64]` |
| 每条序列 Query Decoding | `[B, 1, 64]` |
| 三条序列 decoded query | `[B, 3, 64]` |
| Query Boosting 输入/输出 | `[B, 16, 64]` |
| 下一层 Global / NS | `[B, 3, 64]` / `[B, 13, 64]` |
| Predictor 输入 | `[B, 1024]` |
| CTR logit | `[B]` |

## 6. 合成样本的标签机制

标签不是独立随机数。隐藏打分函数联合使用：

- 用户对候选类目的潜在偏好；
- item 与 author 的潜在质量；
- 候选类目在点赞历史中的占比；
- 候选类目在跳过历史中的占比；
- 用户最偏好类目与候选类目的交叉；
- 平均观看率、视频新鲜度、小时和网络环境。

再从该隐藏概率进行 Bernoulli 采样。模型看不到隐藏偏好矩阵，只能通过输入
特征与行为序列学习规律。这使示例既可重复，又能验证各特征路径是否接通。

## 7. 代码结构

```text
.
├── hyformer/
│   ├── config.py       # 特征词表、序列长度和模型超参数
│   ├── data.py         # 合成短视频样本与 batch collate
│   └── model.py        # Tokenizer、Query Decoding/Boosting、HyFormer
├── tests/
│   └── test_model.py   # 维度、反向传播和 Mixer 重排测试
├── train.py            # 训练、验证 AUC 与累计耗时日志
└── requirements.txt
```

## 8. 运行方式

当前环境已有 PyTorch 时：

```bash
python3 -m pytest -q
python3 train.py --num-samples 4096 --epochs 3 --batch-size 128
```

切换轻量 SwiGLU 序列编码器：

```bash
python3 train.py \
  --sequence-encoder swiglu \
  --num-samples 4096 \
  --epochs 3
```

训练日志包含每轮耗时和累计耗时：

```text
epoch=02 train_loss=... val_loss=... val_auc=...
epoch_elapsed=...s total_elapsed=...s
```

## 9. 已验证结果

本机 CPU 使用 1024 条合成样本、2 个 block、2 个 epoch 的冒烟训练结果：

| Epoch | Train loss | Validation loss | Validation AUC |
|---:|---:|---:|---:|
| 1 | 0.6943 | 0.5717 | 0.6550 |
| 2 | 0.5752 | 0.5845 | 0.6806 |

该数值只能说明代码能够从合成数据中学习，不应与论文工业数据上的
Query-level AUC 比较。

## 10. 与论文生产实现的差异

公开论文没有提供完整源码、真实 feature schema、优化器参数和数据采样
细节。以下部分是基于论文公式的教学实现选择：

- 使用普通 PyTorch embedding，未实现论文的稀疏参数系统；
- 未实现 GPU pooling、稀疏 ID 去重和自定义 grouped GEMM；
- 未实现异步 AllReduce 及其一步 dense-gradient staleness；
- 未实现 M-Falcon、KV cache 和在线 serving 图优化；
- 未实现最长 3000 行为序列，默认长度缩小到 40/20/20；
- 离线指标使用普通样本级 AUC，不是论文的 Query-level AUC；
- 预测目标是短视频互动概率，不是抖音搜索点击率。

尽管规模与系统优化不同，以下核心结构保持一致：

- 语义分组 tokenization；
- 非序列特征与序列 pooling 联合生成初始 query；
- 多序列独立 K/V 编码与 Query Decoding；
- Global Token 与 NS Token 的 Query Boosting；
- Query Decoding 和 Query Boosting 逐层交替；
- 多序列只在 query/token-mixing 层面发生交互。

## 参考资料

1. Huang et al., [HyFormer: Revisiting the Roles of Sequence Modeling and
   Feature Interaction in CTR Prediction](https://arxiv.org/abs/2601.12681v2),
   arXiv:2601.12681v2, 2026.
2. [HyFormer arXiv HTML 全文](https://arxiv.org/html/2601.12681v2)。
3. [DBLP 元数据记录](https://dblp.org/rec/journals/corr/abs-2601-12681.html)。
