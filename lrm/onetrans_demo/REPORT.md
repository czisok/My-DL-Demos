# OneTrans、OneTrans-V2 与 OneTrans-GSR 模型及实现汇总

## 1. 范围、证据与结论

本文汇总以下三篇 ByteDance 推荐系统论文：

1. **OneTrans**：统一用户行为序列建模和非序列特征交互。[cite:1][cite:2]
2. **OneTrans-V2**：把统一范围扩大到召回、粗排和精排整个级联。[cite:3]
3. **OneTrans-GSR**：把重排和混排统一为曝光 slate 的自回归生成。[cite:4]

三篇工作的演进不是简单地加大同一模型，而是逐步扩大 Transformer 所负责的系统边界：

| 模型 | 被统一的对象 | 输出形式 | 最关键的共享对象 |
|---|---|---|---|
| OneTrans | 行为序列建模 + 特征交互 | 候选 CTR/CVR 分数 | 同一候选内的 S/NS token |
| OneTrans-V2 | 召回 + 粗排 + 精排 | SID、粗排分数、精排分数 | 跨阶段用户历史上下文 |
| OneTrans-GSR | 重排 + 异构内容混排 | 有序且无重复的曝光 slate | 请求级候选池与生成前缀 |

OneTrans 建立统一 token 和统一因果 Transformer；V2 进一步利用“用户历史与候选侧计算可分离”这一结构，把历史编码跨阶段复用；GSR 则把逐候选评分改成序列决策，使候选间依赖、位置、配额和长期收益进入同一个生成过程。

论文使用专有生产日志，原始特征字典、完整模型宽深、数据和在线系统代码没有全部公开。因此，下文涉及业务结果时均指“论文报告结果”，不能视为独立复核。本工程复现的是公开算法结构和张量流，不复现专有业务指标。

## 2. 共同建模语言

三篇论文都把推荐问题翻译成类似语言模型的 token 计算：

- **S token**：用户行为序列中的事件，语义相对同质，共享参数。
- **NS/stage/candidate token**：用户画像、候选 item、内容、上下文或阶段特征，语义异质，使用 token 或阶段专属参数。
- **因果上下文**：历史只看过去；候选 token 可以读取截至请求时刻可见的历史。
- **缓存边界**：候选无关的用户历史先算并缓存，候选相关部分后算。
- **任务头或生成头**：OneTrans 输出 CTR/CVR；V2 同时输出 SID 和排序目标；GSR 在请求候选池上输出下一 item。

这一设计的核心价值不是“推荐也使用 Transformer”本身，而是形成统一计算图，使 FlashAttention、KV cache、混合精度、激活重计算、GQA、MoE 和低精度 kernel 等成熟优化可以直接迁移。

## 3. OneTrans：统一序列建模与特征交互

### 3.1 输入、特征与统一 token

对一个用户 $u$ 和候选 item $i$，传统排序模型通常分别计算行为序列 $S$ 和非序列特征 $NS$，再拼接两个模块的输出。OneTrans 改为：

$$
X^{(0)} = [S\text{-tokens}; NS\text{-tokens}]
\in \mathbb{R}^{(L_S+L_{NS})\times d}.
$$

**行为事件 token**由 item ID 和 item 侧信息组成，例如类别、价格、作者、内容类型。不同原始序列先经各自共享 MLP 对齐到 $d$ 维，再按时间交错；无统一时间戳时按行为意图排序，并用可学习 `[SEP]` 区分点击、加购、购买等序列。论文消融显示，有时间戳时按真实时间交错更好。[cite:1]

**非序列特征**包括用户、候选 item 和 context 的类别及数值特征。论文比较两种 tokenizer：

- Group-wise：人工按语义分组，每组经独立 MLP 形成一个 token。
- Auto-Split：拼接全部 NS 特征，经一次 MLP 投影到 $L_{NS}d$ 维，再 reshape 为 $L_{NS}$ 个 token。

Auto-Split 减少 kernel launch，也在论文消融中优于人工分组。代码中的 `AutoSplitTokenizer` 对应第二种方式。

### 3.2 Mixed Parameterization

普通 Transformer 对所有位置使用同一套参数，但推荐 token 的同质性不同。OneTrans 对第 $i$ 个 token 使用：

$$
W_i^\Psi =
\begin{cases}
W_S^\Psi, & i \le L_S,\\
W_{NS,i}^\Psi, & i > L_S,
\end{cases}
\quad \Psi \in \{Q,K,V\}.
$$

FFN 两个线性层采用同样规则。这样：

- 所有历史事件共享 $Q/K/V$ 和 FFN，控制参数量并利用事件同质性。
- 每个 NS token 槽位有独立 $Q/K/V$ 和 FFN，保留 user/item/context 语义差异。

本工程的 `MixedLinear` 为 S 前缀调用共享 `nn.Linear`，对 NS 后缀使用
`[L_NS, d_out, d_in]` 参数，并通过 `einsum` 完成槽位专属投影。

### 3.3 因果注意力和信息流

OneTrans block 是 pre-norm 结构：

$$
Z^{(n)} = X^{(n-1)}
+ \operatorname{MixedMHA}(\operatorname{RMSNorm}(X^{(n-1)})),
$$

$$
X^{(n)} = Z^{(n)}
+ \operatorname{MixedFFN}(\operatorname{RMSNorm}(Z^{(n)})).
$$

统一 causal mask 产生三类交互：

1. S token 只看更早行为，完成常规序列建模。
2. 放在 S 后面的 NS token 能读取完整历史，相当于 candidate-aware target attention。
3. 后面的 NS token还能读取前面的 NS token，形成 user、item、content 和 context 的高阶交互。

因果而非双向注意力的重要工程收益是历史状态不依赖候选，因而可以缓存。论文中全注意力的离线效果接近，但会破坏标准 KV cache 路径。[cite:1]

### 3.4 Pyramid Stack

长历史在每一层都保留全部 query 会造成大量重复计算。第 $n$ 层只让最近的
$L'_n$ 个 S token 和全部 NS token 发出 query，但 key/value 仍覆盖进入该层的完整序列：

$$
q_i = W_i^Q x_i,\quad i \in
\{L-L'_n+1,\ldots,L\}.
$$

计算后只保留这些 query 的状态，再进入下一层。复杂度从全长注意力的
$O(L^2d)$ 逐步降到 $O(LL'_nd)$，FFN 成本则与保留 query 数线性相关。论文的小模型将 S query 从 1190 线性缩到 12，大模型从 1500 缩到 16；每层长度取接近 32 的倍数，顶层 S 数与 NS token 数对齐。[cite:1]

本工程 `PyramidOneTransEncoder` 在每个 block 后保留最新 S token 和全部 NS token。教学配置为历史长度 12、三层、四个 NS token，得到近似 `12 → 9 → 7 → 4` 的收缩路径。

### 3.5 训练和部署优化

**同请求候选复用。** 一个请求内候选共享 S token，只有 NS token 不同：

- Stage I：每请求计算一次 S 侧并缓存每层 K/V。
- Stage II：每候选只计算 NS token，让其读取缓存。

跨请求时，用户行为序列是 append-only 的，只增量计算新增行为的 K/V，可把历史侧重算从 $O(L)$ 降到 $O(\Delta L)$。

论文还使用 FlashAttention-2、BF16/FP16、activation recomputation、pre-norm 和梯度裁剪。公开训练配置包括：小模型 6 层、$d=256$、4 heads；大模型 8 层、$d=384$；16 张 H100、单卡 batch 2048；稀疏 embedding 用 AdaGrad，dense 参数用 RMSProp 风格配置。[cite:1]

论文报告 OneTrans-L 为 330M 非稀疏参数、8.62 training TFLOPs；在 Feeds 场景相对
RankMixer+Transformer 的 GMV/u 提升 5.685%，p99 端到端延迟下降 3.91%。这些数字来自论文线上实验，不可由本合成复现验证。[cite:1][cite:2]

## 4. OneTrans-V2：统一召回、粗排与精排

### 4.1 从模型内统一到级联统一

V2 把输入切成：

$$
S_u,\quad NS_r,\quad NS_p,\quad NS_f,
$$

其中 $S_u$ 是三阶段共享的用户历史，$NS_r/NS_p/NS_f$ 分别是召回、粗排、精排的候选侧特征。共享历史只编码一次；每阶段将自己的 token 接到历史后面，并保留不同计算预算。[cite:3]

**Stage Visibility Mask** 是避免泄漏的关键：

- 历史 token 在 $S$ 内因果注意。
- 每个曝光的阶段 token 只能看到请求时间以前的历史前缀。
- 同一曝光、同一阶段内按预定义 token 顺序因果注意。
- 不同阶段或不同曝光的 token 互相不可见。
- 历史 token 永远看不到阶段 token。

因此，所有任务反向更新同一历史表示，但不会把精排私有特征泄漏给粗排或召回。

### 4.2 DCGR 生成式召回

V2 使用 RQ-KMeans 将 item 多模态 embedding 量化成三级 Semantic ID：

$$
\operatorname{Item}=(SID_0,SID_1,SID_2).
$$

与直接生成 SID 不同，Decision-Conditioned Generative Retrieval 先预测“即将发生何种交互”的 decision prefix，再生成 item：

$$
P(z,\operatorname{Item}\mid H)
=P(z\mid H)P(\operatorname{Item}\mid H,z).
$$

决策维度包括：

- purchase level：0、1 或多次购买。
- discovery level：候选类别对用户的新颖程度。
- supply type：自然或广告供给。
- spending level：订单金额档位。

前三者只依赖上下文，embedding 求和形成并行 token $DT_p$；spending 依赖 purchase，形成后续 token $DT_d$。最终顺序为：

$$
[DT_p,DT_d,SID_0,SID_1,SID_2].
$$

所有决策和 SID 都以交叉熵、teacher forcing 训练。线上可对 decision prefix 加业务偏移：

$$
\log P(z\mid H)+\beta\phi(z)
+\sum_{\ell=0}^{2}\log P(SID_\ell\mid H,z,SID_{<\ell}).
$$

$\beta=0$ 保持模型原分布；增大 $\beta$ 可偏向高消费、广告或探索等决策，而不直接修改给定决策下的 item 条件概率。这比为每个业务目标维护一条独立召回通道更统一。[cite:3]

### 4.3 粗排、精排与在线蒸馏

粗排预算最紧，把轻量特征 $NS_p$ 压成一个 candidate token，预测 CTR/CVR。精排使用更完整的 $NS_f$，保留多个 token 后再预测更多目标。

由于粗排丢弃的候选无法被精排恢复，V2 让精排做 teacher、粗排做 student。对每个任务的 teacher/student logit 分别减去移动均值，再除固定温度 $\tau$：

$$
p^T=\sigma\left(\frac{o^T-\mu^T}{\tau}\right),\qquad
p^S=\sigma\left(\frac{o^S-\mu^S}{\tau}\right).
$$

用 BCE 令 $p^S$ 拟合 detach 后的 $p^T$。总损失为：

$$
\mathcal L=
\lambda_r\mathcal L_r+
\lambda_p\mathcal L_p+
\lambda_f\mathcal L_f+
\lambda_{kd}\mathcal L_{kd}.
$$

公开配置为 $\lambda_r=0.1$，其余三项为 1，$\tau=0.5$，均值 EMA momentum 为 0.9999。[cite:3]

### 4.4 V2 TransBlock 的扩展

V2 在 OneTrans block 上加入多项面向规模化的改造：

- **GQA**：多组 query head 共享少量 K/V head，缩小三阶段共享历史 cache。
- **QKNorm**：每个 head 的 Q/K 做 RMSNorm，限制 attention logit 漂移。
- **Gated Attention**：融合 QKVG 投影，$\sigma(G)$ 乘 attention 输出后再做输出投影，抑制无效 head 和 attention sink。
- **Sparse MoE**：一个 always-on shared expert 加 top-k routed experts；expert 为窄 SwiGLU。
- **Sigmoid Router**：各 expert 独立打分，避免 softmax 的强耦合和 winner-take-all。
- **Residual scaling**：$N$ 个 block 的分支乘 $\gamma=1/\sqrt{2N}$。
- **$\mu$P 和 Depth-$\mu$P**：宽度扩大 $m_d$ 时隐藏层 Adam 学习率按 $1/m_d$ 缩放；深度扩大 $m_N$ 时再按 $1/\sqrt{m_N}$ 缩放。

论文没有公开 V2-L/V2-S 的完整层数、hidden size、head 数、expert 数和 top-k，只有每请求
662/239 GFLOPs 等信息。因此这些值不能被当作可复现超参数。[cite:3]

### 4.5 Sequence-Native Training

传统样本按曝光组织，每条曝光复制一次长历史。SNT 改为按用户时间窗组织：

- 一个用户窗口只保存并编码一次 append-only 行为序列。
- 每次曝光保存请求 ID、时间、阶段、特征和标签。
- 曝光通过 anchor $a_e$ 只读取请求发生时已存在的历史前缀。

为了让同一历史编码适配不同请求时间，V2 使用 request-relative time RoPE。曝光 query 按请求时间
$t_e$ 旋转，行为 key 按事件时间 $t_i$ 旋转，内积只依赖 $t_e-t_i$。key 的旋转只依赖行为自身时间，可缓存并跨阶段复用。论文报告 SNT 在同硬件下训练加速 4.4 倍。[cite:3]

### 4.6 服务系统

线上仍保持“召回 → 粗排 → 精排”的业务级联，但三阶段读取同一用户 cache。决策组合一次并行枚举，SID 使用 beam search。论文还使用二段 top-k、融合 QKVG GEMM、offset QKNorm kernel、融合 SwiGLU GEMM、FP16 主路径和 FP8 SwiGLU。[cite:3]

V2 论文报告全级联 GMV 提升 9.74%，同硬件吞吐为原级联 3.2 倍。该结果依赖生产系统和联合优化，不能归因于单一模块。[cite:3]

## 5. OneTrans-GSR：生成式重排与混排

### 5.1 问题改写

对请求候选池 $C=\{c_1,\ldots,c_N\}$，策略无放回地生成长度为 $T$ 的有序 slate：

$$
\pi_\theta(L\mid u,C)=
\prod_{t=1}^{T}
\pi_\theta(c_{i_t}\mid c_{i_{<t}},u,C).
$$

候选可来自短视频、直播、商品卡和广告。与 pointwise score 后套规则不同，自回归条件显式建模已选内容、位置、类别重复和跨内容类型组合。[cite:4]

### 5.2 Slate-Level Reward Model

Reward Model 与 decoder 都使用 OneTrans block，但参数独立；RM 只在离线训练出现，线上仅部署 decoder。

效率 RM 在完整 slate 后追加 EOS token，EOS 最终状态输出 ListClick、ListOrder、ListGMV 三个 logit：

$$
z_\phi(L,u)=f_\phi(h_{EOS}).
$$

每个目标采用 Weighted Logistic Regression：正例权重随 slate 点击数、订单数或裁剪归一化 GMV 增大。item token 还有 pointwise 辅助头。RM 另加 content-type preference token，预测商品、直播和视频各类型下的点击、订单、GMV偏好。

长期价值由独立 LTV RM 预测 14 天内复购。论文基于“一条 slate 通常至多消费一个 item”的生产统计，将长期 reward 分解为：

$$
R_{ltv}(L,u)=\sum_{c\in L}
pCTR(c,u)\,pCVR(c,u)\,pREP(c,u).
$$

效率 RM 使用即时反馈流，LTV RM 只在延迟标签完整后更新。[cite:4]

### 5.3 Prefill 与候选池 pointer

decoder 输入分两段：

1. **prefilled context**：用户历史 + 请求候选池。
2. **generated sequence**：已经选择的 slate item。

prefill 中候选可以读取用户和全部候选，形成 request-conditioned candidate state；生成 token 可以读取全部 prefill 和更早生成 token，prefill 不能反看生成结果。

第 $t$ 步用 decoder state $h_{t-1}$ 与请求候选 embedding 做温度缩放余弦相似度：

$$
s_{t,i}=
\frac{\cos(h_{t-1},\operatorname{sg}(e_i))}{\tau},
$$

$$
z_{t,i}=s_{t,i}+\delta_t(c_i)+m_{t,i}.
$$

$m_{t,i}$ 对已选 item 置 $-\infty$，实现无放回；$\delta_t$ 注入业务控制。候选 embedding 在输出打分路径使用 stop-gradient，但仍通过 prefill 输入路径训练，防止热门候选 embedding 被同向拉动而坍缩。[cite:4]

训练和服务都使用两个 KV cache：所有 rollout 共享 prefill cache，每个 rollout 维护自己的生成 cache。

### 5.4 业务约束

GSR 将规则分为三类：

- **硬 mask**：已选 item、绝对去重或必须禁止的候选置 $-\infty$。
- **有限 logit 调整**：滑窗配额、类型间隔、广告曝光等违反局部规则时减 $\eta_r$。
- **连续 penalty/boost**：按与已选 item 的多模态相似度降分，或给广告候选加可调 boost。

软业务偏好还形成单独 reward，包括疲劳降低、冷启动曝光、探索和多样性。严格约束作用于解码分布，软偏好作用于策略训练；二者不能互相完全替代。

### 5.5 GMR-PO

后训练对同一请求采样 $G_{train}$ 条 slate，由冻结 RM ensemble 评分。效率 RM 的 ensemble 均值减去 disagreement penalty：

$$
R^v_{q,g}=\mu^v_{q,g}-\kappa\sigma^v_{q,g},\quad \kappa=0.01.
$$

click/order/GMV/LTV 各自在组内 min-max 归一化并设正数下限，再以权重几何平均聚合：

$$
r^{RM}_{q,g}=
\prod_{v\in\{click,order,gmv,ltv\}}
\left(\widetilde R^v_{q,g}\right)^{w_v},
\quad \sum_v w_v=1.
$$

几何平均会惩罚任一目标特别低的 slate，避免加法奖励用一个强目标完全补偿弱目标。RM reward 和规则 reward 分别做组内标准化：

$$
A_{q,g}=A^{RM}_{q,g}
+\lambda_{rule}A^{rule}_{q,g}.
$$

策略损失是 GRPO 风格的 clipped surrogate，并加对冻结 reference decoder 的条件 KL。每批 fresh on-policy rollout 只更新一步，然后丢弃。论文默认
$G_{train}=G_{serve}=32$、request batch 1024、学习率 $10^{-4}$、
$\lambda_{rule}=0.1$。[cite:4]

### 5.6 公开模型配置和业务结果

公开配置中，效率 RM ensemble 有三个成员，每个两层、hidden 512、四 heads；decoder 四层、hidden 256、四 heads。训练数据为三个月生产日志，包含请求候选池、实际曝光 slate 和已曝光 slate 的反馈；未曝光候选没有反事实标签。[cite:4]

论文报告线上 GMV/u 提升 2.63%、advertiser value 提升 2.06%、复购率提升 2.03%，重排和混排端到端延迟下降 13%。这些是相对生产 Generator-Evaluator 系统的论文结果。[cite:4]

## 6. 三个模型的关键差异

| 维度 | OneTrans | OneTrans-V2 | OneTrans-GSR |
|---|---|---|---|
| 系统位置 | 精排/排序 | 召回、粗排、精排 | 重排、混排 |
| 历史使用 | 每请求共享 S cache | 三阶段共享同一 S cache | prefill 中与候选池共同上下文化 |
| 候选建模 | 单候选 NS token | 阶段专属 NS token | 请求内全部候选 token |
| 输出 | CTR/CVR | decision + SID、粗排、精排 | 下一候选的 pointer 分布 |
| 主要监督 | BCE | CE + BCE + KD | RM 预训练 + 生成预训练 + GMR-PO |
| 业务控制 | task heads | decision prefix offset | constrained decoding + rule reward |
| 规模化方法 | pyramid、KV cache | GQA、MoE、$\mu$P、SNT | shared prefill cache、并行 rollout |

从短视频推荐视角看：

- 只需要升级精排时，OneTrans 是最直接的骨干。
- 希望把召回、粗排、精排的用户兴趣表示统一时，V2 的 stage mask、联合损失和 SNT 是关键。
- 最终曝光中同时混合短视频、直播、商品和广告，并需要去重、配额及长期收益时，GSR 才解决 slate 级问题。

## 7. PyTorch 复现设计

### 7.1 合成数据

`SyntheticRankingDataset` 生成以下特征：

- user：`user_id`、活跃度。
- history item：`item_id`、`author_id`、`category_id`、内容类型、时长桶。
- history content：播放完成度、内容质量、归一化事件年龄。
- candidate item/content：相同离散字段，加候选质量、时效、时长归一化。
- context：设备、小时。
- labels：按用户偏好匹配、历史匹配和质量形成概率，再随机采样 click 与 conversion。
- toy SID：类别、item cluster、author cluster 三层代码。

`SyntheticSlateDataset` 为每个请求生成 10 个异构候选和 4 个目标位置。teacher slate 按效用贪心选择，并对重复类别加入 penalty。

所有数据都是确定种子的教学合成数据，目的仅是让网络学到可观察信号并验证实现。

### 7.2 OneTransRanker

主要张量变化：

```text
history categorical/dense
  -> HistoryTokenizer
  -> S tokens [B, 12, d]

user/item/content/context
  -> CandidateFeatureEncoder
  -> AutoSplitTokenizer
  -> NS tokens [B, 4, d]

[S; NS] -> 3 x mixed causal block + pyramid
        -> final NS states [B, 4, d]
        -> flatten -> CTR/CVR logits [B, 2]
```

`MixedLinear`、`MixedCausalAttention`、`MixedFFN` 和
`PyramidOneTransEncoder` 对应论文最具辨识度的实现。

### 7.3 OneTransV2Mini

该模型精确保留以下思想：

- 用户历史只做一次 causal encoding。
- 召回、粗排、精排有独立 candidate-side reader。
- 召回预测三级 SID。
- 粗排和精排预测 CTR/CVR。
- 同一 backward 中做精排到粗排的 centered-logit KD。

为了让 CPU 示例小而清晰，它没有实现生产 V2 的单一 fused mixed-parameter TransBlock、
stage visibility block mask、sparse MoE、GQA 和 $\mu$P；而是用共享历史 encoder 加三个
cross-attention reader 表达同一计算边界。这属于结构等价的教学化简，不是生产级逐算子复刻。

### 7.4 OneTransGSRMini

复现保留：

- 用户历史和完整候选池先 prefill。
- 自回归 Transformer decoder。
- 输出词表是每个请求自己的候选池。
- 温度缩放余弦 pointer score。
- output candidate embedding stop-gradient。
- 已选候选 mask，类别上限、广告上限和相似度 penalty。

当前训练脚本使用目标 slate 做 teacher-forced 监督预训练，没有实现完整 RM ensemble、LTV RM
和 GMR-PO。原因是完整策略后训练需要有反馈的真实曝光 slate、可泛化到反事实 slate 的 RM，
以及每请求 32 条 rollout；在纯合成示例中伪造这些业务结论没有研究价值。

## 8. 已执行验证

环境为 PyTorch 2.12.1、CPU。单元测试覆盖：

- 三个模型的输出 shape。
- 三种损失均可反向传播。
- GSR 生成结果无重复候选。

命令：

```bash
python3 -m unittest discover -s tests -v
python3 train.py --model all --epochs 2 --samples 384 --batch-size 32
```

实际短训练日志：

| 模型 | 参数量 | Epoch 1 loss | Epoch 2 loss | Epoch 2 训练准确率 |
|---|---:|---:|---:|---:|
| OneTrans | 435,362 | 1.0696 | 0.9572 | 0.6406 |
| V2 Mini | 209,572 | 2.8701 | 2.5108 | 0.6527 |
| GSR Mini | 181,969 | 2.5163 | 2.0411 | 0.2274 |

GSR 准确率是每个位置对 10 个候选的 teacher-forced top-1，随机水平约为 0.1，且后续位置因无放回 mask 的随机基线会变化。两轮结果只证明训练链路和梯度有效，不代表收敛或论文效果复现。

## 9. 实际工程落地建议

1. 先以 OneTrans 替换精排中的“序列编码器 + 特征交互器”，对齐现有 CTR/CVR 标签和特征快照。
2. 为同请求候选实现 S-side layer-wise KV cache，再考虑扩大历史长度和 pyramid schedule。
3. 进入 V2 前，先统一三阶段的行为事件 schema、请求时间和曝光 anchor，否则 stage mask 无法正确实现。
4. 召回 SID 需要单独建立多模态 embedding、RQ-KMeans codebook、增量 item 映射和冲突展开机制。
5. GSR 上线前必须先验证 RM 对顺序扰动、内容替换和 OOD slate 的敏感性，不能只看 logged-slate AUC。
6. 所有硬规则都应进入训练 rollout 与线上解码的同一约束函数，避免 policy 在训练时学习不可上线的 slate。

## Sources

[cite:1] OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender. https://arxiv.org/abs/2510.26104v1

[cite:2] ACM Digital Library: OneTrans. https://dl.acm.org/doi/10.1145/3774904.3792838

[cite:3] OneTrans-V2: Unifying Retrieval, Pre-rank, and Fine-rank with One Transformer in Industrial Recommender. https://arxiv.org/abs/2609.28589v1

[cite:4] OneTrans-GSR: A Generative Slate Ranking Paradigm Unifying Reranking and Mix-Ranking with One Autoregressive Transformer. https://arxiv.org/abs/2611.04720v1
