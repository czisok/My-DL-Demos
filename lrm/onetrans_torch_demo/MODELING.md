# 短视频推荐 OneTrans PyTorch 建模说明

## 1. 设计目标与参考实现

本 demo 将 `v98`/`v728` 中面向直播推荐的 OneTrans 思路迁移到短视频推荐：

1. 普通 user/item/context 特征先分组转成全局 token。
2. 两条普通历史序列先通过目标感知 GAU 聚合为全局 token。
3. 长度为 1000 的行为序列保持序列形态，作为每个 OneTrans block 的 K/V。
4. Query Decoding 让部分全局 token 查询长序列。
5. Query Boosting 通过 MLP Mixer 和 token-specific SparseMoE 增强 token 交互。
6. 最终同时预测点击、点赞、关注和观看时长。

当前仓库不存在 `v98h` 目录，只有 `v98` 和 `v728`，因此本文中的 v98h 参考
按 `v98` 实现理解。

与生产实现相比，本 demo 保留核心数据流与张量变换，但使用标准 PyTorch
算子和较小网络宽度，使其可在个人电脑上运行和学习。

## 2. 特征设计

### 2.1 普通用户特征

| 特征 | 类型 | embedding |
|---|---|---:|
| `user_id` | ID | 32 |
| `age_bucket` | 离散桶 | 8 |
| `gender` | 离散值 | 8 |
| `activity_level` | 活跃度等级 | 8 |
| `device` | 设备类型 | 8 |

拼接后：

$$
E_{\mathrm{user}}\in\mathbb{R}^{B\times64}
$$

经过用户 TokenTower：

$$
[B,64]\rightarrow[B,128]\rightarrow[B,128]
$$

得到 `user_token`。

### 2.2 Item 与 Author 特征

item 特征：

| 特征 | embedding |
|---|---:|
| `item_id` | 32 |
| `item_category` | 8 |
| `item_tag` | 8 |
| 归一化视频时长 | 1 |

所以：

$$
E_{\mathrm{item}}\in\mathbb{R}^{B\times49}
$$

author 特征：

| 特征 | embedding |
|---|---:|
| `author_id` | 32 |
| `author_level` | 8 |

所以：

$$
E_{\mathrm{author}}\in\mathbb{R}^{B\times40}
$$

两者分别经独立 TokenTower 得到：

$$
T_{\mathrm{item}},T_{\mathrm{author}}
\in\mathbb{R}^{B\times128}
$$

### 2.3 Context 特征

context 包含小时、推荐场景和网络类型：

$$
E_{\mathrm{context}}\in\mathbb{R}^{B\times(8+8+8)}
=\mathbb{R}^{B\times24}
$$

经 TokenTower 得到：

$$
T_{\mathrm{context}}\in\mathbb{R}^{B\times128}
$$

### 2.4 普通序列 1：看播序列

长度为 50，每个位置包含：

- 历史 `item_id`：32维；
- 历史类目：8维；
- 历史观看时长桶：8维。

拼接得到：

$$
S_{\mathrm{watch}}\in\mathbb{R}^{B\times50\times48}
$$

目标 item token 作为 Query，通过两层 GAU 聚合：

$$
\operatorname{GAU}
\left(T_{\mathrm{item}},S_{\mathrm{watch}}\right)
\rightarrow
T_{\mathrm{watch}}\in\mathbb{R}^{B\times128}
$$

### 2.5 普通序列 2：互动序列

长度为 30，每个位置包含：

- 历史 `item_id`：32维；
- 历史 `author_id`：32维；
- 点赞、关注等 action：8维。

所以：

$$
S_{\mathrm{interact}}\in\mathbb{R}^{B\times30\times72}
$$

Query 采用当前 item 和 author token 的均值：

$$
Q_{\mathrm{interact}}
=\frac{T_{\mathrm{item}}+T_{\mathrm{author}}}{2}
$$

最终：

$$
\operatorname{GAU}
\left(Q_{\mathrm{interact}},S_{\mathrm{interact}}\right)
\rightarrow
T_{\mathrm{interact}}\in\mathbb{R}^{B\times128}
$$

### 2.6 长度 1000 的长行为序列

每个历史位置包含：

| 特征 | embedding |
|---|---:|
| 历史 item ID | 32 |
| 历史 author ID | 32 |
| 历史类目 | 8 |
| 历史 action | 8 |
| 历史观看时长桶 | 8 |

拼接后：

$$
S_{\mathrm{long,raw}}
\in\mathbb{R}^{B\times1000\times88}
$$

通过线性投影、LayerNorm 和位置 embedding：

$$
S_{\mathrm{long}}
=\operatorname{LN}
\left(
S_{\mathrm{long,raw}}W_s+P
\right)
\in\mathbb{R}^{B\times1000\times64}
$$

padding 位置通过：

$$
M_{\mathrm{long}}\in\{0,1\}^{B\times1000}
$$

进行屏蔽。该长序列不会被压成全局 token，而是作为每个 OneTrans block 的
K/V 输入。

## 3. 六个全局 Token

普通特征和普通序列最终组成：

| 索引 | token | 来源 | 是否直接查询1K序列 |
|---:|---|---|---|
| 0 | user | 普通用户特征 | 是 |
| 1 | item | item常规特征 | 是 |
| 2 | author | author特征 | 是 |
| 3 | context | 场景特征 | 是 |
| 4 | watch | 看播序列经过GAU | 否 |
| 5 | interact | 互动序列经过GAU | 否 |

堆叠后：

$$
G_0=
\operatorname{Stack}
\left(
T_{\mathrm{user}},
T_{\mathrm{item}},
T_{\mathrm{author}},
T_{\mathrm{context}},
T_{\mathrm{watch}},
T_{\mathrm{interact}}
\right)
\in\mathbb{R}^{B\times6\times128}
$$

默认取前4个普通 token 作为 Query，这与 v98 仅让前一部分普通 token 查询
1K序列的设计相呼应。

## 4. 普通序列的 GAU

### 4.1 输入构造

先把目标 Query 投影到 GAU 宽度 $H=64$：

$$
q=QW_q\in\mathbb{R}^{B\times1\times64}
$$

历史序列也投影到64维，然后拼接：

$$
X_0=[q;S]
\in\mathbb{R}^{B\times(T+1)\times64}
$$

### 4.2 GAU Block 0：全位置交互

归一化：

$$
\bar X_0=\operatorname{RMSNorm}(X_0)
$$

联合生成 Q/K/V/G：

$$
[Q_0,K_0,V_0,G_0]
=\bar X_0W_{\mathrm{qkvg}}+b
$$

其中：

$$
Q_0,K_0\in\mathbb{R}^{B\times(T+1)\times32}
$$

$$
V_0,G_0\in\mathbb{R}^{B\times(T+1)\times128}
$$

单头 attention：

$$
A_0=
\operatorname{Softmax}
\left(
\frac{
\operatorname{Clip}
\left(
Q_0K_0^\top/\sqrt{32}+P_0,-100,100
\right)
}{\tau_0}
+M_0
\right)
$$

门控输出：

$$
Z_0=
\left(
A_0\operatorname{SiLU}(V_0)
\right)
\odot
\operatorname{SiLU}(G_0)
$$

残差输出：

$$
X_1=X_0+Z_0W_{O,0}
\in\mathbb{R}^{B\times(T+1)\times64}
$$

### 4.3 GAU Block 1：单 Query 聚合

Block 1 只有第0个目标位置生成 Q 和 G：

$$
[Q_1,G_1]
=\operatorname{RMSNorm}(X_1[:,0:1,:])W_{QG}
$$

完整序列产生 K 和 V：

$$
[K_1,V_1]
=\operatorname{RMSNorm}(X_1)W_{KV}
$$

因此 attention 大小为：

$$
A_1\in\mathbb{R}^{B\times1\times(T+1)}
$$

最终得到一个目标相关向量：

$$
T_{\mathrm{seq}}
=
\left[
\left(
A_1\operatorname{SiLU}(V_1)
\right)
\odot
\operatorname{SiLU}(G_1)
\right]W_{O,1}
\in\mathbb{R}^{B\times128}
$$

## 5. OneTrans Block

默认使用2个 block，可通过：

```bash
--num-blocks N
```

进行调整。

第 $l$ 个 block 输入：

$$
G_l\in\mathbb{R}^{B\times6\times128}
$$

以及始终不变的：

$$
S_{\mathrm{long}}\in\mathbb{R}^{B\times1000\times64}
$$

### 5.1 Query Decoding

取前4个普通 token：

$$
Q_l=G_l[:,0:4,:]
\in\mathbb{R}^{B\times4\times128}
$$

先做 LayerNorm，再执行4-head Cross Attention：

$$
\hat Q_l=
Q_l+
\operatorname{MHA}
\left(
\operatorname{LN}(Q_l),
S_{\mathrm{long}},
S_{\mathrm{long}}
\right)
$$

其中每个 block 拥有独立的：

$$
W_l^Q,\quad W_l^K,\quad W_l^V,\quad W_l^O
$$

所以两个 block 使用同一个长序列张量，但实际投影后的 K/V 不同：

$$
K_l=S_{\mathrm{long}}W_l^K,\qquad
V_l=S_{\mathrm{long}}W_l^V
$$

随后每个 Query token 使用独立的三倍扩展 FFN：

$$
\tilde Q_l=
\hat Q_l+
\operatorname{FFN}_{\mathrm{per-token}}
\left(\operatorname{LN}(\hat Q_l)\right)
$$

$$
128\rightarrow384\rightarrow128
$$

更新后的4个 Query 与剩余2个 GAU token 拼回：

$$
\tilde G_l=
\operatorname{Concat}
\left(
\tilde Q_l,G_l[:,4:6,:]
\right)
\in\mathbb{R}^{B\times6\times128}
$$

### 5.2 Query Boosting 第一阶段：MLP Mixer MoE

输入先按8个 mixer head 拆分：

$$
[B,6,128]
\rightarrow
[B,6,8,16]
\rightarrow
[B,8,6,16]
$$

把原 token 轴和每个 head 的16维子空间合并：

$$
[B,8,6,16]\rightarrow[B,8,96]
$$

此时8个 mixer head 被当作8个新的 pseudo-token。每个 pseudo-token 拥有独立
Router 和4个 SwiGLU expert，路由规则与 v98 的 `SparsePerTokensAFFN` 一致：
Router 只对前3个动态专家输出概率，argmax 选择1个并赋予权重 $2p_{h,j^*}$；
第4个专家是每个样本都执行的常驻专家，融合权重固定为1：

$$
j^*=\arg\max_{j\in\{0,1,2\}}p_{h,j}
$$

$$
Y_h=
2p_{h,j^*}\operatorname{Expert}_{h,j^*}(X_h)
+
\operatorname{Expert}_{h,3}(X_h)
$$

再做逆 reshape 回到：

$$
[B,6,128]
$$

并执行残差：

$$
G_l'=
\tilde G_l+
\operatorname{MixerMoE}
\left(
\operatorname{RMSNorm}(\tilde G_l)
\right)
$$

### 5.3 Query Boosting 第二阶段：Token-specific MoE

对6个原始语义 token 再分别配置独立 router 和4个 SwiGLU expert：

$$
G_{l+1}=
G_l'+
\operatorname{TokenMoE}
\left(
\operatorname{RMSNorm}(G_l')
\right)
$$

这里的路由规则与 5.2 完全相同，区别仅在于位置语义从8个 channel-head
pseudo-token 换回6个原始语义 token。

demo 会真实计算并暴露专家均衡 loss：对每个 token 位置统计 batch 内平均路由
概率 $\mathrm{importance}_{t,k}$，鼓励其接近动态专家上的均匀分布：

$$
L_{\mathrm{balance}}
=
\frac{1}{TK}\sum_{t=1}^{T}\sum_{k=1}^{K}
\left(\mathrm{importance}_{t,k}-\frac1K\right)^2,
\qquad K=3
$$

但该 loss 在总损失中的权重**刻意设为 `moe_balance_weight=0.0`**：数值仍会
出现在模型输出 `moe_balance_loss` 和训练日志明细中，方便学习 Router 负载均衡
的计算；同时与 v98 对齐——生产代码的 `get_gate_loss()` 虽有定义，但 `call()`
最终返回固定的 `0.0`，总损失并未加入该项。若要做教学对比实验，把
`compute_multitask_loss(..., moe_balance_weight=0.01)` 改为正数即可启用。

### 5.4 多个 Block 串联

完整路径为：

$$
G_0
\xrightarrow[\mathrm{K/V}=S_{\mathrm{long}}]{\mathrm{Block}_0}
G_1
\xrightarrow[\mathrm{K/V}=S_{\mathrm{long}}]{\mathrm{Block}_1}
G_2
$$

长序列本身不会被上一个 block 修改。更新的是全局 token $G_l$；每层再用
自己的 K/V 投影参数读取同一份长序列。

## 6. 多任务输出

最终 token 经过 LayerNorm 和 mean pooling：

$$
R=
\operatorname{MeanPool}
\left(
\operatorname{LN}(G_L)
\right)
\in\mathbb{R}^{B\times128}
$$

点击、点赞、关注和观看时长分别有独立 task tower：

$$
[B,128]\rightarrow[B,128]\rightarrow[B,64]
$$

### 6.1 点击、点赞和关注

三个任务均输出一个 logit：

$$
z_t=W_tR_t+b_t
$$

训练使用二元交叉熵：

$$
L_t=
-y_t\log\sigma(z_t)
-(1-y_t)\log(1-\sigma(z_t))
$$

### 6.2 观看时长序数回归

观看时长范围为0到600秒，每10秒一个等级：

$$
c=\left\lfloor\frac{y_{\mathrm{seconds}}}{10}\right\rfloor
\in\{0,\ldots,60\}
$$

对60个有序阈值建立累积标签：

$$
y_k^{\mathrm{ord}}=\mathbb{I}(c>k),
\qquad k=0,\ldots,59
$$

模型先预测一个标量偏好分数 $s$，并学习严格递增阈值：

$$
b_0<b_1<\cdots<b_{59}
$$

每个 ordinal logit 为：

$$
z_k=s-b_k
$$

因为阈值递增，所以：

$$
P(c>k+1)\le P(c>k)
$$

天然满足序数概率单调性。训练损失为60个阈值上的 BCE：

$$
L_{\mathrm{watch}}
=
\frac1{60}\sum_{k=0}^{59}
\operatorname{BCEWithLogits}
\left(z_k,y_k^{\mathrm{ord}}\right)
$$

推理时根据尾概率和恢复期望秒数：

$$
\hat y_{\mathrm{seconds}}
=10\sum_{k=0}^{59}\sigma(z_k)
$$

并截断到 $[0,600]$。

### 6.3 总损失

默认：

$$
L=
L_{\mathrm{click}}
+L_{\mathrm{like}}
+L_{\mathrm{follow}}
+0.5L_{\mathrm{watch}}
+\underbrace{0.0}_{moe\_balance\_weight}L_{\mathrm{balance}}
$$

即专家均衡 loss 会被计算和记录，但权重为 0，不参与参数更新，与 v98 当前
不启用 gate loss 的行为对齐。

## 7. Mock 数据生成逻辑

数据不是完全随机标签。标签与以下因素存在显式相关性：

- 用户偏好类目与当前 item 类目是否匹配；
- 当前类目在历史看播序列中的占比；
- 用户活跃度；
- 作者质量；
- 晚间场景；
- item 原始时长；
- 点击和点赞对观看时长的正向影响。

这样做的目的是确保：

1. 模型可以在短训练中学到真实信号。
2. AUC 不会长期停留在纯随机水平。
3. 观看时长回归能够验证 MAE/RMSE 的下降。

mock 数据只用于验证模型代码，不代表线上数据分布和真实指标水平。

## 8. 评估指标

点击、点赞和关注分别监控：

- ROC-AUC：正负样本排序能力；
- PR-AUC：更适合点赞、关注等稀疏正样本；
- LogLoss：预测概率校准与整体拟合质量。

观看时长监控：

- MAE，单位秒；
- RMSE，单位秒；
- `within_30s`：预测误差不超过30秒的样本比例。

快速测试只有16个验证样本，可能出现单一类别。此时 AUC 数学上没有定义，
代码会输出 `NaN`；LogLoss 和观看时长指标仍可正常计算。

## 9. 形状契约与单元测试

关键中间张量形状：

```text
user_raw          [B, 64]
item_raw          [B, 49]
watch_sequence    [B, 50, 48]
interact_sequence [B, 30, 72]
global_tokens     [B, 6, 128]
long_sequence     [B, 1000, 64]
```

模型输出字典额外暴露 `global_tokens` 和 `long_sequence` 两个主干张量，
方便单元测试核对形状与梯度。单元测试覆盖：

- 三个二分类输出均为 `[B]`；
- ordinal logits 为 `[B,60]`；
- ordinal 概率单调不增；
- 预测观看时长位于0到600秒；
- 1K长序列投影层获得非零梯度；
- `PerTokenSparseMoE` 每个位置恰好激活1个动态专家和1个常驻专家。

## 10. 运行与调整

快速 smoke test：

```bash
python3 -m onetrans_torch_demo.train --quick
```

调整 block 数：

```bash
python3 -m onetrans_torch_demo.train --num-blocks 4
```

调整更多结构参数时，修改 `config.py` 中的 `ModelConfig`：

```python
config = ModelConfig(
    token_dim=256,
    long_seq_dim=128,
    num_blocks=3,
    num_query_tokens=4,
    cross_attention_heads=8,
    mixer_heads=8,
)
```

其中必须满足：

$$
\mathrm{token\_dim}
\bmod
\mathrm{cross\_attention\_heads}=0
$$

$$
\mathrm{token\_dim}
\bmod
\mathrm{mixer\_heads}=0
$$

## 11. 与生产 OneTrans 的边界

本实现有意保留以下生产思想：

- 普通特征分组转 token；
- 普通序列先经过 GAU 转 token；
- 1K序列作为独立 K/V；
- 部分 token 参与 Query Decoding；
- Query Boosting 中的 Mixer reshape；
- token-specific top-k SparseMoE；
- 多 block 复用长序列输入；
- 多任务 task tower。

为保证教学可读性，以下部分进行了简化：

- 使用 `nn.MultiheadAttention`，没有接入生产自定义 fused op；
- SparseMoE 显式执行所有 expert 后再加权，未做 expert dispatch 优化；
- 没有实现分布式 embedding、参数服务器和线上 serving graph；
- 没有实现 `v728` 的 request-shared candidate repeat 优化；
- mock 数据没有曝光偏差、负采样和延迟反馈问题。

如果迁移到真实短视频数据，下一步应优先补充：

1. 真实 FeatureSlot/FeatureColumn 到 PyTorch feature schema 的映射；
2. 长序列离线抽取和在线一致性；
3. 曝光去偏、负采样和 delayed feedback；
4. GAUC、分用户 AUC、NDCG 和校准指标；
5. expert dispatch、混合精度和 Flash Attention；
6. 任务 loss 权重和梯度冲突处理。
