![alt text](../resource/imgs/image.png)

![alt text](../resource/imgs/image-1.png)

## 符号约定

V667 实际使用：

```python
CandidateGAU(
    num_layers=2,
    output_dim=512,
    expansion_factor=2.0,
    pre_norm=True,
)
```

记：

- $B$：batch size
- $L$：历史序列长度
- $N=L+1$：候选 token 加历史序列后的总长度
- $D_q$：原始 Query 维度
- $D$：拼接后的序列单步维度
- $d_k=\lfloor D/2\rfloor$
- $d_h=2D$：Value 和 Gate 的维度

当前普通 GAU Query 为 $[B,540]$。`SEQ_VIDEO_LL` 额外拼接一个 16 维特征，因此为 $[B,556]$。

## 1. 构造 GAU 输入

原始输入：

$$
q\in\mathbb{R}^{B\times D_q}
$$

$$
S\in\mathbb{R}^{B\times L\times D}
$$

$$
m\in\{0,1\}^{B\times L}
$$

首先将 Query 转成单 token：

$$
q\rightarrow q^{(1)}\in\mathbb{R}^{B\times1\times D_q}
$$

然后投影到序列宽度：

$$
\hat q=q^{(1)}W_q+b_q
\in\mathbb{R}^{B\times1\times D}
$$

与历史序列拼接：

$$
X^{(0)}=[\hat q;S]
\in\mathbb{R}^{B\times N\times D}
$$

对应代码：[sequence_attention.py:L405-L421](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/live_aweme_ltv/V667/models/sequence_attention.py#L405-L421)

## 2. 构造 Mask

候选 token 永远有效：

$$
\hat m=[1;m]\in\{0,1\}^{B\times N}
$$

Block 0 使用完整二维 Mask：

$$
M^{(0)}_{b,i,j}=\hat m_{b,i}\hat m_{b,j}
$$

$$
M^{(0)}\in\mathbb{R}^{B\times N\times N}
$$

含义是无效历史位置既不能发起 Query，也不能作为 Key/Value 被读取。

Block 1 只保留候选 Query 行：

$$
M^{(1)}\in\mathbb{R}^{B\times1\times N}
$$

注意：$M^{(1)}$ 的第一个 Key 位置为 1，所以候选在第二层可以关注自己，并非只关注历史。

## 3. Block 0：全序列 self-GAU

输入：

$$
X^{(0)}:[B,N,D]
$$

### 3.1 RMSNorm 和联合投影

$$
\bar X^{(0)}=\operatorname{RMSNorm}(X^{(0)})
\quad [B,N,D]
$$

一次 Dense 同时产生四组张量：

$$
[Q,K,V,G]
=
\bar X^{(0)}W_{qkvg}+b_{qkvg}
$$

维度为：

$$
Q,K\in\mathbb{R}^{B\times N\times d_k}
$$

$$
V,G\in\mathbb{R}^{B\times N\times d_h}
$$

联合 Dense 输出总宽度为：

$$
2d_k+2d_h
$$

### 3.2 计算注意力

首先激活 Value 和 Gate：

$$
\tilde V=\operatorname{Swish}(V)
\quad [B,N,d_h]
$$

$$
\tilde G=\operatorname{Swish}(G)
\quad [B,N,d_h]
$$

注意力 logits：

$$
Z=
\operatorname{clip}
\left(
\frac{
QK^\mathsf{T}/\sqrt{d_k}+P^{(0)}
}{
\max(\tau,10^{-4})
},
-100,100
\right)
$$

其中：

$$
QK^\mathsf{T}:[B,N,N]
$$

$$
P^{(0)}:[1,N,N]
$$

$\tau$ 是可学习标量温度。

应用 Mask：

$$
A=\operatorname{MaskedSoftmax}(Z,M^{(0)})
\in\mathbb{R}^{B\times N\times N}
$$

### 3.3 Value 聚合和门控

$$
C=A\tilde V
\in\mathbb{R}^{B\times N\times d_h}
$$

逐元素门控：

$$
H=C\odot\tilde G
\in\mathbb{R}^{B\times N\times d_h}
$$

输出投影：

$$
O^{(0)}=HW_o+b_o
\in\mathbb{R}^{B\times N\times D}
$$

加入残差：

$$
X^{(1)}=X^{(0)}+O^{(0)}
\in\mathbb{R}^{B\times N\times D}
$$

这一层让候选与历史 token 双向交互，因此候选也会影响每个历史位置的增强表示。

对应代码：[sequence_attention.py:L270-L326](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/live_aweme_ltv/V667/models/sequence_attention.py#L270-L326)

## 4. Block 1：候选 query-only GAU

输入仍是完整增强序列：

$$
X^{(1)}:[B,N,D]
$$

先执行：

$$
\bar X^{(1)}=\operatorname{RMSNorm}(X^{(1)})
\quad [B,N,D]
$$

但 Q/G 和 K/V 来自不同范围。

### 4.1 候选生成 Q 和 Gate

只取第一个 token：

$$
X_q=\bar X^{(1)}[:,0:1,:]
\in\mathbb{R}^{B\times1\times D}
$$

$$
[Q,G]=X_qW_{qg}+b_{qg}
$$

$$
Q:[B,1,d_k],\qquad G:[B,1,d_h]
$$

### 4.2 全序列生成 K 和 Value

$$
[K,V]=\bar X^{(1)}W_{kv}+b_{kv}
$$

$$
K:[B,N,d_k],\qquad V:[B,N,d_h]
$$

因此注意力矩阵变成：

$$
A^{(1)}:
[B,1,d_k]\times[B,d_k,N]
\rightarrow[B,1,N]
$$

完整计算为：

$$
A^{(1)}
=
\operatorname{MaskedSoftmax}
\left(
\operatorname{clip}
\left(
\frac{
QK^\mathsf{T}/\sqrt{d_k}+P^{(1)}
}{
\max(\tau,10^{-4})
},
-100,100
\right),
M^{(1)}
\right)
$$

其中：

$$
P^{(1)}:[1,1,N]
$$

### 4.3 聚合、门控和输出投影

$$
C^{(1)}
=
A^{(1)}\operatorname{Swish}(V)
\in\mathbb{R}^{B\times1\times d_h}
$$

$$
H^{(1)}
=
C^{(1)}\odot\operatorname{Swish}(G)
\in\mathbb{R}^{B\times1\times d_h}
$$

最后投影到固定的 512 维：

$$
O^{(1)}
=
H^{(1)}W_o+b_o
\in\mathbb{R}^{B\times1\times512}
$$

这一层不使用残差，因为输入宽度为 $D$，输出宽度固定为 512。

## 5. 最终输出

移除长度为 1 的 Query 维：

$$
\operatorname{squeeze}
\left(
O^{(1)},\text{axis}=1
\right):
[B,1,512]\rightarrow[B,512]
$$

最终结果作为一个 RankMixer 序列 token。

## 核心总结

V667 的 GAU 不是简单的“候选查询原始历史”：

1. Block 0 先让候选和历史序列进行完整 self-GAU，输出 $[B,N,D]$。
2. 候选会参与历史表示的构造。
3. Block 1 再用增强后的候选生成 Q/G，用完整增强序列生成 K/V。
4. 最终将聚合结果压缩为固定的 $[B,512]$。
5. GAU 不是多头注意力，它只有一张注意力矩阵，表达能力主要来自 $2D$ 宽度的 Value/Gate 分支及逐元素门控。



# 豆包对GAU原文的解读
# GAU(Gated Attention Unit)建模完整解析（论文arXiv:2202.10447v2）

> 
> 论文作者**没有公开官方github源码**；附录提供完整TF伪代码（Code6），社区实现：`lucidrains/FLASH‑pytorch`。
> 符号约定：
> 
> 
> - $B$：batch；$T$：序列token长度；$d$：模型隐层维度；$e$：中间扩张维度，论文固定 $(e=2d)$；$s$：attention低维投影，论文固定 $(s=128)$；
> - $\odot$：逐元素哈达玛积；$\phi_z=\text{SiLU/Swish}$；$\text{relu}^2(\cdot)=\big(\text{ReLU}(\cdot)\big)^2$；
> - $\mathcal{Q},\mathcal{K}$：逐维缩放+偏移（scale‑offset，类似LN的$\gamma,\beta$，无矩阵乘法）；
> - $b$：相对位置bias；$A$：attention权重矩阵。

## 一、GAU Block输入输出

- **输入**：$X\in\mathbb{R}^{B\times T\times d}$，残差shortcut直接拷贝输入
- **前置操作**：对输入做LayerNorm / ScaleNorm，得到归一化输入 $\tilde{X}\in\mathbb{R}^{B\times T\times d}$
- **输出**：$Y\in\mathbb{R}^{B\times T\times d}$，输出和输入维度完全相同，支持堆叠多层GAU。

> 
> 论文说明：**2个GAU ≈ 1个标准Transformer Block(MHSA+GLU‑FFN)**，参数量、计算量对齐，GAU把MHSA+FFN融合为单一层结构。

## 二、GAU数学公式（论文式(3)(4)(5)）

[
\begin{align*}
&U = \phi_z\big(\tilde{X}W_u\big)\in\mathbb{R}^{B\times T\times e},\quad
V = \phi_z\big(\tilde{X}W_v\big)\in\mathbb{R}^{B\times T\times e} \
&Z = \phi_z\big(\tilde{X}W_z\big)\in\mathbb{R}^{B\times T\times s} \
&Q = \mathcal{Q}(Z),; K=\mathcal{K}(Z) \in\mathbb{R}^{B\times T\times s}\
&A = \text{relu}^2\big(QK^\top + b\big)\in\mathbb{R}^{B\times T\times T}\
&\hat V = A V \in\mathbb{R}^{B\times T\times e} \
&H = U \odot \hat V \in\mathbb{R}^{B\times T\times e}\
&Y = H W_o + X \in\mathbb{R}^{B\times T\times d}
\end{align*}
]

### 公式含义解读

1. 从归一化输入$\tilde X$投影出三路：$(U,V)$（门控两路，维度扩张$(e=2d)$），$Z$（attention用低维共享表示$(s=128)$，$s\ll d$）；
2. $Z$经过轻量scale‑offset得到$(\mathcal{Q},\mathcal{K})$，**没有单独QKV大矩阵，QK来自同一个Z**，参数量大幅少于MHSA；
3. attention不使用softmax，用$\text{relu}^2$；$A$形状$T\times T$，仍然二次复杂度（FLASH‑Quad就是堆叠这个模块）；
4. $\hat V$是attention聚合后的value；
5. $U\odot\hat V$：**注意力聚合后的特征和门控U逐元素相乘**，这是GAU的核心：把GLU的同token门控升级成交互门控；当$(A=I)$（单位阵）GAU退化成标准GLU；
6. 最后投影回$d$维 + 残差shortcut。

### 每一步维度变化跟踪（B固定）

| 步骤 | 张量 | 维度 |
| --- | --- | --- |
| 输入 | $X$ | $([B,T,d])$ |
| Norm | $\tilde X$ | $([B,T,d])$ |
| 投影U | $U$ | $([B,T,e])$ |
| 投影V | $V$ | $([B,T,e])$ |
| 投影Z | $Z$ | $([B,T,s])$ |
| scale‑offset | $(\mathcal{Q},\mathcal{K})$ | $([B,T,s])$ |
| QK乘积+bias+relu² | $A$ | $([B,T,T])$ |
| attention加权value | $\hat V=AV$ | $([B,T,e])$ |
| 门控哈达玛积 | $H=U\odot\hat V$ | $([B,T,e])$ |
| 输出投影 | $H W_o$ | $([B,T,d])$ |
| 残差相加 | $Y$ | $([B,T,d])$ |

> 
> 关键对比MHSA：MHSA QKV都是$d$维多头；GAU QK压缩到很小的$(s=128)$，主要建模能力交给**门控U**，attention本身是“弱单头注意力”，所以后续做近似（Mixed Chunk Attention）性能损失很小，这是整篇论文的核心洞察。

## 三、GAU流程图（文字版框图，可直接画mermaid）

```
flowchart LR
    In["输入 X ∈ B×T×d"] --> Shortcut["残差分支保留X"]
    In --> Norm["LayerNorm / ScaleNorm<br/>得到 X̃ ∈ B×T×d"]

    Norm --> DenseU["Dense→U<br/>\(e=2d\)"]
    Norm --> DenseV["Dense→V<br/>\(e=2d\)"]
    Norm --> DenseZ["Dense→Z<br/>\(s=128\)"]

    DenseZ --> ScaleQ["scale‑offset → Q"]
    DenseZ --> ScaleK["scale‑offset → K"]

    ScaleQ & ScaleK --> QK["QKᵀ + rel_pos_bias<br/>A=relu²(·) ∈ B×\(T\times T\)"]
    QK --> Attn["ÂV = A @ V<br/>得到 V̂ ∈ B×T×e"]

    DenseU --> Hadamard["U \(\odot\) V̂<br/>逐元素相乘 H ∈ B×T×e"]
    Attn --> Hadamard

    Hadamard --> OutProj["Dense Wₒ → B×T×d"]
    OutProj --> AddRes["+ Shortcut X"]
    AddRes --> Out["输出 Y ∈ B×T×d"]
```

> 
> 论文原图Figure2(b)就是这个结构，省略norm和shortcut。

## 四、结合论文附录TF伪代码Code6（FLASH‑Quad，纯二次GAU）

> 
> 论文附录D Code6 TensorFlow伪代码，我做注释+维度标注：

```
def GAU(x, causal, norm_type='layer_norm', expansion_factor=2):
    """
    x: [B, T, d] 输入
    causal: bool 自回归需要causal mask
    expansion_factor=2 → e = d*2
    return: [B, T, d]
    """
    seq_len = tf.shape(x)[1]
    d = int(x.shape[-1])
    e = int(d * expansion_factor)
    shortcut, x = x, norm(x, norm_type=norm_type) # norm，保留shortcut

    s = 128
    # 一次dense同时分出U、V、Z三路；输出维度 2*e + s
    uv = tf.layers.dense(x, 2 * e + s)
    u, v, base = tf.split(tf.nn.silu(uv), [e, e, s], axis=-1)
    # u:\([B,T,e]\), v:\([B,T,e]\), base(Z):\([B,T,s]\)

    # scale‑offset(\(\mathcal{Q},\mathcal{K}\)的γ β)
    gamma = tf.get_variable('gamma', shape=[2, s])
    beta  = tf.get_variable('beta', shape=[2, s])
    base = tf.einsum('...r,hr->...hr', base, gamma) + beta
    base = rope(base, axis=1) # RoPE位置编码
    q, k = tf.unstack(base, axis=-2) # q,k ∈ \([B,T,s]\)

    # attention计算 A = relu²(QKᵀ + rel_pos_bias)
    qk = tf.einsum('bnd,bmd->bnm', q, k) # \([B,T,T]\)
    bias = rel_pos_bias(seq_len)
    kernel = tf.math.square(tf.nn.relu(qk / seq_len + bias))

    if causal:
        causal_mask = tf.linalg.band_part(tf.ones([seq_len,seq_len]),-1,0)
        kernel *= causal_mask

    v_hat = tf.einsum('bnm,bme->bne', kernel, v) # A@V → \([B,T,e]\)
    h = u * v_hat  # U \(\odot\) V̂，核心门控
    out = tf.layers.dense(h, d) # 投影回d维
    return out + shortcut
```

### 伪代码和公式对应关键点

1. `uv = dense(x,2*e+s)`：**用一个dense生成U、V、Z三路，计算共享**，这是GAU效率来源，不是3个独立dense；
2. `base`就是公式里的$Z$；`gamma/beta`对应$\mathcal Q,\mathcal K$逐维缩放偏移；
3. 没有softmax，`tf.math.square(tf.nn.relu(...))`就是$\text{relu}^2$；
4. `u * v_hat` 对应 $U\odot\hat V$；
5. RoPE加在Q/K的base上，还有相对位置bias；
6. causal场景给attention矩阵上三角mask。

## 五、GAU的核心特性（结合消融实验Table1/2）

1. 去掉softmax换成$\text{relu}^2$，性能几乎不掉；
2. 单头小维度$(s=128)$即可，不需要多头；**注意力模块本身能力被削弱，建模压力转移给门控U**；
3. 正因为注意力“不强”，后续给GAU套上Mixed‑Chunk混合分块近似得到FLASH（线性复杂度），PPL损失很小；如果直接把Mixed‑Chunk套给原生MHSA（MC‑TFM++），困惑度会显著恶化，论文Table5证实这点。

## 六、GAU vs FLASH关系

- **FLASH‑Quad**：直接堆叠GAU，仍然$O(T^2)$二次复杂度；
- **FLASH（线性）**：在GAU内部的attention替换为**Mixed Chunk Attention**：chunk内精确二次attention，chunk之间线性attention；整体$(O(T))$线性，输入要先reshape成`[B,G,C,d]`，$G$是块数量，$C$是块大小（一般256/512），伪代码见论文Code8。

如果你需要，我可以再帮你：

1. 推导Mixed‑Chunk Attention维度变换；
2. 对比GAU、MHSA、gMLP、RWKV的公式差异。


# forge中GAU与GAU原文对比

**核心判断**

v98 不是论文 GAU 的原样复现，而是保留了其门控骨架：

$$
O=\bigl(G\odot(AV)\bigr)W_O
$$

然后将 attention、Q/K 参数化和输出方式改造成了面向推荐历史序列的目标感知聚合器。

论文原始 GAU 是用于替代 Transformer 中“Attention + FFN”的通用 backbone 层，并强调较弱的单头、softmax-free attention；GAU 本身仍是二次复杂度，FLASH 才进一步做线性近似。<cite>[1](https://arxiv.org/pdf/2202.10447v1)</cite>

## 1. Q/K 生成方式不同

### 论文 GAU

论文先生成一个共享低维表示：

$$
Z=\phi_z(XW_z)\in\mathbb{R}^{B\times T\times s}
$$

然后 Q/K 只是对同一个 $Z$ 做逐维缩放和平移：

$$
Q=\gamma_q\odot Z+\beta_q
$$

$$
K=\gamma_k\odot Z+\beta_k
$$

通常 $s=128\ll d$。这种设计参数量很小，Q/K 高度共享。

### v98 GAU

Block 0 直接使用一个大 Dense：

$$
[Q,K,V,G]=XW_{\mathrm{fuse}}+b
$$

虽然代码用一个 `fuse_dense`，但 Q/K 对应独立列空间，本质上是两套独立线性投影，不再共享低维 $Z$。

Block 1 进一步变成异源投影：

$$
[Q,G]=X[:,0:1,:]W_{QG}
$$

$$
[K,V]=XW_{KV}
$$

因此 Block 1 已经更接近“单目标 Query 对历史序列做 Cross Attention”。

对应 [gau.py:L72-L88](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/chandler_live_aweme_tf_multi_cvr/v98/models/gau.py#L72-L88) 和 [gau.py:L145-L154](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/chandler_live_aweme_tf_multi_cvr/v98/models/gau.py#L145-L154)。

## 2. Attention 核不同

### 论文 GAU

论文采用单头、softmax-free 的平方 ReLU：

$$
A=\operatorname{ReLU}^2(QK^\top+b)
$$

论文消融显示，将 $\operatorname{ReLU}^2$ 换成 softmax 会有一定效果损失，这也是论文强调“弱 attention + 强门控”的依据。<cite>[2](https://ar5iv.labs.arxiv.org/html/2202.10447)</cite>

### v98 GAU

当前生效配置 `use_softmax=True`：

$$
S=
\operatorname{Clip}
\left(
\frac{QK^\top}{\sqrt{s}}+P,-100,100
\right)
$$

$$
A=
\operatorname{Softmax}
\left(
\frac{S}{\tau}-10000(1-M)
\right)
$$

它比论文多了：

- 标准 $\sqrt{s}$ 缩放
- 可学习温度 $\tau$
- logits 截断到 `[-100,100]`
- padding mask
- 标准 softmax

因此 v98 的 attention 更接近标准 scaled dot-product attention。代码中的 `use_softmax=False` 分支只是直接计算 $QK^\top V$，也不是论文的 $\operatorname{ReLU}^2$。

见 [gau.py:L107-L130](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/chandler_live_aweme_tf_multi_cvr/v98/models/gau.py#L107-L130) 和 [gau.py:L163-L177](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/chandler_live_aweme_tf_multi_cvr/v98/models/gau.py#L163-L177)。

## 3. Q/K 维度更大

论文通常使用：

$$
s=128\ll d
$$

v98 设置为：

$$
s=\frac H2
$$

见 [aweme_live_multi_ctr_model.py:L596-L609](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/chandler_live_aweme_tf_multi_cvr/v98/models/aweme_live_multi_ctr_model.py#L596-L609)。

因此 v98 没有像论文一样强约束 attention 为“小容量模块”，而是赋予 attention 更强的拟合能力。

两者的门控扩展维度一致：

$$
e=2H
$$

并且都采用：

$$
O=
\left[
\operatorname{SiLU}(G)
\odot
\left(A\operatorname{SiLU}(V)\right)
\right]W_O
$$

这是 v98 与论文最核心的一致点。

## 4. 位置建模不同

论文使用相对位置偏置 $b_{i-j}$，偏置主要由相对距离决定。

v98 直接训练完整的位置参数表：

$$
P_0\in\mathbb{R}^{1\times(T+1)\times(T+1)}
$$

Block 1 使用：

$$
P_1\in\mathbb{R}^{1\times1\times(T+1)}
$$

这不是标准相对位置编码，而是和固定序列长度绑定的二维 attention-logit 参数。它拟合能力更强，但对长度变化的泛化更弱。

见 [gau.py:L101-L105](file:///Users/bytedance/pyworkspace/bytedance_project/forge_models/chandler_live_aweme_tf_multi_cvr/v98/models/gau.py#L101-L105)。

## 5. 层间结构和输出目的不同

论文每个 GAU 都是等宽序列层：

$$
X_{l+1}=X_l+\operatorname{GAU}(X_l)
\in\mathbb{R}^{B\times T\times d}
$$

每个位置都保留，适合堆叠成语言模型 backbone。

v98 使用两层特殊结构：

$$
X_0=[q;E]\in\mathbb{R}^{B\times(T+1)\times H}
$$

$$
X_1=X_0+\operatorname{GAUBlock}_0(X_0)
$$

$$
y=\operatorname{GAUBlock}_1(X_1[:,0:1,:],X_1)
\in\mathbb{R}^{B\times1024}
$$

其中：

- Block 0：所有位置互相交互，有残差。
- Block 1：只有目标 Query 读取完整序列，没有残差。
- 最终只保留一个 `[B,1024]` 向量。

所以 v98 GAU 的最终目的不是更新整条序列，而是把历史行为压缩成一个目标相关的全局 token。

## 6. 复杂度目标不同

论文标题中的 “Linear Time” 来自后续 FLASH：

- 局部 chunk 内精确二次 attention
- chunk 之间使用线性 attention

v98 没有实现这套 FLASH 近似。其 Block 0 仍然是：

$$
O((T+1)^2)
$$

Block 1 是单 Query：

$$
O(T+1)
$$

由于 v98 的 GAU 序列通常只有15～60项，工程上可以接受完整 attention，因此重点是聚合质量而不是线性复杂度。

**一句话总结：v98 保留了论文 GAU 的“Attention 聚合结果 × 门控分支”核心，但把低容量 softmax-free 自注意力，改造成了高容量 softmax、目标感知、两阶段序列池化模块。**