# OneTrans 三篇论文的 PyTorch 教学复现

本工程围绕短视频推荐构造合成的 `user / item / content / context / history / slate`
特征，提供三个可运行模型：

- `OneTransRanker`：统一序列建模与特征交互。
- `OneTransV2Mini`：共享用户历史，联合训练召回、粗排、精排，并做精排到粗排的蒸馏。
- `OneTransGSRMini`：在请求级候选池上无放回地自回归生成曝光 slate，并施加类别和广告约束。

详细的论文结构、公式、训练方式、系统优化和复现边界见
[`REPORT.md`](REPORT.md)。

## 环境与运行

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 train.py --model all --epochs 2 --samples 384 --batch-size 32
```

也可以单独训练：

```bash
python3 train.py --model onetrans
python3 train.py --model v2
python3 train.py --model gsr
```

训练日志包含 `elapsed` 累计耗时。

## 数据张量

点式排序样本的主要字段：

| 字段 | 形状 | 含义 |
|---|---:|---|
| `history_item/author/category/content_type/duration` | `[B, L]` | 用户历史行为的离散特征 |
| `history_dense` | `[B, L, 3]` | 播放完成度、内容质量、归一化时间 |
| `candidate_*` | `[B]` | 当前候选 item/content 特征 |
| `candidate_dense` | `[B, 5]` | 质量、活跃度、时效、时长、短视频标志 |
| `click/conversion` | `[B]` | CTR/CVR 二分类标签 |
| `sid` | `[B, 3]` | 教学用三级 Semantic ID |

GSR 请求级样本将候选特征扩展为 `[B, N]`，目标 `target_slate` 为
`[B, T]`，每个值是请求内候选下标。

## 文件结构

```text
onetrans_repro/
  data.py       # 合成短视频推荐数据
  models.py     # OneTrans、V2、GSR
tests/
  test_models.py
train.py
REPORT.md
```

合成数据只用于验证实现和训练链路，不能用于复现论文业务指标。
