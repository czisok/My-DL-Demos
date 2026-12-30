# OneTrans PyTorch Demo

这是一个可独立运行的短视频推荐多任务模型，参考当前仓库中的 `v98` 和
`v728` OneTrans 实现完成。当前工作区没有找到名为 `v98h` 的目录，因此将
用户所说的 `v98h` 按 `v98` 处理。

模型覆盖：

- 用户、item、author、context 普通特征；
- 看播序列和互动序列两条普通历史序列；
- 一条长度为 1000 的长行为序列；
- GAU 序列聚合；
- 可配置层数的 Query Decoding + Query Boosting；
- 点击率、点赞率、关注率三个二分类目标；
- 0~600 秒观看时长 CORAL 序数回归；
- AUC、PR-AUC、LogLoss、MAE、RMSE 和 30 秒容差准确率。

完整原理与维度说明见 [MODELING.md](./MODELING.md)。

## 快速运行

在仓库根目录执行：

```bash
python3 -m onetrans_torch_demo.train --quick
```

运行两轮完整 mock 训练：

```bash
python3 -m onetrans_torch_demo.train \
  --epochs 2 \
  --train-samples 512 \
  --valid-samples 256 \
  --batch-size 8 \
  --num-blocks 2
```

强制使用 CPU：

```bash
python3 -m onetrans_torch_demo.train --quick --device cpu
```

运行单元测试：

```bash
python3 -m pytest onetrans_torch_demo/tests -q
```

## 目录

```text
onetrans_torch_demo/
├── config.py       # 特征词表、序列长度、模型宽度和 block 数
├── data.py         # 可学习的短视频推荐 mock 数据
├── model.py        # GAU、SparseMoE、OneTrans 和多任务头
├── losses.py       # 二分类 + CORAL 序数损失 + 权重为 0 的 MoE 均衡 loss
├── metrics.py      # 推荐系统评估指标
├── train.py        # 训练与验证入口
├── tests/
│   └── test_shapes.py
├── MODELING.md     # 完整建模说明
└── requirements.txt
```
