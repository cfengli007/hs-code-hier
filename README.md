# HS 编码层级分类实验

面向海关商品归类的层级分类实验，使用真实报关数据（60,690 条，2,659 个十位编码）。

## 数据

`/home/aistudio/data/datasets/407189/hs-code-60690/customs_goods_library.xlsx`

字段：商品编号（10 位 HS 编码）、商品名称、规格型号（`|` 分隔的申报要素）。

## 环境

PaddlePaddle 已自带 PyTorch，仅需：

```bash
pip install transformers pandas openpyxl
```

## 运行

单次完整实验（基线 + 一致性损失 + 树约束解码 + 尾部路由）：

```bash
cd /home/aistudio/work
python src/train_hier.py
```

只跑基线：

```bash
MODE=base python src/train_hier.py
```

调整轮数：

```bash
EPOCHS=4 python src/train_hier.py
```

## 输出

结果写入 `/home/aistudio/work/out/result.json`，包含：

- `level_top1/3/5`：章、品目、子目、十位各层 Top-1/3/5 准确率
- `e2e_argmax`：逐层独立 argmax 的端到端十位准确率（对照）
- `e2e_tree`：税则树约束解码的端到端准确率（实验组）
- `routing`：按 margin 与按前缀频次的"自动放行率—精确率"曲线
- `long_tail`：按训练样本量分桶的准确率

## 说明

TF-IDF + 线性 SVM 的 CPU 基线在 `cpu_baseline.py`，用于对照"轻量方案能达到多少"。
