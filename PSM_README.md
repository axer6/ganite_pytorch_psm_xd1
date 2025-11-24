# PSM (Propensity Score Matching) 改进说明

## 概述

本项目在原始 GANITE 基础上引入了 **Propensity Score Matching (PSM)** 功能，通过在 Inference Network 的损失函数中对 T=0 和 T=1 的样本分别赋权重，来减弱原数据集不同组协变量之间选择偏差所造成的影响。

## 核心改进

### 1. 倾向得分估计 (`data_loading.py`)

- **新增功能**：使用逻辑回归估计倾向得分 P(T=1|X)
- **实现方式**：
  - 对特征进行标准化处理
  - 使用 `sklearn.linear_model.LogisticRegression` 拟合模型
  - 对倾向得分进行裁剪（默认范围 [0.01, 0.99]）以避免极端值
- **返回值**：当 `use_psm=True` 时，额外返回 `train_ps` 和 `test_ps`

### 2. Inference Network 加权损失 (`ganite_torch.py`)

- **核心思想**：在 Inference Network 的损失函数中，对 T=0 和 T=1 的样本分别使用倾向得分权重
- **权重计算**：
  - 对于 T=1 的样本：权重 w₁ = 1/PS
  - 对于 T=0 的样本：权重 w₀ = 1/(1-PS)
  - 权重会进行归一化以稳定训练
- **损失函数修改**：
  - `I_loss1`（预测 Y(1)）：对 T=1 的样本应用权重
  - `I_loss2`（预测 Y(0)）：对 T=0 的样本应用权重
- **效果**：通过加权，平衡不同治疗组之间的协变量分布差异，减弱选择偏差

## 使用方法

### 基本用法（不使用 PSM）

```bash
python main_ganite_torch.py --data_name twin --train_rate 0.8 \
  --h_dim 50 --iteration 10000 --batch_size 4096 --alpha 1 --beta 1 \
  --lr 1e-5 --name baseline --dropout False --adamw False
```

### 使用 PSM

```bash
python main_ganite_torch.py --data_name twin --train_rate 0.8 \
  --h_dim 50 --iteration 10000 --batch_size 4096 --alpha 1 --beta 1 \
  --lr 1e-5 --name psm_experiment --dropout False --adamw False \
  --use_psm --ps_clip 0.01
```

### 参数说明

- `--use_psm`: 启用 PSM 功能（默认：False）
- `--ps_clip`: 倾向得分裁剪值，避免极端权重（默认：0.01）

## 改动位置总结

### 1. `data_loading.py`
- **位置**：函数签名和返回值
- **改动**：
  - 添加 `use_psm` 和 `ps_clip` 参数
  - 添加倾向得分估计逻辑（使用逻辑回归）
  - 返回值根据 `use_psm` 决定是否包含倾向得分

### 2. `ganite_torch.py`
- **位置**：函数签名、数据加载、Inference Network 损失计算
- **改动**：
  - 添加 `train_ps` 和 `test_ps` 参数
  - 添加 `compute_psm_weights()` 函数计算权重
  - 添加 `weighted_bce_loss()` 函数实现加权损失
  - 修改 Inference Network 损失计算，对 T=0 和 T=1 分别应用权重
  - DataLoader 根据是否使用 PSM 决定是否包含倾向得分

### 3. `main_ganite_torch.py`
- **位置**：数据加载调用、参数传递、命令行参数
- **改动**：
  - 添加 `--use_psm` 和 `--ps_clip` 命令行参数
  - 根据参数决定是否估计倾向得分
  - 将倾向得分传递给 `ganite_torch()` 函数

## 理论依据

### Propensity Score Matching (PSM)

PSM 是一种用于处理观察性研究中选择偏差的方法。核心思想是：

1. **倾向得分**：P(T=1|X) 表示给定协变量 X 下接受治疗的概率
2. **权重平衡**：通过给不同治疗组的样本赋权重，使得加权后的协变量分布在两组间更平衡
3. **逆概率加权**：
   - T=1 的样本权重 = 1/PS（因为 PS 大时，该样本更容易被分配到治疗组，需要降权）
   - T=0 的样本权重 = 1/(1-PS)（因为 1-PS 大时，该样本更容易被分配到对照组，需要降权）

### 在 GANITE 中的应用

在 Inference Network 中：
- **I_loss1** 用于预测 Y(1)（接受治疗时的潜在结果）
- **I_loss2** 用于预测 Y(0)（未接受治疗时的潜在结果）

通过分别对 T=1 和 T=0 的样本应用倾向得分权重，可以：
- 平衡不同治疗组之间的协变量分布
- 减弱选择偏差对潜在结果估计的影响
- 提高 ITE（Individual Treatment Effect）估计的准确性

## 预期效果

使用 PSM 后，预期可以：
- 降低 PEHE（Precision in Estimation of Heterogeneous Effect）
- 提高 ATE（Average Treatment Effect）估计的准确性
- 特别是在存在明显选择偏差的数据集上效果更明显

## 注意事项

1. **倾向得分估计质量**：倾向得分的估计质量直接影响 PSM 效果，建议检查倾向得分的分布
2. **权重稳定性**：极端倾向得分会导致极端权重，通过 `ps_clip` 参数可以控制
3. **计算开销**：PSM 会增加少量计算开销（主要是倾向得分估计和权重计算）

## 实验建议

1. **对比实验**：分别运行带 PSM 和不带 PSM 的版本，对比 PEHE 和 ATE 指标
2. **超参数调优**：可以尝试不同的 `ps_clip` 值（如 0.01, 0.05, 0.1）
3. **倾向得分检查**：检查 `results/<name>/` 目录下的倾向得分统计信息（如果添加了相关日志）

