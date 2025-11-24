# 自定义数据集使用说明

本项目已修改为支持自定义观测数据集，无需真实反事实结果。

## 数据格式要求

CSV 文件格式：
- **最后列**：Outcome (Y) - 观测结果
- **倒数第二列**：Treatment (T) - 治疗指示（0 或 1）
- **前面所有列**：Covariates (X) - 特征变量

示例：
```
feature1, feature2, ..., feature_n, Treatment, Outcome
1.2, 3.4, ..., 5.6, 0, 10.5
2.1, 4.5, ..., 6.7, 1, 12.3
...
```

## 使用方法

### 1. 准备数据

将你的数据文件放在 `data/selected_columns.csv`（或指定其他路径）

### 2. 运行训练

```bash
# 基本训练（不使用 PSM）
python main_ganite_torch.py \
  --data_name custom \
  --csv_path data/selected_columns.csv \
  --t_col_name term_binary \
  --y_col_name y \
  --train_rate 0.8 \
  --h_dim 50 \
  --iteration 10000 \
  --batch_size 512 \
  --alpha 1 \
  --beta 1 \
  --lr 1e-4 \
  --name custom_experiment

# 使用 PSM
python main_ganite_torch.py \
  --data_name custom \
  --csv_path data/selected_columns.csv \
  --t_col_name term_binary \
  --y_col_name y \
  --train_rate 0.8 \
  --h_dim 50 \
  --iteration 10000 \
  --batch_size 512 \
  --alpha 1 \
  --beta 1 \
  --lr 1e-4 \
  --name custom_experiment_psm \
  --use_psm \
  --ps_clip 0.01
```

### 3. 输出结果

训练完成后，会在 `results/<name>/` 目录下生成：

- **`ite_prediction_results.csv`**：包含所有样本的 ITE 预测结果
  - 原始特征列（X）
  - Treatment（T）
  - Observed_Outcome（Y）
  - Predicted_Y0（预测的 T=0 时的结果）
  - Predicted_Y1（预测的 T=1 时的结果）
  - Predicted_ITE（个体治疗效应 = Y1 - Y0）

- **`models/`**：保存的模型文件
- **`logs/`**：TensorBoard 日志文件

## 主要修改

1. **`data_loading.py`**：
   - 新增 `data_loading_custom()` 函数
   - 支持读取自定义 CSV 文件
   - 返回 `None` 作为潜在结果（无真实反事实）

2. **`ganite_torch.py`**：
   - 添加 `has_ground_truth` 参数
   - 当无真实反事实时，跳过 PEHE 和 ATE 计算
   - 返回训练好的 `inference_net` 用于 ITE 预测

3. **`main_ganite_torch.py`**：
   - 支持 `--data_name custom` 选项
   - 自动进行 ITE 预测并导出到 CSV
   - 跳过需要真实反事实的评估指标

## 注意事项

1. **数据格式**：确保 CSV 文件格式正确（最后两列是 T 和 Y）
2. **数据类型**：所有列应为数值型
3. **缺失值**：数据不应包含缺失值
4. **训练/测试划分**：使用 `--train_rate` 控制训练集比例（默认 0.8）

## 示例输出

训练完成后会显示：
```
Loaded 1000 samples with 40 features
Treatment distribution: T=0: 500, T=1: 500
Outcome range: [0.0000, 100.0000]
...
Finish GANITE training and potential outcome estimations
No ground truth counterfactuals available. Skipping PEHE and ATE calculation.
Predicting ITE for all samples...
ITE predictions saved to results/custom_experiment/ite_prediction_results.csv
ITE statistics: mean=2.3456, std=1.2345
ITE range: [-5.6789, 10.1234]
```

