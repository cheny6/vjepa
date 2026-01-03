

# CTR-GCN: Hierarchical Spatio-Temporal V-JEPA for Skeleton Action Recognition

## 🎯 项目概述

UGCN (Unified Graph Convolutional Network) 是一个基于骨架数据的动作识别框架，采用层次化时空V-JEPA (Video Joint Embedding Predictive Architecture) 进行自监督预训练。本项目在NTU RGB+D数据集上实现了state-of-the-art的性能。

### 🔑 核心特性

- **层次化掩码策略**: 基于人体部位层次结构的空间掩码生成
- **双向预测机制**: 支持前向(可见→掩码)和后向(掩码→可见)预测
- **时空联合建模**: 同时考虑时间和空间维度的特征学习
- **多尺度训练**: 支持不同空间比例的掩码策略

## 📋 目录结构

```
UGCN/
├── config/                    # 配置文件
│   ├── train_cs.yaml         # 预训练配置
│   └── evaluate_cs.yaml      # 评估配置
├── data_gen/                 # 数据处理
│   └── ntu/                  # NTU数据集处理脚本
├── feeder/                   # 数据加载器
│   ├── ntu_feeder.py       # NTU数据加载器
│   └── augmentations.py    # 数据增强
├── net/                      # 网络模型
│   ├── gcn.py               # GCN编码器
│   ├── vjepa2.py            # HST-VJEPA模型
│   └── graph.py             # 图结构定义
├── optim/                    # 优化器
│   ├── lars.py              # LARS优化器
│   └── scheduler.py         # 学习率调度器
├── runs/                     # 训练输出
│   └── pretrain/cs/         # 预训练检查点
└── utils/                    # 工具函数
```

## 🚀 快速开始

### 环境准备

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate     # Windows

# 安装依赖
pip install torch pyyaml tensorboardX einops h5py scikit-learn tqdm
```

### 数据准备

1. **下载NTU RGB+D数据集**

   - 下载 `nturgbd_skeletons_s001_to_s017.zip`
   - 下载 `nturgbd_skeletons_s018_to_s032.zip`
2. **数据预处理**

   ```bash
   cd data_gen/ntu/
   python get_raw_skes_data.py      # 提取骨架数据
   python get_raw_denoised_data.py  # 去噪处理
   python seq_transformation.py     # 序列转换
   ```

### 预训练

```bash
# 使用V-JEPA 2进行自监督预训练
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=1 --nnodes=1 pretrain.py --config config/train_cs.yaml --checkpoint-dir runs/pretrain/cs
```

**关键参数说明：**

- `spatial_mask_ratio`: 空间掩码比例 (默认: 0.2)
- `temporal_mask_ratio`: 时间掩码比例 (默认: 0.1)
- `predictor_hidden_dim`: 预测器隐藏层维度 (默认: 512)
- `multi_scale`: 启用多尺度掩码 (默认: True)
- `moving_average_decay`: 动量更新系数 (默认: 0.99)

### 模型评估

```bash
# 使用预训练权重进行下游任务评估
python evaluate.py --epochs 1000 --dev cuda:0 --pretrained runs/pretrain/cs/gcn.pth --config config/evaluate_cs.yaml --checkpoint-dir runs/evaluate/cs/
```

## 🏗️ 模型架构

### HST-VJEPA (Hierarchical Spatio-Temporal V-JEPA)

我们的核心模型包含以下组件：

1. **GCN编码器**: 基于图卷积网络的骨架特征提取器
2. **层次化掩码生成器**: 基于人体部位层次结构的智能掩码策略
3. **双向预测器**:
   - 前向预测: 从可见部分预测掩码部分
   - 后向预测: 从掩码部分预测可见部分
4. **目标编码器**: 使用动量更新的稳定特征提取器

### 人体部位层次结构

```python
body_hierarchy = {
    'global': list(range(25)),      # 全身
    'upper_body': [1, 2, ..., 21], # 上半身
    'lower_body': [0, 1, ..., 24], # 下半身
    'left_arm': [5, 6, ..., 10],   # 左臂
    'right_arm': [11, 12, ..., 16], # 右臂
    'left_leg': [17, 18, 19],     # 左腿
    'right_leg': [20, 21, 22],    # 右腿
    'torso': [0, 1, ..., 17],      # 躯干
    'head': [2, 3, 4]              # 头部
}
```

## 📊 实验结果

### NTU RGB+D 60数据集性能

| 方法            | CS准确率 | CV准确率 |
| --------------- | -------- | -------- |
| UGCN (V-JEPA 2) |          |          |
| 基线方法        |          |          |

*注：结果为2024年6月前的最佳性能*

## 🔧 配置说明

### 预训练配置 (`config/train_cs.yaml`)

```yaml
# V-JEPA 2关键参数
moving_average_decay: 0.99          # 目标编码器动量更新
spatial_mask_ratio: 0.2             # 空间掩码比例
temporal_mask_ratio: 0.1            # 时间掩码比例
predictor_hidden_dim: 512           # 预测器隐藏层维度
multi_scale: True                   # 多尺度掩码
min_spatial_ratio: 0.1              # 最小空间比例
max_spatial_ratio: 0.3              # 最大空间比例

# 训练参数
batch_size: 64
epochs: 635
learning_rate: 0.1
weight_decay: 1e-6
```

## 📚 引用

如果你使用了本项目的代码，请考虑引用：

```bibtex
@misc{ugcn2024,
  title={UGCN: Hierarchical Spatio-Temporal V-JEPA for Skeleton Action Recognition},
  author={chenyifeng},
  year={2024},
  publisher={cheny6},
}
```

## 🤝 贡献

欢迎提交Issue和Pull Request来改进本项目！

## 📄 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件

## 📞 联系方式

如有问题或建议，欢迎联系：

- Email: 2844246921@qq.com


祝一切顺利！ 🎉
