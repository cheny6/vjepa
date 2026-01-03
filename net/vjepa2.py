import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy

class HierarchicalMaskGenerator(nn.Module):
    """层次化掩码生成器 - 支持空间层次化预测"""
    
    def __init__(self, num_joints=25, num_frames=64, 
                 spatial_mask_ratio=0.3, temporal_mask_ratio=0.2,
                 mask_consistency=0.3, smooth_kernel_size=3):
        super().__init__()
        self.num_joints = num_joints
        self.num_frames = num_frames
        
        # 定义身体部位层次结构 (NTU RGB+D骨架结构) - 修正为0-based索引
        self.body_hierarchy = {
            'global': list(range(25)),
            'upper_body': [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20], 
            'lower_body': [0,1,11,12,13,14,15,16,17,18,19,20,21,22,23], 
            'left_arm': [4,5,6,7,8,9],
            'right_arm': [10,11,12,13,14,15],  
            'left_leg': [16,17,18], 
            'right_leg': [19,20,21], 
            'torso': [0,1,2,3,11,12,13,14,15,16,17],
            'head': [1,2,3]  # 0-based
        }
        
        self.spatial_mask_ratio = spatial_mask_ratio
        self.temporal_mask_ratio = temporal_mask_ratio
        self.mask_consistency = mask_consistency  # 掩码一致性约束
        self.smooth_kernel_size = smooth_kernel_size  # 平滑核大小
        
    def generate_constrained_mask(self, batch_size, device, mask_ratio, num_elements):
        """生成约束掩码 - 核心优化"""
        # 1. 生成基础随机掩码概率
        base_probs = torch.rand(batch_size, num_elements, device=device)
        
        # 2. 约束边界：防止极端值，确保最小一致性
        min_prob = max(0.1, self.mask_consistency * mask_ratio)
        max_prob = min(0.9, 1.0 - self.mask_consistency * (1 - mask_ratio))
        constrained_probs = torch.clamp(base_probs, min_prob, max_prob)
        
        # 3. 时间/空间平滑：减少突变
        if self.smooth_kernel_size > 1:
            # 对概率进行一维高斯平滑
            probs_reshaped = constrained_probs.unsqueeze(1)  # [B, 1, N]
            smoothed_probs = F.avg_pool1d(
                probs_reshaped, 
                kernel_size=self.smooth_kernel_size, 
                stride=1, 
                padding=self.smooth_kernel_size//2
            ).squeeze(1)
            constrained_probs = smoothed_probs
        
        # 4. 生成最终掩码
        mask = constrained_probs < mask_ratio
        
        return mask
    
    def generate_hierarchical_mask(self, batch_size, device, hierarchy_level='random'):
        """生成层次化掩码 - 使用约束随机性"""
        masks = {}
        
        if hierarchy_level == 'random':
            # 随机选择层次级别
            levels = ['global', 'upper_body', 'lower_body', 'left_arm', 'right_arm', 'left_leg', 'right_leg', 'torso', 'head']
            hierarchy_level = np.random.choice(levels)
        
        # 使用约束掩码生成替代完全随机掩码
        spatial_mask = self.generate_constrained_mask(batch_size, device, self.spatial_mask_ratio, self.num_joints)
        temporal_mask = self.generate_constrained_mask(batch_size, device, self.temporal_mask_ratio, self.num_frames)
        
        # 层次化掩码
        for level, joints in self.body_hierarchy.items():
            level_mask = torch.zeros(batch_size, self.num_joints, device=device, dtype=torch.bool)
            joint_indices = torch.tensor(joints, device=device)
            level_mask[:, joint_indices] = True
            
            # 结合基础掩码和层次掩码
            combined_spatial = spatial_mask & level_mask
            combined_mask = combined_spatial.unsqueeze(1) | temporal_mask.unsqueeze(2)
            masks[level] = combined_mask.permute(0, 2, 1)  # [B, V, T]
        
        return masks, hierarchy_level

class BidirectionalPredictor(nn.Module):
    """双向预测器 - 支持前向和后向预测"""
    
    def __init__(self, input_dim=512, hidden_dim=1024, output_dim=512, num_layers=3):
        super().__init__()
        
        # 前向预测器 (从可见预测掩码)
        self.forward_predictor = self._build_mlp(input_dim, hidden_dim, output_dim, num_layers)
        
        # 后向预测器 (从掩码预测可见)
        self.backward_predictor = self._build_mlp(input_dim, hidden_dim, output_dim, num_layers)
        
        # 融合层 - 结合双向预测结果
        self.fusion_layer = nn.Sequential(
            nn.Linear(output_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def _build_mlp(self, input_dim, hidden_dim, output_dim, num_layers):
        """构建MLP预测器"""
        layers = []
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        
        for i in range(num_layers):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < num_layers - 1:
                layers.append(nn.BatchNorm1d(dims[i+1]))
                layers.append(nn.ReLU(inplace=True))
        
        return nn.Sequential(*layers)
    
    def forward(self, x_visible, x_masked):
        """
        双向预测
        x_visible: 可见部分的特征 [B, D]
        x_masked: 被掩码部分的特征 [B, D]
        """
        # 前向预测：从可见预测掩码部分
        forward_pred = self.forward_predictor(x_visible)
        
        # 后向预测：从掩码部分预测可见
        backward_pred = self.backward_predictor(x_masked)
        
        # 融合双向预测
        combined = torch.cat([forward_pred, backward_pred], dim=1)
        fused_pred = self.fusion_layer(combined)
        
        return fused_pred, forward_pred, backward_pred

class HST_VJEPA(nn.Module):
    """层次化时空VJEPA - 专注于空间层次化和双向预测"""
    
    def __init__(self, encoder, moving_average_decay, num_joints, num_frames, 
                 spatial_mask_ratio=0.15, temporal_mask_ratio=0.08, predictor_hidden_dim=512,
                 multi_scale=True, min_spatial_ratio=0.08, max_spatial_ratio=0.25):
        super().__init__()
        
        # 保存配置参数
        self.multi_scale = multi_scale
        self.min_spatial_ratio = min_spatial_ratio
        self.max_spatial_ratio = max_spatial_ratio
        
        # 编码器
        self.encoder = encoder
        self.target_encoder = copy.deepcopy(encoder)
        
        # 初始化目标编码器
        for param_q, param_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
            
        self.moving_average_decay = moving_average_decay
        
        # 层次化掩码生成器
        self.mask_generator = HierarchicalMaskGenerator(
            num_joints=num_joints,
            num_frames=num_frames,
            spatial_mask_ratio=spatial_mask_ratio,
            temporal_mask_ratio=temporal_mask_ratio
        )
        
        # 双向预测器
        self.predictor = BidirectionalPredictor(
            input_dim=512,
            hidden_dim=predictor_hidden_dim,
            output_dim=512,
            num_layers=4
        )
        
        # 层次化损失权重
        self.hierarchy_weights = {
            'global': 1.0,
            'upper_body': 0.8,
            'lower_body': 0.8,
            'left_arm': 0.6,
            'right_arm': 0.6,
            'left_leg': 0.6,
            'right_leg': 0.6,
            'torso': 0.7,
            'head': 0.5
        }
        
        # 添加Dropout正则化
        self.predictor_dropout = nn.Dropout(0.1)  # 预测器dropout
        self.temporal_dropout = nn.Dropout(0.05)  # 时间维度dropout
        
    def update_target_encoder(self):
        """动量更新目标编码器"""
        for param_q, param_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            param_k.data = param_k.data * self.moving_average_decay + param_q.data * (1. - self.moving_average_decay)
    
    def apply_mask(self, x, mask):
        """应用掩码到输入数据"""
        B, C, T, V, M = x.shape
        mask_expanded = mask.unsqueeze(1).unsqueeze(-1)  # [B, 1, V, T, 1]
        mask_expanded = mask_expanded.permute(0, 1, 3, 2, 4)  # [B, 1, T, V, 1]
        mask_expanded = mask_expanded.expand(B, C, T, V, M)  # 扩展到所有通道和人数
        
        return x * (1 - mask_expanded.float())
    
    def extract_features_with_mask(self, x, mask):
        """提取可见部分和被掩码部分的特征"""
        x_masked = self.apply_mask(x, mask)
        
        # 提取整体特征
        z_visible = self.encoder(x_masked, return_projection=True)
        
        # 提取被掩码部分的特征（通过补零反向推理）
        x_inverted = x * mask.unsqueeze(1).unsqueeze(-1).permute(0, 1, 3, 2, 4).expand_as(x).float()
        z_masked = self.encoder(x_inverted, return_projection=True)
        
        return z_visible, z_masked
    
    def forward(self, x1, x2):
        """层次化双向预测的前向传播 - 只保留主损失"""
        batch_size = x1.size(0)
        device = x1.device
        
        # 层次化掩码
        masks1, level1 = self.mask_generator.generate_hierarchical_mask(batch_size, device)
        masks2, level2 = self.mask_generator.generate_hierarchical_mask(batch_size, device)
        
        mask1 = masks1[level1]
        mask2 = masks2[level2]
        
        # 提取特征
        z1_visible, z1_masked = self.extract_features_with_mask(x1, mask1)
        z2_visible, z2_masked = self.extract_features_with_mask(x2, mask2)
        
        # 目标特征（不计算梯度）
        with torch.no_grad():
            target_z1 = self.target_encoder(x1, return_projection=True)
            target_z2 = self.target_encoder(x2, return_projection=True)
        
        # 双向预测（只保留融合预测，忽略前向和后向预测）
        pred_z1, _, _ = self.predictor(z1_visible, z1_masked)  # 只使用融合预测
        pred_z2, _, _ = self.predictor(z2_visible, z2_masked)  # 只使用融合预测
        
        target_z1_detach = target_z1.detach_()
        target_z2_detach = target_z2.detach_()
        
        # 只计算主损失（对称损失）
        loss_main_1 = self.cosine_similarity_loss(pred_z1, target_z2_detach)
        loss_main_2 = self.cosine_similarity_loss(pred_z2, target_z1_detach)
        total_loss = (loss_main_1 + loss_main_2) / 2
        
        return total_loss
    
    def cosine_similarity_loss(self, p, z):
        """余弦相似度损失"""
        p = F.normalize(p, dim=1)
        z = F.normalize(z, dim=1)
        return 2 - 2 * (p * z).sum(dim=1).mean()
    
    def get_encoder(self):
        """获取编码器用于下游任务"""
        return self.encoder