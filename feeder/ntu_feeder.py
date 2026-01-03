import numpy as np
import torch
from . import tools
import random
from . import augmentations

class Feeder_single(torch.utils.data.Dataset):
    """ Feeder for evaluation (single input, 无随机增强、固定时序裁剪) """

    def __init__(self, data_path, split='test', window_size=64, stream='joint'):
        # 评估阶段仅保留必要参数，关闭所有增强相关参数
        self.data_path = data_path
        self.window_size = window_size  # 与训练窗口大小保持一致
        self.split = split
        self.stream = stream
        self.load_data()

    def load_data(self):
        npz_data = np.load(self.data_path, mmap_mode='r')
        # 加载数据（与训练Feeder_dual逻辑完全对齐）
        if self.split == 'train':
            self.data = npz_data['x_train']
            self.label = np.where(npz_data['y_train'] > 0)[1]
        elif self.split == 'test':
            self.data = npz_data['x_test']
            self.label = np.where(npz_data['y_test'] > 0)[1]
        else:
            raise NotImplementedError('data split only supports train/test')
        
        # 修复数据形状转换问题
        # 原始数据形状: (N, T, 150) -> 需要转换为 (N, 3, T, 25, 2)
        N, T, _ = self.data.shape
        # 正确的形状转换
        self.data = self.data.reshape((N, T, 2, 25, 3)).transpose(0, 4, 1, 3, 2)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        # 1. 加载原始数据（无随机增强），mmap模式下copy避免修改原数据
        data_numpy = self.data[index].copy()
        label = self.label[index]
        
        # 2. 固定时序裁剪（评估阶段取中间段，无随机）
        C, T, V, M = data_numpy.shape
        data_numpy = self._fixed_temporal_crop(data_numpy, T)
        
        # 3. 流转换：与训练Feeder_dual完全一致
        data_numpy = torch.from_numpy(data_numpy).float() 
        if self.stream == 'motion':
            motion = torch.zeros_like(data_numpy)
            motion[:, :, :-1, :, :] = data_numpy[:, :, 1:, :, :] - data_numpy[:, :, :-1, :, :]
            data_numpy = motion
        elif self.stream == 'bone':
            Bone = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21),
                    (10, 9), (11, 10), (12, 11), (13, 1), (14, 13), (15, 14), (16, 15), (17, 1),
                    (18, 17), (19, 18), (20, 19), (21, 21), (22, 23), (23, 8), (24, 25), (25, 12)]
            bone = torch.zeros_like(data_numpy)
            for v1, v2 in Bone:
                bone[:, :, :, v1 - 1, :] = data_numpy[:, :, :, v1 - 1, :] - data_numpy[:, :, :, v2 - 1, :]
            data_numpy = bone
        elif self.stream != 'joint':
            raise ValueError(f"Unsupported stream: {self.stream}")

        return data_numpy, label, index

    def _fixed_temporal_crop(self, data_numpy, valid_frames):
        C, T, V, M = data_numpy.shape
        target_size = self.window_size

        if valid_frames <= target_size:
            pad_left = (target_size - valid_frames) // 2
            pad_right = target_size - valid_frames - pad_left
            data_numpy = np.pad(data_numpy, ((0,0), (pad_left, pad_right), (0,0), (0,0)), mode='constant')
            return data_numpy

        start = (valid_frames - target_size) // 2
        end = start + target_size
        data_numpy = data_numpy[:, start:end, :, :]
        return data_numpy

# 完全保留你原版的 Feeder_dual
class Feeder_dual(torch.utils.data.Dataset):
    """ Feeder for V-JEPA dual inputs """

    def __init__(self, data_path, shear_amplitude=0.5, temperal_padding_ratio=2, 
                 l_ratio=[0.1,1], p_interval=[0.1,1], window_size=64, split='train', stream='joint'):
        self.data_path = data_path
        self.shear_amplitude = shear_amplitude 
        self.temperal_padding_ratio = temperal_padding_ratio
        self.l_ratio = l_ratio
        self.p_interval = p_interval
        self.window_size = window_size
        self.split = split
        self.stream = stream
        self.load_data()

    def load_data(self):
        npz_data = np.load(self.data_path, mmap_mode='r')
        # reshape (N, 3, T, 25, 2)
        if self.split == 'train':
            self.data = npz_data['x_train']
            self.label = np.where(npz_data['y_train'] > 0)[1]
        elif self.split == 'test':
            self.data = npz_data['x_test']
            self.label = np.where(npz_data['y_test'] > 0)[1]
        else:
            raise NotImplementedError('split only supports train/test')
        
        N, T, _ = self.data.shape
        self.data = self.data.reshape((N, T, 2, 25, 3)).transpose(0, 4, 1, 3, 2)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        # 加载原始数据
        data_numpy = np.array(self.data[index])
        label = self.label[index]
        valid_numpy = np.sum(data_numpy.sum(0).sum(-1).sum(-1)!=0)

        # 第一步：时序裁剪（制造双线基础差异）
        data_numpy_v1 = augmentations.temporal_cropresize(data_numpy, valid_numpy, self.p_interval, self.window_size)
        data_numpy_v2 = augmentations.temporal_cropresize(data_numpy, valid_numpy, self.p_interval, self.window_size)

        # 第二步：同策略随机增强（核心：保证策略一致，效果随机）
        data1 = self._vjepa_aug(data_numpy_v1)
        data2 = self._vjepa_aug(data_numpy_v2)

        # 流转换（joint/motion/bone，保持原有逻辑）
        if self.stream == 'motion':
            motion1 = torch.zeros_like(data1)
            motion2 = torch.zeros_like(data2)
            motion1[:, :, :-1, :, :] = data1[:, :, 1:, :, :] - data1[:, :, :-1, :, :]
            motion2[:, :, :-1, :, :] = data2[:, :, 1:, :, :] - data2[:, :, :-1, :, :]
            data1, data2 = motion1, motion2
        elif self.stream == 'bone':
            Bone = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21),
                    (10, 9), (11, 10), (12, 11), (13, 1), (14, 13), (15, 14), (16, 15), (17, 1),
                    (18, 17), (19, 18), (20, 19), (21, 21), (22, 23), (23, 8), (24, 25), (25, 12)]
            bone1, bone2 = torch.zeros_like(data1), torch.zeros_like(data2)
            for v1, v2 in Bone:
                bone1[:, :, :, v1-1, :] = data1[:, :, :, v1-1, :] - data1[:, :, :, v2-1, :]
                bone2[:, :, :, v1-1, :] = data2[:, :, :, v1-1, :] - data2[:, :, :, v2-1, :]
            data1, data2 = bone1, bone2

        return [data1, data2], label

    def _vjepa_aug(self, data_numpy):
        if random.random() < 0.7:
            data_numpy = augmentations.Rotate(data_numpy)
        if random.random() < 0.5:
            data_numpy = augmentations.Flip(data_numpy)
        if random.random() < 0.3:
            data_numpy = augmentations.Shear(data_numpy)
        return data_numpy
