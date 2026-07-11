from __future__ import annotations

"""V1 显式缺失表示的公共工具。

模态缺失协议把缺失模态的 .npy 整块写成全零（scripts/make_random_missing_cache.py）。
本模块负责在归一化（StandardScaler）之前，从原始特征里把"缺失"显式检测出来：

- compute_presence: 在 raw 特征上逐样本逐模态判断是否全零，得到 presence mask [N, 5]。
  必须在 apply_scalers 之前调用——一旦过了 scaler，零会被变成 (0-mean)/std 的非零常量，
  就再也无法和真实特征区分开。
- fit_scalers_present_only: StandardScaler 只在该模态 present 的样本上 fit，避免统计量
  被大量零污染；apply 仍对全部样本（直接复用 train.apply_scalers）。

注意：presence=0 的语义是"该模态无有效信号"，既覆盖协议人为抹零，也覆盖天然全零
（audio 短段、imu 空段、scene 提取失败）。两者都确实不携带信息，按缺失处理是一致的。
"""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from e2e_config import FEATURE_DIMS, MODALITY_KEYS


def compute_presence(features: dict) -> np.ndarray:
    """从原始特征 dict 计算 presence mask。

    Args:
        features: {modality: ndarray}。imu/gesture/audio/text 形如 [N, 10, dim]，
            scene 形如 [N, dim]（2D）。

    Returns:
        presence: float32 数组，形状 [N, len(MODALITY_KEYS)]，列顺序对齐 MODALITY_KEYS。
            1.0 表示该样本该模态在场，0.0 表示缺失（整块全零）。
    """
    sample_count = features[MODALITY_KEYS[0]].shape[0]
    presence = np.ones((sample_count, len(MODALITY_KEYS)), dtype=np.float32)
    for col, key in enumerate(MODALITY_KEYS):
        array = np.asarray(features[key])
        # reshape(N, -1) 对 3D [N,10,dim] 和 2D [N,dim] 都把每个样本压成一行。
        flat = array.reshape(sample_count, -1)
        presence[:, col] = (np.count_nonzero(flat, axis=1) > 0).astype(np.float32)
    return presence


def fit_scalers_present_only(features: dict, presence: np.ndarray) -> dict:
    """只在 present 样本上拟合每个模态的 StandardScaler。

    返回的是标准 StandardScaler 对象 dict，结构与 train.fit_scalers 完全兼容，
    可直接被 train.apply_scalers 使用。
    """
    scalers: dict = {}
    for col, key in enumerate(MODALITY_KEYS):
        array = np.asarray(features[key])
        present_mask = presence[:, col] > 0.5
        scaler = StandardScaler()
        if not present_mask.any():
            # 防御：该模态在该 split 中全部缺失。退回到在全部样本（全零）上 fit，
            # 仅为保证 scaler 的 n_features 正确，不抛空数组错误。
            scaler.fit(array.reshape(-1, FEATURE_DIMS[key]))
        else:
            present_array = array[present_mask]
            scaler.fit(present_array.reshape(-1, FEATURE_DIMS[key]))
        scalers[key] = scaler
    return scalers


class MissingAwareDataset(Dataset):
    """在 train.MultimodalSceneDataset 的基础上多返回一个 presence 向量。

    __getitem__ 返回 9 元组，presence 在末位（[5]）：
        (imu, gesture, audio, text, scene, joint_y, intent_y, scene_y, presence)
    """

    def __init__(
        self,
        features: dict,
        joint_labels: np.ndarray,
        intent_labels: np.ndarray,
        scene_labels: np.ndarray,
        presence: np.ndarray,
    ):
        self.imu = torch.from_numpy(features["imu"].astype(np.float32))
        self.gesture = torch.from_numpy(features["gesture"].astype(np.float32))
        self.audio = torch.from_numpy(features["audio"].astype(np.float32))
        self.text = torch.from_numpy(features["text"].astype(np.float32))
        self.scene = torch.from_numpy(features["scene"].astype(np.float32))
        self.joint_labels = torch.from_numpy(joint_labels.astype(np.int64))
        self.intent_labels = torch.from_numpy(intent_labels.astype(np.int64))
        self.scene_labels = torch.from_numpy(scene_labels.astype(np.int64))
        self.presence = torch.from_numpy(presence.astype(np.float32))

    def __len__(self) -> int:
        return len(self.joint_labels)

    def __getitem__(self, index: int):
        return (
            self.imu[index],
            self.gesture[index],
            self.audio[index],
            self.text[index],
            self.scene[index],
            self.joint_labels[index],
            self.intent_labels[index],
            self.scene_labels[index],
            self.presence[index],
        )


def make_loader_missing(
    features: dict,
    joint_labels: np.ndarray,
    intent_labels: np.ndarray,
    scene_labels: np.ndarray,
    presence: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        MissingAwareDataset(features, joint_labels, intent_labels, scene_labels, presence),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
