"""CNN 信道估计器 — 1D 卷积 + 批归一化"""

import torch
import torch.nn as nn


class CNNChannelEstimator(nn.Module):
    """
    1D 卷积神经网络信道估计器

    输入: LS 插值估计，shape [B, 2, N_sc]（通道0=实部, 通道1=虚部）
    输出: 精炼后的信道估计，shape [B, 2, N_sc]

    架构: 三层 Conv1d 逐步提取多尺度特征 → 全连接精炼
    """

    def __init__(self, n_subcarriers: int = 64, dropout: float = 0.3):
        super().__init__()
        self.n_sc = n_subcarriers

        self.conv_layers = nn.Sequential(
            # 第一层: 大卷积核捕获长距离相关性
            nn.Conv1d(2, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            # 第二层
            nn.Conv1d(64, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            # 第三层
            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )

        # 全连接精炼
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * n_subcarriers, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2 * n_subcarriers),
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 2, N_sc] — LS 插值估计，通道0=实部, 通道1=虚部

        Returns:
            [B, 2*N_sc] — 精炼后的信道估计（实部+虚部拼接）
        """
        x = self.conv_layers(x)  # [B, 16, N_sc]
        x = self.fc(x)           # [B, 2*N_sc]
        return x


def channel_to_cnn_input(H: torch.Tensor) -> torch.Tensor:
    """复数信道 → CNN 输入格式 [B, N_sc] → [B, 2, N_sc]"""
    return torch.stack([H.real, H.imag], dim=1)
