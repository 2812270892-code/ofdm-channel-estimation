"""MLP 信道估计器 — 三层全连接 + Dropout 正则化"""

import torch
import torch.nn as nn


class MLPChannelEstimator(nn.Module):
    """
    多层感知机信道估计器

    输入: LS 插值后的全子载波信道估计（实部+虚部拼接）
    输出: 精炼后的全子载波信道估计（实部+虚部拼接）

    架构:
        Input [B, 2*N_sc] → Dense(256)+ReLU+Dropout → Dense(256)+ReLU+Dropout
        → Dense(128)+ReLU → Output [B, 2*N_sc]
    """

    def __init__(self, n_subcarriers: int = 64, dropout: float = 0.2):
        super().__init__()
        input_dim = 2 * n_subcarriers

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

        # 权重初始化
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 2*N_sc] — LS 插值估计（实部+虚部拼接）

        Returns:
            [B, 2*N_sc] — 精炼后的信道估计
        """
        return self.net(x)


def complex_to_real(H: torch.Tensor) -> torch.Tensor:
    """复数信道 → 实部+虚部拼接 [B, N_sc] → [B, 2*N_sc]"""
    return torch.cat([H.real, H.imag], dim=-1)


def real_to_complex(x: torch.Tensor) -> torch.Tensor:
    """实部+虚部拼接 → 复数信道 [B, 2*N_sc] → [B, N_sc]"""
    mid = x.shape[-1] // 2
    return x[..., :mid] + 1j * x[..., mid:]
