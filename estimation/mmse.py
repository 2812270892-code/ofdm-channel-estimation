"""MMSE 信道估计"""

import numpy as np


def mmse_estimate(
    rx_pilots: np.ndarray,
    tx_pilots: np.ndarray,
    pilot_positions: np.ndarray,
    n_subcarriers: int,
    snr_db: float,
    rms_delay_spread: float = 1.0,
) -> np.ndarray:
    """
    MMSE 信道估计（全子载波）

    H_MMSE = R_HH_p * (R_Hp_Hp + (β/SNR) * I)^(-1) * H_LS_p

    其中 R_HH_p 是导频位置与全子载波之间的互相关矩阵，
    R_Hp_Hp 是导频位置自相关矩阵。

    Args:
        rx_pilots: 接收导频值
        tx_pilots: 发送导频值
        pilot_positions: 导频子载波索引
        n_subcarriers: 子载波总数
        snr_db: 信噪比 (dB)
        rms_delay_spread: RMS 时延扩展（归一化到采样周期）

    Returns:
        H_MMSE_full: 全子载波 MMSE 估计，shape (n_subcarriers,)
    """
    snr_linear = 10 ** (snr_db / 10)
    n_pilots = len(pilot_positions)

    # LS 估计（仅导频位置）
    H_LS_p = rx_pilots / tx_pilots  # shape (n_pilots,)

    # 构造频域相关矩阵（指数衰减功率延迟谱的傅里叶变换）
    all_idx = np.arange(n_subcarriers)
    pilot_idx = pilot_positions

    # 信道协方差: R(k1, k2) = 1 / (1 + j*2π*τ_rms*(k1-k2)/N)
    # 简化：使用 sinc 形相关（对应均匀功率延迟谱）或指数相关
    def correlation(delta_k):
        """频率自相关函数，delta_k = 子载波索引差"""
        tau = rms_delay_spread / n_subcarriers
        return 1.0 / (1.0 + 2j * np.pi * tau * delta_k)

    # 自相关矩阵 R_Hp_Hp: (n_pilots × n_pilots)
    R_Hp_Hp = np.zeros((n_pilots, n_pilots), dtype=complex)
    for i in range(n_pilots):
        for j in range(n_pilots):
            R_Hp_Hp[i, j] = correlation(pilot_idx[i] - pilot_idx[j])

    # 互相关矩阵 R_H_Hp: (n_subcarriers × n_pilots)
    R_H_Hp = np.zeros((n_subcarriers, n_pilots), dtype=complex)
    for i in range(n_subcarriers):
        for j in range(n_pilots):
            R_H_Hp[i, j] = correlation(all_idx[i] - pilot_idx[j])

    # MMSE 估计器
    beta = 1.0  # 对于 QPSK, β=1; 对于高阶 QAM 略有不同
    regularization = (beta / snr_linear) * np.eye(n_pilots)
    W_mmse = R_H_Hp @ np.linalg.inv(R_Hp_Hp + regularization)

    H_MMSE_full = W_mmse @ H_LS_p
    return H_MMSE_full
