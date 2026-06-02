"""信号检测 / 均衡 — ZF 均衡 + QAM 解调"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ofdm.params import OFDMParams
from ofdm.modulator import demodulate


def zf_equalize(
    rx_freq: np.ndarray, H_est: np.ndarray, params: OFDMParams
) -> np.ndarray:
    """
    ZF (Zero-Forcing) 均衡 + QAM 解调

    X̂ = Y / H_est  →  硬判决 →  比特流

    Args:
        rx_freq: 频域接收信号，shape (n_subcarriers,)
        H_est: 估计的信道响应（全子载波），shape (n_subcarriers,)
        params: OFDM 系统参数

    Returns:
        rx_bits: 解调后的数据比特，shape (n_data_symbols * bits_per_symbol,)
    """
    # ZF 均衡（仅数据子载波）
    Y_data = rx_freq[params.data_positions]
    H_data = H_est[params.data_positions]

    # 防止除零
    H_data_safe = np.where(np.abs(H_data) < 1e-10, 1e-10, H_data)
    X_hat = Y_data / H_data_safe

    # QAM 硬判决解调
    rx_bits = demodulate(X_hat, params.modulation)
    return rx_bits


def compute_ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """计算误比特率 (BER)"""
    if len(tx_bits) != len(rx_bits):
        min_len = min(len(tx_bits), len(rx_bits))
        tx_bits = tx_bits[:min_len]
        rx_bits = rx_bits[:min_len]
    return np.mean(tx_bits != rx_bits)
