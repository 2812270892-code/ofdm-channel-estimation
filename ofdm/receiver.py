"""OFDM 接收机 — 去CP → FFT → 导频提取 → 信道估计接口"""

import numpy as np
from .params import OFDMParams


def receive(
    rx_time: np.ndarray, params: OFDMParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    接收机前端处理：去CP + FFT + 提取导频

    Args:
        rx_time: 接收时域信号（含CP），shape (n_subcarriers + cp_len,)
        params: OFDM 系统参数

    Returns:
        rx_freq: 频域接收信号（全子载波），shape (n_subcarriers,)
        rx_pilots: 接收导频值，shape (n_pilots,)
        tx_pilots: 发送导频值，shape (n_pilots,)
        pilot_positions: 导频位置索引，shape (n_pilots,)
    """
    n_sc = params.n_subcarriers
    cp_len = params.cp_len

    # 1. 去循环前缀
    rx_time_data = rx_time[cp_len: cp_len + n_sc]

    # 2. FFT → 频域
    rx_freq = np.fft.fft(rx_time_data, n=n_sc)

    # 3. 提取导频
    pilot_pos = params.pilot_positions
    rx_pilots = rx_freq[pilot_pos]
    tx_pilots = np.ones(len(pilot_pos), dtype=complex)  # 导频值 1+0j

    return rx_freq, rx_pilots, tx_pilots, pilot_pos
