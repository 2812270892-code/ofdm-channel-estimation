"""OFDM 发射机 — 比特 → QAM调制 → 导频插入 → IFFT → 加CP"""

import numpy as np
from .params import OFDMParams
from .modulator import modulate, get_bits_per_symbol


def transmit(params: OFDMParams, rng=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    生成一帧 OFDM 信号

    Args:
        params: OFDM 系统参数
        rng: 随机数生成器

    Returns:
        tx_time: 时域发射信号（含CP），shape (n_subcarriers + cp_len,)
        tx_freq: 频域发射符号（含导频），shape (n_subcarriers,)
        tx_bits: 原始数据比特，shape (n_data_symbols * bits_per_symbol,)
    """
    if rng is None:
        rng = np.random.default_rng()

    n_sc = params.n_subcarriers
    n_data = len(params.data_positions)
    k = params.bits_per_symbol

    # 1. 生成随机数据比特 & QAM 调制
    tx_bits = rng.integers(0, 2, n_data * k).astype(np.uint8)
    data_symbols = modulate(tx_bits, params.modulation)  # shape (n_data,)

    # 2. 构造频域帧：在导频位置插入已知符号，数据位置填入调制符号
    tx_freq = np.zeros(n_sc, dtype=complex)
    tx_freq[params.data_positions] = data_symbols
    # 导频使用 QPSK 符号 1+0j（最大化导频功率，简化实现）
    tx_freq[params.pilot_positions] = 1.0 + 0.0j

    # 3. IFFT → 时域
    tx_time_data = np.fft.ifft(tx_freq, n=n_sc)  # shape (n_sc,)

    # 4. 加循环前缀（复制末尾 cp_len 个样本到开头）
    tx_time = np.concatenate([tx_time_data[-params.cp_len:], tx_time_data])

    return tx_time, tx_freq, tx_bits


def generate_pilot_symbols(params: OFDMParams) -> np.ndarray:
    """返回导频位置上的发送符号（用于信道估计）"""
    return np.ones(params.n_pilots, dtype=complex)  # 1+0j
