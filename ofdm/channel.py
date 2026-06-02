"""无线信道模型 — 多径瑞利衰落 + AWGN"""

import numpy as np
from numpy.random import default_rng


def generate_channel(n_paths: int, power_decay: float, rng=None) -> np.ndarray:
    """
    生成多径瑞利衰落信道冲激响应

    Args:
        n_paths: 多径数量
        power_decay: 功率衰减系数 [0~1]，越小衰减越快
        rng: numpy 随机数生成器

    Returns:
        h: 信道冲激响应 (n_paths,)，复数数组
    """
    if rng is None:
        rng = default_rng()
    # 每个径独立复高斯 ∼ CN(0, σ²_p)，功率指数衰减
    powers = np.exp(-power_decay * np.arange(n_paths))
    powers /= powers.sum()  # 总功率归一化
    h = (rng.normal(0, 1, n_paths) + 1j * rng.normal(0, 1, n_paths)) * np.sqrt(powers / 2)
    return h


def apply_channel(
    tx_signal: np.ndarray,
    h: np.ndarray,
    cp_len: int,
    snr_db: float,
    rng=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    对发射信号施加多径信道 + AWGN，返回接收信号与频域信道响应

    Args:
        tx_signal: 发射信号（时域，含CP），shape (N + cp_len,)
        h: 信道冲激响应，shape (n_paths,)
        cp_len: 循环前缀长度
        snr_db: 接收信噪比 (dB)
        rng: 随机数生成器

    Returns:
        rx_signal: 接收信号（时域，含CP），shape (N + cp_len,)
        H_freq: 频域信道响应，shape (N,) — 用于计算 MSE
    """
    if rng is None:
        rng = default_rng()

    n_fft = len(tx_signal) - cp_len
    n_paths = len(h)

    # 线性卷积: tx * h
    rx_with_tail = np.convolve(tx_signal, h, mode="full")  # length = N+cp+n_paths-1
    # 截取与发射信号对齐的部分（第一个样本对齐第一个到达径）
    rx_signal = rx_with_tail[: len(tx_signal)]

    # 计算信号功率（去CP后，用于SNR定义）
    rx_no_cp = rx_signal[cp_len:]
    signal_power = np.mean(np.abs(rx_no_cp) ** 2)

    # 添加 AWGN
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = (rng.normal(0, 1, len(rx_signal)) + 1j * rng.normal(0, 1, len(rx_signal)))
    noise *= np.sqrt(noise_power / 2)
    rx_signal = rx_signal + noise

    # 计算频域信道响应（FFT 的 N 点）
    h_padded = np.zeros(n_fft, dtype=complex)
    h_padded[:n_paths] = h  # 补零到 N_fft
    H_freq = np.fft.fft(h_padded)  # shape (N,)

    return rx_signal, H_freq
