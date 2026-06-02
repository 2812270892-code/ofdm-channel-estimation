"""数据集生成 — 仿真 OFDM 链路，生成 (LS估计, 真实信道) 训练对"""

import numpy as np
import torch
from torch.utils.data import Dataset

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ofdm.params import OFDMParams
from ofdm.transmitter import transmit
from ofdm.channel import generate_channel, apply_channel
from ofdm.receiver import receive
from estimation.ls import ls_estimate, ls_estimate_full


def generate_one_sample(params: OFDMParams, snr_db: float, rng=None):
    """
    仿真一帧 OFDM 传输，返回训练所需数据

    Returns:
        H_ls_full: LS插值后的全子载波信道估计 (复数)
        H_true: 真实频域信道响应 (复数)
    """
    if rng is None:
        rng = np.random.default_rng()

    # 发射
    tx_time, tx_freq, _ = transmit(params, rng)
    # 信道
    h = generate_channel(params.n_paths, params.power_decay, rng)
    rx_time, H_true = apply_channel(tx_time, h, params.cp_len, snr_db, rng)
    # 接收
    rx_freq, rx_pilots, tx_pilots, pilot_pos = receive(rx_time, params)
    # LS 估计 + 插值
    H_ls_full = ls_estimate_full(
        rx_pilots, tx_pilots, pilot_pos, params.n_subcarriers, interp_kind="linear"
    )

    return H_ls_full, H_true


def generate_dataset(params: OFDMParams, n_samples: int, snr_min: float, snr_max: float):
    """
    批量生成训练/验证数据集

    Returns:
        ls_array: shape (n_samples, 2*n_subcarriers) — LS插值估计 (实+虚)
        true_array: shape (n_samples, 2*n_subcarriers) — 真实信道 (实+虚)
    """
    n_sc = params.n_subcarriers
    ls_array = np.zeros((n_samples, 2 * n_sc), dtype=np.float32)
    true_array = np.zeros((n_samples, 2 * n_sc), dtype=np.float32)

    rng = np.random.default_rng()
    for i in range(n_samples):
        # 随机 SNR（均匀分布）
        snr = rng.uniform(snr_min, snr_max)
        H_ls, H_true = generate_one_sample(params, snr, rng)

        ls_array[i] = np.concatenate([H_ls.real, H_ls.imag])
        true_array[i] = np.concatenate([H_true.real, H_true.imag])

    return ls_array, true_array


class ChannelEstimationDataset(Dataset):
    """PyTorch Dataset 封装"""

    def __init__(self, inputs: np.ndarray, targets: np.ndarray):
        self.inputs = torch.from_numpy(inputs)
        self.targets = torch.from_numpy(targets)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]
