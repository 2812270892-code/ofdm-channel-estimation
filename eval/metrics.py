"""性能评估 — 遍历 SNR 范围，对比 LS / MMSE / MLP / CNN 的 NMSE 和 BER"""

import numpy as np
from tqdm import tqdm
from pathlib import Path
import sys
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from ofdm.params import OFDMParams
from ofdm.transmitter import transmit
from ofdm.channel import generate_channel, apply_channel
from ofdm.receiver import receive
from estimation.ls import ls_estimate_full
from estimation.mmse import mmse_estimate
from estimation.dl_estimator import estimate_channel
from detection.equalizer import zf_equalize, compute_ber


def evaluate_snr_point(
    params: OFDMParams,
    snr_db: float,
    model: nn.Module = None,
    n_frames: int = 1000,
):
    """
    在单个 SNR 点上评估所有算法的 NMSE 和 BER

    Returns:
        dict: {"LS": {"nmse": ..., "ber": ...}, "MMSE": {...}, "DL": {...}}
    """
    n_sc = params.n_subcarriers
    rng = np.random.default_rng()

    results = {
        "LS": {"nmse": [], "ber": []},
        "MMSE": {"nmse": [], "ber": []},
    }
    if model is not None:
        results["DL"] = {"nmse": [], "ber": []}

    for _ in range(n_frames):
        # 发射
        tx_time, tx_freq, tx_bits = transmit(params, rng)
        # 信道
        h = generate_channel(params.n_paths, params.power_decay, rng)
        rx_time, H_true = apply_channel(tx_time, h, params.cp_len, snr_db, rng)
        # 接收
        rx_freq, rx_pilots, tx_pilots, pilot_pos = receive(rx_time, params)

        # ─── LS ─────────────────────────────────────
        H_ls = ls_estimate_full(
            rx_pilots, tx_pilots, pilot_pos, n_sc, interp_kind="linear"
        )
        rx_bits_ls = zf_equalize(rx_freq, H_ls, params)
        results["LS"]["nmse"].append(
            np.mean(np.abs(H_ls - H_true) ** 2) / max(np.mean(np.abs(H_true) ** 2), 1e-12)
        )
        results["LS"]["ber"].append(compute_ber(tx_bits, rx_bits_ls))

        # ─── MMSE ───────────────────────────────────
        H_mmse = mmse_estimate(rx_pilots, tx_pilots, pilot_pos, n_sc, snr_db)
        rx_bits_mmse = zf_equalize(rx_freq, H_mmse, params)
        results["MMSE"]["nmse"].append(
            np.mean(np.abs(H_mmse - H_true) ** 2) / max(np.mean(np.abs(H_true) ** 2), 1e-12)
        )
        results["MMSE"]["ber"].append(compute_ber(tx_bits, rx_bits_mmse))

        # ─── DL ─────────────────────────────────────
        if model is not None:
            H_dl = estimate_channel(H_ls, model, params)
            rx_bits_dl = zf_equalize(rx_freq, H_dl, params)
            results["DL"]["nmse"].append(
                np.mean(np.abs(H_dl - H_true) ** 2) / max(np.mean(np.abs(H_true) ** 2), 1e-12)
            )
            results["DL"]["ber"].append(compute_ber(tx_bits, rx_bits_dl))

    # 取平均
    for algo in results:
        for metric in ["nmse", "ber"]:
            results[algo][metric] = np.mean(results[algo][metric])

    return results


def evaluate_all_snr(
    params: OFDMParams,
    snr_list: list,
    model: nn.Module = None,
    n_frames: int = 1000,
) -> dict:
    """
    遍历 SNR 列表，汇总评估结果

    Returns:
        {"LS": {"nmse": [...], "ber": [...]}, "MMSE": {...}, "DL": {...}}
        每个列表长度与 snr_list 对应
    """
    summary = {"LS": {"nmse": [], "ber": []}, "MMSE": {"nmse": [], "ber": []}}
    if model is not None:
        summary["DL"] = {"nmse": [], "ber": []}

    for snr in tqdm(snr_list, desc="评估进度"):
        point = evaluate_snr_point(params, snr, model, n_frames)
        for algo in summary:
            summary[algo]["nmse"].append(point[algo]["nmse"])
            summary[algo]["ber"].append(point[algo]["ber"])

    return summary
