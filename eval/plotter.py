"""可视化 — BER 曲线 / NMSE 曲线 / 星座图 / 信道响应"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ofdm.params import OFDMParams
from ofdm.transmitter import transmit
from ofdm.channel import generate_channel, apply_channel
from ofdm.receiver import receive
from estimation.ls import ls_estimate_full
from estimation.mmse import mmse_estimate
from estimation.dl_estimator import estimate_channel
from detection.equalizer import zf_equalize

# ─── 颜色方案 ────────────────────────────────────────────────
COLORS = {"LS": "#1f77b4", "MMSE": "#ff7f0e", "DL": "#2ca02c"}
MARKERS = {"LS": "s", "MMSE": "^", "DL": "o"}
LABELS = {"LS": "LS (最小二乘)", "MMSE": "MMSE", "DL": "DL (深度学习)"}


def plot_ber_vs_snr(
    snr_list: list,
    results: dict,
    save_path: str = None,
):
    """绘制 BER vs SNR 对比曲线"""
    fig, ax = plt.subplots(figsize=(8, 5))

    for algo, style in [("LS", "-"), ("MMSE", "--"), ("DL", "-")]:
        if algo not in results:
            continue
        ber = np.array(results[algo]["ber"])
        ax.semilogy(
            snr_list,
            np.maximum(ber, 1e-6),  # 避免 log(0)
            f"{style}{MARKERS[algo]}",
            color=COLORS[algo],
            label=LABELS.get(algo, algo),
            markersize=7,
            linewidth=2,
            markerfacecolor="white",
        )

    ax.set_xlabel("SNR (dB)", fontsize=13)
    ax.set_ylabel("BER (误比特率)", fontsize=13)
    ax.set_title("BER vs SNR 性能对比", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=1e-5)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_nmse_vs_snr(
    snr_list: list,
    results: dict,
    save_path: str = None,
):
    """绘制 NMSE vs SNR 对比曲线"""
    fig, ax = plt.subplots(figsize=(8, 5))

    for algo, style in [("LS", "-"), ("MMSE", "--"), ("DL", "-")]:
        if algo not in results:
            continue
        nmse = np.array(results[algo]["nmse"])
        ax.semilogy(
            snr_list,
            np.maximum(nmse, 1e-6),
            f"{style}{MARKERS[algo]}",
            color=COLORS[algo],
            label=LABELS.get(algo, algo),
            markersize=7,
            linewidth=2,
            markerfacecolor="white",
        )

    ax.set_xlabel("SNR (dB)", fontsize=13)
    ax.set_ylabel("NMSE (归一化均方误差)", fontsize=13)
    ax.set_title("NMSE vs SNR 性能对比", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_constellation(
    params: OFDMParams,
    snr_db: float,
    model=None,
    save_path: str = None,
):
    """绘制接收端均衡前后的星座图对比"""
    rng = np.random.default_rng(42)  # 固定种子，复现

    tx_time, tx_freq, tx_bits = transmit(params, rng)
    h = generate_channel(params.n_paths, params.power_decay, rng)
    rx_time, H_true = apply_channel(tx_time, h, params.cp_len, snr_db, rng)
    rx_freq, rx_pilots, tx_pilots, pilot_pos = receive(rx_time, params)

    Y_data = rx_freq[params.data_positions]
    H_ls = ls_estimate_full(rx_pilots, tx_pilots, pilot_pos, params.n_subcarriers)
    H_data_ls = H_ls[params.data_positions]

    if model is not None:
        H_dl = estimate_channel(H_ls, model, params)
        H_data_dl = H_dl[params.data_positions]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # (a) 接收信号（未均衡）
    axes[0].scatter(Y_data.real, Y_data.imag, s=5, alpha=0.5, color="gray")
    axes[0].set_title(f"接收信号 (SNR={snr_db} dB)", fontsize=12)
    axes[0].set_xlabel("I"); axes[0].set_ylabel("Q")
    axes[0].grid(True, alpha=0.3)
    axes[0].axis("equal")

    # (b) LS 均衡后
    X_ls = Y_data / np.where(np.abs(H_data_ls) < 1e-10, 1e-10, H_data_ls)
    axes[1].scatter(X_ls.real, X_ls.imag, s=5, alpha=0.5, color=COLORS["LS"])
    axes[1].set_title("LS 均衡后", fontsize=12)
    axes[1].set_xlabel("I"); axes[1].set_ylabel("Q")
    axes[1].grid(True, alpha=0.3)
    axes[1].axis("equal")

    # (c) DL 均衡后
    if model is not None:
        X_dl = Y_data / np.where(np.abs(H_data_dl) < 1e-10, 1e-10, H_data_dl)
        axes[2].scatter(X_dl.real, X_dl.imag, s=5, alpha=0.5, color=COLORS["DL"])
        axes[2].set_title("DL 均衡后", fontsize=12)
    else:
        axes[2].text(0.5, 0.5, "需加载模型", ha="center", va="center", transform=axes[2].transAxes)
    axes[2].set_xlabel("I"); axes[2].set_ylabel("Q")
    axes[2].grid(True, alpha=0.3)
    axes[2].axis("equal")

    fig.suptitle("星座图对比", fontsize=15, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_channel_response(
    params: OFDMParams,
    snr_db: float,
    model=None,
    save_path: str = None,
):
    """绘制信道频率响应对比（真实信道 vs LS估计 vs DL估计）"""
    rng = np.random.default_rng(42)
    tx_time, tx_freq, tx_bits = transmit(params, rng)
    h = generate_channel(params.n_paths, params.power_decay, rng)
    rx_time, H_true = apply_channel(tx_time, h, params.cp_len, snr_db, rng)
    rx_freq, rx_pilots, tx_pilots, pilot_pos = receive(rx_time, params)

    H_ls = ls_estimate_full(rx_pilots, tx_pilots, pilot_pos, params.n_subcarriers)

    fig, ax = plt.subplots(figsize=(10, 5))
    subcarriers = np.arange(params.n_subcarriers)

    ax.plot(subcarriers, np.abs(H_true), "k-", linewidth=2, label="真实信道", alpha=0.8)
    ax.plot(subcarriers, np.abs(H_ls), "--", color=COLORS["LS"], linewidth=1.5, label="LS 估计")
    ax.scatter(pilot_pos, np.abs(H_ls[pilot_pos]), color=COLORS["LS"], s=30, zorder=5, label="导频位置")

    if model is not None:
        H_dl = estimate_channel(H_ls, model, params)
        ax.plot(subcarriers, np.abs(H_dl), "-.", color=COLORS["DL"], linewidth=2, label="DL 估计")

    ax.set_xlabel("子载波索引", fontsize=13)
    ax.set_ylabel("|H| (幅度)", fontsize=13)
    ax.set_title(f"信道频率响应对比 (SNR={snr_db} dB)", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
