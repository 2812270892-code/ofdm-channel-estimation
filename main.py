#!/usr/bin/env python
"""CLI 入口 — 训练、评估、运行仪表盘"""

import argparse
import sys
from pathlib import Path

import yaml
import torch
import numpy as np

from ofdm.params import OFDMParams
from estimation.dl_estimator import train_model
from eval.metrics import evaluate_all_snr
from eval.plotter import plot_ber_vs_snr, plot_nmse_vs_snr


def cmd_train(params: OFDMParams):
    """训练深度学习模型"""
    print("=" * 60)
    print("  训练深度学习信道估计模型")
    print("=" * 60)
    model = train_model(params)
    print("\n训练完成！")
    return model


def cmd_evaluate(params: OFDMParams):
    """评估所有算法并生成图表"""
    from estimation.dl_estimator import create_model

    # 加载配置中的 SNR 测试点
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    snr_list = cfg["evaluation"]["snr_test_points"]
    n_frames = cfg["evaluation"]["n_frames_per_snr"]

    # 尝试加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    try:
        model = create_model(params).to(device)
        model.load_state_dict(
            torch.load(params.model_save_path, map_location=device, weights_only=True)
        )
        model.eval()
        print(f"[模型] 已加载: {params.model_save_path}")
    except FileNotFoundError:
        print("[模型] 未找到，仅评估 LS / MMSE")

    print("=" * 60)
    print("  评估中……")
    print("=" * 60)

    results = evaluate_all_snr(params, snr_list, model, n_frames)

    # 保存图表
    Path("figures").mkdir(exist_ok=True)
    plot_ber_vs_snr(snr_list, results, save_path="figures/ber_vs_snr.png")
    plot_nmse_vs_snr(snr_list, results, save_path="figures/nmse_vs_snr.png")

    # 打印关键结果
    for algo in results:
        best_snr_idx = np.argmin(results[algo]["ber"])
        print(
            f"{algo:6s} | SNR={snr_list[best_snr_idx]:2d}dB "
            f"| BER={results[algo]['ber'][best_snr_idx]:.2e} "
            f"| NMSE={results[algo]['nmse'][best_snr_idx]:.4e}"
        )

    print("\n图表已保存到 figures/ 目录")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="基于深度学习的 OFDM 信道估计与信号检测"
    )
    parser.add_argument(
        "--train", action="store_true", help="训练深度学习模型"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="评估所有算法并生成图表"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="配置文件路径"
    )

    args = parser.parse_args()

    # 加载配置
    params = OFDMParams.from_yaml(args.config)

    if args.train:
        cmd_train(params)
    elif args.evaluate:
        cmd_evaluate(params)
    else:
        # 默认：快速测试，打印一帧的结果
        print("快速测试模式 — 生成一帧 OFDM 并对比信道估计")
        from ofdm.transmitter import transmit
        from ofdm.channel import generate_channel, apply_channel
        from ofdm.receiver import receive
        from estimation.ls import ls_estimate_full
        from estimation.dl_estimator import estimate_mse

        rng = np.random.default_rng(42)
        tx_time, tx_freq, tx_bits = transmit(params, rng)
        h = generate_channel(params.n_paths, params.power_decay, rng)
        rx_time, H_true = apply_channel(tx_time, h, params.cp_len, 15.0, rng)
        rx_freq, rx_pilots, tx_pilots, pilot_pos = receive(rx_time, params)
        H_ls = ls_estimate_full(rx_pilots, tx_pilots, pilot_pos, params.n_subcarriers)

        print(f"  LS  估计 NMSE: {estimate_mse(H_ls, H_true):.4e}")
        print(f"  调制方式: {params.modulation}")
        print(f"  子载波数: {params.n_subcarriers}")
        print(f"  导频数:   {params.n_pilots}")
        print("\n运行 python main.py --train   开始训练模型")
        print("运行 python main.py --evaluate 进行评估")
        print("运行 streamlit run app/dashboard.py 启动可视化")


if __name__ == "__main__":
    main()
