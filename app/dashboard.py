"""Streamlit 交互式仪表盘 — 信道估计性能可视化"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt

from ofdm.params import OFDMParams
from ofdm.transmitter import transmit
from ofdm.channel import generate_channel, apply_channel
from ofdm.receiver import receive
from estimation.ls import ls_estimate_full
from estimation.mmse import mmse_estimate
from estimation.dl_estimator import create_model, estimate_channel
from detection.equalizer import zf_equalize, compute_ber
from eval.metrics import evaluate_all_snr
from eval.plotter import (
    plot_ber_vs_snr, plot_nmse_vs_snr,
    plot_constellation, plot_channel_response,
)

# ─── 页面配置 ─────────────────────────────────────────────────
st.set_page_config(
    page_title="AI 信道估计系统",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_resource
def load_model(model_path: str, params: OFDMParams):
    """缓存模型加载，避免重复 I/O"""
    model = create_model(params)
    try:
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        st.sidebar.success(f"✅ 模型已加载: {model_path}")
    except FileNotFoundError:
        st.sidebar.warning("⚠️ 模型文件未找到，仅展示传统算法。请先运行 main.py --train")
        return None
    model.eval()
    return model


@st.cache_data(ttl=300)
def run_ber_evaluation(_params, snr_list, model, n_frames):
    """缓存评估结果（5分钟）"""
    return evaluate_all_snr(_params, snr_list, model, n_frames)


def main():
    st.title("🛰️ 基于深度学习的 OFDM 信道估计与信号检测")
    st.markdown("南京邮电大学 · 通信工程 · 大三项目")
    st.divider()

    # ─── 侧边栏 ─────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ 系统参数")

        modulation = st.selectbox("调制方式", ["QPSK", "16QAM", "64QAM"], index=0)
        n_subcarriers = st.slider("子载波数", 32, 256, 64, 32)
        n_paths = st.slider("多径数", 1, 10, 5)
        cp_len = st.slider("CP 长度", 4, 64, 16, 4)
        snr_default = st.slider("默认 SNR (dB)", 0, 30, 15)

        st.divider()
        st.header("🧠 深度学习模型")
        model_file = st.text_input("模型路径", "checkpoints/best_model.pt")

        n_frames = st.slider("评估帧数/SNR", 100, 2000, 500, 100)

        st.divider()
        run_eval = st.button("🚀 运行性能评估", type="primary", use_container_width=True)

        st.divider()
        st.caption("技术栈: Python + PyTorch + Streamlit")
        st.caption("OFDM + Rayleigh 多径信道")
        st.caption("LS · MMSE · MLP · CNN")

    # ─── 参数对象 ───────────────────────────────────────
    params = OFDMParams(
        n_subcarriers=n_subcarriers,
        n_pilots=n_subcarriers // 4,
        cp_len=cp_len,
        modulation=modulation,
        n_paths=n_paths,
    )

    model = load_model(model_file, params)

    # ─── 实时单帧展示 ───────────────────────────────────
    st.header("📡 实时信道响应与星座图")
    col1, col2 = st.columns(2)

    with col1:
        fig_chan = plot_channel_response(params, snr_default, model)
        st.pyplot(fig_chan)
        plt.close(fig_chan)

    with col2:
        fig_const = plot_constellation(params, snr_default, model)
        st.pyplot(fig_const)
        plt.close(fig_const)

    # ─── 性能评估面板 ───────────────────────────────────
    if run_eval:
        st.divider()
        st.header("📊 性能评估结果")

        snr_list = list(range(0, 31, 2))
        with st.spinner("正在遍历 SNR 范围……"):
            results = run_ber_evaluation(params, snr_list, model, n_frames)

        col3, col4 = st.columns(2)

        with col3:
            fig_ber = plot_ber_vs_snr(snr_list, results)
            st.pyplot(fig_ber)
            plt.close(fig_ber)

        with col4:
            fig_nmse = plot_nmse_vs_snr(snr_list, results)
            st.pyplot(fig_nmse)
            plt.close(fig_nmse)

        # ─── 数据表格 ───────────────────────────────────
        st.subheader("📋 数值结果")
        algo_list = [a for a in ["LS", "MMSE", "DL"] if a in results]
        cols = st.columns(len(algo_list))
        for col, algo in zip(cols, algo_list):
            with col:
                st.markdown(f"**{algo}**")
                if results[algo]["nmse"]:
                    best_nmse = min(results[algo]["nmse"])
                    best_ber = min(results[algo]["ber"])
                    st.metric("最佳 NMSE", f"{best_nmse:.4e}")
                    st.metric("最佳 BER", f"{best_ber:.2e}")


if __name__ == "__main__":
    main()
