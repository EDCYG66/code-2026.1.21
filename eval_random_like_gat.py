#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用和 GAT 相同的 test_environment 流程评估 Random 策略：
- 环境参数与 GAT 一致
- 调用 Agent.test_environment
- 但 predict_batch 始终返回随机动作
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from highway_environment import HighwayTopoEnv
from agent import Agent
from run_compare_gnn_plus import ensure_env_difficulty


class RandomAgentForEval(Agent):
    """
    继承 Agent，只覆盖决策相关方法，使 test_environment 中的动作为随机。
    其余逻辑（环境接口、test_environment 实现）全部复用。
    """
    def __init__(self, *args, **kwargs):
        # gnn_type 只当作 tag，用 fc 避免 build_gnn 报错
        kwargs["gnn_type"] = kwargs.get("gnn_type", "fc")
        super().__init__(*args, **kwargs)

    def predict_batch(self, states_batch, step: int, test_ep=False):
        # 忽略输入，直接随机动作 [0,60)
        num_samples = states_batch.shape[0]
        return np.random.randint(0, 60, size=num_samples, dtype=np.int32)

    def q_learning_mini_batch(self):
        # Random 不训练 DQN
        return

    def train(self, max_steps=0, test_every_steps=0, test_sample=200):
        # 这里不需要训练，只用 test_environment
        pass


def main():
    ap = argparse.ArgumentParser(description="Evaluate Random with same test_environment as GAT.")
    ap.add_argument("--n-up", type=int, default=8)
    ap.add_argument("--n-down", type=int, default=12)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--spacing", type=float, default=25.0)
    ap.add_argument("--base-y", type=float, default=0.0)
    ap.add_argument("--height", type=float, default=1200.0)
    ap.add_argument("--topo", type=str, default="tree")
    ap.add_argument("--v2i-mode", type=str, default="rsu")
    ap.add_argument("--bs-layout", type=str, default="median")
    ap.add_argument("--bs-spacing", type=float, default=250.0)
    ap.add_argument("--bs-min-stay", type=int, default=5)
    ap.add_argument("--bs-hyst", type=float, default=15.0)

    ap.add_argument("--demand-amount", type=float, default=110.0)
    ap.add_argument("--v2v-limit", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--dpi", type=int, default=224)
    ap.add_argument("--out-dir", type=str, default="runs/v2v_random_like_gat")

    # 与 GAT 对齐的测试参数
    ap.add_argument("--test-sample", type=int, default=200)

    args = ap.parse_args()
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = out_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    # 1) 构建与 GAT 相同配置的环境
    env = HighwayTopoEnv(
        n_up=args.n_up,
        n_down=args.n_down,
        lanes_per_dir=args.lanes,
        spacing=args.spacing,
        base_y=args.base_y,
        height=args.height,
        topology_type=args.topo,
        v2i_mode=args.v2i_mode,
        bs_layout=args.bs_layout,
        bs_spacing=args.bs_spacing,
        bs_min_stay_steps=args.bs_min_stay,
        bs_handover_hyst_m=args.bs_hyst,
        seed=args.seed,
    )
    env.new_random_game()
    ensure_env_difficulty(env, args.demand_amount, args.v2v_limit)

    # 2) 创建 RandomAgentForEval，gnn_type 使用 'fc' 以通过 build_gnn
    agent = RandomAgentForEval(
        [],
        env,
        gnn_type="fc",         # 关键：避免 gnn_type=随机字符串导致报错
        warmup_steps=0,
        epsilon_decay_steps=1,
        epsilon_min=0.0,
        speed_mode=False,
        plot_dpi=args.dpi,
        beta_urgency_pos=0.0,
        beta_urgency_neg=0.0,
        urgency_threshold=0.25,
        rb_anti_conc_alpha=0.0,
        rb_hot_threshold=1.0,
        rb_softmask_alpha=0.0,
        rb_softmask_window=1,
    )

    # 3) 调用与 GAT 完全相同的 test_environment
    mean_v2i, fail_percent = agent.test_environment(test_sample=args.test_sample, detailed=False)
    v2v_succ = 1.0 - fail_percent
    print(f"[Random-like-GAT] mean_v2i={mean_v2i:.3f}, v2v_succ={v2v_succ:.3f}")

    # 为了和 GAT 的 test_history_* 结构一致，这里造一条只有一个点的曲线
    steps = [0]
    v2i_vals = [mean_v2i]
    v2v_vals = [v2v_succ]

    csv_path = export_dir / "test_history_random.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("step,v2i_mean,fail_percent,v2v_success\n")
        f.write(f"0,{mean_v2i},{fail_percent},{v2v_succ}\n")

    # 4) 画一张类似 training_effect 的图（只有一个点）
    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    ln1 = ax1.plot(steps, v2v_vals, "o-", label="V2V Success Rate (Random)", color="tab:blue")
    ax1.set_xlabel("step")
    ax1.set_ylabel("V2V Success Rate", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ln2 = ax2.plot(steps, v2i_vals, "s-", label="V2I Rate (Random)", color="tab:orange")
    ax2.set_ylabel("V2I Rate", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    lines = ln1 + ln2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="best")
    plt.title("Random Scheme (same test_environment as GAT)")
    plt.tight_layout()
    fig.savefig(export_dir / "training_effect_random_like_gat.png", dpi=args.dpi)
    plt.close(fig)

    print("[Saved]", csv_path)
    print("[Saved]", export_dir / "training_effect_random_like_gat.png")


if __name__ == "__main__":
    main()