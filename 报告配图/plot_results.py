"""根据实验汇总 CSV 离线绘制报告里的数据图与扫描几何图。"""

import csv
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
DATA = HERE.parent / "工程" / "results"

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "SimSun"],
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.unicode_minus": True,
        "axes.grid": False,
        "lines.linewidth": 1,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 1.2,
        "legend.borderaxespad": 0.3,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
    }
)

ORDER = [
    "fixed",
    "online",
    "schedule",
    "ppo_6000",
    "ppo_24000",
    "oracle",
    "constant",
    "progress",
    "sign_progress",
]
LABEL = [
    "固定补偿",
    "在线估计",
    "强传统调度",
    "PPO 6k",
    "PPO 24k",
    "真角度诊断",
    "常量残差",
    "进度分段",
    "符号＋进度",
]


def rows(name, group="quantitative"):
    with (DATA / group / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plotgrid(width, height, n=1, m=1, **opts):
    return plt.subplots(
        n, m, figsize=(width / 25.4, height / 25.4), layout="constrained", **opts
    )


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=600, facecolor="white")
    fig.savefig(OUT / (name + ".pdf"))
    fig.savefig(OUT / (name + ".svg"))
    plt.close(fig)


def panel(ax, name):
    ax.set_title(name, fontsize=9, loc="left", pad=4)


def plot_geometry():
    joints = rows("fig01_world", "schematics")
    scan = rows("fig01_scan", "schematics")
    params = {
        r["parameter"]: float(r["value"])
        for r in rows("fig01_parameters", "schematics")
        if r["parameter"] in ("angle_deg", "radius_mm")
    }
    fig, axs = plotgrid(144, 114, 2, 2, height_ratios=[1.15, 1])
    a, b = axs[0]
    x, z = ([float(r[k]) for r in joints] for k in ["world_x_mm", "world_z_mm"])
    a.plot(x[:-1], z[:-1], "-ok", mfc="white", ms=3.5)
    a.plot(x[-2:], z[-2:], "k--")
    a.plot(x[-1], z[-1], "ks", ms=3)
    for k, txt, off in [
        (1, "J1/J2", (4, -8)),
        (3, "J3", (4, -9)),
        (4, "J4/J5", (-22, 5)),
        (6, "J6", (3, 3)),
        (7, "TCP", (-19, -12)),
    ]:
        a.annotate(txt, (x[k], z[k]), xytext=off, textcoords="offset points", fontsize=9)
    a.set(
        xlabel="世界坐标 x/mm",
        ylabel="世界坐标 z/mm",
        xlim=(-90, 515),
        ylim=(-30, 570),
        xticks=[0, 200, 400],
        yticks=[0, 200, 400],
        aspect="equal",
    )
    panel(a, "(A)  机械臂世界坐标投影")

    s, h = ([float(r[k]) for r in scan] for k in ["public_s_mm", "nominal_normal_mm_above_apex"])
    j = next(i for i, r in enumerate(scan) if r["selected"] == "True")
    xs = np.array([-2, 14])
    surface = xs * np.tan(np.deg2rad(params["angle_deg"]))
    b.fill_between(xs, surface, -5, color=".89")
    b.plot(xs, surface, "k-", lw=0.8)
    b.add_patch(Circle((s[j], h[j]), params["radius_mm"], facecolor=".94", edgecolor="k", lw=0.7))
    b.plot(s, h, "k-", lw=1)
    b.plot(s[j], h[j], "ko", ms=2.5)
    b.annotate("球心轨迹", (s[-22], h[-22]), (8.2, 6), arrowprops={"arrowstyle": "-", "lw": 0.65}, fontsize=9)
    b.annotate("", (12, 8), (0, 8), arrowprops={"arrowstyle": "<->", "lw": 0.75})
    b.text(6, 8.2, "12 mm", ha="center", va="bottom", fontsize=9)
    b.set(
        xlabel="扫描轴坐标 s/mm",
        ylabel="法向高度/mm",
        xlim=(-2, 14),
        ylim=(-4.5, 10.5),
        xticks=[0, 4, 8, 12],
        yticks=[-4, 0, 4, 8],
        aspect="equal",
    )
    panel(b, "(B)  平板与探针截面")

    for ax, fn, t in zip(
        axs[1], ["scene_overview", "scene_contact"], ["(C)  仿真场景全景", "(D)  接触局部放大"]
    ):
        ax.imshow(Image.open(HERE / (fn + ".png")))
        ax.axis("off")
        panel(ax, t)

    fig.supxlabel("固定补偿，−11°，初始间隙 1.95 mm；C、D 为第 261 拍末同一姿态的静态渲染。", fontsize=9)
    save(fig, "F01")


def plot_training_history():
    b, e = rows("train_rollouts"), rows("train_episodes")
    fig, (a, c) = plotgrid(144, 94, 2)
    a.plot([int(r["step"]) / 1000 for r in b], [float(r["mean_buffer_reward"]) for r in b], "k-")
    a.axvline(6, color=".35", ls="--", lw=0.8)
    a.text(6.3, 0.97, "6k", transform=a.get_xaxis_transform(), va="top")
    a.set(xlabel="累计控制步数/千步", ylabel="批内每步平均奖励", xlim=(0, 24.3), xticks=[0, 6, 12, 18, 24])
    panel(a, "(A)  每 300 步一个采样批")

    full = [r for r in e if r["completed"] == "1"]
    last = e[-1]
    c.plot(
        [int(r["episode"]) + 1 for r in full],
        [int(r["observed_control_steps"]) for r in full],
        "k.-",
        lw=0.8,
        ms=2.5,
        label="完整回合",
    )
    c.plot(int(last["episode"]) + 1, int(last["observed_control_steps"]), "kx", ms=5, label="预算截断")
    c.set(xlabel="回合序号", ylabel="已观测控制步数", ylim=(240, 535))
    c.legend(loc="lower left", ncol=2)
    panel(c, "(B)  已记录的训练回合长度")
    save(fig, "F10")


def plot_method_comparison():
    fig, a = plotgrid(144, 82)
    cases = rows("dev_cases")
    means = {r["method"]: float(r["rework_mm"]) for r in rows("dev_means")}
    for i, m in enumerate(ORDER):
        vals = [float(r["rework_mm"]) for r in cases if r["method"] == m]
        a.scatter(vals, [i] * 8, s=16, facecolors="white", edgecolors=".35", linewidths=0.65)
        a.plot(means[m], i, "kD", ms=4)
    a.set(
        yticks=range(9),
        yticklabels=LABEL,
        xlim=(-0.15, 12.15),
        ylim=(8.6, -0.6),
        xticks=range(0, 13, 2),
        xlabel="每条扫描线的重扫长度/mm",
    )
    a.legend(
        handles=[
            Line2D([], [], marker="o", mfc="white", mec=".35", ls="", label="单工况（同值重叠）"),
            Line2D([], [], marker="D", ms=4, color="k", ls="", label="八工况等权均值"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=2,
    )
    save(fig, "F13")


def plot_case_matrix():
    fig, a = plotgrid(144, 78)
    ds = rows("dev_cases")
    dic = {(int(r["angle_deg"]), float(r["gap_mm"]), r["method"]): float(r["rework_mm"]) for r in ds}
    cs = sorted({(u, g) for u, g, _ in dic})
    M = np.array([[dic[u, g, m] for m in ORDER] for u, g in cs])
    assert M.shape == (8, 9)
    im = a.imshow(M, aspect="auto", vmin=0, vmax=12, cmap="Greys", interpolation="nearest")
    for i, j in np.ndindex(M.shape):
        a.text(
            j,
            i,
            f"{M[i, j]:g}",
            ha="center",
            va="center",
            color="white" if M[i, j] >= 7 else "black",
            fontsize=9,
        )
    a.set(
        xticks=range(9),
        xticklabels=["固定", "在线", "强调度", "6k", "24k", "真角度", "常量", "分段", "符号\n＋进度"],
        yticks=range(8),
        yticklabels=[f"{u:+d}° / {g:.2f}" for u, g in cs],
        ylabel="倾角 / 起始间隙（mm）",
    )
    a.tick_params(length=0)
    c = fig.colorbar(im, ax=a, shrink=0.88, ticks=[0, 3, 6, 9, 12], pad=0.025)
    c.set_label("重扫长度/mm")
    save(fig, "F14")


def plot_replay_traces():
    fig, ax = plotgrid(144, 85, 2, 2, sharey="row")
    ds = rows("replay_slide")
    for j, angle in enumerate([-7, 7]):
        for m, col, ls in [("schedule", "#225180", "-"), ("ppo_24000", "#B54232", "--")]:
            sel = [r for r in ds if r["method"] == m and int(r["angle_deg"]) == angle]
            t = [float(r["since_slide_s"]) for r in sel]
            for i, k in enumerate(["true_force_N", "speed_mm_s"]):
                ax[i, j].plot(t, [float(r[k]) for r in sel], color=col, ls=ls, lw=1)
        for i, v in enumerate([1, 3]):
            ax[i, j].axhline(v, color=".2", ls=":", lw=0.85)
        panel(ax[0, j], f"({'A' if j == 0 else 'B'})  {angle:+d}°，间隙 1.95 mm")
        ax[1, j].set_xlabel("滑动时间/s")
    ax[0, 0].set_ylabel("真法向力/N")
    ax[1, 0].set_ylabel("轴向速度/(mm/s)")
    fig.legend(
        handles=[
            Line2D([], [], color="#225180", label="强传统调度"),
            Line2D([], [], color="#B54232", ls="--", label="PPO 24k"),
            Line2D([], [], color=".2", ls=":", label="任务目标"),
        ],
        loc="outside lower center",
        ncol=3,
    )
    save(fig, "F17")


def plot_followup_protocols():
    fig, axs = plotgrid(144, 65, 1, 3, sharey=True)
    sets = [
        (
            "v61_flat_test",
            "(A)  V6.1 平板独立",
            "16 个工况",
            ["v6_schedule", "v6_ppo24", "dual_PI"],
            ["旧调度", "PPO\n24k", "双通道\nPI"],
        ),
        (
            "v62_flat_test",
            "(B)  V6.2 平板独立",
            "16 个工况",
            ["base", "entry", "exit", "both"],
            ["原规划", "进入", "退出", "组合"],
        ),
        (
            "v62_curve_dev",
            "(C)  V6.2 曲面开发",
            "8 个工况",
            ["reactive", "preview", "preview_PI"],
            ["力反馈\n＋PI", "曲率\n前视", "前视\n＋PI"],
        ),
    ]
    for ax, (ds, title, n, methods, labels) in zip(axs, sets):
        lookup = {r["method"]: float(r["rework_mm"]) for r in rows(ds)}
        for i, m in enumerate(methods):
            y = lookup[m]
            ax.vlines(i, 0, y, color=".45", lw=0.85)
            ax.plot(i, y, "ko", mfc="white", ms=4.5)
            ax.annotate(
                f"{y:g}", (i, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9
            )
        ax.set(
            xticks=range(len(labels)),
            xticklabels=labels,
            xlim=(-0.65, len(labels) - 0.35),
            ylim=(-0.3, 8),
            yticks=[0, 2, 4, 6, 8],
            xlabel=n,
        )
        panel(ax, title)
    axs[0].set_ylabel("平均重扫长度/mm")
    save(fig, "F19")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plot_geometry()
    plot_training_history()
    plot_method_comparison()
    plot_case_matrix()
    plot_replay_traces()
    plot_followup_protocols()

    for filename in ("derive.py", "observation_example.py", "plot.py"):
        subprocess.run([sys.executable, "-B", str(HERE / "扩写" / "scripts" / filename)], check=True)
