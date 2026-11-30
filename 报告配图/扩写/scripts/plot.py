"""用 plot_data 和已核验的记录绘图。Python + Matplotlib；输出 PNG、PDF、SVG。"""

from pathlib import Path
import csv, numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

R = Path(__file__).resolve().parents[1]
P = R / "plot_data"
O = R.parent / "output"
O.mkdir(exist_ok=True)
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
        "lines.linewidth": 1.0,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "piper-evidence-54",
        "savefig.dpi": 600,
    }
)
BLUE = "#244B70"
RED = "#98472C"
TEAL = "#296D68"


def read(n):
    with (P / (n + ".csv")).open(encoding="utf-8-sig", newline="") as s:
        return list(csv.DictReader(s))


def fig(h, n=1, m=1, **opts):
    return plt.subplots(
        n, m, figsize=(144 / 25.4, h / 25.4), layout="constrained", **opts
    )


def put(f, k):
    f.savefig(O / (k + ".png"), facecolor="white", dpi=600)
    f.savefig(
        O / (k + ".pdf"),
        facecolor="white",
        dpi=600,
        metadata={"CreationDate": None, "ModDate": None},
    )
    f.savefig(O / (k + ".svg"), facecolor="white", dpi=600, metadata={"Date": None})
    plt.close(f)


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def conditions():
    f, a = fig(66)
    tab = read("F02")
    styles = {
        "diagnostic": ("x", "k", "初步诊断"),
        "development": ("o", BLUE, "开发评价"),
        "replay": ("s", RED, "闭环重放子集"),
    }
    for r in tab:
        if r["use"] == "train":
            a.vlines(
                float(r["angle_deg"]),
                float(r["gap_low_mm"]),
                float(r["gap_high_mm"]),
                color=TEAL,
                lw=3,
            )
    for k, (sym, color, title) in styles.items():
        sel = [r for r in tab if r["use"] == k]
        a.plot(
            col(sel, "angle_deg"),
            col(sel, "gap_low_mm"),
            ls="",
            marker=sym,
            color=color,
            mfc="none",
            ms=9 if k == "replay" else 4.5,
            label=title,
        )
    handles = [
        Line2D([], [], color=TEAL, lw=3, label="训练间隙范围")
    ] + a.get_legend_handles_labels()[0]
    a.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    a.set(
        xlabel="平板倾角/(°)",
        ylabel="起始间隙/mm",
        ylim=(1.70, 2.21),
        xlim=(-13, 13),
        xticks=[-12, -8, -4, 0, 4, 8, 12],
        yticks=[1.75, 1.85, 1.95, 2.05, 2.15],
    )
    put(f, "F02")


def reward():
    f, a = fig(87)
    force = np.linspace(-0.45, 0.45, 121)
    speed = np.linspace(-2.25, 2.25, 121)
    x, y = np.meshgrid(force, speed)
    v = 0.10 - (x / 0.15) ** 2 - 0.25 * (y / 0.75) ** 2
    levels = [-11.2, -8, -6, -4, -2, -1, -0.5, 0, 0.101]
    fill = a.contourf(x, y, v, levels=levels, cmap="Blues_r")
    a.contour(x, y, v, levels=[-6, -4, -2, -1], colors=".55", linewidths=0.55)
    a.add_patch(
        Rectangle((-0.15, -0.75), 0.30, 1.5, fill=False, ec=RED, ls="--", lw=1.4)
    )
    a.scatter([0], [0], s=18, color="k")
    a.set(
        xlabel="估计法向力相对 1 N 的偏差/N",
        ylabel="扫描轴速度相对 3 mm/s 的偏差/(mm/s)",
    )
    f.colorbar(fill, ax=a, label="滑动奖励（推进项固定为 0.10）")
    f.supxlabel(
        "虚线标出与分箱容差相同的误差尺度；实际计分使用箱内统计量。", fontsize=9
    )
    with (P / "F08.csv").open("w", encoding="utf-8-sig", newline="") as s:
        w = csv.writer(s)
        w.writerow(
            [
                "public_force_error_N",
                "speed_error_mm_s",
                "assumed_progress_term",
                "reward",
            ]
        )
        w.writerows(zip(x.flat, y.flat, [0.10] * v.size, v.flat))
    put(f, "F08")


def tuning():
    f, a = fig(66)
    r = read("F09")
    i = np.arange(4)
    a.bar(
        i - 0.19,
        col(r, "initial_margin_mm"),
        width=0.36,
        color="white",
        edgecolor="black",
        hatch="//",
        label="参数对齐前",
    )
    a.bar(
        i + 0.19,
        col(r, "matched_margin_mm"),
        width=0.36,
        color=BLUE,
        label="参数对齐后",
    )
    a.axhline(1, color=RED, ls="--", lw=1, label="预定改善尺度")
    a.set(
        xticks=i,
        xticklabels=[r0["angle_deg"] for r0 in r],
        xlabel="诊断倾角/(°)",
        ylabel="相对最好可行对照的改善空间/mm",
        ylim=(0, 2.35),
    )
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
    put(f, "F09")


def training():
    f, axs = fig(110, 3, 1, sharex=True)
    r = read("F11")
    for a, k, t in zip(
        axs,
        ["approx_kl", "clip_fraction", "policy_std"],
        ["近似 KL 散度", "裁剪比例", "策略标准差"],
    ):
        for group in [
            [v for v in r if int(v["recorded_at_step"]) <= 6000],
            [v for v in r if int(v["recorded_at_step"]) > 6000],
        ]:
            a.plot(
                col(group, "update_after_step") / 1000,
                col(group, k),
                "-o",
                ms=2.1,
                color=BLUE,
                lw=0.85,
            )
        a.axvline(6, color=".4", ls="--", lw=0.8)
        a.set_ylabel(t)
    axs[-1].set(
        xlabel="被记录的 PPO 更新所对应的累计采样步数/千步",
        xticks=[0, 6, 12, 18, 24],
        xlim=(0, 24.2),
    )
    put(f, "F11")


def training_cases():
    f, axes = fig(81, 1, 2)
    a, b = axes
    r = read("F12")
    r = [v for v in r if v["complete"] == "1"]
    for ang, mark, ink in [
        (-12, "o", BLUE),
        (-6, "s", TEAL),
        (6, "^", RED),
        (12, "D", "k"),
    ]:
        rr = [v for v in r if float(v["angle_deg"]) == ang]
        dur = col(rr, "observed_steps")
        ret = col(rr, "complete_episode_return") / dur
        a.scatter(
            col(rr, "episode_one_based"),
            dur,
            s=14,
            marker=mark,
            facecolors="none",
            edgecolors=ink,
            label=f"{ang:+d}°",
        )
        b.scatter(dur, ret, s=16, marker=mark, facecolors="none", edgecolors=ink)
    a.set(xlabel="完整回合序号", ylabel="回合长度/拍")
    b.set(xlabel="回合长度/拍", ylabel="回合累计奖励 / 已观测拍数")
    f.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=4)
    f.supxlabel("共 53 个完整回合；第 54 回合只记录到 278 拍。", fontsize=9)
    put(f, "F12")


def failures():
    f, a = fig(93)
    r = read("F15")
    names = {
        "fixed": "固定补偿",
        "online": "在线估计",
        "schedule": "强传统调度",
        "oracle": "真角度诊断",
        "ppo_6000": "PPO 6k",
        "ppo_24000": "PPO 24k",
        "constant": "常量残差",
        "progress": "进度分段",
        "sign_progress": "符号＋进度",
    }
    rr = sorted(r, key=lambda v: list(names).index(v["method"]))
    y = np.arange(9)
    left = np.zeros(9)
    for k, t, co, hat in [
        ("force", "仅力超限", "#EEE", "//"),
        ("speed", "仅速度超限", "#AFBFCB", ""),
        ("both", "两项均超限", "#566977", ".."),
        ("empty", "空箱", "white", "xx"),
    ]:
        num = col(rr, k)
        a.barh(y, num, left=left, color=co, hatch=hat, edgecolor=".23", lw=0.5, label=t)
        left += num
    a.set(
        yticks=y,
        yticklabels=[names[v["method"]] for v in rr],
        xlabel="坏箱数（每法共 192 箱）",
        xlim=(0, 150),
    )
    a.invert_yaxis()
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=4)
    put(f, "F15")


def flips():
    f, axes = fig(88, 1, 2, sharey=True)
    rows = read("F16")
    cases = sorted({(int(r["angle_deg"]), float(r["gap_mm"])) for r in rows})
    ys = np.arange(8)
    for ax, m in zip(axes, ["ppo_6000", "ppo_24000"]):
        for k, (ang, g) in enumerate(cases):
            rr = [
                r
                for r in rows
                if int(r["angle_deg"]) == ang
                and float(r["gap_mm"]) == g
                and r["method"] == m
            ]
            ax.plot([0, 23], [k, k], color=".88", lw=0.55)
            for r in rr:
                a, b = r["before"] == "good", r["after"] == "good"
                if a != b:
                    ax.scatter(
                        int(r["bin"]),
                        k,
                        marker="o" if b else "x",
                        color=TEAL if b else RED,
                        s=39,
                    )
        ax.set(
            xticks=[0, 4, 8, 12, 16, 20, 23],
            yticks=ys,
            yticklabels=[f"{a:+d}° / {g:.2f}" for a, g in cases],
            xlabel="空间箱（从 0 起）",
            xlim=(-1, 24),
            ylim=(7.6, -0.6),
        )
        ax.set_title("PPO 6k" if m == "ppo_6000" else "PPO 24k", fontsize=10)
    axes[0].set_ylabel("倾角 / 间隙（mm）")
    f.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=TEAL, label="坏 → 好"),
            Line2D([], [], marker="x", ls="", color=RED, label="好 → 坏"),
        ],
        loc="outside lower center",
        ncol=2,
    )
    put(f, "F16")


def transients():
    f, axs = fig(99, 2, 2, sharex=True, sharey="row")
    r = read("F18")
    for j, ang in enumerate([-7, 7]):
        for m, co, ls in [("schedule", BLUE, "-"), ("ppo_24000", RED, "--")]:
            rr = [v for v in r if v["method"] == m and int(v["angle_deg"]) == ang]
            t = col(rr, "since_slide_s")
            for i, key in enumerate(["true_force_N", "speed_mm_s"]):
                axs[i, j].plot(t, col(rr, key), color=co, ls=ls)
        axs[0, j].set_title(f"{ang:+d}°，起始间隙 1.95 mm", fontsize=9)
        for i, v in enumerate([1, 3]):
            axs[i, j].axhline(v, ls=":", color=".3")
            axs[i, j].set(xlim=(0, 1.5), xticks=[0, 0.5, 1, 1.5])
        axs[1, j].set_xlabel("滑动起点后的时间/s")
    axs[0, 0].set_ylabel("真实法向力/N")
    axs[1, 0].set_ylabel("扫描轴速度/(mm/s)")
    f.legend(
        handles=[
            Line2D([], [], color=BLUE, label="强传统调度"),
            Line2D([], [], color=RED, ls="--", label="PPO 24k"),
            Line2D([], [], color=".3", ls=":", label="目标"),
        ],
        loc="outside lower center",
        ncol=3,
    )
    put(f, "F18")


def phases():
    f, (a, b) = fig(77, 1, 2)
    r = read("F20")
    i = np.arange(4)
    labels = ["原规划", "只改进入", "只改退出", "组合"]
    lo = np.zeros(4)
    for k, n, co, hat in [
        ("entry_mm", "进入段", "#BFCFD6", ""),
        ("steady_mm", "中段", "white", "//"),
        ("exit_mm", "末段", "#798993", ".."),
    ]:
        y = col(r, k)
        a.bar(i, y, bottom=lo, color=co, edgecolor=".2", lw=0.65, hatch=hat, label=n)
        lo += y
    a.plot([3], [0], "ko", ms=3)
    a.set(ylabel="平均重扫长度/mm", ylim=(-0.15, 5.8))
    b.plot(i, col(r, "duration_s"), "ko", mfc="white")
    b.set(ylabel="单回合平均耗时/s", ylim=(7.8, 12.2))
    for ax in (a, b):
        ax.set(xticks=i, xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=25)
    f.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=3)
    put(f, "F20")


if __name__ == "__main__":
    for draw in (
        conditions,
        reward,
        tuning,
        training,
        training_cases,
        failures,
        flips,
        transients,
        phases,
    ):
        draw()
