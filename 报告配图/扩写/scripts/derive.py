"""从冻结记录复算新增图表；此脚本只读工程目录，不加载仿真环境。"""

from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
from math import floor, isclose
import csv, json, gzip

R = Path(__file__).resolve().parents[1]
E = R.parents[1] / "工程"
P = R / "plot_data"
T = R / "tables"


def get(name):
    return json.loads((E / name).read_bytes())


def lines(name):
    return [json.loads(l) for l in (E / name).read_bytes().splitlines()]


def read(name):
    with (E / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def put(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def save(name, header, rows):
    put(P / (name + ".csv"), [header, *rows])


def table(key, header, rows):
    put(T / (key + ".csv"), [header, *rows])


def close(a, b):
    assert isclose(a, float(b), abs_tol=1e-9, rel_tol=0), (a, b)


def main():
    P.mkdir(exist_ok=True)
    T.mkdir(exist_ok=True)
    c = get("configs/sim_platform.json")
    plan = get("configs/training_plan.json")
    ev = get("configs/eval_panel.json")
    task = get("configs/scan_task.json")["scan"]
    gate = get("data/training/admission.json")
    cases = read("results/quantitative/dev_cases.csv")
    bins = read("results/quantitative/dev_bins.csv")
    assert len(cases) == 72 and len(bins) == 1728
    names = list(dict.fromkeys(r["method"] for r in cases))
    bs = {(int(r["episode"]), int(r["bin"])): r for r in bins}
    episodes = lines("data/development/episodes.jsonl")
    buf = defaultdict(list)
    example = []
    counts = Counter()
    with gzip.open(
        E / "data/development/pilot_dev_scoring.jsonl.gz", "rt", encoding="utf-8"
    ) as f:
        for raw in f:
            r = json.loads(raw)
            i, t = r["episode"], r["tick"]
            counts[i] += 1
            assert counts[i] == t
            if r["phase"] != "slide":
                continue
            k = max(0, min(23, floor(r["s_m"] * 2000)))
            df = r["oracle_audit_F"] - 1
            dv = 1000 * r["vt_m_s"] - 3
            buf[i, k].append((df, dv))
            if i == 2 and k == 7:
                example.append(
                    [
                        i,
                        t,
                        r["s_m"],
                        k,
                        r["oracle_audit_F"],
                        r["public_F"],
                        1000 * r["vt_m_s"],
                        abs(df),
                        dv,
                    ]
                )
    assert sum(counts.values()) == 32022 and all(
        counts[e["episode"]] == e["ticks"] for e in episodes
    )
    kinds = defaultdict(Counter)
    lookup = {}
    sample = []
    for e in episodes:
        i = e["episode"]
        m = e["method"]
        good = 0
        for k in range(24):
            pairs = buf[i, k]
            mae = mean(abs(a) for a, b in pairs) if pairs else None
            v = mean(b for a, b in pairs) if pairs else None
            fail = (
                "empty"
                if not pairs
                else (
                    "both"
                    if mae > 0.15 and abs(v) > 0.75
                    else "force"
                    if mae > 0.15
                    else "speed"
                    if abs(v) > 0.75
                    else "good"
                )
            )
            row = bs[i, k]
            assert int(row["samples"]) == len(pairs) and int(row["failed"]) == (
                fail != "good"
            )
            if pairs:
                close(mae, row["force_mae_N"])
                close(v, row["signed_speed_error_mm_s"])
            good += int(fail == "good")
            kinds[m][fail] += 1
            lookup[m, int(e["angle_deg"]), round(1000 * e["case"][1], 2), k] = (
                fail,
                mae,
                v,
            )
            if i == 2:
                sample.append([k, len(pairs), mae, v, fail])
        score = 0.5 * (24 - good) if e["endpoint_complete"] and not e["stop"] else 12.0
        close(score, e["defect_mm"])
        close(score, cases[i]["rework_mm"])
    save(
        "case2_bin7_ticks",
        [
            "episode",
            "tick",
            "s_m",
            "bin",
            "oracle_N",
            "public_N",
            "speed_mm_s",
            "abs_force_error_N",
            "signed_speed_error_mm_s",
        ],
        example,
    )
    save(
        "case2_all_bins",
        ["bin", "n", "force_MAE_N", "speed_bias_mm_s", "status"],
        sample,
    )
    save(
        "F15",
        ["method", "good", "force", "speed", "both", "empty"],
        [
            [m, *[kinds[m][s] for s in ("good", "force", "speed", "both", "empty")]]
            for m in names
        ],
    )
    flips = []
    allpairs = []
    for m in ("ppo_6000", "ppo_24000"):
        for a in ev["panel"]["angles"]:
            for g in ev["panel"]["gaps_mm"]:
                for k in range(24):
                    f, x, y = lookup["schedule", a, g, k]
                    s, v, u = lookup[m, a, g, k]
                    pair = [m, a, g, k, f, s, x, v, y, u]
                    allpairs.append(pair)
                    if (f == "good") != (s == "good"):
                        flips.append(pair)
    header = [
        "method",
        "angle_deg",
        "gap_mm",
        "bin",
        "before",
        "after",
        "base_force_MAE_N",
        "ppo_force_MAE_N",
        "base_speed_bias_mm_s",
        "ppo_speed_bias_mm_s",
    ]
    save("F16", header, allpairs)
    assert (
        len(flips) == 6
        and sum(r[0] == "ppo_6000" and r[5] == "good" for r in flips) == 2
    )
    grp = defaultdict(list)
    for r in read("data/later/v62/episodes.csv"):
        if r["run"] == "flat_test":
            grp[r["method"]].append(r)
    tail = []
    for m in ("base", "entry", "exit", "both"):
        rr = grp[m]
        assert len(rr) == 16
        vals = [
            mean(float(row[k]) for row in rr)
            for k in ["entry_mm", "steady_mm", "end_mm", "rework_mm", "duration_s"]
        ]
        close(sum(vals[:3]), vals[3])
        tail.append([m, 16, *vals])
    save(
        "F20",
        ["method", "n", "entry_mm", "steady_mm", "exit_mm", "total_mm", "duration_s"],
        tail,
    )
    updates = get("data/training/updates.json")
    o = []
    for r in updates:
        s = r["step"]
        v = r["previous_update"]
        if not v:
            continue
        batch_step = int(v["train/n_updates"] / 5 * 300)
        assert batch_step == s - 300
        o.append(
            [
                s,
                batch_step,
                int(v["train/n_updates"]),
                v["train/approx_kl"],
                v["train/clip_fraction"],
                v["train/std"],
            ]
        )
    assert len(o) == 78 and [
        r["step"] for r in updates if not r["previous_update"]
    ] == [300, 6300]
    save(
        "F11",
        [
            "recorded_at_step",
            "update_after_step",
            "epochs_cumulative",
            "approx_kl",
            "clip_fraction",
            "policy_std",
        ],
        o,
    )
    train = lines("data/training/episodes.jsonl")
    lengths = read("results/quantitative/train_episodes.csv")
    episodes_by_id = {int(e["episode"]): e for e in train}
    ep_rows = []
    for r in lengths:
        n = int(r["episode"])
        e = episodes_by_id.get(n)
        ticks = int(r["observed_control_steps"])
        assert bool(e) == bool(int(r["completed"]))
        if e:
            assert e["ticks"] == ticks
        ep_rows.append(
            [
                n + 1,
                int(r["completed"]),
                e["angle_deg"] if e else "",
                round(e["case"][1] * 1000, 8) if e else "",
                ticks,
                float(r["sum_returned_reward"]) if e else "",
            ]
        )
    assert (
        len(train) == 53
        and len(lengths) == 54
        and sum(r[4] for r in ep_rows) == 24000
        and ep_rows[-1][4] == 278
    )
    save(
        "F12",
        [
            "episode_one_based",
            "complete",
            "angle_deg",
            "gap_mm",
            "observed_steps",
            "complete_episode_return",
        ],
        ep_rows,
    )
    diag = lines("data/training/scan_matched/episodes.jsonl")
    diagrows = []
    for i, row in enumerate(gate["cells"]):
        a = row["angle"]
        b = row["strong_mm"]
        matched = min(
            [row["best_observed_mm"]]
            + [e["defect_mm"] for e in diag if e["angle_deg"] == a and e["success"]]
        )
        close(b - matched, gate["matched_headroom_mm"][i])
        close(b - row["best_observed_mm"], gate["strong_headroom_mm"][i])
        diagrows.append(
            [
                a,
                b,
                row["best_observed_mm"],
                matched,
                gate["strong_headroom_mm"][i],
                gate["matched_headroom_mm"][i],
            ]
        )
    save(
        "F09",
        [
            "angle_deg",
            "strong_mm",
            "best_initial_mm",
            "best_matched_mm",
            "initial_margin_mm",
            "matched_margin_mm",
        ],
        diagrows,
    )
    tt = read("results/quantitative/replay_slide.csv")
    trace = [
        r
        for r in tt
        if r["method"] in ("schedule", "ppo_24000")
        and 0 <= float(r["since_slide_s"]) <= 1.5
    ]
    save("F18", list(tt[0]), [list(r.values()) for r in trace])
    design = (
        [["train", a, 1.75, 2.05] for a in task["tune_angles_deg"]]
        + [
            ["diagnostic", a, task["dev_gap_mm"], task["dev_gap_mm"]]
            for a in task["dev_angles_deg"]
        ]
        + [
            ["development", a, g, g]
            for a in ev["panel"]["angles"]
            for g in ev["panel"]["gaps_mm"]
        ]
        + [["replay", a, 1.95, 1.95] for a in [-7, 7]]
    )
    save("F02", ["use", "angle_deg", "gap_low_mm", "gap_high_mm"], design)
    table(
        "T03",
        ["项目", "值或时长", "实现含义"],
        [
            ["球头 / 探针杆", "半径 3.5 mm / 杆长 180 mm", "探针几何"],
            ["有效区 / 标称速度", "12 mm / 3 mm/s", "空间评分与切向给定"],
            ["接触力目标", "1 N", "公开投影力用于滑动力反馈"],
            [
                "控制拍 / 原生步",
                "20 ms / 2 ms",
                "正常控制拍执行 10 个原生步；保护可提前中断",
            ],
            ["稳定 / 接近", "35 / 40 拍", "初始化后保持姿态，再接近平板"],
            ["建立接触", "80 拍", "过渡至目标附近"],
            ["滑动", "由进度决定", "参考到达终点且实际进度满足 0.20 mm 容差"],
            ["卸载退出", "45 拍", "检查退出载荷低于 0.15 N"],
            [
                "保护 / 超时",
                "6 N、0.80 mm / 1,100 拍",
                "检查腕力或接触力、穿透与回合时长",
            ],
        ],
    )
    table(
        "T05",
        ["字段", "单位 / 时刻", "策略可见性及用途"],
        [
            ["episode / tick", "编号 / 控制拍", "离线定位记录"],
            ["phase", "阶段标签 / 执行拍", "评分只选 slide；观测中另有阶段编码"],
            ["s_m", "m / 执行后", "空间分箱；观测内有归一化进度"],
            ["vt_m_s", "m/s / 执行后", "用于速度偏差；观测使用当时可用的运动历史"],
            ["public_F", "N / 执行后", "腕力向估计法向投影并滤波；后续决策可用"],
            [
                "oracle_audit_F",
                "N / 执行后",
                "真实法向评分、指定训练诊断；不进 Actor 或滑动奖励",
            ],
            [
                "obs[0:70]",
                "决策前 / float32",
                "不在精简七字段内；data/sample_obs.json 有真实示例",
            ],
        ],
    )
    x = example[0]
    bf = next(r for r in sample if r[0] == 7)
    e = episodes[2]
    table(
        "T06",
        ["复算步骤", "真实记录或公式", "结果"],
        [
            ["选定回合", "episode 2，schedule", "−11°，1.95 mm"],
            [
                "选一条滑动记录",
                f"tick {x[1]}，s = {x[2]:.8f} m",
                f"clip(floor(2000s),0,23) = {x[3]}",
            ],
            [
                "该箱全部样本",
                f"n = {bf[1]}；力 MAE = {bf[2]:.6f} N",
                f"速度有符号均差 {bf[3]:.6f} mm/s",
            ],
            ["第 7 箱判定", "力 MAE > 0.15 N", "坏箱，计 0.5 mm"],
            ["全部 24 箱", "15 个好箱，9 个坏箱", "正常退出且未停机"],
            ["回合重扫", "9 × 0.5 mm", f"{e['defect_mm']:.1f} mm"],
        ],
    )
    assert (
        e["method"] == "schedule"
        and e["defect_mm"] == 4.5
        and bf[4] == "force"
        and sum(v[4] == "good" for v in sample) == 15
    )
    table(
        "T07",
        ["方法", "斜率或残差来源", "信息 / 比较目的"],
        [
            ["固定补偿", "固定斜率 0；增益 0.006", "公开测量，基础对照"],
            ["在线估计", "12 mm 窗口估计；增益 0.008", "公开测量与历史 TCP"],
            ["强传统调度", "估计斜率映射至 ±tan(10°)；增益 0.004", "PPO 的直接基线"],
            ["真角度诊断", "工件真实倾角", "额外信息，只用于诊断"],
            ["PPO 6k", "强传统调度＋6,000 步策略", "70 维公开观测"],
            ["PPO 24k", "强传统调度＋同一训练的 24,000 步策略", "70 维公开观测"],
            ["常量残差", "用 24k 在训练倾角上的滑动动作拟合常量", "检验常量修正"],
            ["进度分段", "按扫描进度分四段拟合动作均值", "检验仅依赖进度的修正"],
            [
                "符号＋进度",
                "用估计斜率符号和进度分段拟合动作",
                "检验低维静态策略；符号来自估计量",
            ],
        ],
    )
    bounds = get("data/training/summary.json")["boundaries"]
    x, y = bounds
    assert all(all(r["checks"].values()) and len(r["checks"]) == 8 for r in bounds)
    table(
        "T09",
        ["检查项 / 阈值", "6,000 步", "24,000 步"],
        [
            ["步数等于计划且等于动作数 / 控制拍数", "6,000；通过", "24,000；通过"],
            ["动作、奖励、优势与回报有限", "通过", "通过"],
            [
                "Actor 均值头权重变化 > 1e−7",
                f"{x['actor_change']:.6f}",
                f"{y['actor_change']:.6f}",
            ],
            ["覆盖 4 个训练倾角", "通过", "通过"],
            [
                "两项力绝对误差的相关系数 > 0",
                f"{x['force_error_correlation']:.6f}",
                f"{y['force_error_correlation']:.6f}",
            ],
            [
                "滑动原生接触占比 ≥ 90%",
                f"{x['contact_fraction']:.4%}",
                f"{y['contact_fraction']:.4%}",
            ],
            [
                "最大实际斜率变化 > 0.01",
                f"{x['max_applied_slope_difference']:.6f}",
                f"{y['max_applied_slope_difference']:.6f}",
            ],
            ["无硬保护停机", "0 次", "0 次"],
        ],
    )
    table(
        "T12",
        ["PPO", "倾角 / 间隙", "箱号", "判定变化", "越界指标：强调度 → PPO"],
        [
            [
                r[0][4:],
                f"{r[1]:+d}° / {r[2]:.2f} mm",
                r[3],
                ("坏 → 好" if r[5] == "good" else "好 → 坏"),
                (
                    f"力 {r[6]:.6f} → {r[7]:.6f} N"
                    if ("force" in [r[4], r[5]])
                    else f"速度 {r[8]:.6f} → {r[9]:.6f} mm/s"
                ),
            ]
            for r in flips
        ],
    )
    table(
        "T14",
        ["可以回答的问题", "已有证据", "仍需验证"],
        [
            [
                "PPO 是否训练过",
                "80 批、两个检查点、均值头权重发生变化",
                "其他种子的训练表现",
            ],
            [
                "6k 的均值优势来自哪里",
                "192 个配对箱净少 1 个坏箱",
                "独立新工况能否重复",
            ],
            [
                "24k 为何多扫",
                "3 个好箱变坏，5 个工况总重扫持平",
                "奖励、探索或样本的因果贡献",
            ],
            [
                "闭环是否可重复",
                "两组开发子工况、四法共八回合的历史重放",
                "跨平台或实机表现",
            ],
            [
                "后续零重扫的适用范围",
                "V6.2 平板独立与曲面开发分别统计",
                "在其他曲率、噪声与外载下的表现",
            ],
        ],
    )


if __name__ == "__main__":
    main()
