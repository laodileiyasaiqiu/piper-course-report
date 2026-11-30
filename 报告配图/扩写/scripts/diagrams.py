"""用 draw.io 原生图形绘制两幅控制示意图。导出时运行本机 draw.io CLI。"""

from pathlib import Path
import xml.etree.ElementTree as X

R = Path(__file__).resolve().parents[1]
O = R / "结构图"
O.mkdir(exist_ok=True)


def add(el, tag, **kw):
    return X.SubElement(el, tag, {k: str(v) for k, v in kw.items()})


def start(name, w, h):
    global tree, root
    tree = X.Element("mxfile", host="drawio")
    diagram = add(tree, "diagram", name=name, id=name)
    model = add(
        diagram,
        "mxGraphModel",
        page=1,
        pageWidth=w,
        pageHeight=h,
        background="#FFFFFF",
        grid=0,
    )
    root = add(model, "root")
    add(root, "mxCell", id=0)
    add(root, "mxCell", id=1, parent=0)
    for i, (x, y) in enumerate([(0, 0), (w - 1, h - 1)]):
        box(
            "bound" + str(i),
            "",
            x,
            y,
            1,
            1,
            "fillColor=#FFFFFF;strokeColor=none;locked=1;",
        )


def box(id, v, x, y, w, h, style=""):
    c = add(
        root,
        "mxCell",
        id=id,
        value=v,
        parent=1,
        vertex=1,
        style="html=1;whiteSpace=wrap;fontFamily=SimSun;fontSize=20;fontColor=#152C3A;strokeWidth=1.65;align=center;verticalAlign=middle;"
        + style,
    )
    add(c, "mxGeometry", x=x, y=y, width=w, height=h, **{"as": "geometry"})


def lab(id, s, x, y, w, h):
    box(id, s, x, y, w, h, "text;strokeColor=none;fillColor=none;fontSize=18;")


def node(id, s, x, y, w, h, fill="#FFFFFF"):
    box(id, s, x, y, w, h, "strokeColor=#253A47;fillColor=" + fill + ";")


def arr(a, b, ports=(1, 0.5, 0, 0.5), via=(), dash=False):
    style = (
        "edgeStyle=none;rounded=0;endArrow=block;endSize=8;strokeWidth=1.65;strokeColor="
        + ("#935329;dashed=1;" if dash else "#253A47;")
    )
    style += "exitX=%s;exitY=%s;entryX=%s;entryY=%s;" % ports
    c = add(
        root,
        "mxCell",
        id=a + "_" + b,
        edge=1,
        parent=1,
        source=a,
        target=b,
        style=style,
    )
    g = add(c, "mxGeometry", relative=1, **{"as": "geometry"})
    if via:
        ar = add(g, "Array", **{"as": "points"})
        for x, y in via:
            add(ar, "mxPoint", x=x, y=y)


def save(name):
    X.indent(tree)
    X.ElementTree(tree).write(
        O / (name + ".drawio"), encoding="utf-8", xml_declaration=True
    )


start("阶段切换与回合结束", 860, 331)
for i, (k, s) in enumerate(
    [
        ("settle", "稳定<br>35 拍"),
        ("approach", "接近<br>40 拍"),
        ("establish", "建立接触<br>80 拍"),
        ("slide", "滑动扫描<br>12 mm"),
        ("exit", "卸载退出<br>45 拍"),
    ]
):
    node(k, s, 15 + 170 * i, 24, 145, 63)
for a, b in [
    ("settle", "approach"),
    ("approach", "establish"),
    ("establish", "slide"),
    ("slide", "exit"),
]:
    arr(a, b)
lab("rule", "滑动结束：参考到达终点，且实际进度满足 0.20 mm 容差。", 14, 99, 662, 42)
node(
    "complete", "卸载力低于 0.15 N<br>正常结束，奖励 +10", 610, 155, 234, 68, "#F1F6F4"
)
arr("exit", "complete", (0.5, 1, 0.7, 0), [(767.5, 117), (773.8, 117)])
node("any", "每拍执行后<br>检查保护与时长", 20, 187, 191, 67)
node(
    "guard", "保护停机或卸载失败<br>terminated，奖励扣 30", 291, 153, 265, 65, "#FBF6EF"
)
node(
    "timeout",
    "未结束且累计达到 1,100 拍<br>truncated，奖励扣 30",
    291,
    243,
    306,
    65,
    "#FBF6EF",
)
arr("any", "guard", (1, 0.27, 0, 0.5), [(244, 205), (244, 185.5)], True)
arr("any", "timeout", (1, 0.73, 0, 0.5), [(244, 236), (244, 275.5)], True)
lab("normal", "正常退出返回 terminated。", 598, 244, 251, 51)
save("F04")
start("一个控制拍的因果时序", 864, 320)
node("obs", "决策前<br>组装 70 维观测", 13, 22, 173, 65)
node("act", "策略或基线<br>给出动作", 220, 22, 165, 65)
node("slope", "合成斜率<br>计算 TCP 参考", 421, 22, 181, 65)
node("plant", "Mink / DAQP<br>六轴关节目标", 648, 22, 200, 65)
for a, b in [("obs", "act"), ("act", "slope"), ("slope", "plant")]:
    arr(a, b)
node("step", "位置伺服与接触仿真<br>正常拍：10 × 2 ms", 646, 137, 202, 78)
node("measure", "步后测量<br>更新速度、力与历史", 395, 137, 200, 78)
node("reward", "返回观测、奖励<br>及结束标志", 143, 137, 190, 78)
arr("plant", "step", (0.5, 1, 0.5, 0))
arr("step", "measure", (0, 0.5, 1, 0.5))
arr("measure", "reward", (0, 0.5, 1, 0.5))
lab("t", "非终止回合进入下一拍。", 25, 226, 330, 38)
lab(
    "note",
    "斜率每拍计算，只有滑动阶段将其乘以目标进给速度并加到法向速度指令中。",
    17,
    275,
    830,
    35,
)
save("F05")
