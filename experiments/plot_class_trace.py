"""Draw measured patch footprints on uncropped CUB images and show signed occlusion maps."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from plot_baselines import INK, MUTED, DG, DENSE, label
from trace_classes import to_original
from scn_cp.features import IMAGE_SIZE

COLORS = ("#FF6928", "#31ECFA", "#31ECFA")


def frame(ax, box, color, lw):
    left, top, right, bottom = box
    for c, size in [("#0D1D2B", lw+1.6), (color, lw)]:
        ax.add_patch(Rectangle((left, top), right-left, bottom-top, fill=False, ec=c, lw=size))


def picture(fig, bounds, entry, rgb, heat=None):
    ax = fig.add_axes(bounds)
    w, h = entry["size"]
    if list(rgb.size) != [w, h]:
        raise ValueError("Source dimensions changed")
    ax.imshow(rgb, extent=(0, w, h, 0))
    if heat is not None:
        l, t, r, b = to_original((0, 0, IMAGE_SIZE, IMAGE_SIZE), w, h)
        cmap = LinearSegmentedColormap.from_list("effect", ["#009499", "#F3F5F7", "#FF521C"])
        scale = max(np.abs(heat).max(), 1e-7)
        ax.imshow(heat, extent=(l, r, b, t), vmin=-scale, vmax=scale, cmap=cmap,
                  interpolation="nearest", alpha=.47+.48*np.sqrt(abs(heat)/scale))
        ax.add_patch(Rectangle((l, t), r-l, b-t, fill=False, ec="white", lw=1.25, ls="--"))
    for i in reversed(range(len(entry["top"]))):
        frame(ax, entry["top"][i]["original_xyxy"], COLORS[i], 2.1 if i==0 else 1.45)
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()


def name(species):
    return species.split(".", 1)[-1].replace("_", " ")


def detail(folder, entry, rgb, grid):
    uid = entry["image_id"]
    with np.load(folder/f"{uid}.npz") as arrays:
        heat = arrays["pixel_drop"].reshape(grid, grid)
    fig = Figure(figsize=(11.5, 7.8), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .042, .94, f'{name(entry["prediction"])}   /   图像 {uid}', 19)
    label(fig, .043, .877, f'真实类别  {name(entry["ground_truth"])}     ·     '
          f'模型第二选择  {name(entry["runner_up"])}     ·     原预测分数  {entry["logit"]:.3f}', 10.8, MUTED)
    picture(fig, [.04, .402, .444, .42], entry, rgb)
    picture(fig, [.516, .402, .444, .42], entry, rgb, heat)
    label(fig, .262, .367, "原始照片与单块遮挡降分最大的三个位置", 10.4, INK, "center")
    label(fig, .738, .367, "虚线为模型视野，橙色表示降分，绿色表示升分", 10.4, INK, "center")
    xs = [.075, .234, .424, .635, .842]
    for x, title in zip(xs, ["排名", "输入网格（行，列）", "原预测类别分数", "与最强对手的分差", "退出 Top-k 的单元数"]):
        label(fig, x, .29, title, 10.3, MUTED, "center")
    for i, item in enumerate(entry["top"]):
        y = .23 - .056*i
        drop = item["logit_drop"]
        for x, v in zip(xs, [str(i+1), f'({item["row"]}, {item["column"]})',
                              f'{entry["logit"]:.3f} → {entry["logit"]-drop:.3f}',
                              f'{entry["margin"]:.3f} → {item["margin_after"]:.3f}', str(item["lost"])]):
            label(fig, x, y, v, 11.3, DG if i==0 else INK, "center")
    label(fig, .04, .043, "逐块独立遮挡并重新编码。分数为分类头的 logit，分差小于零表示预测翻转。每张热图按本图最大绝对变化缩放。", 9.6, MUTED)
    fig.savefig(folder/f"{uid}-detail.png")


def plot(folder, cub_root):
    data = json.loads((folder/"classes.json").read_text())
    entries = data["images"]
    cols = min(3, len(entries))
    rows = ceil(len(entries)/cols)
    height = 1.85 + 3.95*rows
    fig = Figure(figsize=(13.2, height), dpi=165, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .035, 1-.39/height, "遮住哪一块，模型对原预测鸟种的打分下降最多？", 19)
    label(fig, .036, 1-.85/height, f'CUB 验证集    /    {Path(data["run"]).name}    /    种子 {data["seed"]}    /    '
          f'每张图独立遮挡 {data["grid"]**2} 次，每次遮住模型输入中的 14 × 14 像素', 10.7, MUTED)
    w = .94/cols
    for i, entry in enumerate(entries):
        row, col = divmod(i, cols)
        x, top = .03 + (col+.5)*w, 1-(1.17+3.95*row)/height
        with Image.open(cub_root/"images"/entry["file"]) as opened:
            rgb = opened.convert("RGB")
        picture(fig, [x-w/2+.009, top-3.02/height, w-.018, 3.02/height], entry, rgb)
        label(fig, x, top-3.27/height, f'{name(entry["prediction"])}   ·   {entry["image_id"]}', 12.3, INK, "center")
        desc = "最大降分  " + format(entry["top"][0]["logit_drop"], ".3f") if entry["top"] else "未测得降分"
        label(fig, x, top-3.58/height, desc, 10.6, MUTED, "center")
        detail(folder, entry, rgb, data["grid"])
    for x, c, desc in [(.045, COLORS[0], "降分第 1"), (.181, COLORS[1], "降分第 2、3")]:
        fig.add_artist(Line2D([x, x+.021], [.417/height]*2, transform=fig.transFigure, color=c, lw=4))
        label(fig, x+.032, .417/height, desc, 10.5)
    label(fig, .365, .417/height, "方框已映射回原图。数值为单独遮挡一个位置后的分类分数降幅（logit），各框的降幅不能相加。", 9.8, MUTED)
    fig.savefig(folder/"gallery.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cub-root", type=Path, default=Path("data/CUB_200_2011"))
    args = p.parse_args()
    plot(args.folder, args.cub_root)
