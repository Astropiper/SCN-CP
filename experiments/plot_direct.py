"""Plot original-space patch footprints and positive-share rankings."""

import argparse
import json
from math import ceil
from pathlib import Path

from PIL import Image
from matplotlib import patheffects as effects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from plot_baselines import INK, MUTED, DENSE, label

CYAN, DARK = "#15F8F2", "#001827"


def species(entry):
    return entry["prediction"].split(".", 1)[-1].replace("_", " ")


def draw_image(fig, bounds, entry, photo, numbers=False):
    ax = fig.add_axes(bounds)
    w, h = entry["size"]
    if photo.size != (w, h):
        raise ValueError("Source image dimensions have changed")
    ax.imshow(photo, extent=(0, w, h, 0))
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    # Keep neighboring strokes inside their own cells so they do not add opacity.
    for rank, item in enumerate(entry["top"], 1):
        x, y, r, b = item["original_xyxy"]
        dx, dy = r-x, b-y
        alpha = item["opacity"]
        for color, lw in [(DARK, 3.0), (CYAN, 1.75)]:
            ax.add_patch(Rectangle((x+.065*dx, y+.065*dy), .87*dx, .87*dy,
                                   ec=color, fc="none", lw=lw, alpha=alpha))
        if numbers:
            text = ax.text(x+dx/2, y+dy/2, str(rank), ha="center", va="center",
                           fontsize=8.4, weight="bold", color="white")
            text.set_path_effects([effects.withStroke(linewidth=2.2, foreground=DARK)])


def heading(data):
    if data["unit_rank"] is None:
        return "预测类别的直接贡献", f'汇总 {data["active_units"]} 个入选 DG 单元'
    return "单个 DG 单元的直接贡献", f'每张图激活排名第 {data["unit_rank"]} 的单元，取 Softplus 前的投影值'


def detail(folder, data, entry, photo):
    items = entry["top"]
    height = max(6.8, 3.2+.35*len(items))
    fig = Figure(figsize=(12.6, height), dpi=175, facecolor="white")
    FigureCanvasAgg(fig)
    uid = entry["image_id"]
    title, scope = heading(data)
    if entry["unit"] is not None:
        scope += f'   /   单元 {entry["unit"]}'
    label(fig, .035, 1-.38/height, f"{species(entry)}   /   {title}", 18.5)
    label(fig, .036, 1-.83/height, f'图像 {uid}    ·    {scope}    ·    框越实，正贡献越大', 11, MUTED)
    draw_image(fig, [.034, .97/height, .516, (height-2.1)/height], entry, photo, numbers=True)
    for x, caption in [(.592, "排名"), (.67, "行，列"), (.767, "贡献值"), (.935, "占比")]:
        label(fig, x, 1-1.37/height, caption, 10.4, MUTED, "center")
    for i, item in enumerate(items):
        y = 1-(1.76+i*.35)/height
        label(fig, .592, y, str(i+1), 10.5, INK, "center")
        label(fig, .67, y, f'{item["row"]}, {item["column"]}', 10.5, MUTED, "center")
        label(fig, .767, y, f'{item["contribution"]:+.4f}', 10.5, INK, "center")
        width = .075*item["share"]/items[0]["share"]
        fig.add_artist(Rectangle((.816, y-.046/height), width, .092/height, fc=DENSE,
                                 transform=fig.transFigure))
        label(fig, .935, y, f'{item["share"]:.2%}', 10.6, DENSE, "center")
    label(fig, .58, .996/height, f'前 {len(items)} 格合计占全部正向 patch 贡献的 {entry["top_share"]:.2%}', 11.2, INK)
    label(fig, .035, .397/height, f'网格从左上角第 1 行、第 1 列起算。占比分母为全部 {data["grid"]**2} 格中正贡献的总和，不含 CLS、偏置和负贡献。', 10.1, MUTED)
    fig.savefig(folder/f"{uid}-detail.png")


def plot(folder, cub_root):
    data = json.loads((folder/"direct.json").read_text())
    entries = data["images"]
    cols = min(3, len(entries))
    rows = ceil(len(entries)/cols)
    height = 1.97 + 4.18*rows
    fig = Figure(figsize=(14.1, height), dpi=175, facecolor="white")
    FigureCanvasAgg(fig)
    title, scope = heading(data)
    label(fig, .032, 1-.39/height, f'{title}   /   每张图正贡献最高的 {data["count"]} 个位置', 19)
    label(fig, .033, 1-.858/height, f'CUB 验证集    ·    {Path(data["run"]).name}    ·    {scope}    ·    按图内贡献调节边框不透明度', 11, MUTED)
    w = .95/cols
    for i, entry in enumerate(entries):
        row, col = divmod(i, cols)
        x, top = .025 + (col+.5)*w, 1-(1.20+4.18*row)/height
        with Image.open(cub_root/"images"/entry["file"]) as opened:
            photo = opened.convert("RGB")
        draw_image(fig, [x-w/2+.008, top-3.22/height, w-.016, 3.22/height], entry, photo)
        suffix = f'单元 {entry["unit"]}' if entry["unit"] is not None else str(entry["image_id"])
        label(fig, x, top-3.49/height, f'{species(entry)}   ·   {suffix}', 12.5, INK, "center")
        n = len(entry["top"])
        desc = (f'第 1 格  {entry["top"][0]["share"]:.1%}     /     前 {n} 格合计  {entry["top_share"]:.1%}'
                if n else "没有正贡献位置")
        label(fig, x, top-3.81/height, desc, 10.6, MUTED, "center")
        detail(folder, data, entry, photo)
    cy = .41/height
    label(fig, .033, cy, "弱", 10.4, MUTED)
    fig.add_artist(Rectangle((.054, cy-.15/height), .132, .30/height, fc="#435863", transform=fig.transFigure))
    for j in range(6):
        fig.add_artist(Rectangle((.060+j*.021, cy-.083/height), .012, .166/height, lw=1.7,
                                 ec=CYAN, fc="none", alpha=.25+.15*j, transform=fig.transFigure))
    label(fig, .195, cy, "强", 10.4, MUTED)
    label(fig, .249, cy, "占比按本图所有正向 patch 贡献计算，不含 CLS 和偏置。框表示输出向量对应的网格位置，未遮挡原图。", 10.4, MUTED)
    fig.savefig(folder/"gallery.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cub-root", type=Path, default=Path("data/CUB_200_2011"))
    args = p.parse_args()
    plot(args.folder, args.cub_root)
