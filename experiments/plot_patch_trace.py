"""Render a single unit by its original activation rank, without re-running DINOv2."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from plot_baselines import INK, MUTED, DG, DENSE, label


def plot(folder, rank):
    meta = json.loads((folder / "trace.json").read_text())
    if not 1 <= rank <= len(meta["units"]):
        raise ValueError(f'Rank must be in 1..{len(meta["units"])}')
    row = meta["units"][rank-1]
    grid, side = meta["grid"], meta["patch_size"]
    size = grid * side
    layers = [("rgb", "模型输入", None), ("patch", "输出向量的直接贡献", None),
              ("token_drop", "删除向量后的响应降幅", "token")]
    if "pixel" in row:
        layers.append(("pixel_drop", "遮挡原图后的响应降幅", "pixel"))
    fig = Figure(figsize=(13, 7.1), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .039, .938, f'DG 单元 {row["unit"]}    /    哪个 patch 对它影响最大？', 19)
    label(fig, .04, .872, f'CUB  ·  图像 {meta["image_id"]}    /    {Path(meta["file"]).parent.name}    /    '
          f'{Path(meta["run"]).name}    /    原始排名 {rank}，共保留 {len(meta["units"])} 个单元', 11, MUTED)
    cmap = LinearSegmentedColormap.from_list("signed", ["#00786e", "#f5f6f5", "#ce4c19"])
    width = .94 / len(layers)
    with np.load(folder/"maps.npz") as maps:
        rgb = maps["rgb"]
        for i, (key, title, check) in enumerate(layers):
            x = .04+i*width
            label(fig, x, .784, title, 12)
            ax = fig.add_axes([x, .363, width-.018, .4])
            ax.set_axis_off()
            extent = (0, size, size, 0)
            if key == "rgb":
                ax.imshow(rgb, extent=extent)
            else:
                heat = maps[key][rank-1].reshape(grid, grid)
                scale = max(float(np.abs(heat).max()), 1e-10)
                ax.imshow(rgb.mean(2), extent=extent, cmap="gray", vmin=0, vmax=255)
                ax.imshow(heat, extent=extent, interpolation="nearest", cmap=cmap,
                          vmin=-scale, vmax=scale, alpha=.68+.32*np.sqrt(np.abs(heat)/scale))
            peak = row[check]["max_drop"] if check else row["max_patch"]
            left, top = peak["crop_xyxy"][:2]
            for color, lw in [("white", 3.8), (INK, 1.7)]:
                ax.add_patch(Rectangle((left, top), side, side, fill=False, ec=color, lw=lw))
            ax.set(xlim=(0, size), ylim=(size, 0))
            if key=="rgb":
                text = f'{size} × {size} 像素   /   {grid} × {grid} 网格'
                sub = f'方框对应直接贡献最高的位置'
            else:
                value = peak["drop"] if check else peak["value"]
                text = f'第 {peak["row"]} 行、第 {peak["column"]} 列     {value:+.3f}'
                sub = (f'排名 {peak["original_rank"]} → {peak["rank"]}    ' +
                       ("仍在 Top-k" if peak["retained"] else "退出 Top-k")) if check else "四个查询的有符号贡献之和"
            label(fig, x, .318, text, 11.2, INK)
            label(fig, x, .274, sub, 9.8, MUTED)
    label(fig, .04, .203, f'投影值  {row["preactivation"]:.3f}   =   CLS  {row["cls"]:+.3f}    +    '
          f'全部 patch  {row["patch_sum"]:+.3f}    +    偏置项  ({row["bias"]:+.3f})', 11.8)
    paths = row["max_patch"]["by_query"]
    label(fig, .04, .144, "最高贡献位置的查询分解      " + "        ".join(
          f'Q{i+1}  {v:+.3f}' for i, v in enumerate(paths)) + f'     →     合计  {sum(paths):+.3f}', 11.4)
    label(fig, .04, .064, "橙色为正", 10, DG)
    label(fig, .125, .064, "绿色为负", 10, DENSE)
    label(fig, .21, .064, "各图独立缩放，方框标出最大值。直接贡献分解 Softplus 前的投影值，降幅用干预前后的 Softplus 响应计算。", 9.8, MUTED)
    fig.savefig(folder/f"rank-{rank:03d}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ranks", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    for rank in args.ranks:
        plot(args.folder, rank)
