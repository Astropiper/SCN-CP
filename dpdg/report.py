from .score import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from .cache import rgb
from PIL import Image

Figs = V / "figures"
Figs.mkdir(exist_ok=True)
dslist = ["cub", "aircraft", "cars", "pets", "flowers"]
display = ["CUB", "Aircraft", "Cars", "Pets", "Flowers"]
arms = ["M0", "M1", "M3", "M6"]
labels = ["Dense", "Single DG", "Dual dense", "DP-DG"]
colors = ["#8b96a7", "#4477aa", "#dc8231", "#0a837a"]
encs = ["dinov2-b14", "dinov3-b16"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.dpi": 135,
    }
)


def barplot(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, e in zip(axes, encs):
        for aa, label, c, off in zip(
            ["M1", "M3"],
            ["DP-DG versus single DG", "DP-DG versus dual dense"],
            [colors[1], colors[2]],
            [-0.12, 0.12],
        ):
            rows = [
                next(
                    x
                    for x in data
                    if x["dataset"] == d
                    and x["encoder"] == e
                    and x["head"] == "warm"
                    and x["width"] == 2048
                    and x["reference"] == aa
                    and x["metric"] == "top1"
                )
                for d in dslist
            ]
            mid = np.array([x["mean"] for x in rows])
            lo = [x["low"] for x in rows]
            ax.errorbar(
                mid, np.arange(5) + off, xerr=mid - lo, fmt="o", capsize=3, color=c, label=label
            )
        ax.set_title(e)
        ax.axvline(0, color="#555555", lw=1)
        ax.grid(axis="x", alpha=0.16)
        ax.set(
            yticks=np.arange(5),
            yticklabels=display,
            xlabel="Paired Top-1 difference (pp), 95% t interval",
        )
        ax.legend(fontsize=8)
    axes[0].invert_yaxis()
    fig.savefig(Figs / "paired.png")
    plt.close(fig)


def curves(out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    jj = jobs()
    hist = readcsv(T / "stages.csv")
    for a, label, c in zip(arms, labels, colors):
        y = []
        for w in [512, 1024, 2048, 4096]:
            y.append(
                next(
                    x
                    for x in out
                    if x["batch"] in (0, 4)
                    and x["width"] == w
                    and x["arm"] == a
                    and x["head"] == "warm"
                )
            )
        axs[0].errorbar(
            np.arange(4),
            [x["top1"] for x in y],
            yerr=[x["top1_sd"] for x in y],
            marker="o",
            capsize=3,
            color=c,
            label=label,
        )
        ids = [j.i for j in jj if j.arm == a and j.tag == 0]
        z = np.array([[float(x["accuracy"]) for x in hist if int(x["id"]) == i] for i in ids])
        axs[1].plot(np.arange(1, 12), z.mean(0), ".-", color=c, label=label)
        per = []
        for i in ids:
            stages = read(jj[i - 1].d / "stages.json")
            per.append([np.mean(t["class_accuracy"][:100]) * 100 for t in stages])
        for i, vv in zip(ids, per):
            for t, v in enumerate(vv):
                retention.append(
                    dict(id=i, arm=a, seed=jj[i - 1].s, stage=t + 1, base_100_class_mean=v)
                )
    axs[0].set(
        xticks=range(4),
        xticklabels=["512", "1024", "2048", "4096"],
        xlabel="Width",
        ylabel="Final Top-1 (%)",
        title="CUB  |  10% local selection, mean +/- SD",
    )
    axs[1].set(xlabel="Stage", ylabel="Top-1 (%)", title="CUB  |  Before head continuation")
    for ax in axs:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.16)
    fig.savefig(Figs / "curves.png")
    plt.close(fig)
    write(T / "retention.csv", retention)


retention = []


def visuals():
    table = readcsv(OUT / "cub.csv")
    cmap = LinearSegmentedColormap.from_list(
        "heat", ["#0a36ce", "#00a9ef", "#62d9c2", "#ffe649", "#ed630f", "#d10015"]
    )
    for s in SEEDS:
        z = {a: npz(V / "mechanism" / f"{a}_{s}.npz") for a in ("M1", "M3", "M6")}
        m = z["M6"]
        hits = m["prediction"] == m["truth"]
        # Display first fixed samples in class order, plus first failures for diagnostic comparison.
        picks = np.r_[np.flatnonzero(hits)[:3], np.flatnonzero(~hits)[:3]]
        if not len(picks):
            continue
        for signed in (False, True):
            fig, ax = plt.subplots(
                len(picks), 7, figsize=(15, len(picks) * 2.1), squeeze=False, layout="constrained"
            )
            for col, name in enumerate(
                [
                    "Crop",
                    "Single DG",
                    "Dual dense",
                    "DP-DG local",
                    "DP-DG whole",
                    "DP-DG fused",
                    "Top 10, unit",
                ]
            ):
                ax[0, col].set_title(name, fontsize=11)
            for row, i in enumerate(picks):
                r = table[int(m["image_ids"][i]) - 1]
                image = rgb((ROOT / r["file"]).read_bytes(), 224)
                for a in ax[row]:
                    a.imshow(image)
                    a.set_xticks([])
                    a.set_yticks([])
                ax[row, 0].set_ylabel(
                    "ID %s" % r["image_id"] + ("\ncorrect" if hits[i] else "\nincorrect"),
                    fontsize=9,
                )
                arr = np.stack(
                    [
                        z["M1"]["fused"][i],
                        z["M3"]["fused"][i],
                        m["local"][i],
                        m["whole"][i],
                        m["fused"][i],
                    ]
                )
                scale = max(1e-8, float(np.abs(arr).max() if signed else arr.max()))
                for k, h in enumerate(arr):
                    ax[row, k + 1].imshow(
                        h.reshape(16, 16),
                        extent=(-0.5, 223.5, 223.5, -0.5),
                        interpolation="bilinear",
                        alpha=0.60,
                        cmap="coolwarm" if signed else cmap,
                        vmin=-scale if signed else 0,
                        vmax=scale,
                    )
                single = m["single"][i]
                for k in np.argsort(-single)[:10]:
                    if single[k] > 0:
                        ax[row, -1].add_patch(
                            Rectangle(
                                (14 * (k % 16), 14 * (k // 16)),
                                14,
                                14,
                                fill=False,
                                ec="cyan",
                                lw=1.5,
                            )
                        )
                ax[row, -1].set_xlabel("Unit %d" % m["unit"][i], fontsize=9)
            fig.suptitle(
                (
                    "Signed margin drop, blue negative  /  red positive"
                    if signed
                    else "Positive margin drop, blue low  /  red high"
                )
                + "   |   shared scale within each image   |   seed %d" % s
            )
            fig.savefig(Figs / (("signed_" if signed else "heat_") + str(s) + ".png"))
            plt.close(fig)


def report():
    rows = readcsv(T / "by_seed.csv")
    typed = [
        {
            k: (
                float(v)
                if k not in ["dataset", "encoder", "arm", "protocol", "head"] and v
                else v or None
            )
            for k, v in x.items()
        }
        for x in rows
    ]
    for x in typed:
        for k in ("seed", "batch", "k", "width"):
            x[k] = int(x[k])
    out, diff = summarize(typed)
    from .effects import effects

    effects(typed)
    barplot(diff)
    curves(out)
    visuals()
    report = [
        "# DP-DG 五数据集验证结果",
        "",
        "五个种子等权平均，表中为续训后最终 Top-1 百分比及种子间样本标准差。固定 2048 维，稀疏通路保留 205 个响应。最后两列为 DP-DG 减同条件对照的百分点差值。",
        "",
        "|数据集|编码器|单路稠密|标准 DG|双路稠密|DP-DG|相对标准 DG|相对双路稠密|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    gains = []
    for e in encs:
        for d in dslist:
            four = [
                next(
                    x
                    for x in out
                    if x["dataset"] == d
                    and x["encoder"] == e
                    and x["arm"] == a
                    and x["width"] == 2048
                    and x["head"] == "warm"
                )
                for a in arms
            ]
            gains.append(
                dict(
                    dataset=d,
                    encoder=e,
                    vs_single=four[3]["top1"] - four[1]["top1"],
                    vs_dual=four[3]["top1"] - four[2]["top1"],
                    mutual_change=four[3]["mutual"] - four[2]["mutual"],
                    pair_change=four[3]["pair_err"] - four[2]["pair_err"],
                )
            )
            row = (
                [d, e]
                + ["%.2f ± %.2f" % (x["top1"], x["top1_sd"]) for x in four]
                + ["%+.2f" % gains[-1][n] for n in ["vs_single", "vs_dual"]]
            )
            report.append("|" + "|".join(row) + "|")
    write(T / "gains.csv", gains)
    report.extend(
        ["", "![配对差值](figures/paired.png)", "![学习曲线](figures/curves.png)", "", "## 四个扩展任务", ""]
    )
    for e in encs:
        ext = [x for x in gains if x["dataset"] != "cub" and x["encoder"] == e]
        for title, key in [("标准 DG", "vs_single"), ("双路稠密", "vs_dual")]:
            report.append(
                "- %s 相对%s平均 %+.3f 个百分点，%d/4 个任务提高。"
                % (e, title, np.mean([x[key] for x in ext]), sum(x[key] > 0 for x in ext))
            )
    report += [
        "",
        "## 解释范围",
        "",
        "CUB 参与过模型选择。编码器比较同时改变预训练、输入尺寸及实现。固定 K 只能控制入选个数，宽度也会改变投影与读出参数。汽车和花卉的去重结果见 clean_top1。实际互混率与二选一错误率单列。没有按测试表现删种子。",
        "",
        "[主比较](tables/primary.csv) · [编码器、宽度与回放差值](tables/effects.csv) · [全部统计](tables/summary.csv) · [逐种子](tables/by_seed.csv) · [配对差](tables/paired.csv) · [模式分离](tables/geometry.csv) · [分支互补](tables/branch.csv) · [定位](tables/location.csv) · [遮挡](tables/occlusion.csv) · [复核](tables/audit.csv)",
        "",
        "图像按类别固定各抽一张，遮挡替换的是冻结特征。示例取按类别顺序前 3 张正确及前 3 张错误图像。各模型使用相同真实类别和共同竞争类别。",
        "",
        "![示例](figures/heat_3101.png)",
    ]
    (V / "REPORT.md").write_text("\n".join(report), encoding="utf8")
    atomic(
        V / "FINISHED.json",
        dict(
            time=time.ctime(),
            rows=len(typed),
            conditions=len(out),
            checks={f.name: digest(f) for f in T.glob("*.csv")},
        ),
    )


if __name__ == "__main__":
    report()
