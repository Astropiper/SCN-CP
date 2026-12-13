# SCN-CP

SCN-CP 用 DG 竞争稀疏编码研究鸟种级模式分离，并通过冻结编码器的特征回放做类增量学习。项目约定见 [AGENTS.md](AGENTS.md)，完整研究设计见 [DESIGN.md](DESIGN.md)。

**当前研究重点（2026-12-13）**　[无 CLS 的主实验](#无-cls-的主实验)让下游从冻结的 DINOv2 空间 patch 中汇聚证据。增量训练以标准 DG 的固定轮数、1:1 回放作为学习流程对照。[改进实验](#在历史最佳增量模型上追加训练)同时保留每种架构中已有的最佳方案作直接对照。

## 安装与数据

在已激活的 Python 3.10 或更新版本的环境中安装：

```bash
python -m pip install -e .
```

从官方页面下载并解压 CUB-200-2011。将 `--cub-root` 指向含 `images/`、`images.txt`、`image_class_labels.txt`、`train_test_split.txt` 和 `classes.txt` 的目录。CUB 原图限非商业研究与教育用途。 [CUB 官方下载](https://www.vision.caltech.edu/datasets/cub_200_2011/)

## 编码一次，复用缓存

```bash
python -m scn_cp cache \
  --cub-root data/CUB_200_2011 \
  --cache artifacts/cub-dinov2-b14 \
  --device auto
```

首次运行会用 PyTorch Hub 获取固定版本的 DINOv2 代码和官方 ViT-B/14 权重。离线环境可传 `--dinov2-repo` 和 `--weights`，分别指向本地 DINOv2 checkout 和 ViT-B/14 权重文件。输出按图像 ID 保存 FP16 的 `[CLS]` 和 patch tokens，完整 CUB 缓存约 4.34 GiB。现有缓存目录受到覆盖保护。 [DINOv2 官方仓库](https://github.com/facebookresearch/dinov2)

## 无 CLS 的主实验

使用 `--descriptor-source patch-only --pair-feature patch-mean`。分类器只读四个查询从空间 patch 聚合出的描述符，原 CLS 槽置零。评估种对由验证集的冻结 patch 均值特征确定。复用已有特征缓存及张量布局。普通增量 DG 对照使用 100 个基础类，此后每阶段新增 10 类，每阶段固定 10 轮。当前训练图逐轮打乱，增量批次从预算内回放抽取等量旧图，使用已见类交叉熵。

单独复现普通增量 DG 对照时，可运行以下命令并用 `--seed 73` 重复一遍。

```bash
OMP_NUM_THREADS=4 python -m scn_cp train --device cpu --seed 42 \
  --cache artifacts/cub-dinov2-b14 --output runs/patch-dg-replay-42 \
  --descriptor-source patch-only --pair-feature patch-mean --dg --replay \
  --epochs 10 --no-adaptive-sampling --no-adaptive-stopping
```

全组复现使用新的输出目录。

```bash
export OMP_NUM_THREADS=4
root=runs/patch-study
python experiments/run_baselines.py --patch-only --device cpu --output "$root/baselines"
python experiments/run_pairs.py --patch-only --output "$root/pairs"
export OMP_NUM_THREADS=3
python experiments/summarize_pairs.py "$root/pairs" --baseline "$root/baselines"
python experiments/refit_heads.py --patch-only --baseline "$root/baselines" --paired "$root/pairs" --output "$root/heads"
python experiments/summarize_heads.py "$root/heads"
python experiments/verify_heads.py "$root/heads"
python experiments/run_baselines.py --patch-only --replay-only --device cpu --output "$root/replay-3threads"
python experiments/run_population.py --patch-only --device cpu --output "$root/population"
python experiments/summarize_population.py "$root/population" --patch-only --baseline "$root/replay-3threads"
python experiments/plot_population.py "$root/population"
```

区别训练和临界梯度使用各进程 3 个 CPU 线程，并用同线程数重跑普通回放参照。临界梯度两折分别选择和评价种对，训练阶段仅使用当前图及限额回放。

```bash
python experiments/run_boundary.py --patch-only --output "$root/gradient"
for seed in 42 73; do
  python experiments/run_boundary.py --patch-only --output "$root/gradient" --seed "$seed"
  python experiments/evaluate_boundary.py "$root/gradient" --seed "$seed"
  python experiments/verify_boundary.py "$root/gradient" --seed "$seed" --baseline "$root/replay-3threads"
done
python experiments/summarize_boundary.py "$root/gradient"
python experiments/plot_boundary.py "$root/gradient"
```

## 在历史最佳增量模型上追加训练

比较范围为 CUB 200 类、仅用 patch、100 个基础类加十个增量阶段、每阶段固定 10 轮、限额回放。在 42、73 上用最终测试 Top-1 找到历史最高的 DG 和稠密方案，分别为每阶段 A 配对和 G 配对，均在末阶段均衡续训分类头 20 轮。另用 401、509 复核。A 固定共享头，随机抽取三张竞争图做二分类。G 选最近三张，用全类交叉熵更新投影和头。

从项目根目录运行。需要 `artifacts/cub-dinov2-b14` 和[无 CLS 主实验](#无-cls-的主实验)中 `runs/patch-only-20261212` 下的 `pairs/smoke/cache`、两个原种子的 `pairs` 与 `heads` 检查点。如需重建，请将主实验的 `root` 设为这一目录。脚本要求新的输出目录。

```bash
bash experiments/run_stacked.sh runs/stacked-repeat
```

脚本先在小缓存核对 DG 开关与回放开关的四种组合。主训练用 4 个 CPU 线程，末阶段追加实验用 3 个线程，与历史记录一致。各分支均从相应阶段训练完成的检查点独立出发。实际比较时，5、10、20、40 轮分别使用同一打乱顺序的相应前缀。

- `clean` 和 `noise` 保存主训练。原种子的干净对照直接复用历史文件。加噪只作用于常规训练输入，标准差为每图 patch RMS 的 5%。新增种子的加噪复核固定为稠密 G 的 5 和 20 轮。
- `heads` 中的 `head5.pt`、`head20.pt` 等是只续训共享头的完整模型。`errors`、`margin`、`random_correct` 分别对应仅错图、错图加低分差判对图、等量同类随机判对图对照。各组先更新投影和头 5 步，再恢复分组前的分类头、冻结编码、均衡续训 20 轮。无可用分组时跳过前 5 步。`short` 对三组做相同处理，仅续训 5 轮。
- `prototypes` 直接使用每类回放图的平均激活方向，或将其与已训练的分类方向等权相加后做 L2 归一化。推理仍用单个 200 类余弦头。
- `summary.json` 的 `by_seed` 给出逐种子分数、差值、训练步数和样本张次，`cohorts` 分开汇总原种子、新种子及全部种子。默认差值为候选减去各自无噪声的 `head20`，带 `_vs_` 的键按两侧名称相减。`verified.json` 复算逐图预测及 25 对物种的测试指标。

[实验记录](DESIGN.md#2026-12-13-在历史最佳增量模型上追加训练) · [四种子对比图](runs/stacked-20261213/comparison.png) · [原种子对比图](runs/stacked-20261213/original-seeds.png) · [汇总与预算](runs/stacked-20261213/summary.json)

## 常规训练中的 DG 低频激活惩罚

`--rare-activation-start-epoch 8` 从每个类增量阶段第 8 轮起，在已见类交叉熵上增加低频激活惩罚。每轮开始，用当期训练图和限额内的旧类回放各统计一次 Top-205，计算同种支持率时排除当前图。只惩罚当前批中实际入选且支持率低于阈值的 DG 单元。低频权重随支持率线性下降，随同种参考图数量增加。阈值默认为 `--rare-activation-threshold 0.20`，附加损失系数默认为 `--rare-activation-weight 0.15`。

为将每阶段的 10 轮预算按约 4/3 扩充并平分，下面使用 14 轮，前 7 轮做普通训练，后 7 轮加惩罚。优化器和训练参数贯穿 14 轮，回放批次仍为 1:1。`metrics.json` 每阶段记录启用轮次、逐轮未加权惩罚和额外统计用的当前图与回放图张次。统计只做前向。

```bash
export OMP_NUM_THREADS=4
root=runs/rare-activation-study
for seed in 42 73; do
  for mode in ce14 rare14; do
    extra=()
    if [ "$mode" = rare14 ]; then
      extra=(--rare-activation-start-epoch 8 --rare-activation-threshold 0.20 --rare-activation-weight 0.15)
    fi
    python -m scn_cp train --device cpu --seed "$seed" \
      --cache artifacts/cub-dinov2-b14 --output "$root/seed-$seed/$mode" \
      --descriptor-source patch-only --pair-feature patch-mean --dg --replay \
      --epochs 14 --no-adaptive-sampling --no-adaptive-stopping "${extra[@]}"
  done
done
for mode in ce14 rare14; do
  python experiments/compare_baseline.py --baseline runs/patch-only-20261212/baselines \
    --reference replay-dg --candidate "$root/seed-{seed}/$mode" --output "$root/$mode-vs-ce10"
done
```

[实验记录与等轮数对照](DESIGN.md#2026-12-12-常规训练中的-dg-低频激活惩罚) · [14 轮配对图](runs/rare-activation-20261212/rare14-vs-ce14/comparison.png) · [14 轮逐种子差值](runs/rare-activation-20261212/rare14-vs-ce14/comparison.json)

## 约束错图分组训练

本轮只用全分类器交叉熵，更新投影和已见类分类头。分别从基础 100 类和最终 200 类的原模型出发。训练入口的可选参数 `--save-base` 在第一阶段额外保存仅含已见类权重的 `base.pt`，不会改变后续训练。旧种子 42、73 复用[上一轮分组训练](#按错图的激活相似度分组训练)的原始检查点，另跑 101、137、211、307。以下命令在项目根目录执行，使用新输出目录。

```bash
export OMP_NUM_THREADS=4
out=runs/constrained-study
python experiments/run_constrained.py "$out"
for seed in 101 137 211 307; do
  python -m scn_cp train --device cpu --seed "$seed" --save-base \
    --cache artifacts/cub-dinov2-b14 --output "$out/sources/seed-$seed/rare14" \
    --descriptor-source patch-only --pair-feature patch-mean --dg --replay \
    --epochs 14 --no-adaptive-sampling --no-adaptive-stopping \
    --rare-activation-start-epoch 8 --rare-activation-threshold 0.20 --rare-activation-weight 0.15
done
python experiments/run_constrained.py "$out" --seeds 42 73 101 137 211 307
python experiments/run_constrained.py "$out" --long-base
python experiments/run_constrained.py "$out" --long-base --seeds 42 73 101 137 211 307
python experiments/control_margin.py "$out"
python experiments/verify_constrained.py "$out"
python experiments/verify_constrained.py "$out/long-base"
python experiments/summarize_constrained.py "$out"
```

不带 `--seeds` 的两次运行分别检查 5 步、20 步的小缓存。若另行复现旧种子，带 `--seeds` 的命令加 `--previous` 指向上一轮输出，保留其 `run.json` 记录的来源目录。末阶段旧类只读限额内回放。对每个将 A 判成 B 的样本，取 B 类中激活余弦严格大于 0.50 的至多 3 张近邻。三项开关的全部八种组合见 [scn_cp/constrained.py](scn_cp/constrained.py)。

- `reference` 加入一张最相似且判对的同种图，排除自身，与原图平分 A 侧的半数权重。找不到参考时，原图独占 A 侧。
- `balanced` 合并同一物种对的两个方向，按物种对等权，每对每步轮换至多 2 张主样本。
- `margin` 在错图之外加入第一、二名分数差不超过 2 的判对图，令 B 为次高类。余弦头的缩放为 16，对应余弦差不超过 0.125。

`errors` 只用错图，`all` 同时启用三项。`random` 在三项基础上对 B 类随机抽同样多的图，`margin_only` 保留参考和均衡，只用低分差判对图触发分组。`control_margin.py` 固定错图和 B 侧全部成员，把 `margin` 的判对图换成同类随机判对图，独立抽取五次。每步汇总全部入选组，按训练图合并重复权重，实际张次和去重前向数分别记录为 `draws` 和 `forwards`。无组时跳过更新。

各目录的 `run.json` 记录来源、类序、训练池、组员和每步权重。组中 `a`、`b` 是分类头列号，通过 `class_order` 转回物种编号。成员索引对应训练池行号。`metrics.json` 保存验证和测试结果，`crosscheck.json` 复算测试预测，`pair-errors.json` 列出固定 25 对的测试样本数和各分支二选一错误率，`probe.json` 记录交换投影或分类头后的表现。`summary.json` 按种子、原有种子和新种子汇总，差值均为前者减后者。

[实验记录](DESIGN.md#2026-12-12-约束错图分组训练) · [末阶段对比](runs/constrained-groups-20261212/comparison.png) · [基础阶段对比](runs/constrained-groups-20261212/base-comparison.png) · [逐种子差值](runs/constrained-groups-20261212/summary.json)

## 按错图的激活相似度分组训练

以下脚本复用 200 类训练完成后的检查点。先用 8 类小缓存检查 DG 和回放的四种组合，再分别从 10 轮普通 DG、10 轮稠密、14 轮普通 DG 和 14 轮低频惩罚 DG 出发。传入自己复现的目录时，`--baseline` 指向上文的 `baselines`，`--rare` 指向包含 `seed-*/ce14` 和 `seed-*/rare14` 的目录。输出使用新目录。

```bash
export OMP_NUM_THREADS=4
out=runs/error-groups-study
python experiments/run_error_groups.py --output "$out" --cutoff 0.50 \
  --baseline runs/patch-only-20261212/baselines --rare runs/rare-activation-20261212
python experiments/audit_base_errors.py "$out"
for seed in 42 73; do
  python experiments/audit_base_errors.py "$out" --seed "$seed"
done
python experiments/summarize_error_groups.py "$out" --verify
```

200 类分组只读末阶段的 1,000 条回放。每张仍将 A 判为 B 的图配 B 类中归一化激活余弦严格大于阈值的至多 3 张近邻，没有近邻就跳过。随机对照保留同一错图、误判物种与组大小，在 B 类全部可用训练图中无放回抽样。每组两侧各占一半权重，固定 5 轮，每轮每组一次，每批至多 8 组。AdamW 学习率 0.00015，投影权重衰减 0.01，分类头不衰减。

| 结果名 | 分组更新 | 是否均衡续训全分类头 |
| --- | --- | --- |
| `source` | 原检查点 | 否 |
| `head-direct` | 近邻组，全类交叉熵，只更新头 | 否 |
| `full-direct` / `random-direct` | 近邻组 / 随机组，全类交叉熵，更新投影和头 | 否 |
| `unchanged` | 不做分组更新 | 是 |
| `full` | 用 `full-direct` 的投影，恢复分组前的头 | 是 |
| `binary` / `random` | 近邻组 / 随机组，更新投影与独立的种对二分类头，随后丢弃二分类头 | 是 |

二分类头由原头对应的两个权重向量复制初始化，同一物种对两个方向共享。均衡续训时冻结所有编码参数，各分支从同一来源的原头出发，按相同顺序用每类 5 张回放训练 20 轮、640 步。所有预测都用全类头。每个目录的 `run.json` 记录来源指纹、回放行号、组员、相似度和预算，`metrics.json` 同时报告验证集固定种对和训练错图涉及种对的测试表现。`summary.json` 中 `rare14_vs_ce14/source` 给出常规训练的等轮数对照。

`audit_base_errors.py` 不带种子时在小缓存检查四种组合。指定种子时，独立重建最初 100 类的三组 DG 模型，核对逐轮损失并统计可组数。对低频惩罚模型再跑上表各分支，训练池改为当期全部基础训练图，全分类头只保留已见的 100 行。每次续训头用 20 轮、1,500 步。输出在 `seed-*/base-rare14/`。这次诊断到基础阶段即止，不会修改 200 类模型。汇总命令的 `--verify` 选项从原缓存独立复算 200 类结果。

[结果与限制](DESIGN.md#2026-12-12-错图与误判物种近邻的分组训练) · [对比图](runs/error-groups-controls-20261212/comparison.png) · [逐种子差值](runs/error-groups-controls-20261212/summary.json)

## 冻结 patch 特征加噪

`--patch-noise-std 0.05` 在常规训练前向中，为当前样本和回放样本的空间 patch 特征加入逐坐标独立的零均值高斯噪声。标准差为该图原始 patch 特征 RMS 的 5%，每次取样重新生成。缓存与回放保存干净特征，验证和测试也使用干净特征。参数默认是 0。

以下命令复现 200 类增量 DG 的两种子配对实验。对照使用 CPU、4 线程的 [普通 patch-only 基线](runs/patch-only-20261212/baselines/)。重建对照时可用 `OMP_NUM_THREADS=4 python experiments/run_baselines.py --patch-only --device cpu --output runs/patch-noise-controls`，并将比较命令的 `--baseline` 指向该目录。

```bash
export OMP_NUM_THREADS=4
root=runs/patch-noise-study
for seed in 42 73; do
  python -m scn_cp train --device cpu --seed "$seed" \
    --cache artifacts/cub-dinov2-b14 --output "$root/seed-$seed/patch-noise" \
    --descriptor-source patch-only --pair-feature patch-mean --dg --replay \
    --epochs 10 --no-adaptive-sampling --no-adaptive-stopping --patch-noise-std 0.05
done
python experiments/compare_baseline.py --baseline runs/patch-only-20261212/baselines \
  --reference replay-dg --candidate "$root/seed-{seed}/patch-noise" --output "$root/comparison"
```

[结果与逐种子差值](DESIGN.md#2026-12-12-冻结-patch-特征加噪)

## 四组等参数基线

本节命令复现历史的 CLS 加 patch 实验。[当前无 CLS 入口](#无-cls-的主实验)

**基础参照采用常规监督学习，所有 200 类共同训练，无 DG、无回放。** 每轮打乱全部训练图，每张图使用一次。为分清 DG 的作用和训练方式的影响，每种训练方式都配一组同宽 DG，使用相同局部聚合和余弦头。默认每个模型有 1,822,592 个可训练参数，读出分别保留 2048 和 205 个单元。

| 要回答的问题 | 稠密对照 | 加入 DG |
| --- | --- | --- |
| 所有训练类同时可见时，DG 有帮助吗？ | `joint-dense` | `joint-dg` |
| 增量学习中，同样的回放预算下 DG 能改善识别吗？ | `replay-dense` | `replay-dg` |

同一行比较 DG 的作用。同一列的差距反映从常规监督学习切换到有回放增量学习的整体变化，不能单独归因于回放。详见 [实验记录](DESIGN.md#等参数基线与实验记录)。

```bash
python experiments/run_baselines.py --output runs/baseline-study --device cpu
```

脚本先在 8 类小缓存验证全部四组，再按种子 42、73 各训练四组。可加 `--smoke-only` 仅做小缓存检查，或用 `--seeds 42 73 101` 指定不同种子。配置相同的完整运行可复用。更换缓存、设备或训练配置时使用新目录。只跑基础参照时，在 `python -m scn_cp train` 命令中使用 `--base-classes 200 --no-dg --no-replay --no-adaptive-sampling --no-adaptive-stopping --epochs 10`。

- 运行结束自动生成 `comparison.png`（四组均值和逐种子 DG 差值）、`stages.png`（增量阶段整体、旧类与新类曲线）和 `summary.json`（逐种子得分、配对差值、训练步数、样本抽取量和回放字节）。比例按 0–1 保存，图中差值换算为百分点。联合训练的新旧类、阶段平均和遗忘量在横向汇总中留空。
- 每次训练的 `run.json` 记录实际可训练参数、划分中图像 ID 与标签的 SHA-256、类别顺序及检查点来源。仅重新汇总和绘图可用 `python experiments/summarize_baselines.py runs/baseline-study`。
- 后续实验使用与基线相同的种子目录。下例用回放组演示如何检查配对并生成 `comparison.json` 和 `comparison.png`。替换 `--candidate` 即可比较新实验，保留路径中的 `{seed}`。对照脚本要求相同的参数量、编码器、数据划分、阶段、设备、PyTorch 版本、优化器及易混名单，并列出发生变化的训练参数。多项同时改变时，差值只能解释为组合效果。早期缺少划分指纹的运行需重新训练才能通过检查。

```bash
python experiments/compare_baseline.py --baseline runs/baseline-study --reference replay-dense \
  --candidate 'runs/baseline-study/seed-{seed}/replay-dg' --output runs/replay-dg-comparison
```

## 临界单元梯度实验

这组实验在基础 100 类训练后分支。临界 DG 给第 206–410 名响应传递系数 0.25 的替代梯度，随机 DG 从落选单元中抽取同样数量。两者都保持原来的 Top-205 前向。训练脚本只读取当前训练类与限额回放，评估脚本从各阶段的权重重新前向。默认训练入口不变。

在项目根目录、装有 PyTorch 2.11.0 的环境中运行，使用新的输出目录。以下命令按种子串行复现，原实验在同一台机器上同时运行两个独立的 CPU 进程，各 4 线程。

```bash
export OMP_NUM_THREADS=4
OUT=runs/dg-gradient-study
python -m unittest discover -s tests
python experiments/run_boundary.py --output "$OUT"
for seed in 42 73; do
  python experiments/run_boundary.py --output "$OUT" --seed "$seed"
  python experiments/evaluate_boundary.py "$OUT" --seed "$seed"
  python experiments/verify_boundary.py "$OUT" --seed "$seed" \
    --baseline runs/baselines-20261211 --refit runs/frozen-heads-20261211
done
python experiments/summarize_boundary.py "$OUT"
python experiments/plot_boundary.py "$OUT"
```

省略种子的第一条训练命令只用 8 类小缓存，先检查有无回放和 DG 的组合。正式运行的 `seed-*/run.json` 记录缓存、划分、类序和优化配置，`folds.json` 保存每折的选对与评分行号。每个分支的 `training.json` 记录训练预算、批次与回放指纹，`evaluation.json` 保存分层原型、逐种对、逐阶段与重训头结果。复核命令的两个历史目录参数用于检查基线权重逐张量一致性。缺少历史检查点时可省略这两个参数，仍会独立复算各分支指标。

开发种子只用验证集两折交叉评估。汇总中的 `pass_gate` 由[预设规则](DESIGN.md#固定预算与判定规则)决定。本轮未通过，未启动新种子或官方测试评估。

[原始运行](runs/dg-gradient-20261212/) · [关键对照](runs/dg-gradient-20261212/comparison.png) · [阶段与分层读出](runs/dg-gradient-20261212/diagnostics.png) · [配对差值与判定](runs/dg-gradient-20261212/summary.json)

## 只用 CLS 的联合训练基线

Baseline 0 用冻结的 768 维 CLS 直接训练带偏置的线性层。Baseline 1 用 768 → 1881 → 200 的两层 MLP，中间使用 ReLU。二者均使用普通交叉熵，不使用局部聚合、余弦分类头、DG 或回放。MLP 宽度按原稠密模型的参数量就近选择。

从项目根目录运行，使用新输出目录。下例引用上节已复现的 CPU 联合训练结果。省略 `--baseline` 时读取原实验 `runs/baselines-20261211`。

```bash
python experiments/run_cls.py --baseline runs/baseline-study --output runs/cls-study
python experiments/summarize_cls.py runs/cls-study
```

第一条命令先做 8 类小缓存检查（可加 `--smoke-only`），然后按种子 42、73 各训练两个分类器并重载检查点。第二条命令从 `records.json` 生成四组对比图和配对差值。每个种子共用验证集选出的 25 对易混种，指标和差值按 0–1 比例保存。线性层参数量较少，因此这里单独汇总，保留原四组等参数实验。

[对比图](runs/cls-20261211/comparison.png) · [逐种子结果](runs/cls-20261211/summary.json)

## 同架构 CLS 消融

保留原 640 维描述符、2048 维投影和余弦头，在 LayerNorm 前改变输入。`--descriptor-source cls-only` 将四个局部描述符置零，`patch-only` 将 CLS 描述符置零，`patch-mean` 用同一张图的平均 patch 描述符代替 CLS。默认 `full` 保留 CLS 与四个局部描述符。四组使用相同的缓存、投影宽度与回放计费。

```bash
python experiments/run_cls_ablation.py --output runs/cls-ablation-study
python experiments/summarize_cls_ablation.py --output runs/cls-ablation-study
```

第一条命令先用 8 类小缓存检查三种消融，覆盖稠密、DG 各自有无回放的组合。可用 `--smoke-only` 只运行检查。正式训练用 CPU 和种子 42、73，对联合训练与类增量回放分别配对。完整输入检查点默认复用 `runs/baselines-20261211`，可用 `--baseline` 指向同配置的基线。第二条命令重载检查点并复算测试指标。固定完整模型时，再比较 CLS 描述符置零、替换为训练集 CLS 均值、跨测试图打乱 CLS 三种干预。`summary.json` 保存逐种子差值、训练更新量、回放容量和固定模型的正确性变化。

[实验记录](DESIGN.md#2026-12-12-同架构消融-dinov2-cls) · [比较图](runs/cls-ablation-20261212/comparison.png) · [逐种子结果](runs/cls-ablation-20261212/summary.json)

## 固定投影宽度的稀疏度消融

固定 2048 维投影，按 5%、10%、20%、40%、60%、100% 分别保留 102、205、410、819、1229、2048 个单元。复用 `runs/baselines-20261211` 中的 10% DG 和全激活稠密组，其余四档分别从头训练。若使用上文复现的基线，前两条命令另加 `--baseline runs/baseline-study`。

```bash
python experiments/run_sparsity.py --output runs/sparsity-study
python experiments/summarize_sparsity.py --output runs/sparsity-study
python experiments/plot_sparsity.py runs/sparsity-study
```

第一条先做 8 类小缓存检查，可加 `--smoke-only`。正式训练采用 CPU、种子 42 和 73，新运行的 `metrics.json` 仅含验证集结果。第二条重载六档共 12 个检查点，逐图检查激活数，先写出验证集选档文件 `selection.json`，再计算测试集指标。主指标为两种子平均二选一错误率，另列 Top-1 等指标的最优档，保留并列项。各档的逐种对数据在 `evaluation/` 下。`summary.json` 中 `differences_from_percent` 表示各档减去 10% 或 100% 参照，比例差乘 100 后为百分点。

[稀疏度对比图](runs/sparsity-20261211/comparison.png) · [验证集选档](runs/sparsity-20261211/selection.json) · [逐种子差值](runs/sparsity-20261211/summary.json)

## 联合训练容量缩放

固定 4 个局部查询与 640 维输入，将稠密和 DG 的投影宽度设为 64、128、256、512、1024、2048。DG 每张图保留最接近 10% 的整数个单元。每档用可训练参数量最接近的 CLS MLP 做对照，另画同一条 CLS 线性参照线。默认复用 `runs/baselines-20261211`、`runs/cls-20261211` 的 2048 档和线性分类器。

```bash
python experiments/run_capacity.py --output runs/capacity-study
python experiments/summarize_capacity.py --output runs/capacity-study
python experiments/plot_capacity.py runs/capacity-study
```

若用上两节新训练的结果，前两条命令加 `--baseline runs/baseline-study`，第二条另加 `--cls runs/cls-study`。第一条先用 8 类小缓存检查 64 维 DG、稠密各自有无回放以及小型 MLP，可加 `--smoke-only`。正式训练按种子 42、73 分两个 CPU 进程，补跑五档共 30 次。使用新输出目录，已完成的同配置运行可复用。第二条重载全部 38 个检查点，核对划分、易混种对和训练预算，在测试集复算五项指标。第三条从汇总文件绘制对比图。

[`summary.json`](runs/capacity-20261211/summary.json) 的 `records` 保存逐种子指标。`widths` 按宽度记录参数量、均值、组间差值 `contrasts` 和各组相对自身 2048 档的差值 `vs_2048`。四项比例乘以 100 得到百分数，差值换算为百分点。余弦间隔保留原值。[对比图](runs/capacity-20261211/comparison.png)

## 冻结 DG 后训练 200 类分类头

用已经完成 11 阶段训练的模型，固定局部聚合、归一化、投影和竞争规则。保留原头作参照，分别从原权重继续训练、从相同随机初值重训余弦分类头。只用末阶段更新后的 1,000 条回放，每个物种 5 张，训练 20 轮。分类头训练发生在最后一个增量阶段之后。

从根目录运行以下命令。需要已有的 CPU 有回放基线和下节 A、B、C、D、G 的完整检查点。可通过 `--baseline` 和 `--paired` 指定来源目录。请使用新的输出目录。

```bash
python experiments/refit_heads.py --output runs/frozen-head-study
python experiments/summarize_heads.py runs/frozen-head-study
python experiments/verify_heads.py runs/frozen-head-study
```

第一条命令先在 8 类小缓存检查稠密、DG 各自开关回放的四种组合，可加 `--smoke-only`。每个来源目录生成两个包含完整模型的检查点，`warm.pt` 为继续训练，`fresh.pt` 为随机重训。`run.json` 记录来源、回放数量和批次顺序指纹，`metrics.json` 含两条训练曲线及三种分类头的逐种对结果。汇总脚本检查同种子样本顺序及随机初始化，复核脚本重新读取全部测试图的缓存特征，逐项检查冻结参数和预测指标。

[实验记录](DESIGN.md#等参数基线与实验记录) · [分类头对照图](runs/frozen-heads-20261211/comparison.png) · [逐种子差值](runs/frozen-heads-20261211/summary.json)

## 错分图片配对与共享二分类器

这组实验在每阶段的普通训练结束后，对具体的错图和竞争类别做第二轮训练。使用 `--pair-refinement A` 到 `--pair-refinement G` 选择方案。不传该选项时默认关闭。它与原有的 `--discrimination` 共用第二阶段的位置，两者不能同时启用。

| 组别 | 从误判类别 B 抽取 | 更新范围 | 区分训练损失 |
| --- | --- | --- | --- |
| A | 随机 3 张 | 投影层 | A/B 二分类 |
| B | 随机 3 张 | 投影层、分类头 | A/B 二分类 |
| C | 最近 1 张 | 投影层、分类头 | A/B 二分类 |
| D | 最近 3 张 | 投影层、分类头 | A/B 二分类 |
| E | 最近 3 张 | 投影层、分类头 | A/B 二分类 + 全部已见类交叉熵 |
| F | 最近 3 张 | 分类头 | A/B 二分类 + 全部已见类交叉熵 |
| G | 最近 3 张 | 投影层、分类头 | 全部已见类交叉熵 |

**怎样选图。** 每个阶段单独记录常规训练每批更新前的误判。阶段末在当前训练图和预算内回放上重算，补入当前错误。每张图只保留曾错判或仍错判的竞争类中分差 `s_A − s_B` 最小的一个。跳过没有可用图片的竞争类。按分差升序选前 64 张，包含仍未改正的错图及已改正但分差较小的历史错图。每个错图按归一化编码的余弦相似度在 B 内找邻居，或在 B 内无放回随机抽取。稀疏组使用 205 个入选单元的幅值，稠密组使用全部 2048 维。配对名单在每次区分训练开始时固定。

**怎样更新。** 从共享分类头中读取 A、B 两列做二分类。对每个损失，A 图占一半权重，B 图的平均损失占另一半。E 和 F 直接相加两项损失。每批 8 组，每轮 64 组，固定 5 轮。错图不足时打乱后循环取样，完全没有可用配对时跳过。若 B 图不足 k 张，仅有效图片参与均值。投影和分类头以外的参数保持固定。每阶段重建区分训练的 AdamW，学习率 0.00015，投影权重衰减 0.01，分类头无衰减。推理只需单张图片，直接在全部已见类中分类。

**复现。** 在包含 PyTorch 的项目环境中，从项目根目录运行。第一条实验命令会先检查 8 类小缓存的 DG、稠密和有无回放组合，再跑两个种子、两种编码、七种配对方案。使用 `--smoke-only` 可只做检查，`--variants D E` 可选跑部分组。完整汇总需要所有七组。默认引用已完成的 CPU 基线 `runs/baselines-20261211`，也可以先按上节复现基线，再给后两个分析脚本传入相应的 `--baseline`。

```bash
python -m unittest discover -s tests -v
python experiments/run_pairs.py --output runs/pair-study
python experiments/summarize_pairs.py runs/pair-study
python experiments/audit_pair_updates.py runs/pair-study
python experiments/plot_pairs.py runs/pair-study
```

- `run.json` 记录训练和配对设置。各阶段 `metrics.json` 中的 `pair_refinement.events` 保存图片来源、真实及竞争物种、余弦相似度、更新前后分差与抽取次数。非负行号指当前类缓存行，负数 r 指该阶段开始时回放中的第 `−1−r` 行。
- `summary.json` 保存逐种子差值、训练预算、逐种对结果、预测去向和检查点复算。比例以 0–1 保存。主比较连续训练 11 个阶段，各阶段更新后的权重进入下一阶段。不同模型在后续阶段可能选择不同的错图。
- `validation-controls/` 单独验证每阶段从相同普通训练权重出发的即时变化，固定错图及对手类。同一种抽样方式共用竞争图片。另含 E 组改用随机配对或冻结分类头的对照。每次评估后丢弃分支，并核对普通训练最终权重与基线逐项相同。

[本轮实验记录](DESIGN.md#等参数基线与实验记录) · [七组结果](runs/pair-refinement-20261211/comparison.png) · [逐阶段结果](runs/pair-refinement-20261211/stages.png) · [按新旧类分解](runs/pair-refinement-20261211/pair_breakdown.png) · [固定错图对照](runs/pair-refinement-20261211/validation-controls/comparison.png)

## 追踪 DG 单元和分类依据

### 直接追踪前十个正贡献位置

只使用缓存中的 DINOv2 向量和训练好的模型，读取原图用于画框。第一行追踪预测类别分数，第二行单独追踪激活最强的 DG 单元。两者都不遮挡原图、不删除向量、不重新运行编码器。

```bash
python experiments/trace_direct.py --output runs/direct-class --count 10
python experiments/trace_direct.py --output runs/direct-unit --count 10 --unit-rank 1
```

默认使用种子 42 的 `replay-dg` 和与遮挡实验相同的六张验证图。可通过 `--run` 和 `--ids` 指定模型和相应验证集图像。输出 `gallery.png`、逐图编号与分数表 `*-detail.png`、坐标及占比 `direct.json` 和每张图的 NPZ 矩阵。矩阵 `unit_query_patch` 保存逐单元、逐查询、逐位置的投影贡献，`class_unit_patch` 保存逐单元、逐位置的预测类别分数贡献。网格行、列和 `--unit-rank` 从 1 开始，单元与 patch ID 从 0 开始。

每张图按全部正贡献 patch 的总和计算占比。边框不透明度为 0.25 + 0.75 × √(本格正贡献 / 本图最大正贡献)，便于看清低分位置。各图独立缩放，详细数值见单图右侧。若正贡献位置不足指定个数，只画实际正贡献位置。[分类总览](runs/direct-top10-20261211/class/gallery.png) · [最强单元总览](runs/direct-top10-20261211/unit/gallery.png)

### 删除向量和遮挡原图

使用已有的连续 DG 检查点做推理，不更新模型。默认使用 `runs/baselines-20261211/seed-42/replay-dg`。换模型时传 `--run`，换图片时使用 CUB 的图像 ID。原图遮挡需要本地 DINOv2 代码和权重，可用 `--dinov2-repo`、`--weights` 指定。

```bash
python experiments/trace_classes.py --ids 2857 6175 861 502 900 4203 --output runs/class-trace
python experiments/trace_patches.py --image-id 2857 --output runs/unit-trace --pixel-check
python experiments/plot_patch_trace.py runs/unit-trace --ranks 1 2 82
```

- **分类依据**。第一条命令使用该种子的验证图，逐个遮挡 16 × 16 网格中的每个位置，每次在 224 × 224 输入上用 ImageNet 均值覆盖 14 × 14 像素，重新执行整个模型。按原预测类别的 logit 降幅从高到低排序，取至多三个正值，映射回原图。总览为 `gallery.png`，每张图的 `*-detail.png` 同时报告分差与 Top-k 更替。分差是原预测类别分数减去当时得分最高的其他类别分数。原图没有进入中心裁剪的部分未经评估。
- **逐单元追踪**。第二条命令记录所有入选单元的贡献分解与逐个删除 DINOv2 输出向量的响应变化。省略 `--pixel-check` 可跳过原图遮挡和重新编码。第三条命令按激活排名选取单元出图，排名和网格行列从 1 开始，DG 单元 ID 和按行排列的 patch ID 从 0 开始。缓存第 0 个向量为 CLS，patch 对应的向量下标为 patch ID 加 1。
- **原始数值**。`classes.json` 保存遮挡排名、原图坐标和分类分数变化最大的正向分项。每个图像 ID 的 NPZ 中，`pixel_terms` 和 `token_terms` 按干预位置 × 全部 DG 单元存放分类分数降幅，含新入选与退出的单元。单元追踪的 `trace.json` 和 `maps.npz` 保存原始排名、逐查询贡献和所有位置的干预结果。单块遮挡反映对该干预的敏感性，各块的降幅不能相加。

[六张原图示例](runs/class-trace-20261211/gallery.png) · [单元追踪示例](runs/class-trace-20261211/units-2857/rank-001.png) · [分析记录](DESIGN.md#等参数基线与实验记录)

## 训练与消融

以下命令单独运行增量实验。无回放仅供专项消融，不纳入四组基线。默认先学习 100 个基础类，随后每阶段新增 10 类。每阶段最多训练 10 个 epoch，默认根据验证集调整每轮抽样和阶段结束时机。

```bash
python -m scn_cp train --cache artifacts/cub-dinov2-b14 --output runs/dg-replay --seed 42
python -m scn_cp train --cache artifacts/cub-dinov2-b14 --output runs/dense-replay --seed 42 --no-dg
python -m scn_cp train --cache artifacts/cub-dinov2-b14 --output runs/dg-no-replay --seed 42 --no-replay
python -m scn_cp train --cache artifacts/cub-dinov2-b14 --output runs/dense-no-replay --seed 42 --no-dg --no-replay
```

`--replay-mib` 设置旧样本张量预算，默认 376.5 MiB，约容纳 1,000 条 B/14 特征和标签。旧样本按类限额随机保留。

用 `--separation-weight 1.0 --separation-margin 0.15` 在交叉熵之外启用难负例排序，默认权重 0 沿用交叉熵基线。每批用冻结 CLS 特征选出异种近邻。`--separation-target embedding`（默认）也选取同种不同图，要求表征的同种相似度相对异种相似度达到设定间隔。`--separation-target class-score` 直接对正确种和该异种近邻所属种的分类余弦分数施加间隔。DG 和 `--no-dg` 均可启用两种目标。做消融时采用固定抽样和固定轮数，使各组每轮看到相同的训练批次。

- **按类抽样**。每轮以当前新类训练样本数为抽样预算，有可用回放时预算加倍。当前新类训练图和旧类回放记录共用名额，训练时按抽出的样本平均计算交叉熵。验证准确率低于 `--review-threshold`（默认 0.95）的类别按 `1 − 准确率` 分配名额，达到阈值的类别暂停抽样。新类首轮和缺少验证样本的类别按准确率 0 分配。某类样本用完后可以重复抽取；暂停复习的旧类仍保留在缓存内，准确率回落时可重新参与抽样。
- **阶段结束**。默认至少训练 5 轮（`--min-epochs`，受 `--epochs` 上限约束）。新类验证宏平均 Top-1 达到 `--new-accuracy-target`（默认 0.90），且旧类验证宏平均 Top-1 相对上一阶段下降不超过 `--max-old-accuracy-drop`（默认 0.02）时，结束当前阶段。达到轮数上限或耗尽可抽样类别时，选择新旧类验证宏平均准确率调和平均最高的轮次，并恢复对应的模型和优化器状态。基础阶段按新类宏平均准确率选择。没有验证样本的类别会使达标条件保持未满足；完全没有验证分数时保留最后一轮。

验证集的预测在当前全部已见类中计算。采样、提前停止和检查点选择都使用验证集。默认仍在官方测试集报告阶段结果，可用 `--evaluate-on validation` 在验证集报告结果。可分别用 `--no-adaptive-sampling` 和 `--no-adaptive-stopping` 关闭两项机制。关闭两者即可复现固定轮数基线，启用回放时每步使用等量的新旧样本。

每次运行使用新的输出目录。`run.json` 记录模型、缓存和类别顺序，`metrics.json` 记录阶段准确率、旧类遗忘量、回放字节和易混对诊断，`model.pt` 保存最终分类模型与类别映射。JSON 中的准确率和误判率以 0–1 的比例记录。用 `python -m scn_cp train --help` 查看参数。

训练完成后，输出目录中还会生成 PNG 图表。

- `training_loss.png` 展示每个 epoch 的平均训练目标，虚线标出新增类别的阶段边界。原始数据保存在每个阶段的 `epoch_train_losses` 中，`train_loss` 为阶段均值。启用难负例排序时，`epoch_separation` 另外记录每轮有效锚点的平均排序损失、锚点总数、有效锚点数及仍违反间隔的数量。
- `stage_accuracy.png` 展示所选评估划分上整体、旧类和新类的阶段末 Top-1 准确率，横轴同时标出已见类别数。图中还汇总最终准确率、阶段平均准确率和可计算时的最终旧类遗忘量（百分点）。
- 自适应抽样运行还会生成 `training_allocation.png`，展示每轮新类训练样本和旧类回放的实际抽取比例。`metrics.json` 中的 `epoch_history` 记录逐轮验证准确率和抽样量，`class_train_draws` 和 `validation_class_accuracy` 按 `run.json` 的已见类别顺序排列。`selected_epoch` 和 `stop_reason` 记录使用的轮次和阶段结束原因。

## 稀疏记忆实验

`--memory-mask bottom` 在每阶段常规训练结束后，用所有当前新类训练图的前向结果，找出每图对 DG 当前入选单元贡献最小的一组空间 patch token。遮罩按图固定，CLS 保留。之后整理训练和后续回放都使用置零后的特征。`--memory-drop-fraction` 默认为 `0.5`，`--consolidation-epochs` 默认为 `2`，设为 `0` 时跳过整理训练。`--memory-mask random` 随机选择相同数量的 patch，`--memory-mask full` 用完整输入做等轮数整理。默认关闭稀疏记忆。回放仍按稠密 FP16 张量计费，验证与测试使用完整输入。

```bash
OMP_NUM_THREADS=4 python experiments/run_sparse_memory.py --device cpu --output runs/sparse-memory-study
OMP_NUM_THREADS=4 python experiments/summarize_sparse_memory.py runs/sparse-memory-study --verify-checkpoints
```

脚本先检查小缓存中 DG 和回放的四种组合，再运行 200 类、两个种子的对照。`metrics.json` 的 `memory_consolidation` 记录每阶段额外训练的实际步数、置零情况和整理前的即时影响。实验结果见 [DESIGN.md](DESIGN.md#等参数基线与实验记录)。

## 错分后追加训练

`--correction off` 是默认值。设为 `projection` 时，额外步骤只更新 640→2048 的投影权重与偏置。设为 `all` 时，额外步骤也更新描述符、查询、归一化和分类头。普通训练步骤保持原有更新范围，DINOv2 始终冻结。Apple GPU 可用 `--device mps` 指定，启动日志和 `run.json` 记录实际设备与 PyTorch 版本。显式指定不可用的设备会报错，`auto` 依次尝试 CUDA、MPS 和 CPU。

```bash
python -m scn_cp train --cache artifacts/cub-dinov2-b14 --output runs/pair-proj \
  --seed 42 --device mps --no-adaptive-sampling --no-adaptive-stopping --correction projection
python -m scn_cp train --cache artifacts/cub-dinov2-b14 --output runs/random-proj \
  --seed 42 --device mps --no-adaptive-sampling --no-adaptive-stopping --correction projection \
  --random-control-from runs/pair-proj
```

每阶段从第 2 轮开始（`--correction-start-epoch`），用普通批次更新前的预测找出错分图，随机选一个具备足够样本的 A→B 错误。普通更新完成后，再以该图、另外 3 张 A 和 4 张 B 做一次全部已见类别的交叉熵更新。每类图片数由 `--correction-per-class` 控制，包含锚图。每批最多追加一步，组内图片不重复。新类来自当前训练划分，旧类只读回放。某类样本不足时跳过该候选，关回放时无法用旧类构造纠错批次。每阶段为额外更新新建独立的 AdamW，默认学习率为主学习率的 0.3 倍（`--correction-lr-scale`）。额外抽样使用独立的随机数生成器。

随机对照需要固定抽样和轮数。它读取纠错组的训练事件，在相同的阶段、轮次和批次追加更新，按原来两个物种各自的新旧类别来源随机选择两个不同物种，匹配额外步数和回放量。`correction_schedule.json` 按阶段、轮次保存事件 `[批次下标, 真实类 ID, 预测类 ID]`，下标和 ID 从 0 开始，对照组的两个 ID 是随机抽出的物种。文件不含评估结果。

`metrics.json` 中的 `epoch_correction` 单列额外步骤和抽样量，主训练损失曲线仅含普通更新。前后测量紧邻额外步骤，`anchor_correct_before` 已包含普通更新的影响，`anchor_fixed` 是从错误变正确的事件占全部额外步骤的比例。稀疏组记录锚图的激活替换比例、与同种其他图及竞争种的平均激活重叠。重叠率为共同激活数除以 k。最终 `separation` 另报留出数据上的重叠率，以及以两类分差为评分的种对 AUC。

### 复现实验

在项目根目录运行以下命令。实验脚本先检查 8 类小缓存上的 DG、稠密及有无回放组合，再按种子 42 和 73 分别跑 10 组完整 CUB 实验。可加 `--smoke-only` 仅做小规模检查，或改用 `--device cpu`。请为不同配置使用不同输出目录。汇总脚本在 CPU 上重新读入最终检查点，复核测试指标并对实际触发的物种对做额外分析。

```bash
python -m unittest discover -s tests -v
python experiments/run_correction.py --device mps --output runs/correction-study
python experiments/summarize_correction.py runs/correction-study
python experiments/plot_correction.py runs/correction-study
```

## 分阶段的群体特征学习

默认 `--discrimination off` 保持原有训练。下面的命令在每次引入新物种时先用通常的训练过程熟悉当前类，然后只更新投影层。两个阶段都沿用同一个冻结编码器，区别阶段固定分类头、局部聚合和输入归一化。推理仍然用相同数量的激活，只有额外运行补全脚本时才查询记忆。

```bash
python -m scn_cp train --cache artifacts/cub-dinov2-b14 --output runs/two-phase-dg \
  --device mps --seed 42 --epochs 10 --no-adaptive-sampling --no-adaptive-stopping \
  --discrimination group --discrimination-rounds 10
```

- `ce` 在训练池和已有回放中，按双向二分类平均交叉熵选出分辨困难的物种对，以全部已见类交叉熵做区别训练。每阶段固定最多 25 对（`--discrimination-pairs`），每轮每对各取最多 4 张，双边数量相同。没有足够旧类回放时跳过对应种对。
- `rare` 在 `ce` 基础上压低较少获得同类支持的激活。`group` 进一步鼓励经常在同类其他图出现、在竞争种中较少出现的落选单元重新入选。每轮先用每张可用训练图各统计一次。计算同种支持率时排除当前图，按样本量减弱小样本惩罚。`--rare-weight` 和 `--reentry-weight` 默认均为 0.15。稠密对照统计同样的前 205 名，但分类始终使用全部 2048 维。
- 每个增量阶段新建区别训练优化器，默认学习率 `--discrimination-lr 0.00015`。每轮在独立验证图片上评估训练池选出的种对。二选一错误率达到 `--discrimination-error 0.10`，或种对平均余弦间隔增加 `--discrimination-gain 0.02` 且二选一错误率没有上升时，可提前停止。总体验证 Top-1 最多下降 1 个百分点，新旧类分别最多下降 2 个百分点。选取符合限制且二选一错误率最低的轮次，同分看间隔、再看总准确率，允许回退到区别训练之前。达到停止条件的轮次可能与最终选用轮次不同。
- `metrics.json` 中每阶段的 `discrimination` 记录训练种对、样本数、每轮验证指标、额外更新数、停止原因和采用的轮次。`units_entered` 统计相关训练图每轮进入前 k 的单元数，`supported_entries` 统计其中在上一轮起点至少有 30% 同类其他图支持的数量。普通训练损失图只含第一阶段。

### 复现两阶段训练与补全评估

已有的 10 轮 MPS 基线默认从 `runs/dg-correction-20261211` 读取，可用 `--baseline` 改为同结构的基线目录。补全评估使用本地权重和 Torch Hub 缓存的同版本 DINOv2 checkout，可用 `--weights`、`--dinov2-repo` 指定。遮挡缓存只需生成一次，已有目录可直接复用。执行训练和缓存命令前选用新的输出目录。

```bash
python experiments/run_population.py --output runs/population-study --device mps
python experiments/summarize_population.py runs/population-study
python experiments/cache_occlusions.py --output artifacts/cub-beak-20261211 --device mps
python experiments/evaluate_completion.py --output runs/population-study --masked artifacts/cub-beak-20261211
python experiments/plot_population.py runs/population-study
```

训练脚本先验证四种小缓存组合，再运行两个种子的 DG、稠密模型，各自对照 `ce`、`rare`、`group`。汇总脚本以最终测试图重新测量同种支持和种间差异，统计结果不会传回训练。推理脚本在 CPU 上按原始种子重建末阶段限额回放，对每个模型独立比较直接分类、最近邻混合、CA3 启发的两次检索和 CA3 加 CA1 局部匹配门控。各方案共享余弦头。每种配置的 `*-completion.json` 记录全部测试图和三种配对条件（原图、鸟喙遮挡、随机遮挡）的指标及逐种子结果。

## 脉冲编码与 Top-k 对照

`--spike-steps 0` 默认保留连续输出。指定 `--spike-steps 8` 将 2048 维投影换成 8 步泄漏积分发放（LIF）编码，冻结的 DINOv2、局部聚合和余弦头仍用连续计算。每张图从零膜电位开始。Softplus 响应的三分之一在各步提供恒定电流，膜电位保留系数为 0.9，达到阈值 1 后允许发放。发放时扣除 1，未抢到名额的单元保留电位，下一步继续竞争。分类头只接收归一化的发放次数。仿真步不对应真实视频帧。

| 命令选项（均另加 `--spike-steps 8`） | 每步竞争 | 分类头接收的单元 |
| --- | --- | --- |
| `--no-dg` | 仅阈值 | 所有发放过的单元 |
| `--dg --spike-competition readout` | 仅阈值 | 按累计次数取前 k |
| `--dg --spike-competition step` | 按膜电位最多 k 个发放 | 所有发放过的单元，累计可能超过 k |
| `--dg --spike-competition both` | 按膜电位最多 k 个发放 | 按累计次数取前 k |

k 仍由 `--active-fraction` 决定，默认 205。累计次数相同时用原始电流排序。没有发放的单元不补成非零值。`run.json` 的 `active_units` 记录最终读出上限，实际非零数见汇总中的 `readout_units`。以下实验使用固定 10 轮交叉熵，关闭两阶段区别训练、即时纠错和 CA3。训练脚本先在小缓存上检查 4 个脉冲配置各自有无回放，再跑种子 42 和 73 的完整 CUB 训练。可用 `--smoke-only` 只做小规模检查。

```bash
python -m unittest discover -s tests -v
python experiments/run_spikes.py --device mps --output runs/spike-study --steps 8
python experiments/summarize_spikes.py runs/spike-study --baseline runs/dg-correction-20261211
python experiments/plot_spikes.py runs/spike-study
```

连续基线沿用上文错分实验的 `seed-*/dense-ce` 和 `seed-*/dg-ce`，可用 `--baseline` 指向相同结构的复现目录。汇总会核对同种子类别顺序、训练设置、检查点来源和验证集易混名单，重新在 CPU 上计算测试指标与逐步发放。如果更换时间步数，请使用新的输出目录。`summary.json` 中 `mean_effects` 将启用竞争后的数值减去对应对照，`interaction` 再以脉冲组的变化减去连续组的变化。错误率变化为负才表示改善。
