# 第24组

成员：金鹏、魏昕原、林尔亮、张欣然

# DP-DG · Dual-Path Dentate Gyrus

[研究导读与实验结果](agent.md) · [实验清单](config/matrix.csv) · [单 DG 与 DP-DG 逐种子参考结果](config/reference.csv)

用冻结视觉特征研究细粒度类增量学习。**M1** 是原始单 DG，**M6** 是双通路 DP-DG。默认命令只训练这两个模型。完成下方环境和原始输入准备后，在包含本 README 的目录运行 `python -m dpdg.reproduce` 即可得到两个模型的五种子结果。

| 模型 | 竞争方式 | 原头 Top-1 ↑ | 续训 Top-1 ↑ |
|---|---|---:|---:|
| M1 · 单 DG | 全层 2048 个单元中选 205 个 | 81.46 ± 1.31 | 84.16 ± 0.96 |
| M6 · DP-DG | 四组局部竞争与整体稠密投影等权融合 | **81.94 ± 1.17** | **85.15 ± 0.70** |

上表为 CUB-200-2011、DINOv2-B/14、五种子的测试集平均准确率和样本标准差，单位为 %。续训后 DP-DG 减单 DG 的同种子平均差为 **+0.998 个百分点**，95% 配对区间为 [0.286, 1.710]。单种子的排序会变化。

## 获取代码

```bash
git clone https://github.com/Astropiper/SCN-CP.git
cd SCN-CP
```

已下载 ZIP 时，请进入解压后同时含有 `README.md`、`dpdg/`、`scn_cp/` 和 `config/` 的根目录。以下命令都在这里执行。使用本目录随附的模块，无需额外安装 SCN-CP。可用 `python -c "import scn_cp; print(scn_cp.__file__)"` 检查导入路径。

## 1. 安装最小环境

使用 64 位 Python 3.12 和支持 CUDA 的 NVIDIA GPU。Windows 建议使用较短的路径。主实验在 Windows、Python 3.12.15、RTX 4070 Ti 12 GB 上测试。Linux 命令供移植参考。准备约 15 GB 空间放数据、权重、缓存及结果，另给 Python 环境预留空间。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

若没有 `py` 命令，用已安装的 Python 3.12 执行 `python -m venv .venv`。如果 PowerShell 禁止激活脚本，后续命令中的 `python` 可直接换成 `.\.venv\Scripts\python.exe`。

**Linux Bash**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**安装和检查**

参考环境采用 [PyTorch CUDA 13.0 发行包](https://download.pytorch.org/whl/cu130/torch/)。先装 GPU 版本，再安装其余依赖。

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.13.0+cu130 --extra-index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-core.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -m dpdg.reproduce --plan
python -m dpdg.smoke --cuda
```

应看到 CUDA 可用、10 个训练作业、20 行评估记录、1 套特征缓存，以及 24 项模型检查与 12 项合成数据训练和重载检查通过。仅有 CPU 时可运行 `python -m dpdg.smoke` 和 `--plan`。正式提取特征和训练需要 GPU。保留 Python 默认断言，避免使用 `-O`。默认环境不安装 xFormers，DINOv2 输出的 xFormers is not available 提示可忽略。如果驱动不支持 cu130，请选择与驱动相容的 PyTorch CUDA 构建，记录版本差异。

## 2. 主实验只需准备三项输入

1. 从 [CaltechDATA](https://data.caltech.edu/records/65de6-vp158) 下载 **CUB_200_2011.tgz**，解压到 `data/` 下，确认存在 `data/CUB_200_2011/images/`。使用含图像和标注的版本，保留原始 JPEG 字节。[数据集主页](https://www.vision.caltech.edu/datasets/cub_200_2011/) 给出使用条件及引用方式。
2. 从 [DINOv2 固定提交](https://github.com/facebookresearch/dinov2/tree/b8931f7bf91576930313be2c6d6af376033b35f0) 下载完整源码，[直接下载 ZIP](https://github.com/facebookresearch/dinov2/archive/b8931f7bf91576930313be2c6d6af376033b35f0.zip)。解压后将包含 `hubconf.py` 的那层目录命名为 `artifacts/dinov2/`。程序通过本地 torch.hub 加载该目录中的 Python 代码。
3. 下载 [Meta DINOv2 ViT-B/14 预训练权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14_pretrain.pth)，保存为 `artifacts/dinov2_vitb14_pretrain.pth`。若官方地址返回 403，可改用 [相同 SHA-256 的 Hugging Face 镜像](https://huggingface.co/hdtech/dinov2_vitb14_pretrain/blob/main/dinov2_vitb14_pretrain.pth)。两个来源均按 [config/dinov2.json](config/dinov2.json) 校验。使用普通 B/14，避免误用带寄存器的版本。

也可用以下命令准备三项输入。权重命令采用上述镜像，程序在加载权重前检查完整文件的 SHA-256。Windows PowerShell 请将 `curl` 写为 `curl.exe`。若下载站要求浏览器确认，请按上方链接手动下载。已手工准备好对应输入时跳过相应命令。

```bash
python -c "from pathlib import Path; [Path(x).mkdir(exist_ok=True) for x in ['data','artifacts']]"
curl -fL --retry 3 https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz -o data/CUB_200_2011.tgz
python -c "import hashlib,pathlib; p=pathlib.Path('data/CUB_200_2011.tgz'); assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()=='0c685df5597a8b24909f6a7c9db6d11e008733779a671760afef78feb49bf081'"
tar -xzf data/CUB_200_2011.tgz -C data
curl -fL --retry 3 https://github.com/facebookresearch/dinov2/archive/b8931f7bf91576930313be2c6d6af376033b35f0.zip -o artifacts/dinov2.zip
python -m zipfile -e artifacts/dinov2.zip artifacts
python -c "from pathlib import Path; Path('artifacts/dinov2-b8931f7bf91576930313be2c6d6af376033b35f0').rename('artifacts/dinov2')"
curl -fL --retry 3 https://huggingface.co/hdtech/dinov2_vitb14_pretrain/resolve/main/dinov2_vitb14_pretrain.pth -o artifacts/dinov2_vitb14_pretrain.pth
python -c "import hashlib,json,pathlib; p=pathlib.Path('artifacts/dinov2_vitb14_pretrain.pth'); expected=json.loads(pathlib.Path('config/dinov2.json').read_text(encoding='utf8'))['sha256']; assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==expected; print('DINOv2 SHA-256 OK')"
```

逐条执行命令，下载或校验失败时先检查文件再解压。准备完成后，请检查目录层级。

```text
SCN-CP/
├── README.md
├── agent.md
├── config/
├── dpdg/
├── scn_cp/
├── artifacts/
│   ├── dinov2_vitb14_pretrain.pth
│   └── dinov2/
│       ├── hubconf.py
│       └── dinov2/
└── data/
    └── CUB_200_2011/
        ├── images/
        ├── images.txt
        ├── classes.txt
        ├── image_class_labels.txt
        ├── train_test_split.txt
        ├── bounding_boxes.txt
        └── parts/part_locs.txt
```

## 3. 复现单 DG 和 DP-DG

推荐先跑两个模型的同一个种子。每个模型执行 11 个阶段，1550 步常规训练，加 160 步均衡分类头续训。首次运行会从 11,788 张原图构建约 4.65 GB 的特征缓存。

```bash
python -m dpdg.reproduce --seeds 3101 --parallel 1
```

种子 3101 的续训测试 Top-1 参考值为 M1 **82.62%**、M6 **84.10%**。再执行下面的命令得到五种子主结果。程序复用同一工作区内已校验的缓存与已完成作业，补齐剩余种子。

```bash
python -m dpdg.reproduce --parallel 3
```

并行度可以选 1、2 或 3，默认 1。显存不足时先改为 `--parallel 1`。若在提取特征时内存不足，再改为 `--batch-size 16`，默认 48。该参数只影响提取，每步常规训练最多取 32 张当前图像，另配等量回放图像（有旧类时）。想要单独复现其中一个模型时，分别使用以下命令。

```bash
python -m dpdg.reproduce --arms M1
python -m dpdg.reproduce --arms M6
```

### 结果与验收

两模型五种子输出到 `work/comparison/cub/M1-M6_3101-3109-3119-3121-3137/`。选择子集会使用独立目录，具体路径会打印在终端。

| 文件 | 应有内容 |
|---|---|
| `by_seed.csv` | 20 行，两个模型 × 五个种子 × 原头 source 和续训头 warm |
| `summary.csv` | 4 行，按模型和分类头给出均值及样本标准差。本文主表的续训结果对应 warm |
| `paired.csv` | 两模型共同运行时生成，给出逐种子 M6 − M1、均值和配对 t 区间 |
| `reference_delta.csv` | 每个指标减去 [逐种子参考值](config/reference.csv)，单位是百分点 |

如需只对现有训练输出重新评分并严格核对，可执行以下命令。

```bash
python -m dpdg.reproduce --score-only --strict
```

同样的选择器必须对应已完成的作业。只跑过单种子时，在命令末尾追加 `--seeds 3101`。校验覆盖图像索引、缓存指纹、模型重载、训练和回放顺序、类别顺序、步数、测试样本数及六项指标。严格模式在输入指纹不符或任一指标差超过 0.000001 个百分点时返回非零状态。不同 GPU、驱动、算子实现和提取批大小可能改变浮点结果。普通模式保留实际分数并报告差异，参考分数只在训练后的核对步骤读取。

- `top1`、`old`、`new` 越高越好。旧类是最后一批之前的已见类，新类是末批类别。
- `forgetting`、`pair_err`、`mutual` 越低越好。前者为旧类历史峰值到最终准确率的平均降幅。后二者分别为固定易混对的二选一错误率、全类别决策下的双向互混率。用验证集的 DINOv2 空间均值表征选择每个种子的 25 对，测试集用于最终评价。
- 原始输出位于 `work/results/`。每个作业有配置、阶段记录、回放审计、预测、检查点和 `DONE.json`。中断后重新执行同一命令，完整作业跳过，未完成作业从头训练。更换数据、超参或代码时，先将已有 `work/` 改名存档。不要同时启动多个进程写同一工作区。

### 发布前验证

在独立的 Windows Python 3.12.15 环境中安装最小依赖。以本地 CUB 原图和预训练输入为起点，重新提取特征、训练两个模型各五个种子，并核对两种读出。20 行 × 6 个指标均通过严格校验。复跑时 10 个完整作业全部跳过。含主实验在内的完整双模型清单共 170 个作业，按存档结果核对了清单、汇总及配对计算，本次从头复跑的范围为 CUB 主实验。

## 4. 扩展到五个数据集与两套编码器

只跑 CUB 主结果可跳过本节。请在上述 Python 环境中追加安装下列依赖。

```bash
python -m pip install torchvision==0.28.0+cu130 --extra-index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m pip check
```

| 输入 | 项目内位置 | 需要的文件 |
|---|---|---|
| [FGVC-Aircraft 2013b](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz) | `data/aircraft/fgvc-aircraft-2013b/data/` | images/、variants.txt、images_box.txt、images_variant_{train,val,test}.txt |
| [Stanford Cars 固定镜像](https://huggingface.co/datasets/koorye/Stanford-Cars/tree/c118b6daafe56eaba931ae584a3ae67ad0c711d8) | `data/cars/stanford_cars/` | cars_train/、cars_test/、devkit/cars_meta.mat、devkit/cars_train_annos.mat、cars_test_annos_withlabels.mat |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | `data/pets/` | images/、annotations/trainval.txt、annotations/test.txt |
| [Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) | `data/flowers/` | jpg/、imagelabels.mat、setid.mat |
| [DINOv3 B/16 固定版本](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/tree/c6a5fb7d12bbd3cf3b0079253141c3332aaed7da) | `artifacts/dinov3-b16/model.safetensors` | 按模型页要求取得文件，校验值见 config/dinov3.json |

十套特征缓存合计约 42 GB，另需原图和输出空间。下表每一行都是可独立选择的范围。可在命令后追加 `--plan` 检查作业数，追加 `--arms M1` 或 `--arms M6` 可只跑一个模型。

| 命令 | 范围 | 两模型作业数 | 评估行数 |
|---|---|---:|---:|
| `python -m dpdg.reproduce` | CUB、DINOv2、2048 维、回放 | 10 | 20 |
| `python -m dpdg.reproduce --study transfer` | 五个任务 × 两个编码器、2048 维、回放 | 100 | 200 |
| `python -m dpdg.reproduce --study full` | 上述全部和 CUB 的联合、无回放、宽度、固定 K 消融 | 170 | 320 |

完整范围内每个模型有 85 个作业。扩展命令自动提取所需的两版缓存，并在相应 study 目录分别写出统计表。

## 5. 额外对照、机制与热力图

如果只比较 CUB 主表中的四个模型，先运行第 3 节的两模型五种子命令，再执行以下两行。已有的作业会跳过，`work/tables/partial.csv` 包含全部已完成作业。筛选 `batch=0`、`head=warm`，按 `arm` 对五个种子的指标求均值和样本标准差，即可核对[四模型主表](agent.md)。

```bash
python -m dpdg.train --arms M0 M3 --parallel 1
python -m dpdg.score --partial
```

只需鸟类热力图时，先完成第 3 节中 M1 和 M6 的全部五个种子，再补 M3 双路稠密对照。三个模型共同确定每张图的竞争类别，因此此项需要 M3。以下命令输出机制数据和热力图数组。

```bash
python -m dpdg.train --arms M3 --parallel 1
python -m dpdg.score --partial
python -m dpdg.mechanism
```

安装扩展依赖后，可用以下命令生成热力图 PNG。

```bash
python -c "from dpdg.report import visuals; visuals()"
```

[固定样本](config/visual_sample.json)覆盖 200 类，每类一张。程序逐图替换全部 256 个空间位置，数组保存在 `work/mechanism/`。每个种子的 PNG 在 `work/figures/`，按类别顺序展示 DP-DG 前 3 张答对和前 3 张答错的图像。`heat` 用蓝到红表示正贡献由弱到强，`signed` 用蓝色表示负贡献、红色表示正贡献。[研究导读](agent.md)解释了分差和替换对照。

若还需要 M0 单路稠密和 M3 双路稠密的全量报告，在第 4 节 full 完成后执行以下命令。

```bash
python -m dpdg.train --all --parallel 1
python -m dpdg.score
python -m dpdg.mechanism
python -m dpdg.report
```

四模型全量清单为 320 个作业、600 行读出、120 组汇总，保存在 `work/tables/` 与 `work/REPORT.md`。单独使用底层训练入口时，先运行 `python -m dpdg.cache cub dinov2-b14 --batch-size 48`。对未完成全矩阵的工作区使用 `python -m dpdg.score --partial`，它会输出 `work/tables/partial.csv`。DINOv3 评分还依赖同一任务的 DINOv2 缓存。

## 6. 方法与源码导航

- [单 DG](scn_cp/model.py) 和 [DP-DG](dpdg/models.py) 共用四个 128 维查询和余弦分类头。通过 `from dpdg.models import build` 导入后，使用 `build("M1")` 或 `build("M6")` 实例化。输入为 257 × 768 的冻结特征，CLS 槽不参与读出。DP-DG 局部四组各保留 51 项，余下 1 项由各组剩余响应竞争。整体支路联合读取四组，保留全部 2048 项，两支路分别归一化后等权相加，再次归一化。两模型在 CUB 上各有 1,822,592 个可训练参数。
- [数据划分](dpdg/data.py) 和 [特征提取](dpdg/cache.py) 生成 `work/01_audit/` 与 `work/02_features/`。CUB 的训练、验证、测试数为 4794、1200、5794，类序为 100 + 10 × 10，种子为 3101、3109、3119、3121、3137。
- [训练](dpdg/train.py) 使用 AdamW、学习率 0.0003、每阶段 10 轮。每步最多 32 张当前图像及等量已有回放。容量为总类别数乘 5。末阶段仅在回放上均衡续训分类头 5 轮。
- [统一入口](dpdg/reproduce.py) 按 [实验清单](config/matrix.csv) 选择作业。[评分](dpdg/score.py) 使用测试预测。只有两个模型都完成同一组种子时才计算配对差。单种子不估计标准差及置信区间。
- [原始实验说明](https://github.com/Astropiper/SCN-CP/blob/6bb42feafeb1171cf855b7353854e215635bd3b1/README.md)记录了单 DG 的初始设计和协议。早期错例强化、偏差参考和检索探索未纳入本包训练矩阵。输入数据和第三方模型需按各自使用条件取得。本包不含原图、特征缓存、预训练或训练权重。
- [原始版本存档](https://github.com/Astropiper/SCN-CP/tree/6bb42feafeb1171cf855b7353854e215635bd3b1)保留旧版设计文档、探索脚本及测试。当前版本使用 `python -m dpdg.reproduce` 作为主入口。
