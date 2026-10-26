**隧道自动标注系统 · 最终时序 v3**

视频或图片 → GroundingDINO Tiny 检测 → SAM2.1 Large 分割及框细化 → Qwen3-VL-8B-Instruct 存在性与类别审核 → YOLO / COCO 导出。暗区、小目标和语义冲突候选可以使用原视频前后帧辅助判断。默认开启时序审核，使用原来的八类。

统一工作区：`D:\env\tunnelbw_workspace`；项目目录：`D:\env\tunnelbw_workspace\auto_label_system`。当前交付仅保留最终配置和 v3 的 30 张试跑结果。

**启动与使用**

双击工作区根目录的 `打开自动标注.cmd`，或项目中的 `start_ui.cmd`。工作台地址为 [http://127.0.0.1:7876/](http://127.0.0.1:7876/)，最终样例对比为 [http://127.0.0.1:7876/comparison/](http://127.0.0.1:7876/comparison/)。对比页显示工作台当前打开的任务。

1. 填写输入视频、图片或目录；多个输入逐行填写。
2. 指定新的结果目录，放在输入目录以外。
3. 设置抽帧间隔、数量、裁剪和类别；先以 30 张检查效果。
4. 启动后观察抽帧、检测、千问审核和导出进度，完成后查看最终标签和疑难清单。

命令行也可执行完整流程：

```powershell
& 'D:\env\tunnelbw_workspace\auto_label_system\run.cmd' --input 'D:\videos\example.mp4' --output 'D:\env\tunnelbw_workspace\annotation_runs\my_run' --stride 10 --max-frames 30
```

`--stride 10` 从原视频帧 0 开始每 10 帧抽一张。`--max-frames 30` 是所有输入的总抽样图片上限；0 表示不限。图片输入逐张处理。多个输入可重复指定 `--input`。

在同一命令后加 `--check`，只检查配置及路径；加 `--resume`，按原参数断点续跑。配置、输入身份、模型信息、核心包版本和流程代码共同形成任务指纹；更改裁剪、类别、抽样数量或模型后应使用新的输出目录。

**最终流程与判定规则**

- DINO 按类别提示词独立检测每张图片；SAM2 用框分割，检查掩膜并细化候选框。掩膜无效时保留 DINO 框并记录原因。
- 千问不接收原类别或置信度，分别检查紧框局部与带定位框的上下文；判断候选是否属于目标，以及属于哪个类别。最终类别采用千问确认结果，几何框来自 DINO/SAM2。
- 两次明确判定为非目标的候选可以删除；暗、模糊或看不清不直接等价于非目标。无法确认存在性或类别的候选记为 `uncertain`。
- 视频疑难候选可以取 ±0.4、0.8、1.6、2.4、3.2 秒的邻帧，以连续 KLT 光流、前后向误差、局部外观和几何一致性关联同一候选。关联不足时保留不确定性。
- 时序千问使用当前帧及最多 3 张选定邻帧，输入放大后标注精确绿色边界。固定背景不能仅因邻帧有车经过就被认定为车辆；车灯、局部和截边证据不足时仍待核对。
- 同类确认框按重叠关系去重。系统不自动补充 DINO 未提出的目标，也不通过千问扩展不完整框。

初查、复核和时序审核均使用同一个千问模型。此流程仅使用 DINO、SAM2、Qwen，不调用 CLIP、SAM3 或深度模型。纯图片输入没有原视频邻帧时，使用单帧证据。

检测结束后释放 DINO/SAM2，再加载千问。千问默认 NF4 量化，初查批量 4、复核批量 2，等待至少 9216 MiB 空闲显存再启动。实际峰值随图像大小、视图数和批量变化。

**配置与类别**

日常配置为 `configs/default.yaml`；已通过本轮检查的 30 张视频样例配置为 `configs/trial_yundingshan30_temporal_v3.yaml`。先复制默认配置，再设置新任务：

```powershell
Copy-Item -LiteralPath 'D:\env\tunnelbw_workspace\auto_label_system\configs\default.yaml' -Destination 'D:\env\tunnelbw_workspace\auto_label_system\configs\my_run.yaml'
& 'D:\env\tunnelbw_workspace\auto_label_system\run.cmd' --config 'D:\env\tunnelbw_workspace\auto_label_system\configs\my_run.yaml'
```

`${workspace}` 指统一工作区；其他相对路径以配置文件所在目录为基准。下面是替换配置中的输入与输出片段：

```yaml
inputs:
  - path: D:/videos/example.mp4
    crop_xyxy: [0.125, 0.0, 0.875, 1.0]
    crop_aspect: '4:3'
output: ${workspace}/annotation_runs/my_run
```

裁剪使用归一化 `[左, 上, 右, 下]` 坐标。此示例对 1920×1080 图像得到 1440×1080；其他分辨率按实际宽高计算。设置 `crop_aspect: '4:3'` 会校验比例，系统不拉伸图像、不自动定位洞口。默认配置不裁剪；30 张试跑配置保留已确认的洞口裁剪。`sampling.max_side: 0` 保留原生尺寸，正数为最大边长限制。

| YOLO ID | 类别 | 定义 |
|---:|---|---|
| 0 | bus | 中大型客车、公交车、长途大巴 |
| 1 | bicycle | 自行车本体，不含骑行者人体 |
| 2 | car | 轿车、SUV、普通家用 MPV、面包型小客车 |
| 3 | motorcycle | 摩托车、机动踏板车本体 |
| 4 | person | 行人、站立者、道路工作人员 |
| 5 | rider | 骑自行车或摩托车的人体 |
| 6 | train | 有轨列车、火车、有轨电车 |
| 7 | truck | 皮卡、货厢车、轻型篷布货车、中重型货车等载货汽车 |

类别列表可配置；每类需提供从 0 连续编号的 `id`、唯一小写英文 `name`、DINO 检测用 `prompts` 和千问语义用 `definition`。默认八类没有单独的 van；乘用型按 car、载货型按 truck 的定义审核。

**结果与人工核对**

| 文件或目录 | 内容 |
|---|---|
| `images/`、`manifest.jsonl` | 抽取图片及原视频、帧号、时间、裁剪来源 |
| `labels_original/` | DINO+SAM2 原始候选 |
| `labels/`、`labels_suggested/` | 默认模式下千问确认、去重后的 YOLO 标签 |
| `annotations.jsonl` | 包含保留、删除、待定候选的完整证据 |
| `annotations.coco.json` | 当前标签及可用 SAM2 掩膜 |
| `training-ready.txt`、`annotations.training-ready.coco.json` | 所有候选均已完成确定处理的图片及其 COCO 标签 |
| `pending.txt`、`uncertain.jsonl` | 尚有疑难候选的图片与对象 |
| `classes.txt`、`class_definitions.json` | 本任务类别编号与语义 |
| `dataset.template.yaml` | 数据集配置模板，未指定训练、验证和测试划分 |
| `state.sqlite3`、`run.json` | 断点状态、配置与指纹 |
| `summary.json`、`progress.json` | 结果汇总与运行进度 |
| `temporal_evidence/` | 记录的邻帧关联证据 |
| `previews/`、`comparison/` | 标注预览、审核前后对比 |

`training-ready` 表示已有候选处理完成，不等于人工确认无漏检。含疑难候选的图片不会当作已确认空白负样本。YOLO 类别编号为 0–7，COCO 为 1–8，并记录类别编号偏移。图片命名为 `来源路径哈希_f九位原帧号.jpg`，来源以清单为准。

界面保留类别建议确认功能：空格保持原标注，Enter 采用修正类别，每次操作立即写入 SQLite，累计 25 个目标后统一导出。队列完成、立即写入或正常关闭时提交余量。当前默认 `verify_classify/qwen_final` 自动处理确认目标；兼容模式的类别确认区不提供手动画框或增删目标。

需要刷新预览时按同一配置执行 `--stage export --resume`。也可分别执行 `extract`、`detect`、`review`、`export` 阶段，后续阶段均带 `--resume`。迁移正在使用的 SQLite 任务前应先停止任务并正常关闭服务。

新任务生成对比页：

```powershell
& 'D:\env\tunnelbw_workspace\.venv_autolabel\Scripts\python.exe' 'D:\env\tunnelbw_workspace\auto_label_system\build_comparison.py' --run 'D:\env\tunnelbw_workspace\annotation_runs\my_run'
```

最终 v3 的对比页已包含单帧基线的渲染图、对象记录和邻帧图片，可独立查看。旧试跑目录清理后，页面中的旧路径仅作为历史来源；无需访问该目录。若对 v3 重新运行上述生成命令而不提供 `--baseline`，将生成 DINO→千问对比，替换现有的版间对比页面。

**环境安装**

已运行的环境为 `D:\env\tunnelbw_workspace\.venv_autolabel`，Python 3.10、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128、NumPy 1.26.4、Transformers 4.57.6。

`requirements.txt` 按实际可用环境锁定本流程所需的直接及间接依赖。`environment.yml` 使用相同版本。模型权重与 SAM2 本地源码不由 pip 依赖文件下载。

本机安装脚本在 `.venv_autolabel` 中安装依赖并绑定本地 SAM2，共享原 `tunnelbw` 的基础包：

```powershell
powershell -ExecutionPolicy Bypass -File 'D:\env\tunnelbw_workspace\auto_label_system\install.ps1'
```

独立重建 Conda 环境：

```powershell
Set-Location 'D:\env\tunnelbw_workspace\auto_label_system'
conda env create -f environment.yml
conda activate tunnelbw_autolabel
$env:SAM2_BUILD_CUDA = '0'
python -m pip install --no-deps --no-build-isolation -e '..\Grounded-SAM-2-main\Grounded-SAM-2-main'
python env_probe.py --require-cuda
python app.py --open
```

在已有 Python 3.10 环境中也可先执行 `python -m pip install -r requirements.txt`，再执行上述 SAM2 安装与检查。SAM2 关闭可选 CUDA 扩展编译，核心推理仍使用 CUDA。独立环境使用 `python app.py` 或 `python run_pipeline.py`；本机 `.cmd` 启动器固定使用 `.venv_autolabel`。

权重与源码路径：

```text
D:\env\tunnelbw_workspace\
├─ auto_label_system\                         最终项目
├─ .venv_autolabel\                           本机运行环境
├─ Grounded-SAM-2-main\Grounded-SAM-2-main\    SAM2 源码
│  ├─ models\grounding-dino-tiny\             DINO 权重
│  └─ checkpoints\sam2.1_hiera_large.pt        SAM2 权重
├─ qwen_van_review\models\Qwen3-VL-8B-Instruct\  千问权重
└─ annotation_runs\yundingshan_trial30_temporal_20261025_v3\
```

运行 `env_probe.py --require-cuda` 检查导入、版本、GPU 和权重完整性；`python -m pip check` 检查包依赖。代码压缩包不包含权重、Python 环境或试跑图片；迁移机器时需一起准备上述依赖目录并调整配置。

**最终 30 张样例与验证**

最终配置为 `configs/trial_yundingshan30_temporal_v3.yaml`，结果在 `D:\env\tunnelbw_workspace\annotation_runs\yundingshan_trial30_temporal_20261025_v3`。其中 `code_snapshot/` 是该次最终运行的精确源码与配置，保留用于指纹复现。

相同 30 张图片、36 条 DINO+SAM2 候选，本轮保留 17 个框（12 car、5 truck），删除 12 个背景候选，7 个候选待核对。原单帧版确认的 10 个框全部保留，额外恢复 3 个被删除目标和确认 4 个待定目标；第 15、26、28 张的典型误删得到修正。

疑难位于第 13、14、16、27 张，涉及车灯、局部、截边和背景冲突。框数不是独立车辆数；本轮未修复检测阶段的漏框和不完整框。`quality_review.json` 保留这些实际限制。

本版已有 66 项 CPU 回归通过、真实千问结构化解析错误 0；浏览器核查覆盖 30 张图、36 个候选及 320 个图片资源。最终试跑耗时约 386.5 秒，包含模型加载。清理清单及环境、页面验证记录保存在项目 `verification/`。
