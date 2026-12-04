# SCoPSurv

Site-Cohort-Patient Representation Learning for Multimodal Cancer Survival Prediction.

本项目包含 SCoPSurv 的训练与评估代码、五个 TCGA 癌种的基因和生存数据、患者级五折划分及环境依赖。实验结果和训练生成的 checkpoint 保存在本地，并由 `.gitignore` 排除。

模型流程：WSI patch features 与基因特征 → pathology slot compression → multimodal fusion → site-associated、cohort-shared 和 patient-specific representations → prototype-conditioned FiLM → discrete-time survival prediction。

## 文件结构

```text
SCoPSurv/
  main.py                    # 训练、断点恢复与评估入口
  models/CFSurv/             # 网络与 pathology slot compressor
  utils/                     # 数据加载、损失、优化器及训练引擎
  csv/                       # 五份基因与生存信息 CSV（Git LFS）及数据说明
  splits/                    # signatures.csv 与 25 份五折划分文件
  tests/                     # 核心回归测试
  requirements.txt           # 依赖安装入口
  requirements-lock.txt      # csfpytorch 环境依赖版本
```

源代码沿用 `CFSurv` 作为内部类名和命令行模型参数；项目名称为 SCoPSurv。

## 环境

依赖配置采用 Python 3.11.9、PyTorch 2.4.1、NumPy 1.26.4，完整版本见 `requirements-lock.txt`。使用 Conda 环境 `csfpytorch`，其他机器按 `requirements.txt` 配置依赖；PyTorch 的 CUDA 构建需匹配目标机器。

本机命令：

```powershell
& 'E:\anaconda3\envs\csfpytorch\python.exe' main.py CFSurv --help
```

## 数据准备

基因与生存信息 CSV 通过 Git LFS 保存。克隆仓库后，在已安装 Git LFS 的环境中运行：

```powershell
git lfs pull --include="csv/*.csv" --exclude=""
```

文件字段、基因维度及患者划分说明见 [`csv/README.md`](csv/README.md)。`csv/` 和 `splits/` 是训练输入。

WSI 特征需单独准备，默认使用 ResNet-50 的 1024 维 patch features：

```text
<data_root_dir>/
  BLCA/patch/<slide_id>.pt
  BRCA/patch/<slide_id>.pt
  GBMLGG/patch/<slide_id>.pt
  LUAD/patch/<slide_id>.pt
  UCEC/patch/<slide_id>.pt
```

每个 `.pt` 保存一个形状为 `[N_patches, 1024]` 的 Tensor，文件名移除原始切片的 `.svs` 等扩展名。多张切片按患者聚合。数据集名称目录使用大写。

## 训练

从项目根目录运行，例如训练 UCEC 的五折模型：

```powershell
& 'E:\anaconda3\envs\csfpytorch\python.exe' main.py CFSurv --sets ucec --fold 0,1,2,3,4 --lr 5e-5 --data_root_dir 'E:\Resnet50_Features_cyp'
```

上述命令使用当前实现的其他默认参数，默认启用 adaptive slot capacity，batch size 为 1。生存时间分箱与基因特征标准化在训练折拟合，并应用于验证折。

Linux 服务器在激活 `csfpytorch` 后使用：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py CFSurv --sets ucec --fold 0,1,2,3,4 --lr 5e-5 --data_root_dir /path/to/Resnet50_Features
```

训练输出保存在 `results/`，包括 best/last checkpoint、`run_config.json`、数据检查、日志和逐折指标。

## 评估与断点恢复

使用 `main.py` 评估当前实现训练生成的 checkpoint。将 `<checkpoint_path>` 替换为实际文件路径，并保持癌种、折号、模型和训练参数与该次运行的 `run_config.json` 一致。以下示例对应上述默认配置训练的 UCEC 第 0 折：

```powershell
& 'E:\anaconda3\envs\csfpytorch\python.exe' main.py CFSurv --sets ucec --fold 0 --lr 5e-5 --data_root_dir 'E:\Resnet50_Features_cyp' --evaluate --resume '<checkpoint_path>'
```

`--evaluate` 在所选折的验证集上计算指标。断点恢复使用同一入口的 `--resume '<checkpoint_path>'`，省略 `--evaluate`，并将 `--num_epoch` 设置为目标总轮数。
