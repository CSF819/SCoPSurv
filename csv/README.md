# 训练数据

此目录保存五个 TCGA 癌种的基因特征与生存信息，文件名为 `tcga_<dataset>_all_clean.csv`。这些文件由 Git LFS 管理；在仓库根目录获取实际数据：

```powershell
git lfs pull --include="csv/*.csv" --exclude=""
```

若 CSV 内容以 `version https://git-lfs.github.com/spec/v1` 开头，当前文件仍是 LFS 指针，需要先完成数据获取。

## 字段与预处理

- `case_id`：患者标识；`slide_id`：切片标识。同一患者的多张切片在数据加载时聚合。
- `site`：采集中心标识；缺失该列时，加载器从 TCGA 患者标识提取。
- `oncotree_code`：肿瘤类型；表中包含 IDC 时，当前加载器保留 IDC 患者。
- `survival_months`：生存时间（月）。
- `censorship`：0 表示观察到事件，1 表示删失。
- 基因特征列由 `splits/signatures.csv` 中的六组基因集合选择；元信息列不作为基因输入。

当前代码要求的基因输入维度：

| 癌种 | 数据集参数 | 基因维度 |
|---|---|---:|
| BLCA | `blca` | 3392 |
| BRCA | `brca` | 3523 |
| GBMLGG | `gbmlgg` | 3135 |
| LUAD | `luad` | 3420 |
| UCEC | `ucec` | 150 |

患者级五折划分位于 `splits/5foldcv/tcga_<dataset>/splits_<fold>.csv`，折号为 0–4。训练使用其中的 `train` 与 `val` 列，患者标识与数据加载后的队列取交集。生存时间分箱与基因特征标准化在训练折拟合。

WSI patch features 单独存放，通过 `--data_root_dir` 指定路径；目录结构见[项目说明](../README.md)。
