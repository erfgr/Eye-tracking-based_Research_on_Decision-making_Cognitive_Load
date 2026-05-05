# 基于眼动追踪的决策认知负荷研究

项目综述

本仓库包含用于“基于眼动追踪的决策认知负荷研究”的实验代码、数据与图像，用于复现与分享实验流程、分析脚本与结果。

主要内容概览

- 实验1代码/: 实验1 的 RMarkdown 与 Python 脚本（`ExptOneNotebook.Rmd`, `RQ1.py` 等）。
- 实验1数据/: 实验1 的原始与导出数据（注意：部分大文件使用 Git LFS 存储）。
- 实验1图片/: 实验1 中使用或生成的图片素材。
- 实验1论文分析/: 与论文写作相关的分析文件。
- 实验2代码&论文分析/: 实验2 的分析脚本与相关文件。
- 实验2数据/, 实验2图片/: 实验2 的数据与图片。

快速开始

1. 克隆仓库并拉取 LFS 对象（如果尚未安装 Git LFS，请先安装）：

```powershell
git clone https://github.com/erfgr/Eye-tracking-based_Research_on_Decision-making_Cognitive_Load.git
cd "Eye-tracking-based_Research_on_Decision-making_Cognitive_Load"
git lfs install
git lfs pull
```

2. 运行示例脚本

- Python 脚本示例：

```powershell
python "实验1代码/RQ1.py"
```

- RMarkdown（需 R + rmarkdown）

```r
# 在 R 或 RStudio 中打开并渲染 ExptOneNotebook.Rmd
rmarkdown::render("实验1代码/ExptOneNotebook.Rmd")
```

关于大文件与隐私

- 本仓库使用 Git LFS 存储较大的原始数据文件。例如：`实验1数据/EMS_Expt_One Data export.csv` 已通过 Git LFS 管理。
- 请在公开分享或发布数据前，确认已满足所有伦理与隐私要求。

贡献与联系

如需复现、改进分析或有问题，请在仓库 Issues 中提交，或联系仓库维护者。

---

（自动生成 README — 若需更详细的使用说明或引用格式，我可以继续完善）
