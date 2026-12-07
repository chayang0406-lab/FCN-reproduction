# FCN 课程论文

本目录保存 FCN 复现与改进实验对应的 LaTeX 论文源码，并与仓库中的模型代码、配置和实验工具同步维护。

## 目录

- `main.tex`：论文正文
- `refs.bib`：参考文献
- `styles/report.sty`：论文版式
- `figures/`：正文使用的图片与 TikZ 图
- `main.pdf`：最近一次编译结果
- `build.ps1`：Windows 下的编译与引用检查脚本

## 编译

需要 XeLaTeX、Biber，以及 `ctex`、`biblatex-gb7714-2015` 等 LaTeX 宏包。

```powershell
cd paper
.\build.ps1
```

脚本依次执行 XeLaTeX、Biber 和两次 XeLaTeX，并检查未解析的文献引用和交叉引用。

## 更新原则

论文中的实验结果应对应仓库内实际配置和运行记录。修改模型配置或补充实验后，同时更新正文、结果表和 `main.pdf`。
