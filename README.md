<p align="center">
  <img src="assets/readme/hero.png" width="100%" alt="PeakComb — Shared-width decomposition of broad diffraction peaks / 宽衍射峰的共享峰宽分解. Conceptual illustration / 概念插图。">
</p>

# PeakComb

**用共享峰宽的 PseudoVoigt 分量，分解选定 XRD / SXRD 宽峰包络。**

A standalone broad-peak decomposition tool with two models: a fixed-center distribution comb and a small set of discrete domain peaks. Python NNLS supplies previews; supported fits can also use Fityk / `cfityk`.

[选择模式](#两个模式) · [安装](#安装) · [图形界面](#图形界面) · [合成示例与命令](#命令行) · [导出文件](#导出)

[![MIT](https://img.shields.io/badge/License-MIT-455A64)](LICENSE)

![共享峰宽的宽峰分解示例：仓库提供的Distribution模式叠加图](docs/figures/distribution_overlay.png)

*上图展示仓库示例的模型分解；合成输入见下方命令行示例，不代表实验机制验证。*

| 选择 | 模型约束 | 适用的比较问题 |
| --- | --- | --- |
| Distribution / 密梳拆分 | 等间距固定中心、共享 FWHM、非负高度 | 检查包络可由怎样的强度分布描述 |
| Domain / 少数分立峰 | 少量共享峰宽分量，中心可在窗口内移动 | 比较离散亚峰模型 |

`area_frac` 是衍射强度份额。应变或应力解释还需要独立参考晶面间距和相应物理假设；峰分解本身不能区分应变、化学或结构来源。

## 原理示意 / Principle schematic

<p align="center">
  <img src="assets/readme/principle.png" width="100%" alt="固定中心密梳与可移动离散峰的共享峰宽约束 — conceptual schematic / 概念示意图">
</p>

*概念示意：Distribution 使用等间距固定中心，Domain 允许少量中心在窗口内移动；各分量共享峰宽并具有非负幅度。强度份额不自动等于体积分数，示意曲线不是实验结果或机制验证。*

*Conceptual schematic: Distribution uses equally spaced fixed centers, while Domain allows a few centers to move within a window; components share width and nonnegative amplitudes. Intensity shares are not automatically volume fractions; curves are synthetic, not experimental or mechanistic evidence.*

[查看完整示意图 / View full-size schematic](assets/readme/principle.png)

## 这是干什么的

实验室或同步辐射 XRD 里，一条 Bragg 峰常常比仪器宽度更宽、甚至劈裂。原因可能是：

- **Type II 内应变**：晶粒或相内部的弹性应变把 *d* 拉成一条连续分布
- **nanodomain / 化学不均匀**：少数几个离散晶格种群，各自给出一个亚峰

PeakComb 的做法很窄：在选定窗口里，用一组 **共享 FWHM** 的 PseudoVoigt 去铺这个包络。

共享 FWHM 代表「单个 domain 自己的峰宽」（仪器 + 尺寸核）。高度（强度）自由；Distribution 模式下中心锁死在等间距密梳上，Domain 模式下中心可以在小窗口里动。

`area_frac`（表里的 *w*）是该中心处的 **衍射强度份额**。只有结构因子、多重性和织构近似可比时，才能把它当作体积份额的 proxy。本工具不能单独区分 Type II 应变分布和化学/结构 nanodomain。

## 两个模式

| 模式 | 界面名称 | 用途 | 模型 |
|---|---|---|---|
| **Distribution** | 密梳拆分 | 内应力导致的连续 *d* 分布 | 等间距密梳，中心锁死，只拟合非负高度 |
| **Domain** | 少数分立峰 | 少数离散 nanodomain / 劈裂亚峰 | *N* 个等宽峰，高度自由，中心可在小窗口内动 |

<p align="center">
  <img src="docs/figures/domain_overlay.png" width="46%" alt="Domain mode: a few discrete equal-width subpeaks.">
  <img src="docs/figures/distribution_weights.png" width="46%" alt="Distribution mode: intensity share versus d-spacing.">
</p>

Distribution 的密梳可以铺满拟合窗口，也可以取消「密梳范围 = 拟合范围」后单独设密梳区间。默认铺峰是 **对称密梳**（关于窗内峰顶镜像）。

给定参考 *d*<sub>0</sub> 后，每个分量写成晶格应变

```text
ε_i = (d_i − d_0) / d_0
σ_h = E / (1 − 2ν) · ε
ε̄   = Σ w_i ε_i
```

默认 *E* = 80 GPa、*ν* = 0.33。平均应变只有在 *d*<sub>0</sub> 独立给定（不是面积加权平均）时，才是有物理内容的平衡检查。

## 它不是什么

- 不是 Warren–Averbach、不是 Rietveld、不是物相检索
- 不是 PeakTrace：不做连续帧跟踪、方位扫描或机制挖掘
- Domain 的峰个数 *N* 是模型选择；*N* 太大会拟合噪声
- Distribution 网格过密会共线，过疏会在包络上留下锯齿；`qc.json` 报告条件数和空分量比例

## 安装

Python 3.10+。建议用本机的 Miniconda / `py` 启动器。

```powershell
git clone https://github.com/D-sudoasd/PeakComb.git
Set-Location PeakComb
py -m pip install -e ".[dev]"
py -m peakcomb
```

Windows 也可双击仓库里的 `PeakComb_GUI.bat`。

可选依赖：**Fityk / `cfityk.exe`**。查找顺序：

1. 显式指定的 `cfityk` 路径
2. 环境变量 `PEAKCOMB_CFITYK`、`FITYK_FLOW_CFITYK`
3. `PATH`
4. 本仓库的 `Fityk` 目录、同级 `PeakTrace/Fityk` 目录
5. Program Files

没有 `cfityk` 时，GUI 预览和 `--nnls-only` 导出仍然可用。Distribution 模式的实际分量数超过 30 时，即使找到 `cfityk` 也保持 NNLS，不进入 Fityk 拟合。

## 图形界面

```powershell
py -m peakcomb
# 或
peakcomb-gui
# command-line entry, same as py -m peakcomb.cli:
peakcomb-cli --help
```

推荐流程：

1. **打开谱…**（`.xy` / `.xye` / `.chi` / `.csv` / `.txt`）
2. 在图上 **拖选** 要拆的峰
3. 选模式：密梳拆分 或 少数分立峰
4. 拖 **N** 和 **FWHM**；预览在后台线程里刷新
5. 需要时在「高级参数」里扣背底、改密梳范围、改 PseudoVoigt shape
6. **导出当前图**，或在装了 Fityk 时跑 **Fityk 拟合**

菜单 **帮助 → 这是什么** 有同一段说明。

支持的横轴：*d* (Å)、*q* (Å⁻¹)、2θ (°)。同步辐射默认能量 83 keV。

扣背底在拟合窗口内进行，方法可选 `asls` / `arpls` / `airpls` / `snip` / `modpoly` / `rubberband`（需要 `pybaselines`；缺库时用 rubberband 兜底）。原始谱保留。

## 命令行

```powershell
py -m peakcomb.cli examples\synthetic_domain.xy `
  --out runs\domain --mode domain --fwhm 0.012 `
  --centers 2.28,2.30,2.32,2.34,2.36 `
  --xmin 2.22 --xmax 2.42 --nnls-only
```

密梳模式（梳子要比 FWHM 更密，包络才平滑；下例 N=24，间距 = 0.4×FWHM）：

```powershell
py -m peakcomb.cli examples\synthetic_distribution.xy `
  --out runs\dist --mode distribution --fwhm 0.010 --n 24 `
  --spacing 0.40 --xmin 2.24 --xmax 2.40 --d0 2.32 --nnls-only
```

常用参数：`--axis d_a|q_inv_a|two_theta_deg`、`--baseline asls`、`--comb-xmin` / `--comb-xmax`、`--background linear`、`--shape 0.35`、`--preview-only`。

示例谱：

| 文件 | 内容 |
|---|---|
| `examples/synthetic_domain.xy` | 五个等宽 PseudoVoigt（Domain） |
| `examples/synthetic_distribution.xy` | 高斯 *d* 分布与固定核卷积（Distribution） |

```powershell
py -m peakcomb.synthesize
```

## 导出

导出采用实际完成的拟合参数与标定。预览、正式拟合共用一条后台计算队列。切换谱、扣除或恢复背底后，旧任务的返回值会丢弃。取消目录选择会直接返回。

- `--d0` 使用 Å。指定后按该参考值逐峰计算应变，省略时取最强峰。按有效分量面积加权得到参考值时，平均应变为零由定义保证，不能独立验证卸载平衡。
- Fityk 路径按求解器返回的背景系数、共享峰宽和峰形重建全曲线。导出目录中保留本次的输入与脚本，可以在该目录中用 `cfityk -I -n -q fit.lua` 复算。复算会改写拟合文件，请先复制目录。
- 程序按模型中的分量顺序逐一核对峰位、峰高、半高半宽和峰形。默认的 `levenberg_marquardt` 若给出格式完整但超出约束的解，程序从相同初值用 `mpfit` 重试一次。时间与次数上限分别适用于两次调用。实际采用的求解器写入 `session.yaml` 和 `fit.lua`，重试原因写入 `qc.json`。重试仍不合格时使用全网格 NNLS，固定峰位始终按原始分量核对。
- `qc.json` 中的 `solver_wssr` 为 Fityk 对两列 XY 输入给出的目标值。原有 `wssr` 按有效的第三列标准差计算残差平方和，缺少完整正值标准差时为未加权残差平方和。`rwp` 沿用现有计算定义。空强度行不参与拟合，第三列不能补作强度。无法计算或主动关闭的数值在 JSON 中为 `null`。
- 外部程序超时或输出不完整时，正式拟合回退到完整的 NNLS 网格，原因写入 QC。若目标内已有 Fityk 文件，NNLS 另写入新的 `nnls-*` 子目录。交互预览仍可能抽稀。
- `auto` 对点数乘峰数小于 65,536 的单峰宽矩阵优先用 CPU，显式设备选择与批量峰宽搜索沿用原路径。半高宽工具只取最高峰两侧最近的半高交点，截断峰无法确定时会提示。

每个 run 目录包含下列文件。

| 文件 | 内容 |
|---|---|
| `session.yaml` | 完整拟合会话（可复现） |
| `components.csv` | 每个小峰的 *d*、*w*、*ε*、*σ*<sub>h</sub>、FWHM |
| `curves.csv` | 观测、背景、拟合和各分量曲线 |
| `distribution.csv` | 强度份额对 *d* / *ε* |
| `qc.json` | *R*<sub>wp</sub>、条件数、空分量、解释边界 |
| `figures/` | overlay / residual / distribution / strain（PNG、SVG、PDF） |
| `origin/peakcomb.xlsx` | Origin 友好工作簿 |
| `input.xy` / `fit.lua` / `fit.peaks` / `fit.peaks_err` / `fit.fit` / `fit.log` | Fityk 的输入、模型、误差、状态与目标值 |

## 测试

```powershell
py -m pytest
```

覆盖共享 FWHM 的 Fityk 定义、Lua `$hwhm` 契约、NNLS 对合成 Domain/Distribution 的回收、窗口背底、以及 *ε* / *σ*<sub>h</sub> 换算。

## English summary

PeakComb decomposes one broad XRD/SXRD envelope into a **shared-FWHM** PseudoVoigt comb.

- **Distribution** — locked, equally spaced comb for a continuous *d* distribution (Type II internal strain).
- **Domain** — a few movable equal-width subpeaks for discrete nanodomain populations.

Live preview is NNLS; the official fitter is `cfityk`. Distribution fits with more than 30 components remain on NNLS even when `cfityk` is available. `area_frac` is an intensity share, not an automatic volume fraction. The shared width is the single-domain kernel (instrument + size). This is not Rietveld, Warren–Averbach, or PeakTrace frame tracking.

## License

MIT. See [LICENSE](LICENSE).
