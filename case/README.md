# 算例运行与输出约定

各算例路径和计算内容见[根README](../README.md)。参数、网格、命令及实测结果见各自README。

## 目录约定

`case/` 是 Python 命名空间包，根目录只放说明和算例目录，不放 Python 文件。每个算例的代码、说明、参考数据与图片放在自己的目录中：

```text
case/<name>/
  __init__.py       导出的算例类和公共辅助函数
  __main__.py       python -m case.<name> 的入口
  solve.py          算例组装和求解
  README.md         当前设计、运行方式和结果
```

辅助模块按职责放在相应算例目录内，例如 `mie_cylinder/exact.py` 存放圆柱级数参考解，`mesh_generation/mesh/` 存放 Gmsh 模板。复杂算例可在目录内进一步拆分模块；入口及运行参数见各自 README。

## 可压缩流动入口

从仓库根目录运行 `python -m fr.compressible`，用 `--dim` 和 `--equation` 选择维数与方程，用 `--model` 选择 NS 的 DNS、SGS 或 RANS。二维和三维分别使用各自的空间离散、分组和 native 内核。把算例原有参数放在 `--` 之后，可用 `-- --help` 查看。

| 维数与方程 | 模型 | `--case` |
|---|---|---|
| 2D Euler | 无黏 | `naca0012`（默认）、`ringleb`、`prandtl-meyer`、`isentropic-vortex` |
| 2D NS | `dns` | `naca0012`（默认）、`cylinder` |
| 3D Euler | 无黏 | `tgv`（默认），支持 `native-p3` 和 Torch |
| 3D NS | `dns` 或 `sgs` | `tgv`（默认）、`channel`、`round-jet` |
| 3D 流动配置 | `rans` | `channel` 的半槽一维 Wilcox k–ω，或 `round-jet` 的轴对称薄剪切层 k–ε |

NS 默认选择 `dns`，即关闭显式湍流闭合。DNS 所需的网格和时间步仍由算例设置。`--model sgs` 可搭配 `--sgs wale`、`--sgs vreman` 或 `--sgs smagorinsky`，省略时沿用算例默认闭合。RANS 行的维数表示原始流动的配置，入口调用的是现有降维方程。可用 `--case` 或 `--rans-model wilcox2006-lrn|k-epsilon` 选择。

```bash
python -m fr.compressible --dim 2 --equation euler --case naca0012 -- --help
python -m fr.compressible --dim 2 --equation euler --case isentropic-vortex -- --n 16 --p 3 --time 0.1
python -m fr.compressible --dim 3 --equation euler -- --n 8 --p 3 --steps 2 --no-plot --no-fields
python -m fr.compressible --dim 3 --equation ns --model sgs --sgs wale -- --n 8 --steps 2 --no-plot --no-fields
python -m fr.compressible --dim 3 --equation ns --model rans --rans-model k-epsilon -- --no-plot
```

### 三维时间推进

TGV、槽道和圆射流共用 [FlowStepper](../fr/flow_stepper.py)。`steps()` 按 CFL 选步长，在采样、快照或终止时刻截断，只在成功推进后返回状态、时间、绝对步数和实际步长。曲网格射流触发滤波限步时，公共循环从上一个已接受状态缩步重试。算例负责统计、扰动和检查点。

原生后端默认轮换两块完整步状态。槽道默认保留最近 5 步供故障诊断，循环复用移出历史窗口的缓冲区，设置 `--failure-history-steps 0` 后使用双缓冲。需要长期保留的状态应在下一步前调用 `clone()`。直接调用笛卡尔原生内核的 `advance_finish` 时，省略 `out` 仍会返回独立状态。

### CPU 单步基准

下列基准中的三维原生算例均使用双缓冲，不保留故障历史。

```bash
python -m fr.bench_fluid --threads 8 --output results/fluid-bench.json
python -m fr.bench_fluid --quick --threads 2 --warmup 1 --steps 2 --repeats 2
python -m fr.bench_fluid --case channel-dns --case round-jet-sgs --threads 8
```

默认测全部 13 个时间推进配置，包括翼型、圆柱、Ringleb 流、膨胀扇、等熵涡、TGV、槽道和圆射流。全部采用 `p=3`、CPU FP64。TGV 各模式使用同一 `32³` 网格，槽道采用各自默认网格，圆射流采用默认圆柱网格。翼型和圆柱由 Gmsh 生成曲边网格，网格生成和初始化在计时前完成。RANS 和声学算例在本基准范围外。

每轮对完整 SSPRK(4,3) 步取平均，报告各轮的中位数以及每解点耗时。计时包含 CFL 和有效性检查，使用各后端的阶段融合与残差复用。计时排除编译、时均统计、诊断、绘图和磁盘输出。JSON 记录每轮耗时、工作负载参数和 CPU 亲和力。使用 `taskset` 可固定 CPU 亲和力。

## 云图与动画

直接运行算例就会在 `--output` 目录中生成图片，原有 CSV/PT/VTK 等输出继续保留。

| 算例 | 最后时刻 PNG | 非定常 GIF |
|---|---|---|
| `ringleb`、`prandtl_meyer` | 密度、压力、Mach 三幅云图 | 定常问题，不生成动画 |
| `isentropic_vortex` | 密度、压力、Mach | 三个物理量随时间演化 |
| `acoustic_pml`、`acoustic_mean_flow_pml` | 压力扰动 | 柱面波传播及 PML 吸收 |
| `maxwell_cavity` | Ez、电场模、磁场模 | 同一物理截面的驻波振荡 |
| `parabolic_antenna` | xy 截面 Ez、远场功率方向图 | 焦点馈源和抛物面反射辐射的建立过程 |
| `uniform_array` | xy 截面 Ez、远场功率方向图及解析对照 | 阵列辐射的建立过程 |
| `advection` | 标量场；1D 为曲线 | 1D/2D/3D 对流演化 |
| `mesh_advection` | 曲边混合网格上的标量云图 | 标量传播 |
| `schrodinger` | 一维概率密度曲线及波函数实部 | 波包传播、势阱振荡和势垒散射 |
| `quantum_double_slit` | 二维概率密度和远场角分布 | 量子双缝波包散射与论文结果对照 |
| `mie_cylinder` | 瞬时散射 Ez，以及采样所得散射 Ez 相量幅值 | 瞬时散射 Ez 从启动到结束的演化 |
| `cylinder_flow` | 二维圆柱绕流涡量 | 全局物理时间推进的脱涡过程，见[运行参数](cylinder_flow/README.md) |
| `round_jet_rans` | 圆射流平均轴向速度、中心线速度和半速度半径 | 定常问题，不生成动画 |

```bash
# 定常算例：最后一步的 PNG
python -m case.ringleb
python -m case.prandtl_meyer

# 非定常算例：最后一步 PNG + GIF；--fps 只影响播放速度
python -m case.isentropic_vortex --time 6 --frames 120 --fps 12
python -m case.acoustic_pml --time 3 --frames 60
python -m case.acoustic_mean_flow_pml --time 4 --frames 60
python -m case.maxwell_cavity --periods 3 --frames 120 --fps 12
python -m case.mesh_advection --kind mixed --time 2 --frames 120 --fps 12
python -m case.mie_cylinder --validate --frames 120 --fps 12
```

通用非定常算例默认 `--frames 60 --fps 12`，`cylinder_flow` 默认 `--frames 120 --fps 15`；`--frames 0` 只生成最后一步 PNG，
`--no-plot` 完全关闭绘图（无需绘图库）。定常算例也支持 `--no-plot`。
网格生成工具本身没有物理场，不输出云图。

绘图在每个单元内独立插值再细分着色，保留 DG 单元间的不连续，不跨越曲边或材料界面连接插值。
三维场绘制物理域中间的 **z=(zmin+zmax)/2 的 xy 截面**，在该位置插值，不是沿 z 平均；截面位置写在图标题中。
声学移动坐标算例 `acoustic_pml` 的图中 x/y 表示随框架移动的计算坐标 xi/eta，
固定背景流算例则是实验室坐标。

动画使用整段动画统一的色标，正负扰动采用对称色标。初始状态、最后状态都会记录，
中间帧取接近均匀目标时间的首个已完成时间步，**不修改 RK 时间步或保存 RK 中间阶段**。
如果总时间步较少，实际帧数会少于 `--frames`；每帧显示真实物理时间。
GIF 按固定播放帧率播放，精确采样时间和色标写在对应的 `*_plot.json` 中。
收敛计算按网格分辨率分别输出图片和动画。PNG 表示指定结束时间的解，不额外宣称已达到稳态；
Mie 的相量幅值使用原有末尾周期采样结果，不能由单个瞬时值替代。
## 公共推进与边界工具

算例新增实现时优先复用以下公共层：

- `fr.time.rk4`、`ssprk43`：支持阶段时间和广播的局部步长；
  `ssprk43(..., first_rhs=...)` 可复用当前状态的残差。
  `ssprk43_stages(t, dt)` 为融合 native 推进提供阶段时间、导数系数和原状态混合标记。
- `fr.boundaries`：按面/物理标签分发、Euler 滑移壁面、归一化特征远场、Maxwell PEC。
  特征远场目前限定二维、gamma=1.4、rho_inf=c_inf=1。
- `fr/native/time.hpp`：RK4 调度和逐点代数、SSPRK(4,3) 调度和逐点更新。
  调用方管理缓冲区、并行循环及 RHS；无需虚函数或额外的全场拷贝。
  RK4 的投影回调接收更新后阶段的时间，适用于电压馈源等约束。
- `fr/native/boundaries.hpp`：Maxwell PEC/零入射外状态、Euler 特征远场、
  BR1 原始变量边界迹和跳量。物理标签由算例映射，不能用于内部面。
  壁面通量、热流等模型专用处理仍由空间离散实现负责。

NACA0012、圆柱和天线 native 已使用这些头文件；NACA0012 和圆柱共享
`fr/native/compressible.cpp` 的 Euler/BR1 NS 算子。channel-dns 的融合 native 推进复用
Python 阶段表，保留其 SIMD、源项和局部残差输出路径。编译缓存必须把
`fr.native.header_bytes()` 纳入摘要，以便公共头文件修改后重新构建。


## 公共对流选项

Cartesian Euler/NS 算例应复用公共界面通量和通量去混叠，不复制到 case：
`interface_flux='rusanov'|'roe'`，`anti_alias='none'|'flux'|'surf-flux'|'flux, surf-flux'`，
`quadrature_order` 指定求积点数。`CartesianNavierStokes` 的 Torch 和 native-p3 均支持。
默认 Rusanov、无去混叠；算例可通过显式参数开启，不能因框架增加模式而更改旧默认。
详见[公共 NS 对流模式](../doc/framework.md#公共-ns-对流模式)。

三维 channel-dns、channel-les、Taylor–Green DNS/LES 的命令行入口默认读取各自 `mesh/default.json`，由框架 `CartesianMesh` 统一解析结构化网格；各算例保留 `generate_mesh.py`。使用 `--mesh PATH` 指定文件，显式指定单元数参数时仍可直接生成。详见对应算例 README。
