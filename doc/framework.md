# FR 框架与接口说明

算例路径索引见[根README](../README.md)，具体配置与结果见各算例README。

各领域方程、空间离散与边界条件的实现说明见[algorithm.md](algorithm.md)。

未来并行扩展方向见 [MPI + OpenMP 混合并行扩展备忘](mpi-openmp.md)（尚未实施）。

### 功能范围

| 类别 | 当前支持 |
|---|---|
| 一阶空间离散 | 1D/2D/3D Cartesian FR-DG；二维非结构曲边 DG/FR-DG |
| 二阶空间离散 | Cartesian LDG / BR1加惩罚；公共NS黏性接口另支持二维曲边三角形/四边形/混合网格 |
| 物理方程 | 常物性可压缩 Navier–Stokes、非线性 Euler、均匀背景线化 Euler、静止/均匀对流声学、Maxwell、含时薛定谔 |
| 时间推进 | SSPRK(4,3)、经典 RK4、自定义步进；固定或回调时间步 |
| 界面通量 | 中心、Rusanov；具备特征分解的系统支持 Roe/迎风；Cartesian Richtmyer 预测通量 |
| 网格 | Cartesian 张量积；二维共形三角形/四边形/混合网格；ASCII Gmsh MSH 2.2/4.1 |
| 边界与源项 | 周期、给定外部状态、外推、声学刚壁、Maxwell PEC、标签组合、体源和方向分裂 PML；LDG 支持周期/Dirichlet |
| 数据与图像 | 按算例输出 JSON、PT、CSV、SVG、VTK，以及 PNG 云图和 GIF 动画 |
| 验证 | 解析解误差、网格收敛、离散守恒/能量收支、扩大域参考、[量子双缝与论文数字化曲线对照](../case/quantum_double_slit/README.md) |

默认多项式次数通常为 `p=3`。光滑问题的实际收敛阶取决于方程、通量、边界和时间误差，不能统一宣称四阶；各算例给出实际结果。

### 安装与运行

从项目根目录运行；已有 `venv` 时直接激活，否则先创建：

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 查看入口参数并运行一个算例
python -m case.ringleb --help
python -m case.ringleb --n 8 --p 3 --time .1

# 完整回归测试
python -m unittest discover -s tests -v
```

`requirements.txt` 统一包含数值计算、绘图和声学后处理依赖；运行时可用相应入口的 `--no-plot` 关闭绘图。Gmsh 网格生成另外需要 PATH 中的 `gmsh` 可执行文件，读入已有网格无需调用 Gmsh。

`--n` 通常表示每个方向的单元数，`--p` 为多项式次数；不同入口的参数以 `--help` 为准。Cartesian 每单元有 `(p+1)^d` 个解点。部分入口提供 `--threads`、`--device`、`--cfl`；默认的小网格计算通常使用 CPU 单线程。

### 适用范围与待支持功能

- Euler 尚无激波限制器或正性保持器；非物理密度/压力会报错。Cartesian 可选通量去混叠，非结构入口使用积分点通量求值；去混叠不替代激波捕捉。
- 二维非结构离散实现 DG/FR-DG 成员，尚无完整 VCJH 参数族或非共形面。三维圆射流另有共形曲边六面体的原生分组路径。
- 公共 NS 黏性接口支持 Cartesian 及二维曲边上的 LDG 和 BR1 加惩罚。通用 Cartesian 二阶接口尚无 Neumann 或 Robin 配置。公共 Cartesian NS 提供三向周期或 y 向恒温无滑移壁面，二维曲边 NS 由边界回调处理壁面及远场。圆射流的三维曲边六面体后端支持 LDG 和 WALE。
- 固定网格斜向背景流直接复用 PML 属于数值实验，其一般稳定性和长时间完美匹配尚未证明。

## 模块分工与计算流程

```text
case/                         初值、解析解、物理参数、边界组装、命令行入口
  ↓ 组装
fr/equations/                 物理方程、特征速度与诊断
fr/fluxes.py + boundaries.py  公共界面通量与边界回调
  ↓ 空间离散
fr/core.py                    CartesianFR：1–3 维张量积 FR-DG
fr/second_order.py            Cartesian LDG / BR1加惩罚二阶算子
fr/viscous.py                 NS公共黏性接口、曲边LDG / BR1加惩罚
fr/unstructured.py            MeshFR2D：二维曲边 DG/FR-DG
  ↓ 半离散右端 rhs(U,t)
fr/time.py                    RK4 / SSPRK(4,3) / 自定义步进
  ↓ 结果与诊断
fr/output.py + plotting.py    数据导出、云图和动画
```

`fr/operators.py` 提供 Gauss 点、插值/微分矩阵和 Radau 修正；`fr/reference.py` 提供二维参考单元基与积分规则；`fr/mesh.py` 管理几何和邻接；`fr/gmsh.py` 提供网格生成工具。算例模块可以安全导入，导入时不会启动计算。

非周期 `CartesianFR` 可通过 `active_cells` 指定与单元网格形状相同的流体掩码。`solid_boundary(coords, inside, axis, side, t)` 返回流固界面的外侧状态，`side` 从流体单元指向固体。固体单元不参与残差更新、积分及 CFL 扫描。外域仍由 `boundary` 处理。

### 公共 Navier–Stokes 与执行预配置

`fr/equations/navier_stokes.py` 的 `NavierStokes` 提供理想气体（R=1）、常黏度、
Stokes 假设的应力、Fourier 导热及声学/显式黏性联合步长限制；也可以通过
`make_equation('navier-stokes', dim=3, mu=..., prandtl=.71)` 构造。

`fr/navier_stokes.py` 的 `CartesianNavierStokes` 组装三维 FR/Rusanov 与所选黏性算子。
`viscous_scheme='ldg'`为默认互补迹LDG，`'br1-penalty'`选择平均迹加跳跃惩罚，
由独立的`penalty=4.`指定惩罚系数。两者均支持Torch及`native-p3`。
`boundary='periodic'` 为三向周期；`boundary='isothermal-channel'` 为 x/z 周期、
y 向静止无滑移恒温壁面，须指定 `wall_temperature`，包含静止壁机械功通量修正。
`boundary='open'` 为三向非周期路径，Torch 参考实现要求按
`(coords, inside, axis, side, t)` 提供 `inviscid_boundary` 和 `viscous_boundary`。
前者返回外侧守恒状态，后者返回黏性算子的原始变量边界值。
圆射流算例另提供原生边界参数和入口面坐标，供 `native-p3` 的对流、LDG 和 SGS 步长扫描使用。
`forcing` 是均匀 x 向单位体积力，动量源为 G、能量源为 Gu，默认为零。

```python
import math
import torch
from fr import CartesianNavierStokes

model = CartesianNavierStokes(
    (8, 8, 8), ((-math.pi, math.pi),)*3, p=3,
    mu=1/1600, prandtl=.71, boundary='periodic', viscous_scheme='ldg',
)
x, y, z = model.s.coords
velocity = torch.stack((torch.sin(x)*torch.cos(y)*torch.cos(z),
                        -torch.cos(x)*torch.sin(y)*torch.cos(z),
                        torch.zeros_like(z)), -1)
# 此处仅演示接口；完整 Taylor–Green 基准还需配置一致的压力/密度初值。
U = model.soa(model.eq.conservative(1., velocity, 1/(1.4*.1**2)))
stepper = model.make_stepper('native-p3')
valid, dt = stepper.scan(U, cfl=.1)
U, valid, next_dt = stepper.advance_finish(U, 0., dt, cfl=.1)
```

| 预配置 | 范围与行为 |
|---|---|
| `make_stepper('torch')` | 独立参考实现，SSPRK43；支持 Cartesian 任意阶、设备及对流通量去混叠 |
| `make_stepper('native-p3')` | CPU FP64、AVX2/FMA、p=3、SoA；4×4×4组、私有halo/scratch、对流/所选黏性方法/局部RK融合 |

两者都返回可调用的 `advance(U,t,dt)`；接入 `integrate` 时使用
`method=lambda rhs,U,t,dt: stepper(U,t,dt)` 适配其四参数接口。
`model.rhs` 始终为独立 Torch 参考；native 的 `stepper.plan(U)` 返回公共原生 RHS。
原生 `scan` 计算有效性和时间步，`advance_finish` 返回状态、有效性与下一时间步，
可选传入 `NativeMeanAccumulator(model).zeros()` 累计12场矩：ρ、u/v/w、p、T、uu/vv/ww/uv/uw/vw。
无效步必须丢弃，其可选统计缓冲可能已部分更新。
原生 RK 步进器复用两块中间阶段缓冲。默认返回独立的完整步状态，长跑调用者可用
`advance_finish(U, t, dt, cfl, out=next_state)` 提供预分配的下步缓冲，在有效步后交换两块状态。
`next_state` 必须与输入和统计缓冲区分离。

恒流量是显式选项：`make_stepper('native-p3', constant_mass_flux=True)`，
也适用于 Torch；它保持初始的体积平均ρu，而非设置一个新的目标值，且要求 `forcing=0`。
默认不启用约束，适合无驱动周期流动。采样起止、初场、扰动、检查点和运行调度属于算例。

native 边界处理默认 `boundary_mode='separate'`，在组内分别遍历内部与边界面/单元，
复用 scratch，不新增全域边界数组或同步；`'fused'` 保留为性能和正确性对照。
`make_stepper('native-p3', group_packet=0)` 默认静态切分融合计算的空间组。
正整数让线程每次领取相应数量的连续组，共用现有的线程局部工作区。
不支持的阶数、设备或边界会明确报错，不静默忽略配置。
Rusanov/Roe 界面和体/面通量去混叠在这两条执行路径中均为公共可选项，见下节。
原生对流和 LDG 在原始变量转换中复用 FP64 密度倒数，Rusanov 面通量也用该倒数计算声速。
与逐项除法相比，乘法形式会产生末位舍入差异。
在解点直接计算体通量时，原生对流按单元、分量计算通量并立即做导数和面提升，
中间体通量只占一块 64 点临时区。启用体通量过积分时，体通量先经过求积和投影。
Cartesian 和曲六面体原生后端通过 `fr/native/rk.py` 共用 SSPRK(4,3) 阶段调度。后端管理缓冲区，在阶段回调中融合空间残差和状态更新，并处理恒流量归约、滤波或 CFL 检查。网格初始化生成几何类型和度量，构造推进器时选择对应的 SGS 模板实例。需输运湍流变量的 RANS 方程可为时间推进提供自己的状态和残差。槽道一维定常 RANS 与轴对称薄剪切层射流 RANS 分别采用非线性求根和空间推进。

几何可包含非均匀单元宽度。原生实现位于 `fr/native/cartesian_ns/`，导入不编译，
首次构造时按源码、头文件、编译参数和 Torch 版本缓存到 `/tmp/fr-cartesian-ns-native/`。
线程数由 `torch.set_num_threads` 控制；分组计划/步进器的调用需串行，不共享给并发任务。

### 公共 NS 对流模式

`CartesianNavierStokes` 的界面通量和去混叠是两个独立选项，各算例只传参，不复制算法：

| 参数 | 默认值 | 可选模式 |
|---|---|---|
| `interface_flux` | `'rusanov'` | `'roe'` |
| `anti_alias` | `'none'` | `'flux'`、`'surf-flux'`、`'flux, surf-flux'` |
| `quadrature_order` | `None` | 每方向 Gauss 求积点数，至少 `p+1`；p=3 默认5点 |

```python
from fr import CartesianNavierStokes

# 原计算方式：Rusanov 界面、无去混叠；Gauss 解点、Radau 修正、LDG 黏性。
base = CartesianNavierStokes((16, 16, 16), ((-1., 1.),)*3, p=3)

# 显式启用公共模式；其他算例可以使用相同参数。
optional = CartesianNavierStokes(
    (16, 16, 16), ((-1., 1.),)*3, p=3,
    interface_flux='roe', anti_alias='flux, surf-flux', quadrature_order=6,
)
stepper = optional.make_stepper('native-p3')  # 或 'torch'
```

Roe 只替换界面数值通量；Gauss 解点、Radau 修正和黏性方法不变。
过积分会改变单元内部及/或界面上的对流通量求值/投影，但不增加解自由度，
不改变 SGS、黏性离散或时间推进。非线性有理通量的有限点求积只能减轻混叠。
原生核在计划创建时选择缓存的特化；未启用时不分配加密求积场，不执行过积分。

公共实现为 `fr.fluxes.make_numerical_flux`、`Euler.absolute_jacobian_action`、
`CartesianFR`、`fr.operators.overintegration`，native 对应
`fr/native/cartesian_ns/kernels/roe.hpp` 和 `dealiasing.hpp`。
`TaylorGreenVortex`、`TaylorGreenVortexLES` 的类/运行入口直接转发这些选项；
其默认值仍为 Rusanov、无去混叠。CLI 可用 `--interface-flux roe` 和
`--anti-alias 'flux, surf-flux' --quadrature-order 6` 显式选择。
数值模式写入运行配置，续算时检查一致性；旧的默认 Rusanov 检查点仍可读取。

### Cartesian FR-DG 离散

Cartesian 离散对应 Huynh (2007), *A Flux Reconstruction Approach to High-Order Schemes Including Discontinuous Galerkin Methods* 中的 FR-DG 方法。

- Cartesian 张量积单元，张量积 Legendre–Gauss 解点，重心 Lagrange 插值和微分。
- 论文式 (3.8)：`F = f^D + (f*_L-f^D_L)g_L + (f*_R-f^D_R)g_R`。
- `g_L=(-1)^p(P_p-P_{p+1})/2`，`g_R=(P_p+P_{p+1})/2`。在 Gauss 解点用等价的 Radau 导数 `g'_L=-l_i(-1)/w_i`、`g'_R=l_i(1)/w_i` 实现。
- 面上由插值得到左右**状态**后计算所选公共通量（例如 Rusanov）；修正量中减去的是插值得到的**离散通量**，保证非线性情形下的离散守恒。
- 按论文第 VIII 节逐空间方向分别重构，乘物理尺度 `2/h` 后相加。
- 时间推进与空间离散分离。双曲算例通常默认 SSPRK(4,3)，薛定谔算例使用 RK4；算例不通过精确残差抵消制造参考解。

### Cartesian 回调与时间推进

#### 可选通量去混叠

`CartesianFR` 默认 `anti_alias='none'`，保留原计算路径。可分别开启体通量、面通量，或同时开启：

```python
eq = Euler(2)
solver = CartesianFR(
    (16, 16), ((0., 1.), (0., 1.)), p=3,
    flux=eq.flux, numerical_flux=rusanov_flux(eq.speed), periodic=True,
    anti_alias='flux, surf-flux',
    quadrature_order=5,
)
```

`anti_alias` 支持 `'none'`、`'flux'`、`'surf-flux'`、`'flux, surf-flux'`。

- `flux`：沿所有参考坐标方向将状态插值到额外 Gauss 点，计算非线性通量，再以加权 L2 投影回原 `P_p`/张量积 `Q_p` 空间。求导和面修正均使用投影后的离散通量，保持守恒。
- `surf-flux`：将面状态及坐标插值到额外切向积分点，在那里调用边界条件、物理面通量和公共通量回调，再沿切向投影公共通量。1D 的面没有切向方向，此开关无额外操作。
- `quadrature_order` 是每个方向的 Gauss **点数**，必须为至少 `p+1` 的整数。默认 `ceil((3*p+1)/2)`，足以精确计算仿射单元上二次多项式通量的 L2 投影积分。例如 `p=3` 时默认 5 点。Euler 通量为有理函数，有限点数通常只能降低混叠，需按精度需求提高点数。

自由度、输出节点、时间积分和 CFL 估计不变；源项仍在原解点计算。本选项不保证正性或激波稳定性，也不自动去混叠自定义源项。自定义回调应支持额外积分点对应的张量形状；面坐标与面状态同步加密。CUDA 及求导通过同样的张量运算执行，但实际性能依赖硬件。

计算和临时内存会增加：设 `n=p+1`、积分点数为 `q`，体通量求值点数由 `n^d` 增至 `q^d`，面通量点数由 `n^(d-1)` 增至 `q^(d-1)`，另有插值/投影矩阵乘法。`p=3,q=5` 时二维体点数为原来的 `25/16`，三维为 `125/64`；这些是点数比例，不是运行时间倍数。线性问题通常无需开启。

二维 `MeshFR2D` 已在积分点求体通量并进行弱形式积分；其既有 `quadrature_order` 同时控制体、面积分点数，默认值保持不变。这里新增的 `anti_alias` 开关仅属于 `CartesianFR`，不改变非结构入口。

目前通用空间离散支持 1–3 维 Cartesian 张量积网格，每个方向可设置不同单元数和区域范围，默认单个方向等距；可通过 `edges` 指定非均匀单元边界。所有方向使用相同多项式次数。曲边和非结构二维网格使用独立的 `MeshFR2D` 接口，见下文。

#### 用 lambda 配置通量

以下代码可以直接运行，展示一维周期平流 `u_t + (2u)_x = 0`：

```python
import torch
from fr import CartesianFR, integrate

s = CartesianFR(
    cells=(16,), bounds=((0., 1.),), p=3,
    flux=lambda U, axis: 2*U,           # 解点物理通量
    face_flux=lambda U, axis: 2*U,      # 面上物理通量；省略则使用 flux
    flux_pair=lambda Fminus, Fplus: Fminus,  # 正速度的迎风公共通量
    speed=lambda U, axis: torch.full_like(U[..., 0], 2.),
    periodic=True,
)
U0 = torch.sin(2*torch.pi*s.coords[0])[..., None]
U, stats = integrate(
    s.rhs, U0, final_time=.1,
    dt=lambda U, t: s.timestep(U, cfl=.15), method='ssprk43',
)
```

维数由 `cells` 的长度确定，例如二维 `(8,12)`、三维 `(4,6,8)`，并提供对应数量的 `bounds`。状态张量布局统一为 `[*单元维度, *解点维度, 变量]`，标量方程也保留末尾长度为 1 的变量维度；`s.coords` 是物理坐标张量的 tuple，`s.shape` 是去掉变量轴后的形状。数值计算默认使用 float64 解点，用户可直接据此构造初值。

通量接口约定如下：

| 回调 | 参数与返回值 |
|---|---|
| `flux(U, axis)` | 输入守恒状态，返回同形状的正坐标方向物理通量 |
| `face_flux(U, axis)` | 输入插值到面的状态，返回同形状物理通量；默认与 `flux` 相同 |
| `flux_pair(Fminus, Fplus)` | 输入两个同方向物理通量张量，返回同形状公共通量；与 `numerical_flux` 二选一 |
| `numerical_flux(minus, plus, axis)` | 输入两个 `Face`（具有 `.state`、`.flux`），返回公共通量，可访问状态和方向 |
| `boundary(coords, inside, axis, side, t)` | 返回域外状态，与 `inside` 同形状；`side=-1/+1` 表示下/上边界，`coords` 与 `inside` 的空间形状对应 |
| `speed(U, axis)` | 返回去掉变量轴后的非负最大特征速度，用于可选 CFL 估计 |

`minus` 始终为坐标较小的一侧，`plus` 为较大的一侧；即使在域下边界，传入的通量也沿正坐标方向，用户不需要乘外法向符号。`flux_pair` 不接收方向；需要按轴选择迎风侧时使用 `numerical_flux`。

仅有两个物理通量不足以构造一般非线性方程的 Rusanov 耗散，因为耗散还需要 `Uplus-Uminus` 和特征速度。对此可以使用富接口（所有入口同样接受 lambda）：

```python
from fr import CartesianFR, Euler, rusanov_flux

e = Euler(dim=3, gamma=1.4)
s = CartesianFR(
    cells=(4, 6, 8), bounds=((0., 1.),)*3, p=3,
    flux=lambda U, axis: e.flux(U, axis),
    numerical_flux=rusanov_flux(lambda U, axis: e.speed(U, axis)),
    speed=lambda U, axis: e.speed(U, axis),
    periodic=True,
)
```

`rusanov_flux(speed)` 返回的函数等价于：

```python
lambda minus, plus, axis: (
    .5*(minus.flux + plus.flux)
    - .5*torch.maximum(speed(minus.state, axis), speed(plus.state, axis))[..., None]
      *(plus.state - minus.state)
)
```

面通量用面状态重新计算；FR 修正中减去的仍是从单元内插值得到的离散通量。这两者对非线性方程通常不同，保留这种区别才能得到正确的守恒离散。公共通量需要满足一致性（相同两侧状态时还原物理通量）。

非周期边界可通过 lambda 给出域外状态，例如外流 `boundary=lambda coords,inside,axis,side,t: inside`，或给定解析状态 `boundary=lambda coords,inside,axis,side,t: exact(coords,t)`。`periodic` 可设为每方向 tuple，如 `(True,False)`，周期方向会绕过边界回调。

#### 四阶段三阶 SSPRK(4,3)

`ssprk43` 的阶段公式（`L=L(U,t)`）为：

```
u1 = u + dt/2 L(u,t)
u2 = u1 + dt/2 L(u1,t+dt/2)
u3 = 2/3 u + 1/3 u2 + dt/6 L(u2,t+dt)
u_next = u3 + dt/2 L(u3,t+dt/2)
```

阶段时间为 `t, t+dt/2, t+dt, t+dt/2`，边界回调使用各阶段时间。实现参考 [Gkeyll 官方 SSP 时间推进文档](https://gkeyll.readthedocs.io/en/latest/dev/ssp-rk.html)。该方法时间三阶、SSP 系数为 2：如果空间离散的前向 Euler 步在 `dt_FE` 下具有强稳定性质，那么此 RK 可在 `dt<=2*dt_FE` 下继承该性质。这个条件不自动使无限制器的高阶 Euler FR 格式具有正性或 TVD 性质。当前默认 CFL 保持为 0.15。

`integrate` 接受固定 `dt`，也接受 `dt(U,t)` 回调；最后一步截断到终止时间。自定义 RK 可以传入 `method=lambda rhs,U,t,dt: ...`；`validate(U)` 可用于每步前和结束时验证状态，如 Euler 的 `e.valid`。

### 物理方程与通量选择

一阶双曲方程拆分在 `fr/equations/`，物理通量与数值界面通量独立选择：

| 方程 | 文件 | 状态变量顺序 | 工厂名称 |
|---|---|---|---|
| 非线性 Euler | `fr/equations/euler.py` | `rho, rho*u_1, ..., rho*u_d, E` | `euler` |
| 完整线化 Euler | `fr/equations/linearized_euler.py` | `rho', u'_1, ..., u'_d, p'` | `linearized-euler` |
| Maxwell | `fr/equations/maxwell.py` | `Ex, Ey, Ez, Hx, Hy, Hz` | `maxwell` |
| 等熵声学特例 | `fr/equations/acoustics.py` | `p', u'_1, ..., u'_d` | `acoustics` / `convected-acoustics` |

统一提供 `eq.flux(U,axis)`、`eq.speed(U,axis)`、`eq.valid(U)` 和 `eq.nvars`。这些是公共可调用函数，可直接传入 FR，也可用 lambda 包装。Euler 和线化 Euler 支持 `dim=1/2/3`；Maxwell 保留六个场分量，网格可只使用其中一至三个空间方向。各测例负责初始条件、状态布局、边界和物理参数。

```python
from fr import CartesianFR, make_equation, make_numerical_flux

# 分别选择任一方程；下面的网格示例使用线化 Euler
# eq = make_equation('euler', dim=2, gamma=1.4)
# eq = make_equation('maxwell', epsilon=1., mu=1.)
eq = make_equation('linearized-euler', dim=2,
                   mean=(.3,.2), rho0=1., p0=1/1.4, gamma=1.4)
mesh = CartesianFR((8,8), ((0.,1.),)*2, p=3,
                   flux=eq.flux,
                   numerical_flux=make_numerical_flux('rusanov',eq),
                   speed=eq.speed, periodic=True)
```

`make_numerical_flux(name,eq)` 支持 `central`、`rusanov`、`lax-wendroff`；提供特征绝对 Jacobian 的线化 Euler、声学、Maxwell 还支持 `roe` / `upwind`。Cartesian 非线性 Euler/NS 已提供 Roe 平均特征分解，声学波加宽度 0.05c 的二次熵修正；接触/剪切波使用 |u_n|。也可传入自定义 `lambda minus,plus,axis: ...`，原样返回。Lax–Wendroff 需要在实际时间步确定后调用 `prepare_step`，见下文工具说明。

完整线化 Euler 使用均匀背景 `rho0,p0,mean`，声速 `c0=sqrt(gamma*p0/rho0)`。独立的熵扰动 `rho' - p'/c0²` 和横向速度以背景流速对流；声学特例相当于令熵扰动为零。线化状态是扰动量，可为正或负。`from_acoustic` / `acoustic_state` 提供两种布局间的映射；线化方程的 `energy` 只统计声学能量，不包含独立熵扰动。

背景流PML算例的具体说明见[算例README](../case/acoustic_mean_flow_pml/README.md)。例如选择完整线化Euler：

```bash
python -m case.acoustic_mean_flow_pml --equation linearized-euler --validate
```

它仍使用同一个未经修改的 `SplitPML`。初始密度扰动取 `rho'=p'/c0²`，因此本脉冲应与等熵声学特例一致。测试另外验证了独立熵模态对流、线化通量与非线性 Euler 通量导数的一致性，以及旧导入路径兼容性。

含时薛定谔方程位于 `fr/equations/schrodinger.py`，通过 `Schrodinger(ldg, potential=...)` 或 `make_equation('schrodinger', ldg=..., potential=...)` 组装，状态为 `[Re psi, Im psi]`，直接提供 Hamiltonian 和演化右端；它使用下文的二阶 LDG 接口。

### 通量、边界与源项工具

各 case 自行传入框架回调，原有 lambda 接口继续可用。工具包括：

- `fr.fluxes.central`、`rusanov_flux(speed)`：中心与局部 Lax–Friedrichs 通量。
- `roe_flux(absolute_jacobian_action)`：传入 `abs(A) @ jump` 的方程实现；声学已提供精确特征分解。声学静止介质的 Roe 与特征迎风等价；Euler/NS 提供独立的 Roe 平均实现。
- `upwind_flux(velocity)`：常速度标量平流迎风；系统使用特征分解通量。
- `LaxWendroffFlux(flux)`：Richtmyer 半步界面预测器，再求物理通量。与 FR + RK 组合后不等同于经典二阶有限体积 Lax–Wendroff 格式，也不保证任意 CFL 下稳定。通过 `integrate(..., prepare_step=...)` 在每个实际步长确定后调用 `face.prepare_step(dt, mesh.h)`，包含末步截断。
- `fr.boundaries.extrapolate`、`prescribed(state)`、`per_face({(axis,side): callback}, default=...)`、`acoustic_wall`：分别为外推、给定状态、逐面组合和声学刚壁。已有 Maxwell PEC 回调仍可直接组合；周期边界仍通过网格 `periodic` 指定。
- `CartesianFR(..., source=lambda coords,U,t: ...)`：在每个 RK 子步添加体源；`fr.pml.SplitPML` 提供通量、边界包装和阻尼源项，支持张量积 1D/2D/3D 布局。已有二维声学及下文 TMz 圆柱散射验证，尚未验证一般三维 Maxwell PML。

声学 case 可通过 `--flux central|roe|upwind|rusanov|lax-wendroff` 选择。其他 case 现有的默认通量和入口保持原有行为，需要时可导入这些工厂自主组合。

### Cartesian 二阶 LDG 算子

`fr/second_order.py` 中的 `CartesianLDG`，在现有 1D/2D/3D Cartesian FR 网格上实现两步 LDG：先求 `G(U)`，再求 `D(F)`。内部面采用互补交替迹 `U_hat=U_minus`、`F_hat=F_plus`。周期边界或齐次 Dirichlet 边界下，Gauss 加权内积满足 `D=-G*`，因而 `〈U,D G U〉=-||G U||²`。这是半离散性质；RK4 时间离散不严格保概率或能量。

梯度布局为 `[*单元维度,*解点维度,变量,空间方向]`，保留各方向梯度和变量间耦合，供后续 NS 黏性应力、热通量使用：

```python
from fr import CartesianLDG

ldg = CartesianLDG(s, boundary=lambda coords,U,axis,side,t: U*0)
grad = ldg.gradient(U, t)
# viscous_flux(coords,U,grad,t) 返回与 grad 同布局的通量张量。
viscous_rhs = ldg.diffusion(U, t, constitutive=viscous_flux)
```

这里的 `boundary` 返回实际 Dirichlet 边界值，而非 Euler 接口中的外部状态；散度在这些边界取内部通量。这个通用Cartesian接口尚未提供Neumann/Robin条件。`CartesianBR1Penalty`提供相同的梯度/散度接口，标量`diffusion(U,t)`另加入跳跃惩罚；耦合本构的惩罚应由具体物理系统组装。一般本构回调的稳定性还需由具体物理模型保证，不能由标量扩散测试代替。

### 公共NS黏性算子

`fr/viscous.py`提供`ViscousConfig`与`make_viscous_operator(grid,equation,...)`，
支持1–3维Cartesian及二维曲边三角形/四边形/混合网格。
`scheme='ldg'`与`'br1-penalty'`使用相同的`gradient(W,t)`、`flux(W,G)`、
`evaluate(U,t)`及`rhs(U,t)`接口；W为速度和T=p/ρ，U为守恒量。
`evaluate`返回`(viscous_rhs,face_flux)`，曲边的面通量为外法向通量，Cartesian返回`None`。
应力和导热由`NavierStokes.viscous_flux_from_primitive`统一提供。

`boundary`返回原始变量边界值：Cartesian签名为`(coords,inside,axis,side,t)`，
曲边为`(coords,inside,normal,tag,t)`。曲边可另传
`normal_flux(coords,inside,normal,tag,t,flux)`，返回物理边界修正后的黏性通量。
恒温槽道的静止壁机械功修正仍由`CartesianNavierStokes`公共组装负责。
曲边native支持同类二维单元块的两种方法；混合网格使用Torch参考算子。
完整算法、支持矩阵和验证范围见[algorithm.md](algorithm.md)。

### 二维曲边与非结构网格

提供独立于 `CartesianFR` 的 `Mesh2D` / `MeshFR2D`。支持直边/曲边三角形、一般四边形及两者共形混合连接；单元无需正交、均匀或全局结构化编号。单元允许顺时针输入，读入时统一为逆时针。共享面自动建立邻接和积分点反向排列，材料及边界使用 Gmsh Physical 标签。现有笛卡尔测例保留原入口。

网格生成调用 PATH 中的 `gmsh` 可执行文件，不需要 venv 安装 Python gmsh、NumPy 或 meshio。已使用本机 Gmsh 4.12.1 实测；该版本在不规则四边形示例使用 Algorithm 8 时发生崩溃，示例已改用正常运行的 Algorithm 6 + Recombine。生成文件均保留 Physical 区域，读入器支持 **ASCII MSH 2.2 / 4.1**。支持完整 Lagrange 三角形和四边形，几何阶数 1–5；主要实测为一阶和三阶。二进制、serendipity 不完整单元、非 XY 平面网格和三维体单元会明确拒绝。要求共形连接，不支持悬挂节点、自适应非共形面或混合解阶；不负责修复这些网格。

`HexGeometry.read` 与二维求解器共用 ASCII MSH 解析，面向完整的二次曲边六面体（hex27）和边界四边形（quad9）。它计算高斯解点上的坐标、雅可比及逆变面积度量，返回朝外的面面积向量，并给出共形共享面的邻居及 Gauss 点重排。圆射流的 `native-hex-p3` 使用这些几何数据做原生分组 FR/LDG、WALE 和 SSPRK(4,3) 推进。

圆射流六面体内核按组间共享面数安排 OpenMP 批次，默认每批 8 个组。每组只为自有单元计算 LDG 梯度，并发布邻组所需的黏性 trace。面数据就绪时立即完成面修正。尚缺数据的单元只暂存残差和待修正面掩码，收尾时从只读 RK 输入重插值两侧守恒变量。组内共享面一次求通量并同时修正两侧。

从仓库根目录运行 `python -m case.round_jet_les.benchmark_interfaces <checkpoint.pt> --threads 8` 测量默认内核。网格默认取检查点同目录的 `mesh.msh`。基准报告九次测量的中位数和下一步步长扫描的挂起面数。稳态单步耗时包含下一步的步长扫描，可用 `--group-packet` 调整 OpenMP 批次大小。

默认内核在 Round Jet SP3 的 `tanh_width=0.08D` 第 300000 步检查点上实测 **83.70 ms/步**。网格有 28224 个六面体，`p=3`，`dt=0.003047290971`，开启 WALE 和模态滤波。i7-14700 绑 8 个 P 核，每批 8 组。组间 trace 和暂存残差的缓冲区共 56.8 MiB。开发时同一检查点的组合版与旧融合内核的单步最大绝对差为 2.665e-15。

#### 离散方法

依据 [Castonguay–Vincent–Jameson 的三角形 FR 论文](<A New Class of High-Order Energy Stable Flux Reconstruction Schemes for Triangular Elements.pdf>) 第 5.4 节，首先采用 VCJH 的 **c=0，即 DG 成员**。三角形使用完整 `P_p` 多项式空间，四边形使用张量积 `Q_p`。`p=3` 时每个三角形为 10 个自由度，每个四边形为 16 个自由度；面上积分点数另行确定。

`fr/reference.py` 构造节点基、导数和积分规则；`fr/mesh.py` 管理网格、Gmsh 高阶节点排列与邻接；`fr/unstructured.py` 预积分每个曲边单元的物理质量矩阵、体积项和面提升矩阵。曲边 Jacobian、物理法向和边长因子均来自等参映射，并检查节点、边及积分点的 Jacobian 为正。三角形使用 Duffy 变换的 Gauss 积分，体积与曲边积分过积分，质量矩阵通过 Cholesky 求解。

这里实现的是 DG/FR-DG 成员；非线性通量采用积分点求值以减少欠积分误差，与论文中一般的节点通量插值不完全相同。**未实现 c>0 的完整 VCJH 参数族，也未把该文线性、直边条件下的稳定性证明推广宣称到任意曲边非线性问题。**

已验证：参考单元 SBP 恒等式、曲边自由流保持、仿射解析解、全局边界通量收支、封闭 PEC Maxwell 半离散能量、三角形平流加密收敛，以及真实 Gmsh 2.2/4.1 三次曲边文件。

#### 程序构造与回调接口

```python
from fr import Mesh2D, MeshFR2D, make_equation, make_normal_numerical_flux

# 也可 mesh = Mesh2D.read('grid.msh')
mesh = Mesh2D.from_cells(
    points=[(0,0), (1,0), (1.1,1), (0,1), (2,0), (2,1)],
    cells=[(0,1,2,3), (1,4,2), (4,5,2)],
    regions=[1,1,2],
)
eq = make_equation('linearized-euler', dim=2, mean=(.3,.2))
solver = MeshFR2D(mesh, p=3, flux=eq.flux,
                  numerical_flux=make_normal_numerical_flux('roe',eq),
                  speed=eq.normal_speed,
                  boundary=lambda coords, inside, normal, tag, t: inside)
# 状态布局为 (solver.ndof, eq.nvars)，solver.coords 为各自由度的 (x,y)
```

`Mesh2D.rectangle(nx,ny,kind='tri'|'quad'|'mixed',jitter=.2,seed=...)` 可直接构造抖动的不规则网格；`.mapped(lambda x,y: (X,Y), order=3)` 升阶几何后应用平滑映射。`write_svg` 输出实际采样的曲边网格预览。

公共物理通量仍为 `eq.flux(U,axis)`。不规则网格的数值通量则为 `callback(minus,plus,unit_normal)`，返回沿当前单元**外法向**的通量；`NormalFace` 包含状态、该法向的物理通量、坐标、区域和曲线标签。公共方程新增 `normal_speed`，`make_normal_numerical_flux` 支持中心、Rusanov 和已提供法向特征分解的 Roe/迎风（非线性 Euler/NS 尚未提供一般法向 Roe；Cartesian Roe 不能直接替代此接口）。Cartesian 的 Lax–Wendroff 接口不直接套用于一般曲面。

边界回调为 `boundary(coords,inside,unit_normal,physical_tag,t)`，可使用 `fr.boundaries.per_tag` 逐标签配置。体源为 `source(coords,U,t,region)`，在体积分点求值。时间推进继续使用公共 RK4 / SSPRK(4,3)。开放边界平流例使用随时间变化的解析外部状态，不使用周期面配对。

### 验证组织

`tests/` 覆盖参考单元恒等式、多项式精确性、自由流保持、面通量平衡、非自治时间推进、解析解收敛、边界条件、PML 参考对照、二阶算子伴随性质与双缝指数推进验证。最近一次通用回归共 **83 项测试通过**，槽道专用回归另有 **23 项测试通过**。以下算例中的误差表是各自列明参数下的实测结果。


### 公共 SGS 模型长度工具

`fr.les.filter_width(grid, mode)` 和 `filter_width_scale(grid, mode)` 为三维
Cartesian SGS 提供模型长度与相对原 `h_eff/(p+1)` 的缩放，`h_eff=(hx hy hz)^(1/3)`。
`mode='dof'` 是原默认；实验性 `mode='gauss-center'` 取 `h_eff min|ξ_Gauss|/2`，
是等体积立方体中心到最近一维 Gauss 解点的距离。
偶数 p 含中心点，该模式会给零宽度，因此明确拒绝。
它不改变解网格分辨率，也不是额外的显式场滤波。
LES 算例通过 `--filter-width` 选择；native 应力、热通量及 CFL 扫描共享 runtime
宽度缩放，默认模式保持旧算例与检查点兼容。

实验性 `mode='half-dof'` 使用 `h_eff/[2(p+1)]`，对所有非负阶数有效；
相对原宽度的缩放为0.5，SGS黏性强度为原来的1/4。该模式改变模型长度，
不增加解自由度，也不能由Gauss求积的多项式精确次数推导为更高空间分辨率。


静态 Smagorinsky 与 Vreman 共用 `fr.les.EddyViscosity` 的偏应力和热通量。
`Smagorinsky(cs=0.1)` 采用 `μ_t=ρ(Cs Δ)² sqrt(2 Sᵈ:Sᵈ)`，
其中 `Sᵈ` 为三维去迹应变率。Cartesian native-p3 按模型编译专门化，
Cs 为运行时参数，完整速度梯度同时用于应力与扩散 CFL。
LES 算例支持 `--sgs smagorinsky --cs 0.1 --filter-width dof --filter-ratio 2`：
宽度为 `2 V_cell^(1/3)/(p+1)`，对应 HiFiLES 输入模板；倍率必须为有限正数，
默认 1，并在非默认时记录到运行配置以校验续算。
