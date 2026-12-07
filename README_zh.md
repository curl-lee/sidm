# SIDM 引力俘获与碰撞演化

用逐轨道的动力学模型研究中心引力势中自相互作用暗物质迷你晕的形成与演化。

[English](README.md) · [中文综合报告](reports/SIDM_unified_research.pdf) · [主要结果](docs/results.md) · [计算复现](docs/reproducibility.md)

## 研究问题

两个未束缚粒子在中心势中碰撞后，一个可以落在束缚轨道上。本项目计算粒子的出生位置、轨道占据及后续碰撞和边界逃逸对包围质量的影响。三个阶段采用相同的经典、弹性、等质量散射定律。

```mermaid
flowchart TD
 A[未束缚 Maxwell 浴] --> B[弹性两体散射]
 B --> C[引力俘获] --> D[相空间注入]
 D --> E[轨道输运] --> F[后续碰撞]
 F --> G[轨道平均 Boltzmann 方程] --> H[长期轨道占据]
 H --> I[径向密度与质量] --> J[天体物理量级]
```

## 核心结果

- 在完整各向同性 Maxwell 浴和常截面下，单位束缚速度体积的源为 $Q_0=n_\infty^2\sigma_\chi/(\pi^2s^2)$。全空间初始源给出 $n_b\propto t r^{-3/2}$。透明有限壳的相位平均增长率在内、外区的斜率分别为 −1/2 和 −4。
- 对完整浴中的一个束缚靶，净粒子数产额在 $E=s^2$ 变号。自俘获、驱逐和蒸发改变数目，交换和内部散射输运能量与角动量。均匀束缚速度球的初始碰撞中，三分之一会蒸发一个粒子。
- 在 $T=100$，反射盒 A 的热平衡数目为 $N_*=60.495$。透明模型 B 在 $x_{\min}=0.004$ 下有 $N_*=368.820$，此时仍在增长。吸收模型 C 形成持续吞吐的稳态 $39.454$，其中 4.85% 具有 $E>s^2$。C 在 $T=8.69$ 达到终态质量的 95%，三项稳态指标从 $T=20$ 达标。这些数值依赖 C 的损失边界。Plummer 盒 D 检验扩展中心势下的热平衡。[模型条件与数据](docs/results.md)

## 科研图像

![自俘获、驱逐与按事件加权的蒸发积分](figures/overview/collision_rates.png)

![质量演化与弱束缚截断](figures/overview/mass_history.png)

![B、C 的能量角动量占据](figures/overview/occupation.png)

![散射壳内外的密度轮廓](figures/overview/density_profiles.png)

![碰撞通道竞争与局部净产额分界](figures/overview/dynamical_regions.png)

## 安装与快速运行

在仓库根目录使用 Python 3.11 或更新版本。快速 C 演示使用 8 × 3 个格、2¹⁴ 个提议样本。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
python examples/initial_capture.py
python scripts/reproduce_phase3.py --mode quick --model C
```

```python
from sidm.capture import capture_source
from sidm.collision_rates import self_capture_rate, ejection_rate
from sidm.evolution import evolve_distribution
from sidm.diagnostics import reconstruct_density

print(capture_source(), self_capture_rate(1.), ejection_rate(1.))
state = evolve_distribution("C", [0, .1, 1], ne=8, nj=3, level=14)
density = reconstruct_density(state, [.3, 1.])
```

## 复现计算

```sh
python scripts/reproduce_phase1.py --mode quick
python scripts/reproduce_phase2.py --mode quick
python scripts/reproduce_phase3.py --mode standard --model C
python scripts/reproduce_figures.py
python scripts/validate_all.py
sh scripts/build_report.sh
```

标准 C 计算采用论文的 24 × 9 网格、2²¹ 个样本。第三阶段 full 模式重算全部 22 个算例、独立粒子实验、细格和截断扫描、诊断表、算符缓存及 19 幅阶段图。新计算默认写入 `runs/`。综合报告使用 XeLaTeX、BibTeX、ctex 和 Fandol 编译。[全部命令、计算参数与验证状态](docs/reproducibility.md)

## 仓库与报告

| 目录 | 内容 |
|---|---|
| [src/sidm](src/sidm) · [examples](examples) | 公开接口、独立积分、求解器、粒子方法及可运行示例 |
| [configs](configs) · [scripts](scripts) | 边界与天体输入、三个阶段的计算命令 |
| [data](data) · [figures](figures) | 基准、轨迹、科学数表及插图 |
| [tests](tests) · [自动化验证](.github/workflows/tests.yml) | 物理回归与持续验证 |
| [docs](docs) · [reports](reports) | 符号、独立审查、历史论文与综合报告 |

阶段论文依次为[初始俘获](reports/phase1/capture/initial_capture.pdf)、[轨道占据](reports/phase1/occupation/orbital_occupation.pdf)、[径向密度](reports/phase1/density/capture_density.pdf)、[完整重推导](reports/phase1/derivation/SIDM_capture_density_full_derivation.pdf)、[后续碰撞](reports/phase2/SIDM_collisional_evolution.pdf)及[长期演化](reports/phase3/SIDM_long_term_evolution.pdf)。[综合报告源文件](reports/unified/main.tex) · [理论框架](docs/theory.md) · [数值方法](docs/numerical_methods.md) · [验证](docs/validation.md)

## 研究状态与适用范围

项目处于持续研究阶段，当前版本 0.3.0，尚未经正式同行评审。背景与中心引力势按模型给定。年轻或弱束缚轨道可能保留相位，密度斜率依赖边界。将质量和透镜结果用于天体时，需要检查自引力及该天体的实际几何。公开分发的许可证由作者决定。[适用范围](docs/limitations.md) · [路线图](ROADMAP.md)

双自由粒子注入、太阳自俘获及导热尖峰分别有相关文献。[Ebadi 与 Tanin](https://arxiv.org/abs/2507.11601) · [Zentner](https://doi.org/10.1103/PhysRevD.80.063501) · [Shapiro 与 Paschalidis](https://doi.org/10.1103/PhysRevD.89.023506) · [文献导读](docs/literature.md)
