# SIDM 引力俘获与碰撞演化

[English](README.md)

两个未束缚暗物质粒子在中心势中碰撞，可留下一个束缚粒子。以下笔记从它的初始轨道出发，追踪再次碰撞如何改变相空间分布，并计算留下多少质量、分布在哪些半径。

| 阶段 | 研究笔记 |
|---|---|
| Phase 1 | [初始引力俘获、轨道注入谱与密度增长率](reports/phase1/SIDM_initial_capture.pdf) |
| Phase 2 | [自俘获、驱逐、蒸发与轨道平均碰撞方程](reports/phase2/SIDM_collisional_evolution.pdf) |
| Phase 3 | [长期非线性演化、径向密度与质量](reports/phase3/SIDM_long_term_evolution.pdf) |
| Supplementary | [补充推导、算法与验证](reports/supplementary/SIDM_supplementary_notes.pdf) |

[历史参考报告和源码](reports/reference/README.md) · [符号表](docs/notation.md)

Phase 2 从相对通量和散射角推导六个通道的事件率，再将末态增益与入射损失投影到轨道上。Phase 3 把跃迁核积入能量与角动量格，计算粒子数、径向密度和边界流失率。[理论推导](docs/theory.md) · [数值核验](docs/validation.md)

## 主要结果

完整 Maxwell 背景中的单靶净自俘获率在 $E=s^2$ 变号。长期行为还依赖角动量和边界。在 $T=100$，反射盒 A 已热化，透明模型 B 仍在积累弱束缚轨道，吸收模型 C 则以持续注入和流失维持 $N_*=39.45$。物理质量单位为 $\rho_\infty r_h^3$。[数据与模型条件](docs/results.md)

![边界条件与长期质量](figures/overview/mass_history.png)

![能量和角动量占据](figures/overview/occupation.png)

![束缚与自由密度](figures/overview/density_profiles.png)

## 运行与复现

在仓库根目录使用 Python 3.11 或更新版本。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/reproduce_phase3.py --mode quick --model C
python scripts/validate_all.py
```

完整计算、依赖和报告编译见[复现说明](docs/reproducibility.md)。模型采用固定势和外部粒子库。极弱束缚端、年轻轨道的相位及真实天体的损失边界仍限制质量预测。项目仍在研究中，许可证待作者决定。[验证记录](docs/validation.md) · [后续研究](ROADMAP.md)
