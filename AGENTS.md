# SIDM research development

This repository follows identical classical SIDM particles from two-body capture to a six-channel orbit-averaged evolution. Read [notation](docs/notation.md), [boundary models](docs/boundary_conditions.md) and [theory audit](docs/THEORY_AUDIT.md) before changing physics.

- Use positive specific binding E, signed mechanical energy epsilon, and the units in the symbol table. Respect archival APIs documented with signed energy. Distinguish cell counts, relative thermal occupations and orbit-number densities.
- Public entry points are in src/sidm/capture.py, collision_rates.py, evolution.py and diagnostics.py. Stage-specific modules include independent benchmarks. Configurations, immutable reference outputs, reports and figures live in configs, data, reports and figures.
- Verify the derivation, measure, pair factor and limiting cases before changing a formula. Preserve source history and the distinct forward vs inverse tests. Changes to kernels require single-event conservation, all-daughter gain/loss, equilibrium and open boundary accounting checks.
- Run the regression suite and a small fresh trajectory after solver changes. Recompute affected formal results at their documented resolution and seeds. Record new tables, manifests, report figure sources and model domains together.
- Keep original research outputs. Put new runs into separate directories. Publish only verified calculated quantities, document approximations and maintain compatibility across stages. [Reproduction commands](docs/reproducibility.md)

Use the [Phase 1 manuscript](reports/phase1/SIDM_initial_capture.pdf) as the notation and derivation baseline. Preserve its original PDF bytes. Phases 2 and 3 are the main continuations. Keep the principal derivations, assumptions and physical checks in the main text. Use the [supplement](reports/supplementary/SIDM_supplementary_notes.pdf) for extended algebra, quadrature and implementation details. Historical material belongs in the [reference archive](reports/reference/README.md). Build the active notes with `sh scripts/build_report.sh`.

研究报告采用简洁的理论物理研究笔记风格。正文必须保留所有核心公式的主要推导过程及物理解释；补充说明主要存放繁琐积分、重复代数步骤和数值实现细节。不得将报告精简为只有结论和公式的提纲。中文物理术语应自然、规范，并保持统一。
