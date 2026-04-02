# Agent Manager Status

## Current State
- **Date**: 2026-04-02
- **Status**: Active — Python 3 modernization in progress, goal: reproduce paper Fig. 4

## Milestone: Reproduce Fig. 4 (w0waCDM baseline constraints)
Paper: Schaan, Ferraro & Seljak 2021 (arXiv:2007.12795)
Target: LSST + Planck + CMB S4 lensing, w0waCDM, 10 bins, 50 ell bins, fsky=0.35

### Worker plan
1. **Worker 1**: Modernize infrastructure + science modules (headers, utils, universe, projection_kernel, parameters_fisher, cmb)
2. **Worker 2**: Modernize cmb_lensing_rec.py (vegas __func__ refactoring) and fisher_lsst.py (largest file)
3. **Worker 3**: Modernize drivers + mycorner.py, create clean Fig. 4 reproduction script, test run

## Session History

### Session 1 (2026-04-02) — Project initialization and planning
- Created `.agent/project-context.md` with LaSSI overview and mnu_de linkage
- Reviewed paper (arXiv:2007.12795) — Fig. 4 is baseline w0waCDM contours
- Thorough codebase exploration: 16K lines across 15 Python files
- Identified 335+ Python 2 → 3 incompatibilities
- Key issues: 262 print statements, 44 `__func__` state attrs, 9 `<>` operators, 20 reload() calls
- Drafted 3-worker modernization plan
- HPC modules documented in project context
