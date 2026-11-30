# Raw vs Supermodel CLI: 20261129-163938

Example `churn`, 1 repeat(s) per agent and arm, steps: setup, fold_check, freeze. 2.1.332 (Claude Code), codex-cli 0.172.0, supermodel @ 0fba120 **+ 25 uncommitted file(s)**.

Goal: the CLI arm is significantly faster and cheaper. Target saving 25%; a saving counts only if its 95% CI is above zero.

## Verdict

| agent | metric | raw (mean) | cli (mean) | saved | 95% CI | verdict |
|---|---|---|---|---|---|---|
| claude:sonnet | time to completion | 2.6 min | 2.2 min | +13% | – | inconclusive (fewer than 3 repeats) |
| claude:sonnet | tokens, total (incl. cache reads) | 294,026 | 696,679 | -137% | – | inconclusive (fewer than 3 repeats) |
| claude:sonnet | tokens, uncached (input + cache writes + output) | 68,454 | 94,998 | -39% | – | inconclusive (fewer than 3 repeats) |
| claude:sonnet | cost | $0.38 | $0.51 | -32% | – | inconclusive (fewer than 3 repeats) |

## Did each arm finish the work?

| agent | raw checks passed | cli checks passed | raw errors/timeouts | cli errors/timeouts | raw top-level .py files | cli top-level .py files | cli approvals per run |
|---|---|---|---|---|---|---|---|
| claude:sonnet | 3/3 | 2/3 | 0 | 0 | 0 | 0 | 1 |

## Flags

- **claude:sonnet**: the cli arm passed fewer task checks (67% vs 100% raw). Some of its savings may come from not finishing. Read the transcripts.
- claude:sonnet cli r1: the agent didn't freeze; the harness did. Count it as a failed step.

## Per step (medians across repeats)

Where the savings come from. Small per-step gaps are noise; the verdict above is what counts.

### claude:sonnet

| step | raw tokens | cli tokens | saved | raw time | cli time | saved | checks raw / cli |
|---|---|---|---|---|---|---|---|
| setup | 98,533 | 327,254 | -232% | 68s | 72s | -6% | 1/1 / 1/1 |
| fold_check | 81,555 | 293,633 | -260% | 21s | 37s | -79% | 1/1 / 1/1 |
| freeze | 113,938 | 75,792 | +33% | 65s | 24s | +63% | 1/1 / 0/1 |

