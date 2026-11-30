# Raw vs Supermodel CLI: 20261129-185637

Example `churn`, 3 repeat(s) per agent and arm, steps: eda_overview, eda_region, target_encoding, fe_missing_count, fe_user_aggregates, recall, reproduce, write_report. 2.1.332 (Claude Code), codex-cli 0.172.0, supermodel @ e4ff687.

Goal: the CLI arm is significantly faster and cheaper. Target saving 25%; a saving counts only if its 95% CI is above zero.

**Sample mode (apples to apples):** setup (setup, freeze, baseline, lightgbm) ran once per arm; each sampled task then ran 3× from a fresh copy of that arm's post-setup snapshot. The verdict covers the sampled tasks only, summed per repeat. Setup is reported separately below.

## Verdict (all sampled tasks, setup excluded)

| agent | metric | raw (mean) | cli (mean) | saved | 95% CI | verdict |
|---|---|---|---|---|---|---|
| claude:sonnet | time to completion | 16.3 min | 11.5 min | +29% | +25% to +34% | **SIGNIFICANT** |
| claude:sonnet | tokens, total (incl. cache reads) | 896,075 | 2,121,138 | -137% | -155% to -120% | **WORSE** |
| claude:sonnet | tokens, uncached (input + cache writes + output) | 178,847 | 308,069 | -72% | -81% to -66% | **WORSE** |
| claude:sonnet | cost | $0.97 | $1.65 | -69% | -77% to -63% | **WORSE** |

## Verdict per task

| agent | task | raw tokens | cli tokens | tokens saved (95% CI) | raw time | cli time | time saved (95% CI) |
|---|---|---|---|---|---|---|---|
| claude:sonnet | eda_overview | 69,017 | 55,656 | +19% (-4% to +31%) | 74s | 63s | +14% (-21% to +40%) |
| claude:sonnet | eda_region | 96,022 | 74,078 | +23% (+18% to +29%) | 72s | 46s | +37% (+13% to +54%) ✔ |
| claude:sonnet | target_encoding | 163,313 | 361,112 | -121% (-167% to -87%) ✘ | 3.0 min | 107s | +40% (+25% to +52%) ✔ |
| claude:sonnet | fe_missing_count | 118,719 | 297,338 | -150% (-163% to -140%) ✘ | 81s | 91s | -12% (-31% to +5%) |
| claude:sonnet | fe_user_aggregates | 109,022 | 435,779 | -300% (-380% to -230%) ✘ | 105s | 117s | -11% (-38% to +11%) |
| claude:sonnet | recall | 92,653 | 103,042 | -11% (-30% to +3%) | 69s | 72s | -4% (-30% to +24%) |
| claude:sonnet | reproduce | 123,188 | 475,266 | -286% (-370% to -226%) ✘ | 5.1 min | 2.1 min | +59% (+51% to +65%) ✔ |
| claude:sonnet | write_report | 124,142 | 318,868 | -157% (-243% to -86%) ✘ | 94s | 69s | +27% (+7% to +39%) ✔ |

✔ significant saving (≥ target, CI above 0); ✘ significantly worse; otherwise inconclusive.

## Setup (one-time, not in the verdict)

| agent | arm | tokens | cost | time | checks |
|---|---|---|---|---|---|
| claude:sonnet | raw | 489,365 | $0.50 | 3.2 min | 4/4 |
| claude:sonnet | cli | 910,211 | $0.60 | 3.1 min | 5/6 |

claude:sonnet, cost: the cli setup costs $0.10 more and the sampled tasks don't save any, so it isn't recovered.

claude:sonnet, time: the cli setup was no more expensive (-4s difference).

claude:sonnet, tokens: the cli setup costs 420,846 more and the sampled tasks don't save any, so it isn't recovered.

## Did each arm finish the work?

| agent | raw checks passed | cli checks passed | raw errors/timeouts | cli errors/timeouts | raw top-level .py files | cli top-level .py files | cli approvals per run |
|---|---|---|---|---|---|---|---|
| claude:sonnet | 24/24 | 47/48 | 0 | 0 | 4 | 0 | 0 |

## Flags

- **claude:sonnet**: the cli arm passed fewer task checks (98% vs 100% raw). Some of its savings may come from not finishing. Read the transcripts.

## Per step (medians across repeats)

Where the savings come from. Small per-step gaps are noise; the verdict above is what counts.

### claude:sonnet

| step | raw tokens | cli tokens | saved | raw time | cli time | saved | checks raw / cli |
|---|---|---|---|---|---|---|---|
| eda_overview | 69,041 | 47,709 | +31% | 80s | 61s | +25% | 3/3 / 6/6 |
| eda_region | 92,711 | 73,305 | +21% | 66s | 45s | +32% | 3/3 / 6/6 |
| target_encoding | 160,786 | 348,477 | -117% | 2.9 min | 101s | +43% | 3/3 / 6/6 |
| fe_missing_count | 118,970 | 294,058 | -147% | 79s | 88s | -11% | 3/3 / 9/9 |
| fe_user_aggregates | 101,779 | 456,787 | -349% | 93s | 110s | -18% | 3/3 / 6/6 |
| recall | 88,015 | 95,047 | -8% | 72s | 76s | -5% | 3/3 / 3/3 |
| reproduce | 123,898 | 444,700 | -259% | 5.4 min | 2.0 min | +63% | 3/3 / 6/6 |
| write_report | 125,383 | 296,934 | -137% | 103s | 64s | +38% | 3/3 / 5/6 |

