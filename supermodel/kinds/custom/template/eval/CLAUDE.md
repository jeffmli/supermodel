This folder is the frozen evaluator and is root-owned after freeze. Do not edit, regenerate or "fix" anything here.
evaluate.py and the cases are written with the modeler before freeze. SUPERMODEL_TODO marks anything unfinished.
Cases: eval/cases/<split>/inputs/ (what methods see) and eval/cases/<split>/answers/ (what only the evaluator sees), one file per case in each with the same name.
Check details are persisted: describe the failure, never the case data.
If you think the scoring or a case is wrong, stop and explain why; only the modeler runs supermodel unfreeze.
