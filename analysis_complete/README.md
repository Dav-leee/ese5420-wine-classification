# Analysis Complete — Wine classification

## 先看这里（中文）

- 这次作业要提交的是本文件夹中的 `draft.pdf`：正文 4 页，参考文献 1 页。
- 原来的 checkpoint 和 early draft 没有被覆盖；新版代码、结果、论文都在这里。
- 在 PyCharm 中使用之前跑通的解释器，右键运行 `run_analysis.py` 即可。
  实验已经完整运行过，现有结果会自动复用，不会再次训练所有模型。
- `run_analysis.py` 负责实验：20 组随机噪声、7 个水平、相同的嵌套交叉验证、近邻分析。
- `summarize_analysis.py` 负责统计：区分噪声波动和酒样 bootstrap，直接计算模型差值的区间。
- `check_results.py` 负责独立核验：检查调参选择、预测完整性、核心差值和配对区间。
- `build_paper.py` 负责论文：从结果表读取数字，调用 LaTeX 编译器生成 PDF。
  跑实验不需要安装 LaTeX；当前 PDF 已经生成，可以直接打开。
- 不要把“20 个噪声种子”和“交叉验证重复 20 次”混为一谈：前者改变随机输入，
  后者改变训练/验证划分；两者都仍然使用同一批 178 个酒样。
- 主要结果：加入 100 个噪声输入，kNN 平均下降 9.15 个百分点，逻辑回归下降
  4.06 个百分点。两者下降幅度之差为 5.09，条件配对区间为 [3.29, 6.79]。
  20 个种子下，这个下降幅度之差均为正；不能据此声称在所有数据集上都成立。
- 图上的噪声 SD 表示换一组噪声后的波动；表里的 95% 酒样区间是固定已训练模型后的
  条件估计，不包含重新抽取训练数据、重新训练模型的全部不确定性。
- 这批新文件尚未上传到 GitHub 或 Canvas。请先阅读 PDF，再提交。

This folder extends the baseline checkpoint in response to the November 24
draft feedback. The original `baseline_checkpoint` and `early_paper_draft`
folders are unchanged. Author: Kewei (individual course project).

## Run in PyCharm

1. Open this folder, or open `run_analysis.py` from the existing project.
2. Select the same Python 3.10 interpreter used for the successful baseline.
3. Right-click `run_analysis.py` and choose Run. No arguments are needed.
4. Completed conditions are reused. A finished run prints the audit and headline
   results, then writes tables and figures into `outputs`.

From a terminal with this folder as the working directory:

```powershell
python -m pip install -r requirements.txt
python run_analysis.py --validate
python run_analysis.py
python check_results.py
```

`--workers 4` reduces concurrent CPU use. The default is at most eight worker
processes, with one numerical-library thread per worker. No GPU is needed.
On the task computer, the complete experiment took approximately four minutes,
excluding reporting and PDF compilation; timing on other computers will vary.

## What the program does

- Reads the original UCI Wine archive, checks its SHA-256 hash, dimensions,
  labels, missing values and duplicate rows. It never silently substitutes data.
- Generates 20 independent 178-by-200 standard-normal noise matrices using
  seeds 5421–5440. For each seed, the levels 5, 10, 25, 50, 100, and 200 use
  nested prefixes of the same matrix. The zero-noise result is shared.
- Uses the same stratified outer 5-fold splits, repeated 20 times, for every
  condition. CV seed: 5420. Inner split seed: 6420 plus outer split index.
- Fits scaling only to the relevant training partition. Tunes kNN over odd
  k=1–31, and L2 multinomial logistic regression over C=10^-3 through 10^3.
  Inner scores average five validation-fold accuracies without weighting,
  exactly as in the original GridSearchCV. The first grid value wins ties.
- Scores only held-out predictions. Final repeat accuracies weight every wine
  equally, accounting for the unequal fold sizes of 35 and 36 wines.
- At 0 and 100 noise inputs, measures overlap of ten nearest training neighbors
  and the fraction from the test wine's cultivar. Ten is a diagnostic setting,
  independent of the tuned classifier k. No test wine can be its own neighbor.
- Saves each completed seed/level to `results`. A rerun resumes those files.
  The manifest refuses to combine changed code/settings with earlier runs.
- Calls `summarize_analysis.py`, which requires all 121 conditions to exist
  before producing final output. There are 24,300 outer model fits: 300
  zero-noise fits and 24,000 noisy fits. Inner search fits are additional.

The efficient kNN search sorts distances once per fold and reuses the ordering
for all candidate k values. `--validate` compares this implementation and the
logistic search against sklearn Pipeline + GridSearchCV for 9 configurations.
All candidate scores, winning parameters, and predictions must agree.

## How uncertainty is handled

These are different summaries, not interchangeable error bars:

1. **Noise-draw SD:** each seed contributes one mean across all 20 CV repeats.
   The SD of these 20 means measures sensitivity to the random added inputs.
   Zero noise has no noise-draw variation. Twenty copies of its predictions
   are used only to form paired contrasts, not as independent experiments.
2. **Conditional 95% wine-bootstrap interval:** average correctness over
   repeats and seeds for each wine, then resample wine IDs within cultivar
   10,000 times, preserving class counts. The same IDs are used for all models
   and conditions. Models are not refitted. The interval is conditional on
   the saved fits, folds and draws and does not capture full training-sample
   uncertainty or uncertainty over an unlimited population of noise draws.
3. **Paired contrasts:** calculate logistic minus kNN, and
   `(kNN at 0 - kNN at q) - (logistic at 0 - logistic at q)` for each wine
   before bootstrapping. Never subtract bounds of separate accuracy intervals.
   Positive difference in drops means kNN deteriorated more.

The figure's left accuracy panel uses noise SD; the right gap panel uses wine
intervals. All table captions specify their interval type. Individual-seed
paired intervals are also retained in `paired_by_seed.csv`.

## Files

| File or directory | Purpose |
| --- | --- |
| `run_analysis.py` | All model fits, noise generation and neighbor diagnostics |
| `summarize_analysis.py` | Audits, paired intervals, numeric tables and figures |
| `build_paper.py` | Generates numeric LaTeX macros and compiles the paper |
| `check_results.py` | Independently checks the endpoint arithmetic, paired bootstrap and tuning records |
| `draft.tex`, `neurips_2026.sty` | Paper source and unchanged official style |
| `draft.pdf` | Analysis Complete submission document |
| `results/` | 121 resumable condition files, settings and split assignments |
| `outputs/accuracy_summary.csv` | Accuracy means, wine intervals, noise SD and CV-repeat SD |
| `outputs/paired_summary.csv` | Model gaps and differences in drops, with paired intervals |
| `outputs/seed_results.csv` | Each of the 20 draws, without seed selection |
| `outputs/neighbor_summary.csv` | Retention, same-cultivar shares and purity drop |
| `outputs/all_predictions.npz` | Seed × level × model × repeat × wine predictions |
| `outputs/neighbor_per_wine.npz` | Seed × diagnostic × repeat × wine measurements |
| `outputs/fold_results.csv` | Outer-fold scores, selected parameters and inner scores |
| `outputs/audit.json` | Counts, baseline equivalence and uncertainty scope |

`class_recall.csv` is an exploratory class-level summary, not a headline claim
or a separate inferential analysis. Figures are exported as both PNG and PDF.

## Rebuild the paper

```powershell
python summarize_analysis.py
python build_paper.py
```

The second step requires Tectonic on PATH; experiment execution does not.
Alternatively run `python build_paper.py --numbers-only`, then upload
`draft.tex`, `neurips_2026.sty`, and `outputs/` to Overleaf and select `draft.tex`
as the main document. The official style is not modified. T1 font encoding
prevents the font substitution that occurred in the earlier XeTeX compilation.

To intentionally rerun every fit, rename `results` to a backup name before
running. Keep the backup if you need the original outputs. Do not mix results
from different code or settings. To regenerate only tables, figures and
intervals, run `summarize_analysis.py`; no fitting is needed.

## Submission and repository

The November 30 Analysis Complete assignment requests one updated `draft.pdf`.
The video is a later deliverable. This folder has not been uploaded to Canvas
or GitHub automatically. To update the existing repository, add this complete
`analysis_complete` directory (except `qa`, `.mplconfig`, `__pycache__` and logs).
Keep the existing baseline files to preserve the submitted checkpoint.

Dataset: Aeberhard and Forina, UCI Wine, CC BY 4.0,
https://doi.org/10.24432/C5PC7J .
Official template: https://neurips.cc/Conferences/2026/CallForPapers .
Style file SHA-256: c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a.

OpenAI Codex assisted with code, execution, checks, and writing. Kewei should
review the analysis and manuscript before submission.
