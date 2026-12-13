# Are Some NHS Hospitals Really Worse? Funnel Plots and a Bayesian Hierarchical Model

NHS England publishes a mortality ratio (the SHMI) for every non-specialist acute trust. A trust can look worse than average just by chance. This project uses the latest data (discharges July 2025 to June 2026, **117 trusts, 280,400 deaths**) to separate real differences from noise.

## What it does

1. **Data quality checks.** It finds a trust whose SHMI fell from 0.93 to 0.53 in seven months, which is almost certainly missing records.
2. **Rebuilds NHS England's funnel plot** (exact Poisson and over-dispersion limits) from scratch. **All 117 bandings match** the published ones.
3. **Bayesian hierarchical model** in PyMC (Poisson likelihood, non-centred random effects), checked with R-hat, effective sample size, divergences and a posterior predictive check.
4. **Shrinkage and rank uncertainty.** Each trust gets a 95% interval for its rank, not just one league-table position.
5. **Deprivation.** Tests whether patients' deprivation explains the differences between trusts.
6. **Regression to the mean.** Checks whether trusts flagged one year are flagged again the next.

## Main findings

- Trusts vary far more than chance allows (over-dispersion factor 12.9). Their true mortality ratios range from about **0.79 to 1.26** (middle 95%).
- Ranks are very uncertain. The median trust's 95% rank interval spans **24.5 places**, and only 11 trusts are confidently in the top or bottom 10.
- The Bayesian model agrees with every NHS flag. It also flags **5 large trusts** whose consistent 12-16% excess sits just inside the NHS's deliberately wide funnel.
- Deprivation has a real but small effect: **+2.2% mortality per 10 points** more patients from the most deprived areas, explaining only 7% of the variation.
- **7 of 10** trusts flagged "higher than expected" in 2024/25 were flagged again in 2025/26. Most flags reflect persistent differences.

![Funnel plot](output/chart_funnel.png)

## Repository structure

```
hospital_mortality_bayesian.py   The full analysis (9 steps, with comments)
make_charts.py                   Draws the four charts
data/                            NHS England SHMI files used (Open Government Licence)
output/                          Results tables and charts
report/                          The full write-up (PDF)
```

## How to run

```
pip install -r requirements.txt
python hospital_mortality_bayesian.py
python make_charts.py
```

## Data and licence

Data: NHS England (2026) *Summary Hospital-level Mortality Indicator (SHMI), July 2025 - June 2026*, published 12 November 2026, under the Open Government Licence v3.0. Counts are rounded to the nearest 5 by NHS England.

Code: MIT (see `LICENSE`).
