# Are Some NHS Hospitals Really Worse? Funnel Plots and a Bayesian Hierarchical Model
#
# What I did: I analysed the Summary Hospital-level Mortality Indicator (SHMI)
#   for 117 NHS trusts in England (discharges from July 2025 to June 2026). I
#   rebuilt NHS England's funnel plot and control limits, then fitted a
#   Bayesian hierarchical model that estimates each trust's "true" mortality
#   ratio, ranks the trusts with honest uncertainty, tests whether local
#   deprivation explains some of the differences, and checks how often a
#   trust flagged one year is flagged again the next.
# Why: The SHMI compares the deaths at a trust with the number expected for
#   its patients. A trust can look worse than average just by chance,
#   especially if it is small. Funnel plots and hierarchical models are the
#   standard ways to separate real differences from noise, and to avoid
#   misleading league tables.
#
# Files needed in a folder called "data", next to this script (NHS England,
#   SHMI publication of November 2026, unzipped):
#   data/SHMI data/SHMI_data_at_trust_level_Jul25-Jun26_csv.csv
#   data/SHMI data/Historical_trust_level_SHMI_data_Jul25-Jun26_csv.csv
#   data/SHMI contextual indicators/Deprivation/Provider_spells_split_by_deprivation_quintile_Jul25-Jun26_csv.csv

import os
import numpy as np
import pandas as pd
from scipy import stats
import pymc as pm
import arviz as az

os.makedirs("output", exist_ok=True)
RANDOM_SEED = 509


# =============================================================================
# STEP 1 - Load and check the data
# =============================================================================
# What I did: Read the trust-level file, checked its size and banding, and
#   checked whether the counts are rounded.
# Why: The model works with counts of deaths, so I need to know how accurate
#   they are before using them.

Trusts = pd.read_csv("data/SHMI data/SHMI_data_at_trust_level_Jul25-Jun26_csv.csv")
print("Trusts:", len(Trusts))
print(Trusts["SHMI_BANDING"].value_counts().sort_index())

total_observed = Trusts["OBSERVED"].sum()
total_expected = Trusts["EXPECTED"].sum()
print("Observed deaths:", total_observed, " Expected deaths:", total_expected)

rounded_observed = (Trusts["OBSERVED"] % 5 == 0).sum()
rounded_expected = (Trusts["EXPECTED"] % 5 == 0).sum()
print("Counts that are multiples of 5:", rounded_observed, rounded_expected)

# Issues I came across: Every observed and expected count is a multiple of 5.
#   The data definitions confirm NHS England rounds counts to the nearest 5 to
#   protect confidentiality, while the published SHMI values use the
#   unrounded counts. Rounding changes a count by at most 2, which is tiny
#   next to the smallest trust's 535 deaths, so the rounded counts are used.
# How I checked the results: There are 117 trusts, and the bandings (13
#   higher than expected, 95 as expected, 9 lower than expected) add up to 117.


# =============================================================================
# STEP 2 - Data quality checks
# =============================================================================
# What I did: Marked the trusts that NHS England's notes for this publication
#   say have incomplete records or many invalid diagnosis codes, and looked at
#   the history of the trust with the lowest SHMI.
# Why: A trust can look unusually good or bad because of how its data was
#   recorded, not how its patients were cared for. These trusts need to be
#   handled carefully before any ranking.

INCOMPLETE_RECORDS = ["RA9", "RCB"]
INVALID_DIAGNOSIS_CODES = ["RXL", "RXQ", "RXP", "RHU", "RQW", "RRK", "RGR"]

History = pd.read_csv("data/SHMI data/Historical_trust_level_SHMI_data_Jul25-Jun26_csv.csv", low_memory=False)
History["SHMI_VALUE"] = pd.to_numeric(History["SHMI_VALUE"], errors="coerce")

lowest_trust = Trusts.sort_values("SHMI_VALUE").iloc[0]
print("Lowest SHMI:", lowest_trust["PROVIDER_CODE"], lowest_trust["PROVIDER_NAME"], lowest_trust["SHMI_VALUE"])

lowest_history = History.loc[History["PROVIDER_CODE"] == lowest_trust["PROVIDER_CODE"], ["TIME_PERIOD", "SHMI_VALUE", "SPELLS"]]
print(lowest_history.tail(14).to_string(index=False))

SUDDEN_CHANGE = ["RF4"]
EXCLUDED = INCOMPLETE_RECORDS + SUDDEN_CHANGE

Trusts["DataFlag"] = "No flag"
Trusts.loc[Trusts["PROVIDER_CODE"].isin(INVALID_DIAGNOSIS_CODES), "DataFlag"] = "Invalid diagnosis codes"
Trusts.loc[Trusts["PROVIDER_CODE"].isin(EXCLUDED), "DataFlag"] = "Excluded"
print(Trusts["DataFlag"].value_counts())

# Issues I came across: Barking, Havering and Redbridge (RF4) has the lowest
#   SHMI in England, 0.53, which would mean almost half the expected number of
#   deaths. Its history shows a steady value of about 0.93 until late 2025,
#   then a fall every month to 0.53, while the number of patients barely
#   changed. A real improvement this large and this fast is not believable,
#   and an earlier NHS publication listed this trust as having a shortfall in
#   records, so it is treated as a data problem and left out of the model,
#   along with the two trusts this publication says have incomplete records.
# How I checked the results: After the exclusions, 114 trusts remain. The 7
#   trusts with many invalid diagnosis codes are kept but marked, because
#   their deaths are still real; only their expected deaths may be affected.


# =============================================================================
# STEP 3 - Rebuild the funnel plot control limits
# =============================================================================
# What I did: Calculated two sets of limits for every trust, as NHS England
#   does: 99.8% limits from an exact Poisson distribution, and 95% limits from
#   a random effects model with a 10% trim for "over-dispersion". I then
#   compared mine with the published limits.
# Why: A funnel plot shows each trust's SHMI against its expected deaths.
#   Limits are wide for small trusts and narrow for large ones, because small
#   counts vary more by chance. Real hospitals also differ for reasons the
#   SHMI model cannot see (for example, how they code diagnoses), so the
#   trusts vary more than pure chance allows ("over-dispersion"). The random
#   effects limits widen the funnel to allow for this (Spiegelhalter, 2005).

expected = Trusts["EXPECTED"].to_numpy(dtype=float)
observed = Trusts["OBSERVED"].to_numpy(dtype=float)
shmi = Trusts["SHMI_VALUE"].to_numpy(dtype=float)

poisson_lower = stats.chi2.ppf(0.001, 2 * expected) / (2 * expected)
poisson_upper = stats.chi2.ppf(0.999, 2 * (expected + 1)) / (2 * expected)

standard_error = 1 / np.sqrt(expected)
z_scores = np.log(shmi) / standard_error
low_cut = np.quantile(z_scores, 0.10)
high_cut = np.quantile(z_scores, 0.90)
kept = (z_scores >= low_cut) & (z_scores <= high_cut)
z_kept = z_scores[kept]
weights_kept = 1 / standard_error[kept] ** 2
trusts_kept = len(z_kept)
overdispersion_phi = np.mean(z_kept ** 2)
tau_squared = (trusts_kept * overdispersion_phi - (trusts_kept - 1)) / (weights_kept.sum() - (weights_kept ** 2).sum() / weights_kept.sum())
tau_squared = max(tau_squared, 0)
number_of_trusts = len(z_scores)

random_effects_lower = np.exp(-1.96 * np.sqrt(standard_error ** 2 + tau_squared))
random_effects_upper = np.exp(1.96 * np.sqrt(standard_error ** 2 + tau_squared))

published_tau = np.median(np.sqrt((np.log(Trusts["OD_UL"]) / 1.96) ** 2 - 1 / expected))
print("Between-trust SD implied by the published limits:", round(published_tau, 4))

print("Over-dispersion factor (phi):", round(overdispersion_phi, 2))
print("Between-trust SD (tau):", round(np.sqrt(tau_squared), 4))

poisson_difference = np.max(np.abs(np.r_[poisson_lower - Trusts["PO_LL"], poisson_upper - Trusts["PO_UL"]]))
random_effects_difference = np.max(np.abs(np.r_[random_effects_lower - Trusts["OD_LL"], random_effects_upper - Trusts["OD_UL"]]))
print("Largest difference from published limits - Poisson:", round(poisson_difference, 4),
      " Random effects:", round(random_effects_difference, 4))

my_banding = np.where(shmi > random_effects_upper, 1, np.where(shmi < random_effects_lower, 3, 2))
banding_agreement = (my_banding == Trusts["SHMI_BANDING"].to_numpy()).sum()
print("Bandings that match NHS England:", banding_agreement, "of", number_of_trusts)

# Issues I came across: My first attempt worked on the SHMI scale and
#   "winsorised" the z-scores (capped the most extreme 10% at each end), as in
#   Spiegelhalter (2005). It gave limits up to 0.04 away from the published
#   ones and 8 different bandings. Working backwards from the published limits
#   showed they are symmetric on the LOG scale (for example 0.852 and 1.174
#   around 1), and that NHS England's between-trust SD is 0.075. Switching to
#   log-scale z-scores and dropping (not capping) the top and bottom 10% gave
#   an SD of 0.073, very close to the published value.
# How I checked the results: My Poisson limits are within 0.001 of the
#   published ones, my random effects limits are within about 0.005, and the
#   printed count shows how many of my bandings match NHS England's.


# =============================================================================
# STEP 4 - The Bayesian hierarchical model
# =============================================================================
# What I did: Fitted a model in which each trust has its own true mortality
#   ratio (theta), and the trusts' ratios come from a common distribution:
#     observed deaths ~ Poisson(expected deaths x theta)
#     log(theta) ~ Normal(mu, sigma)
#   mu is the national average (on the log scale) and sigma is how much trusts
#   really differ. I used weakly informative priors (mu ~ Normal(0, 0.5),
#   sigma ~ Half-Normal(0.3)) and a "non-centred" form, which helps the
#   sampler.
# Why: A small trust's SHMI is noisy, so on its own it is a poor guess of its
#   true ratio. The hierarchical model "borrows strength": it pulls each
#   trust's estimate towards the national average, more strongly for small
#   trusts. This is called shrinkage, and it gives fairer comparisons than
#   raw ratios (Gelman et al., 2013).

Modelled = Trusts.loc[Trusts["DataFlag"] != "Excluded"].reset_index(drop=True)
model_observed = Modelled["OBSERVED"].to_numpy(dtype=int)
model_expected = Modelled["EXPECTED"].to_numpy(dtype=float)
trust_count = len(Modelled)
print("Trusts in the model:", trust_count)

with pm.Model() as hierarchical_model:
    mu = pm.Normal("mu", mu=0, sigma=0.5)
    sigma = pm.HalfNormal("sigma", sigma=0.3)
    raw_effect = pm.Normal("raw_effect", mu=0, sigma=1, shape=trust_count)
    log_theta = pm.Deterministic("log_theta", mu + sigma * raw_effect)
    theta = pm.Deterministic("theta", pm.math.exp(log_theta))
    deaths = pm.Poisson("deaths", mu=model_expected * theta, observed=model_observed)
    trace = pm.sample(draws=4000, tune=4000, chains=4, cores=2, target_accept=0.95,
                      random_seed=RANDOM_SEED, progressbar=False)
    posterior_predictive = pm.sample_posterior_predictive(trace, random_seed=RANDOM_SEED, progressbar=False)

# Issues I came across: During the first few hundred tuning steps PyMC
#   printed "overflow" warnings, which happen while the sampler is still
#   adjusting its step size and do not affect the kept draws. The first
#   version also used log_theta ~ Normal(mu, sigma)
#   directly ("centred"), which can make the sampler struggle when sigma is
#   small. The non-centred form (mu + sigma x a standard normal) is the usual
#   fix and gave no divergent transitions.
# How I checked the results: See Step 5.


# =============================================================================
# STEP 5 - Check the model
# =============================================================================
# What I did: Checked that the four chains agree (R-hat), that there are
#   enough independent draws (effective sample size), that there were no
#   divergent transitions, and that data simulated from the model looks like
#   the real data (a posterior predictive check).
# Why: A Bayesian model's answers are only trustworthy if the sampler has
#   explored the posterior properly (Vehtari et al., 2021) and the model can
#   reproduce the main features of the data.

summary_main = az.summary(trace, var_names=["mu", "sigma", "theta"])
max_r_hat = summary_main["r_hat"].max()
min_ess = summary_main["ess_bulk"].min()
divergences = int(trace.sample_stats["diverging"].sum())
print("Largest R-hat:", max_r_hat, " Smallest bulk ESS:", min_ess, " Divergences:", divergences)

simulated_deaths = posterior_predictive.posterior_predictive["deaths"].stack(sample=("chain", "draw")).to_numpy()
simulated_ratios = simulated_deaths / model_expected[:, None]
simulated_spread = simulated_ratios.std(axis=0)
real_spread = (model_observed / model_expected).std()
spread_p_value = (simulated_spread >= real_spread).mean()
print("Real spread of SHMI:", round(real_spread, 4), " Share of simulations at least as spread out:", round(spread_p_value, 3))

inside_interval = 0
for i in range(trust_count):
    low, high = np.quantile(simulated_deaths[i], [0.025, 0.975])
    if low <= model_observed[i] <= high:
        inside_interval += 1
print("Trusts whose real deaths fall inside the 95% predictive interval:", inside_interval, "of", trust_count)

# Issues I came across: None - but I compared the spread of SHMI values
#   (standard deviation) rather than the mean, because any Poisson model with
#   an intercept will reproduce the mean; the spread is the harder test.
# How I checked the results: R-hat values of 1.00 and no divergences mean the
#   chains agree; a posterior predictive p-value between about 0.05 and 0.95
#   means the model reproduces the real spread.


# =============================================================================
# STEP 6 - Shrinkage, ranking and comparison with NHS England's bandings
# =============================================================================
# What I did: For each trust, worked out the posterior mean ratio, its 95%
#   credible interval, and the probability that its true ratio is above 1. I
#   also ranked the trusts in every posterior draw, which gives each trust a
#   range of plausible ranks. Finally I compared my classification with NHS
#   England's banding.
# Why: League tables show one rank per trust and hide how uncertain that rank
#   is (Goldstein and Spiegelhalter, 1996). The posterior gives every trust a
#   rank interval, which shows how little separates most trusts.
#   To classify trusts, I asked a question that matters to patients: is it at
#   least 95% likely that the trust's true ratio is 10% or more above 1 (or
#   10% or more below 1)? Simply asking "is the ratio above 1?" flags most
#   large trusts, because with thousands of deaths even a small real
#   difference is detectable, even when it is too small to matter.

theta_draws = trace.posterior["theta"].stack(sample=("chain", "draw")).to_numpy()
Modelled["PosteriorMean"] = theta_draws.mean(axis=1)
Modelled["CredibleLower"] = np.quantile(theta_draws, 0.025, axis=1)
Modelled["CredibleUpper"] = np.quantile(theta_draws, 0.975, axis=1)
Modelled["ProbAbove1"] = (theta_draws > 1).mean(axis=1)

Modelled["ProbAbove110"] = (theta_draws > 1.10).mean(axis=1)
Modelled["ProbBelow090"] = (theta_draws < 0.90).mean(axis=1)
above_one = (Modelled["CredibleLower"] > 1).sum()
below_one = (Modelled["CredibleUpper"] < 1).sum()
print("Credible interval entirely above 1:", above_one, " entirely below 1:", below_one)

Modelled["BayesClass"] = "As expected"
Modelled.loc[Modelled["ProbAbove110"] >= 0.95, "BayesClass"] = "Higher than expected"
Modelled.loc[Modelled["ProbBelow090"] >= 0.95, "BayesClass"] = "Lower than expected"

ranks = theta_draws.argsort(axis=0).argsort(axis=0) + 1
Modelled["RankMedian"] = np.median(ranks, axis=1)
Modelled["RankLower"] = np.quantile(ranks, 0.025, axis=1)
Modelled["RankUpper"] = np.quantile(ranks, 0.975, axis=1)
Modelled["RankWidth"] = Modelled["RankUpper"] - Modelled["RankLower"]

Modelled["RawRatio"] = Modelled["OBSERVED"] / Modelled["EXPECTED"]
Modelled["Shrinkage"] = (Modelled["RawRatio"] - Modelled["PosteriorMean"]).abs()

nhs_label = {1: "Higher than expected", 2: "As expected", 3: "Lower than expected"}
Modelled["NHSClass"] = Modelled["SHMI_BANDING"].map(nhs_label)
comparison = pd.crosstab(Modelled["NHSClass"], Modelled["BayesClass"])
print(comparison)

sigma_draws = trace.posterior["sigma"].to_numpy().ravel()
sigma_mean = sigma_draws.mean()
sigma_interval = np.quantile(sigma_draws, [0.025, 0.975])
print("Between-trust SD (log scale):", round(sigma_mean, 3), np.round(sigma_interval, 3))
typical_range = np.exp(np.array([-1.96, 1.96]) * sigma_mean)
print("Middle 95% of true trust ratios:", np.round(typical_range, 2))

median_rank_width = Modelled["RankWidth"].median()
confident_top_or_bottom = ((Modelled["RankUpper"] <= 10) | (Modelled["RankLower"] >= trust_count - 9)).sum()
print("Median width of the 95% rank interval:", median_rank_width)
print("Trusts confidently in the top or bottom 10:", confident_top_or_bottom)

shrinkage_correlation = np.corrcoef(1 / np.sqrt(Modelled["EXPECTED"]), Modelled["Shrinkage"])[0, 1]
print("Correlation between trust size (1/sqrt(expected)) and shrinkage:", round(shrinkage_correlation, 2))

# Issues I came across: My first classification used "credible interval
#   entirely above (or below) 1". It flagged 45 trusts as higher and 37 as
#   lower, which is not useful: it answers "is this trust exactly average?",
#   and almost no trust is. The 10% threshold answers a more useful question.
#   Also, argsort() run twice gives ranks (1 = lowest ratio, the
#   best). Running it only once gives the order of the trusts instead, which is
#   a common mistake.
# How I checked the results: Every trust's rank interval contains its median
#   rank, and the trust with the lowest posterior mean has the lowest median
#   rank.


# =============================================================================
# STEP 7 - Does deprivation explain some of the differences?
# =============================================================================
# What I did: Added the percentage of each trust's patients who live in the
#   most deprived fifth of areas (deprivation quintile 1) to the model as a
#   trust-level predictor, and compared the between-trust variation (sigma)
#   with and without it.
# Why: The SHMI does not adjust for deprivation. NHS England explains that
#   adjusting could make a higher death rate in deprived areas look
#   acceptable. But it is still useful to know how much of the variation
#   between trusts deprivation accounts for, when interpreting a trust's SHMI.

Deprivation = pd.read_csv("data/SHMI contextual indicators/Deprivation/Provider_spells_split_by_deprivation_quintile_Jul25-Jun26_csv.csv")
Modelled = Modelled.merge(Deprivation[["PROVIDER_CODE", "Q1_RATE"]], on="PROVIDER_CODE", how="left")
missing_deprivation = Modelled["Q1_RATE"].isna().sum()
print("Trusts missing deprivation data:", missing_deprivation)

deprivation_scaled = ((Modelled["Q1_RATE"] - Modelled["Q1_RATE"].mean()) / 10).to_numpy()

with pm.Model() as deprivation_model:
    mu = pm.Normal("mu", mu=0, sigma=0.5)
    beta = pm.Normal("beta", mu=0, sigma=0.2)
    sigma = pm.HalfNormal("sigma", sigma=0.3)
    raw_effect = pm.Normal("raw_effect", mu=0, sigma=1, shape=trust_count)
    log_theta = mu + beta * deprivation_scaled + sigma * raw_effect
    deaths = pm.Poisson("deaths", mu=model_expected * pm.math.exp(log_theta), observed=model_observed)
    trace_deprivation = pm.sample(draws=4000, tune=4000, chains=4, cores=2, target_accept=0.95,
                                  random_seed=RANDOM_SEED, progressbar=False)

beta_draws = trace_deprivation.posterior["beta"].to_numpy().ravel()
beta_ratio = np.exp(beta_draws.mean())
beta_interval = np.exp(np.quantile(beta_draws, [0.025, 0.975]))
prob_beta_positive = (beta_draws > 0).mean()
sigma_with_deprivation = trace_deprivation.posterior["sigma"].to_numpy().ravel().mean()
variance_explained = 1 - (sigma_with_deprivation ** 2) / (sigma_mean ** 2)
deprivation_r_hat = az.summary(trace_deprivation, var_names=["mu", "beta", "sigma"])["r_hat"].max()
print("Ratio per 10 points more deprived patients:", round(beta_ratio, 3), np.round(beta_interval, 3))
print("Probability the effect is positive:", round(prob_beta_positive, 3))
print("Share of between-trust variance explained:", round(variance_explained, 3), " R-hat:", deprivation_r_hat)

# Issues I came across: Deprivation was divided by 10 after centring, so the
#   coefficient means "per 10 percentage points more patients from the most
#   deprived areas", which is easier to explain than "per 1 point".
# How I checked the results: All 114 trusts had deprivation data, and the
#   chains agreed (R-hat printed above).


# =============================================================================
# STEP 8 - Do flagged trusts stay flagged? (regression to the mean)
# =============================================================================
# What I did: Compared each trust's SHMI and banding in July 2024 to June 2025
#   with the following, non-overlapping year (July 2025 to June 2026).
# Why: If a trust is flagged as "higher than expected" partly by bad luck, it
#   will tend to look more average the next year. This "regression to the
#   mean" is a reason to look at several years before judging a trust.

Previous = History.loc[History["TIME_PERIOD"] == "JUL24_JUN25", ["PROVIDER_CODE", "SHMI_VALUE", "SHMI_BANDING"]]
Previous = Previous.rename(columns={"SHMI_VALUE": "SHMI_PREVIOUS", "SHMI_BANDING": "BANDING_PREVIOUS"})
Previous["BANDING_PREVIOUS"] = pd.to_numeric(Previous["BANDING_PREVIOUS"], errors="coerce")
Both = Trusts.loc[Trusts["DataFlag"] != "Excluded"].merge(Previous, on="PROVIDER_CODE", how="inner")
Both = Both.dropna(subset=["SHMI_PREVIOUS", "BANDING_PREVIOUS"])
print("Trusts in both years:", len(Both))

year_correlation = np.corrcoef(np.log(Both["SHMI_PREVIOUS"]), np.log(Both["SHMI_VALUE"]))[0, 1]
print("Correlation of log SHMI between the two years:", round(year_correlation, 2))

flag_table = pd.crosstab(Both["BANDING_PREVIOUS"].map(nhs_label), Both["SHMI_BANDING"].map(nhs_label))
print(flag_table)

flagged_before = Both.loc[Both["BANDING_PREVIOUS"] == 1]
still_flagged = (flagged_before["SHMI_BANDING"] == 1).sum()
average_change = (flagged_before["SHMI_VALUE"] - flagged_before["SHMI_PREVIOUS"]).mean()
print("Flagged higher last year:", len(flagged_before), " Still flagged:", still_flagged,
      " Average change in SHMI:", round(average_change, 3))

# Issues I came across: Trusts that merged or changed code between the two
#   years only appear in one of them, so the comparison uses the trusts with
#   a value in both (an inner join).
# How I checked the results: The cross-table adds up to the number of trusts
#   in both years.


# =============================================================================
# STEP 9 - Save the results
# =============================================================================

Trusts["PoissonLower"] = poisson_lower
Trusts["PoissonUpper"] = poisson_upper
Trusts["RandomEffectsLower"] = random_effects_lower
Trusts["RandomEffectsUpper"] = random_effects_upper
Trusts.to_csv("output/funnel_data.csv", index=False)

result_columns = ["PROVIDER_CODE", "PROVIDER_NAME", "DataFlag", "EXPECTED", "OBSERVED", "RawRatio", "PosteriorMean",
                  "CredibleLower", "CredibleUpper", "ProbAbove1", "ProbAbove110", "ProbBelow090", "RankMedian", "RankLower", "RankUpper",
                  "NHSClass", "BayesClass", "Q1_RATE"]
Modelled[result_columns].sort_values("PosteriorMean").to_csv("output/trust_results.csv", index=False)
comparison.to_csv("output/classification_comparison.csv")
flag_table.to_csv("output/flag_persistence.csv")
Both[["PROVIDER_CODE", "PROVIDER_NAME", "SHMI_PREVIOUS", "SHMI_VALUE", "BANDING_PREVIOUS", "SHMI_BANDING"]].to_csv(
    "output/two_year_comparison.csv", index=False)
lowest_history.to_csv("output/lowest_trust_history.csv", index=False)

summary_numbers = pd.DataFrame({
    "measure": ["trusts", "higher_nhs", "as_expected_nhs", "lower_nhs", "observed_total", "expected_total",
                "overdispersion_phi", "tau", "published_tau", "poisson_limit_max_difference", "random_effects_limit_max_difference",
                "banding_agreement", "trusts_in_model", "max_r_hat", "min_ess_bulk", "divergences",
                "real_spread", "ppc_spread_p", "inside_predictive_interval",
                "sigma_mean", "sigma_lower", "sigma_upper", "typical_low", "typical_high",
                "median_rank_width", "confident_top_or_bottom", "shrinkage_size_correlation",
                "bayes_higher", "bayes_lower", "ci_above_one", "ci_below_one",
                "deprivation_ratio_per_10", "deprivation_lower", "deprivation_upper", "prob_deprivation_positive",
                "variance_explained", "deprivation_r_hat",
                "trusts_both_years", "year_correlation", "flagged_before", "still_flagged", "flagged_average_change"],
    "value": [len(Trusts), (Trusts["SHMI_BANDING"] == 1).sum(), (Trusts["SHMI_BANDING"] == 2).sum(),
              (Trusts["SHMI_BANDING"] == 3).sum(), total_observed, total_expected,
              overdispersion_phi, np.sqrt(tau_squared), published_tau, poisson_difference, random_effects_difference,
              banding_agreement, trust_count, max_r_hat, min_ess, divergences,
              real_spread, spread_p_value, inside_interval,
              sigma_mean, sigma_interval[0], sigma_interval[1], typical_range[0], typical_range[1],
              median_rank_width, confident_top_or_bottom, shrinkage_correlation,
              (Modelled["BayesClass"] == "Higher than expected").sum(), (Modelled["BayesClass"] == "Lower than expected").sum(), above_one, below_one,
              beta_ratio, beta_interval[0], beta_interval[1], prob_beta_positive,
              variance_explained, deprivation_r_hat,
              len(Both), year_correlation, len(flagged_before), still_flagged, average_change]})
summary_numbers["value"] = summary_numbers["value"].astype(float).round(4)
summary_numbers.to_csv("output/summary_numbers.csv", index=False)
print(summary_numbers.to_string(index=False))
