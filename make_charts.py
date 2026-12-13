# Charts for the NHS hospital mortality project
#
# What I did: Read the saved results and drew four charts: the funnel plot,
#   the shrinkage of each trust's estimate, the uncertainty in each trust's
#   rank, and each trust's SHMI in two consecutive years.
# Why: The funnel plot is how NHS England presents the SHMI; the other three
#   charts show what the Bayesian model adds. Run this after
#   hospital_mortality_bayesian.py.

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2E5FAA"
ORANGE = "#E08A2E"
GREY = "#9A9A9A"
TEXT = "#222222"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.edgecolor"] = "#BBBBBB"


def TidyAxis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.set_axisbelow(True)


# Chart 1 - Funnel plot

Funnel = pd.read_csv("output/funnel_data.csv")
tau = pd.read_csv("output/summary_numbers.csv").set_index("measure").loc["tau", "value"]
expected_range = np.linspace(400, 8000, 300)
figure, axis = plt.subplots(figsize=(7.5, 5.2))
axis.fill_between(expected_range, np.exp(-1.96 * np.sqrt(1 / expected_range + tau ** 2)),
                  np.exp(1.96 * np.sqrt(1 / expected_range + tau ** 2)), color="#EAF0F8", label="95% limits allowing for over-dispersion")
from scipy import stats
axis.plot(expected_range, stats.chi2.ppf(0.001, 2 * expected_range) / (2 * expected_range), color=GREY, lw=1, ls="--")
axis.plot(expected_range, stats.chi2.ppf(0.999, 2 * (expected_range + 1)) / (2 * expected_range), color=GREY, lw=1, ls="--",
          label="99.8% Poisson limits (chance alone)")
axis.axhline(1, color=TEXT, lw=0.8)
colours = Funnel["SHMI_BANDING"].map({1: ORANGE, 2: "#7F9CCB", 3: BLUE})
excluded = Funnel["DataFlag"] == "Excluded"
axis.scatter(Funnel.loc[~excluded, "EXPECTED"], Funnel.loc[~excluded, "SHMI_VALUE"], c=colours[~excluded], s=26, edgecolor="white", linewidth=0.6, zorder=3)
axis.scatter(Funnel.loc[excluded, "EXPECTED"], Funnel.loc[excluded, "SHMI_VALUE"], facecolor="none", edgecolor=TEXT, s=34, zorder=3, label="Data quality problem (excluded from model)")
axis.scatter([], [], c=ORANGE, s=26, label="Higher than expected (NHS banding)")
axis.scatter([], [], c=BLUE, s=26, label="Lower than expected (NHS banding)")
axis.set_xlabel("Expected deaths")
axis.set_ylabel("SHMI (observed / expected deaths)")
axis.set_ylim(0.45, 1.45)
axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
TidyAxis(axis)
plt.tight_layout()
plt.savefig("output/chart_funnel.png", dpi=200)
plt.close()


# Chart 2 - Shrinkage

Results = pd.read_csv("output/trust_results.csv")
figure, axis = plt.subplots(figsize=(7, 4.2))
for i in range(len(Results)):
    axis.plot([0, 1], [Results["RawRatio"][i], Results["PosteriorMean"][i]], color=GREY, lw=0.6, alpha=0.7)
sizes = 10 + Results["EXPECTED"] / 60
axis.scatter(np.zeros(len(Results)), Results["RawRatio"], s=sizes, color=ORANGE, alpha=0.8, edgecolor="white", linewidth=0.4, zorder=3)
axis.scatter(np.ones(len(Results)), Results["PosteriorMean"], s=sizes, color=BLUE, alpha=0.8, edgecolor="white", linewidth=0.4, zorder=3)
axis.set_xticks([0, 1])
axis.set_xticklabels(["Published SHMI\n(observed / expected)", "Bayesian estimate\n(after shrinkage)"])
axis.set_xlim(-0.3, 1.3)
axis.set_ylabel("Mortality ratio")
axis.text(-0.28, 1.36, "Dot size = expected deaths. Small trusts move most.", fontsize=8, color=TEXT, ha="left")
TidyAxis(axis)
plt.tight_layout()
plt.savefig("output/chart_shrinkage.png", dpi=200)
plt.close()


# Chart 3 - Rank intervals

Ranked = Results.sort_values("RankMedian").reset_index(drop=True)
figure, axis = plt.subplots(figsize=(7.5, 4.4))
colour_map = {"Higher than expected": ORANGE, "Lower than expected": BLUE, "As expected": GREY}
for i in range(len(Ranked)):
    colour = colour_map[Ranked["BayesClass"][i]]
    axis.plot([i + 1, i + 1], [Ranked["RankLower"][i], Ranked["RankUpper"][i]], color=colour, lw=1.4)
    axis.scatter(i + 1, Ranked["RankMedian"][i], color=colour, s=8, zorder=3)
axis.set_xlabel("Trusts, ordered by median rank (1 = lowest mortality ratio)")
axis.set_ylabel("Rank (95% interval)")
axis.scatter([], [], color=BLUE, label="Lower than expected (Bayesian)")
axis.scatter([], [], color=GREY, label="As expected")
axis.scatter([], [], color=ORANGE, label="Higher than expected (Bayesian)")
axis.legend(frameon=False, fontsize=8, loc="upper left")
TidyAxis(axis)
plt.tight_layout()
plt.savefig("output/chart_rank_intervals.png", dpi=200)
plt.close()


# Chart 4 - Two consecutive years

Years = pd.read_csv("output/two_year_comparison.csv")
figure, axis = plt.subplots(figsize=(5.6, 4.6))
flagged = Years["BANDING_PREVIOUS"] == 1
axis.scatter(Years.loc[~flagged, "SHMI_PREVIOUS"], Years.loc[~flagged, "SHMI_VALUE"], s=22, color=GREY, edgecolor="white", linewidth=0.5, label="Not flagged higher in 2024/25")
axis.scatter(Years.loc[flagged, "SHMI_PREVIOUS"], Years.loc[flagged, "SHMI_VALUE"], s=30, color=ORANGE, edgecolor="white", linewidth=0.5, label="Flagged higher in 2024/25")
axis.plot([0.6, 1.45], [0.6, 1.45], color=TEXT, lw=0.8, ls="--")
axis.set_xlim(0.6, 1.45)
axis.set_ylim(0.6, 1.45)
axis.set_xlabel("SHMI, July 2024 to June 2025")
axis.set_ylabel("SHMI, July 2025 to June 2026")
axis.legend(frameon=False, fontsize=8, loc="upper left")
TidyAxis(axis)
plt.tight_layout()
plt.savefig("output/chart_two_years.png", dpi=200)
plt.close()

print("Charts saved in the output folder")
