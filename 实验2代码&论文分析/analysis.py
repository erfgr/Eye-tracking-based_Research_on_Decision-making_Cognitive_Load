import os
import sys
import textwrap
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# analysis.py
# Generates Statistical Analysis and Results sections + figures/tables from an experiment XLSX.
# Usage: adjust column mapping in CONFIG, then run: python analysis.py
# Outputs:
#  - figures: figs/figure_01_...png
#  - tables: outputs/...
#  - textual sections: outputs/statistical_analysis.txt, outputs/results.txt

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

# ------------- CONFIG -------------
INPUT_XLSX = "SA.xlsx"  # replace with your uploaded xlsx filename
SHEET_NAME = 0  # sheet index or name
OUT_DIR = "outputs"
FIG_DIR = os.path.join(OUT_DIR, "figs")

# Mapping column names in your sheet to these keys.
# Edit values below to match your actual column names.
CONFIG = {
    "participant_id": "participant_id",
    "trial": "trial",
    "env_berry_count": "berry_count",        # raw berry count (int) if present
    "env_stag_prob": "stag_prob",           # 0, 30, 90 (preferred). If not present, will be inferred from berry_count
    "env_label": "env_label",               # optional categorical environment label
    "team_selected": "team_selected",       # categorical: e.g., "Stag","Hare","DisAvoid"
    "response_time": "rt",                  # numeric RT (ms or s)
    "confidence": "confidence",             # optional
    "correct_team": "correct_team"          # optional: label of "correct" team for trial
}

# Probability mapping from berry_count to stag probability used in the experiment:
BERRY_TO_PROB = {
    (1, 2): 0,
    (3, 4): 30,
    (5, 999): 90
}

# Visual style
sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 150})

# ------------- Helpers -------------
def ensure_dirs():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

def infer_stag_prob_from_berries(df, col):
    prob = []
    for v in df[col].fillna(-1):
        assigned = np.nan
        try:
            vi = int(v)
            for rng, p in BERRY_TO_PROB.items():
                if rng[0] <= vi <= rng[1]:
                    assigned = p
                    break
        except Exception:
            assigned = np.nan
        prob.append(assigned)
    return pd.Series(prob, index=df.index)

def load_data(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = df.columns.astype(str)
    return df

def safe_col(df, key):
    name = CONFIG.get(key)
    if name in df.columns:
        return name
    return None

# ------------- Main analysis -------------
def main():
    ensure_dirs()
    if not os.path.exists(INPUT_XLSX):
        print(f"Input file not found: {INPUT_XLSX}. Please place your experiment xlsx as '{INPUT_XLSX}' or edit CONFIG.")
        sys.exit(1)

    df = load_data(INPUT_XLSX, SHEET_NAME)

    # Map columns
    pid_col = safe_col(df, "participant_id")
    sel_col = safe_col(df, "team_selected")
    rt_col = safe_col(df, "response_time")
    prob_col = safe_col(df, "env_stag_prob")
    berry_col = safe_col(df, "env_berry_count")
    corr_col = safe_col(df, "correct_team")
    env_label_col = safe_col(df, "env_label")
    conf_col = safe_col(df, "confidence")

    # Minimal required columns
    if pid_col is None or sel_col is None:
        print("Required columns not found. Ensure CONFIG maps 'participant_id' and 'team_selected' to existing columns.")
        sys.exit(1)

    data = df.copy()

    # Infer stag probability if missing
    if prob_col is None and berry_col is not None:
        data["stag_prob_inferred"] = infer_stag_prob_from_berries(data, berry_col)
        prob_col = "stag_prob_inferred"
    elif prob_col is None and berry_col is None:
        print("No stag probability or berry count found. Analysis will continue without env probability grouping.")
        prob_col = None

    # Standardize categorical columns
    data[sel_col] = data[sel_col].astype(str).str.strip()
    if env_label_col:
        data[env_label_col] = data[env_label_col].astype(str).str.strip()

    if prob_col:
        data[prob_col] = pd.to_numeric(data[prob_col], errors="coerce")

    # Save cleaned data
    data.to_csv(os.path.join(OUT_DIR, "cleaned_data.csv"), index=False)

    # ---------- Statistical Analysis (tests to run) ----------
    sa_text = []
    sa_text.append("Statistical Analysis\n")
    sa_text.append("Planned tests and rationale:\n")
    sa_text.append("1) Chi-square test of independence between environment (stag probability) and team selection counts. "
                   "Purpose: test whether team selection distribution varies by environment condition. Procedure: contingency table across environment categories and team labels; use scipy.stats.chi2_contingency.\n")
    sa_text.append("2) Multinomial logistic regression predicting chosen team from environment (categorical) with participant-level clustering. "
                   "Purpose: model how environment condition affects selection probabilities while accounting for repeated measures. Procedure: fit MNLogit with dummy-coded environment predictors and compute cluster-robust SEs by participant.\n")
    sa_text.append("3) Mixed-effects linear model for response time: RT ~ environment + team_selected + (1 | participant). "
                   "Purpose: test whether RT differs by environment or team while modeling participant-level random intercepts. Procedure: use statsmodels MixedLM on log(RT) if RT is skewed.\n")
    sa_text.append("4) Descriptive plots: bar plots of selection proportion per environment (separate figures for each team), stacked proportion plots, and boxplots of RT by environment and by chosen team. Figures include axis labels, units, confidence intervals or violin distributions where appropriate.\n")

    with open(os.path.join(OUT_DIR, "statistical_analysis.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sa_text))

    # ---------- Results: compute and save figures/tables ----------
    results_lines = []
    results_lines.append("Results\n")
    # -- 1: contingency table & chi-square --
    if prob_col:
        # Create categorical environment label from stag_prob
        data["env_prob_cat"] = data[prob_col].map(lambda x: f"{int(x)}%" if pd.notna(x) else "unknown")
        ct = pd.crosstab(data["env_prob_cat"], data[sel_col])
        ct.to_csv(os.path.join(OUT_DIR, "contingency_table_env_vs_team.csv"))
        # Chi-square
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        results_lines.append("1) Chi-square test between environment (stag probability) and team selected:")
        results_lines.append(f"Contingency table saved to outputs/contingency_table_env_vs_team.csv")
        results_lines.append(f"Chi2 = {chi2:.3f}, df = {dof}, p = {p:.4f}")
        # plot bar proportions per env
        prop = ct.div(ct.sum(axis=1), axis=0)
        fig1, ax1 = plt.subplots(figsize=(6,4))
        prop.plot(kind="bar", stacked=False, ax=ax1, colormap="tab10")
        ax1.set_xlabel("Environment (stag ill probability)")
        ax1.set_ylabel("Proportion of selections")
        ax1.set_title("Team selection proportions by environment")
        ax1.legend(title="Team selected", bbox_to_anchor=(1.05,1), loc="upper left")
        plt.tight_layout()
        fig1_path = os.path.join(FIG_DIR, "figure_01_selection_proportions_by_env.png")
        fig1.savefig(fig1_path)
        results_lines.append(f"Figure 1 saved: {fig1_path}")
        plt.close(fig1)
    else:
        results_lines.append("Environment stag probability not available; skipping chi-square and env-based plots.")

    # -- 2: Multinomial logistic regression --
    # Prepare data for MNLogit: dependent is team_selected (categorical)
    try:
        df_mn = data[[pid_col, sel_col]].copy()
        if prob_col:
            df_mn = df_mn.join(data["env_prob_cat"])
        else:
            # if no env prob, try env_label
            if env_label_col:
                df_mn = df_mn.join(data[env_label_col].rename("env_prob_cat"))
            else:
                raise RuntimeError("No environment grouping available for MNLogit test.")
        df_mn = df_mn.dropna(subset=[sel_col, "env_prob_cat"])
        # encode
        df_mn["env_cat"] = df_mn["env_prob_cat"].astype("category")
        df_mn["team_cat"] = df_mn[sel_col].astype("category")
        # design matrices
        y = pd.get_dummies(df_mn["team_cat"], drop_first=False)
        X = pd.get_dummies(df_mn["env_cat"], drop_first=True)
        X = sm.add_constant(X, prepend=False)
        mn = sm.MNLogit(y, X)
        mn_res = mn.fit(method="newton", disp=False)
        # cluster-robust cov via sandwich with groups
        if pid_col in data.columns:
            groups = df_mn[pid_col]
            cov = mn_res.get_robustcov_results(cov_type='cluster', groups=groups)
            summary_str = cov.summary().as_text()
        else:
            summary_str = mn_res.summary().as_text()
        with open(os.path.join(OUT_DIR, "mnlogit_summary.txt"), "w", encoding="utf-8") as f:
            f.write(summary_str)
        results_lines.append("2) Multinomial logistic regression predicting chosen team from environment categories (cluster-robust SE by participant if available). Summary saved to outputs/mnlogit_summary.txt")
    except Exception as e:
        results_lines.append(f"Multinomial logistic regression could not be run: {e}")

    # -- 3: Mixed-effects model for RT --
    if rt_col is not None:
        df_rt = data[[pid_col, sel_col, rt_col]].copy()
        if prob_col:
            df_rt = df_rt.join(data["env_prob_cat"])
        elif env_label_col:
            df_rt = df_rt.join(data[env_label_col].rename("env_prob_cat"))
        df_rt = df_rt.dropna(subset=[rt_col, sel_col])
        # Transform RT if skewed
        df_rt["rt_num"] = pd.to_numeric(df_rt[rt_col], errors="coerce")
        df_rt = df_rt.dropna(subset=["rt_num"])
        # log transform for modeling
        df_rt["log_rt"] = np.log(df_rt["rt_num"] + 1e-6)
        # fit MixedLM: log_rt ~ C(env) + C(team)
        try:
            df_rt["C_env"] = df_rt["env_prob_cat"].astype("category")
            df_rt["C_team"] = df_rt[sel_col].astype("category")
            formula = "log_rt ~ C_env + C_team"
            md = smf.mixedlm(formula, df_rt, groups=df_rt[pid_col])
            mdf = md.fit(reml=False, method="lbfgs")
            with open(os.path.join(OUT_DIR, "mixedlm_rt_summary.txt"), "w", encoding="utf-8") as f:
                f.write(mdf.summary().as_text())
            results_lines.append("3) Mixed-effects linear model for log(RT) with participant random intercept. Summary saved to outputs/mixedlm_rt_summary.txt")
            # plot RT distributions by env and team
            fig2, ax2 = plt.subplots(figsize=(6,4))
            sns.boxplot(x="env_prob_cat", y="rt_num", data=df_rt, ax=ax2, palette="Set2")
            ax2.set_xlabel("Environment (stag ill probability)")
            ax2.set_ylabel("Response time (units as in data)")
            ax2.set_title("Response time by environment")
            plt.tight_layout()
            fig2_path = os.path.join(FIG_DIR, "figure_02_rt_by_env.png")
            fig2.savefig(fig2_path)
            results_lines.append(f"Figure 2 saved: {fig2_path}")
            plt.close(fig2)

            fig3, ax3 = plt.subplots(figsize=(6,4))
            sns.boxplot(x=sel_col, y="rt_num", data=df_rt, ax=ax3, palette="Set3")
            ax3.set_xlabel("Team selected")
            ax3.set_ylabel("Response time (units as in data)")
            ax3.set_title("Response time by team selected")
            plt.tight_layout()
            fig3_path = os.path.join(FIG_DIR, "figure_03_rt_by_team.png")
            fig3.savefig(fig3_path)
            results_lines.append(f"Figure 3 saved: {fig3_path}")
            plt.close(fig3)
        except Exception as e:
            results_lines.append(f"Mixed-effects RT model could not be fit: {e}")
    else:
        results_lines.append("No response time column found; skipping RT analyses.")

    # -- 4: Optional confidence analysis --
    if conf_col is not None:
        try:
            df_conf = data[[pid_col, conf_col]].copy().dropna()
            conf_desc = df_conf[conf_col].describe().to_string()
            with open(os.path.join(OUT_DIR, "confidence_summary.txt"), "w", encoding="utf-8") as f:
                f.write(conf_desc)
            results_lines.append("Confidence descriptive statistics saved to outputs/confidence_summary.txt")
        except Exception as e:
            results_lines.append(f"Confidence analysis skipped/error: {e}")

    # Save results narrative
    with open(os.path.join(OUT_DIR, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(results_lines))

    print("Analysis complete. Outputs are in the 'outputs' directory and figures in 'outputs/figs'.")

if __name__ == "__main__":
    main()