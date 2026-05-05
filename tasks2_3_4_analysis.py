# ============================================================
#  PROBABILITY & STATISTICS PROJECT
#  Task 02 — Summary Statistics
#  Task 03 — Box & Whisker Plots (fixed for binary variables)
#  Task 04 — Scatter Plot Grid
#
#  Run AFTER task1_prepare_data.py
#  Required files: blood_pressure_raw.csv
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from scipy import stats

# ── LOAD DATASET ─────────────────────────────────────────────
df = pd.read_csv('blood_pressure_raw.csv')

print("=" * 60)
print("  Dataset loaded:", df.shape[0], "rows ×", df.shape[1], "columns")
print("=" * 60)

CONTINUOUS_VARS = ['Systolic_BP', 'Age', 'Diastolic_BP', 'Pulse_Rate', 'Cholesterol_mgdL']
BINARY_VARS     = ['Gender', 'Smoking', 'High_BP_History', 'High_Cholesterol_History']
INDEP_VARS      = ['Age', 'Gender', 'Diastolic_BP', 'Pulse_Rate',
                   'Cholesterol_mgdL', 'Smoking', 'High_BP_History',
                   'High_Cholesterol_History']
ALL_VARS        = ['Systolic_BP'] + INDEP_VARS

COLORS = {
    'Systolic_BP':              '#E63946',
    'Age':                      '#457B9D',
    'Gender':                   '#2A9D8F',
    'Diastolic_BP':             '#F4A261',
    'Pulse_Rate':               '#8338EC',
    'Cholesterol_mgdL':         '#06D6A0',
    'Smoking':                  '#FFB703',
    'High_BP_History':          '#FB5607',
    'High_Cholesterol_History': '#3A86FF',
}

SHORT_LABELS = {
    'Systolic_BP':              'Systolic\nBP',
    'Age':                      'Age',
    'Gender':                   'Gender',
    'Diastolic_BP':             'Diastolic\nBP',
    'Pulse_Rate':               'Pulse\nRate',
    'Cholesterol_mgdL':         'Cholesterol\nmg/dL',
    'Smoking':                  'Smoking',
    'High_BP_History':          'High BP\nHistory',
    'High_Cholesterol_History': 'High Chol\nHistory',
}

AXIS_LABELS = {
    'Age':                      'Age (years)',
    'Gender':                   'Gender (0=Female, 1=Male)',
    'Diastolic_BP':             'Diastolic BP (mmHg)',
    'Pulse_Rate':               'Pulse Rate (bpm)',
    'Cholesterol_mgdL':         'Cholesterol (mg/dL)',
    'Smoking':                  'Smoking (0=No, 1=Yes)',
    'High_BP_History':          'High BP History (0=No, 1=Yes)',
    'High_Cholesterol_History': 'High Chol. History (0=No, 1=Yes)',
}

# ============================================================
#  TASK 02 — SUMMARY STATISTICS
# ============================================================
print("\n" + "=" * 60)
print("  TASK 02 — SUMMARY STATISTICS")
print("=" * 60)

stats_rows = []
for col in ALL_VARS:
    series      = df[col].dropna()
    mode_result = stats.mode(series, keepdims=True)
    mode_val    = mode_result.mode[0]

    stats_rows.append({
        'Variable': col,
        'Count':    int(series.count()),
        'Mean':     round(series.mean(),             4),
        'Median':   round(series.median(),           4),
        'Mode':     round(mode_val,                  4),
        'Std_Dev':  round(series.std(),              4),
        'Min':      round(series.min(),              4),
        'Q1_25%':   round(series.quantile(0.25),     4),
        'Q2_50%':   round(series.quantile(0.50),     4),
        'Q3_75%':   round(series.quantile(0.75),     4),
        'Max':      round(series.max(),              4),
        'IQR':      round(series.quantile(0.75) -
                          series.quantile(0.25),     4),
        'Skewness': round(series.skew(),             4),
        'Kurtosis': round(series.kurt(),             4),
    })

summary_df = pd.DataFrame(stats_rows).set_index('Variable')

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.4f}'.format)
print(summary_df.T.to_string())

summary_df.to_csv('task2_summary_statistics.csv')
print("\n✅ Saved → task2_summary_statistics.csv")

print("\n── Key Observations ──────────────────────────────────────")
print(f"  Systolic BP  : Mean={summary_df.loc['Systolic_BP','Mean']:.1f} mmHg, "
      f"Median={summary_df.loc['Systolic_BP','Median']:.1f} mmHg, "
      f"IQR={summary_df.loc['Systolic_BP','IQR']:.1f}")
print(f"  Age          : Mean={summary_df.loc['Age','Mean']:.1f} yrs, "
      f"Range {summary_df.loc['Age','Min']:.0f}–{summary_df.loc['Age','Max']:.0f}")
print(f"  Diastolic BP : Mean={summary_df.loc['Diastolic_BP','Mean']:.1f} mmHg")
print(f"  Cholesterol  : Mean={summary_df.loc['Cholesterol_mgdL','Mean']:.1f} mg/dL")
print(f"  Smoking      : {df['Smoking'].mean()*100:.1f}% ever smoked")
print(f"  High BP Hx   : {df['High_BP_History'].mean()*100:.1f}% previously diagnosed")
print(f"  High Chol Hx : {df['High_Cholesterol_History'].mean()*100:.1f}% previously diagnosed")

# ============================================================
#  TASK 03 — BOX & WHISKER PLOTS (FIXED)
#  Continuous vars → standard box plots (normalized for comparison)
#  Binary vars     → proportion bar charts (0 vs 1 breakdown)
# ============================================================
print("\n" + "=" * 60)
print("  TASK 03 — BOX & WHISKER PLOTS")
print("=" * 60)

fig = plt.figure(figsize=(20, 13))
fig.patch.set_facecolor('#F8F9FA')
fig.suptitle(
    'Box & Whisker Plot — Blood Pressure Study Variables\n'
    'NHANES 2017-2018  |  Continuous vars normalized [0,1]  |  '
    'Binary vars shown as proportion bars',
    fontsize=13, fontweight='bold', y=0.98
)

gs = gridspec.GridSpec(2, 1, height_ratios=[1.6, 1], hspace=0.45)

# ── TOP: Continuous Box Plots ─────────────────────────────────
ax_box = fig.add_subplot(gs[0])
ax_box.set_facecolor('#F8F9FA')

df_cont      = df[CONTINUOUS_VARS].copy()
df_norm_cont = (df_cont - df_cont.min()) / (df_cont.max() - df_cont.min())
data_to_plot = [df_norm_cont[col].dropna().values for col in CONTINUOUS_VARS]
cont_colors  = [COLORS[c] for c in CONTINUOUS_VARS]

bp = ax_box.boxplot(
    data_to_plot,
    patch_artist=True,
    notch=False,
    vert=True,
    widths=0.5,
    showfliers=True,
    flierprops=dict(marker='o', markersize=3, linestyle='none', alpha=0.35),
    medianprops=dict(color='white', linewidth=2.5),
    whiskerprops=dict(linewidth=1.5, color='#444444'),
    capprops=dict(linewidth=2, color='#444444'),
)

for patch, color, flier in zip(bp['boxes'], cont_colors, bp['fliers']):
    patch.set_facecolor(color)
    patch.set_alpha(0.85)
    flier.set_markerfacecolor(color)
    flier.set_markeredgecolor(color)

ax_box.set_xticks(range(1, len(CONTINUOUS_VARS) + 1))
ax_box.set_xticklabels([SHORT_LABELS[c] for c in CONTINUOUS_VARS], fontsize=11)
ax_box.set_ylabel('Normalized Value [0, 1]', fontsize=10)
ax_box.set_title('Continuous Variables — Box & Whisker', fontsize=11,
                 fontweight='bold', pad=8)
ax_box.yaxis.grid(True, linestyle='--', alpha=0.5, color='#AAAAAA')
ax_box.set_axisbelow(True)
ax_box.spines['top'].set_visible(False)
ax_box.spines['right'].set_visible(False)
ax_box.annotate('● = Outliers', xy=(0.01, 0.02), xycoords='axes fraction',
                fontsize=8, color='#666666', style='italic')

# Outlier counts above each box
for i, col in enumerate(CONTINUOUS_VARS):
    s   = df[col].dropna()
    q1  = s.quantile(0.25)
    q3  = s.quantile(0.75)
    iqr = q3 - q1
    n_out = int(((s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)).sum())
    ax_box.text(i+1, 1.04, f'{n_out} outliers',
                ha='center', va='bottom', fontsize=7.5, color='#555555')

# ── BOTTOM: Binary Variables as Proportion Bar Charts ─────────
gs_bot = gridspec.GridSpecFromSubplotSpec(
    1, len(BINARY_VARS), subplot_spec=gs[1], wspace=0.4)

for j, col in enumerate(BINARY_VARS):
    ax_b = fig.add_subplot(gs_bot[j])
    ax_b.set_facecolor('#F8F9FA')

    counts = df[col].value_counts().sort_index()
    total  = counts.sum()
    labels = ['No (0)', 'Yes (1)']
    vals   = [counts.get(0.0, 0) / total * 100,
              counts.get(1.0, 0) / total * 100]
    color  = COLORS[col]
    alphas = [0.4, 0.9]

    bars = ax_b.bar(labels, vals,
                    color=color,
                    edgecolor='white', linewidth=1.2, width=0.5)

    for bar, alpha, val in zip(bars, alphas, vals):
        bar.set_alpha(alpha)
        ax_b.text(bar.get_x() + bar.get_width()/2,
                  bar.get_height() + 1.5,
                  f'{val:.1f}%',
                  ha='center', va='bottom',
                  fontsize=9, fontweight='bold', color='#333333')

    ax_b.set_title(SHORT_LABELS[col], fontsize=10, fontweight='bold')
    ax_b.set_ylabel('% of Participants', fontsize=8)
    ax_b.set_ylim(0, 105)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.yaxis.grid(True, linestyle='--', alpha=0.4, color='#CCCCCC')
    ax_b.set_axisbelow(True)
    ax_b.tick_params(labelsize=8)

plt.savefig('task3_boxplot.png', dpi=150, bbox_inches='tight',
            facecolor='#F8F9FA')
plt.show()
print("✅ Saved → task3_boxplot.png")

print("\n── Outliers Detected (beyond 1.5×IQR) ───────────────────")
for col in CONTINUOUS_VARS:
    s   = df[col].dropna()
    q1  = s.quantile(0.25)
    q3  = s.quantile(0.75)
    iqr = q3 - q1
    n   = int(((s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)).sum())
    pct = n / len(s) * 100
    print(f"  {col:<25}: {n:>4} outliers  ({pct:.1f}%)")

# ============================================================
#  TASK 04 — SCATTER PLOT GRID
# ============================================================
print("\n" + "=" * 60)
print("  TASK 04 — SCATTER PLOT GRID")
print("=" * 60)

fig2, axes = plt.subplots(2, 4, figsize=(22, 11))
fig2.patch.set_facecolor('#F8F9FA')
fig2.suptitle(
    'Scatter Plot Grid — Independent Variables vs Systolic Blood Pressure\n'
    'NHANES 2017-2018  |  Each subplot shows relationship with Systolic BP (mmHg)',
    fontsize=13, fontweight='bold', y=1.01
)

axes_flat = axes.flatten()

for i, col in enumerate(INDEP_VARS):
    ax    = axes_flat[i]
    ax.set_facecolor('#F8F9FA')
    color = COLORS[col]

    x = df[col].dropna()
    y = df.loc[x.index, 'Systolic_BP']

    # Jitter binary variables so points don't overlap
    if col in BINARY_VARS:
        x_plot = x + np.random.uniform(-0.08, 0.08, size=len(x))
    else:
        x_plot = x

    ax.scatter(x_plot, y, c=color, alpha=0.18, s=7, linewidths=0)

    # Trend line
    z      = np.polyfit(x, y, 1)
    p      = np.poly1d(z)
    x_line = np.linspace(x.min(), x.max(), 300)
    ax.plot(x_line, p(x_line), color='#111111',
            linewidth=2, linestyle='--', zorder=5)

    # Pearson correlation
    corr, pval = stats.pearsonr(x, y)
    sig_star   = ('***' if pval < 0.001 else
                  '**'  if pval < 0.01  else
                  '*'   if pval < 0.05  else 'ns')

    ax.set_title(
        f'{AXIS_LABELS[col]}\nr = {corr:.3f}  |  p = {pval:.4f}  {sig_star}',
        fontsize=8.5, fontweight='bold'
    )
    ax.set_xlabel(AXIS_LABELS[col], fontsize=8)
    ax.set_ylabel('Systolic BP (mmHg)',  fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, color='#CCCCCC')
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)

    # Strength label inside plot
    strength  = ('Strong'   if abs(corr) > 0.4 else
                 'Moderate' if abs(corr) > 0.2 else 'Weak')
    direction = 'Positive' if corr > 0 else 'Negative'
    ax.text(0.97, 0.04, f'{strength}\n{direction}',
            transform=ax.transAxes, fontsize=7,
            ha='right', va='bottom', color=color,
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3',
                      facecolor='white', alpha=0.7, edgecolor=color))

fig2.tight_layout()
fig2.savefig('task4_scatterplot_grid.png', dpi=150,
             bbox_inches='tight', facecolor='#F8F9FA')
plt.show()
print("✅ Saved → task4_scatterplot_grid.png")

print("\n── Scatter Plot Interpretations ──────────────────────────")
print(f"  {'Variable':<30} {'r':>7}  {'p-value':>10}  {'Sig':>8}  Interpretation")
print(f"  {'-'*80}")
for col in INDEP_VARS:
    x          = df[col].dropna()
    y          = df.loc[x.index, 'Systolic_BP']
    corr, pval = stats.pearsonr(x, y)
    direction  = 'positive' if corr > 0 else 'negative'
    strength   = ('strong'   if abs(corr) > 0.4 else
                  'moderate' if abs(corr) > 0.2 else 'weak')
    sig        = ('Yes ***' if pval < 0.001 else
                  'Yes **'  if pval < 0.01  else
                  'Yes *'   if pval < 0.05  else 'No (ns)')
    print(f"  {col:<30} {corr:>7.3f}  {pval:>10.4f}  {sig:>8}  "
          f"{strength} {direction}")

print("\n" + "=" * 60)
print("  ALL TASKS COMPLETE!")
print("  Files saved:")
print("    → task2_summary_statistics.csv")
print("    → task3_boxplot.png")
print("    → task4_scatterplot_grid.png")
print("=" * 60)