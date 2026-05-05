# ============================================================
#  PROBABILITY & STATISTICS PROJECT
#  Task 01 — Data Collection & Preparation
#  Dependent Variable  : Systolic Blood Pressure (mmHg)
#  Independent Variables: Age, Gender, Diastolic_BP,
#                         Pulse_Rate, Cholesterol_mgdL,
#                         Smoking, High_BP_History,
#                         High_Cholesterol_History
#  Data Source: NHANES 2017-2018 (CDC — US Govt)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ── 1. LOAD RAW XPT FILES ────────────────────────────────────
# Place all XPT files in the same folder as this script
bpx   = pd.read_sas('BPX_J.xpt',   format='xport')   # Blood Pressure
demo  = pd.read_sas('DEMO_J.xpt',   format='xport')   # Demographics
tchol = pd.read_sas('TCHOL_J.xpt',  format='xport')   # Cholesterol
smq   = pd.read_sas('SMQ_J.xpt',    format='xport')   # Smoking
bpq   = pd.read_sas('BPQ_J.xpt',    format='xport')   # BP Questionnaire

print("=" * 55)
print("  NHANES 2017-2018 | Blood Pressure Dataset")
print("=" * 55)
print(f"  BPX_J   (Blood Pressure)  : {len(bpx):>6,} rows")
print(f"  DEMO_J  (Demographics)    : {len(demo):>6,} rows")
print(f"  TCHOL_J (Cholesterol)     : {len(tchol):>6,} rows")
print(f"  SMQ_J   (Smoking)         : {len(smq):>6,} rows")
print(f"  BPQ_J   (BP Questionnaire): {len(bpq):>6,} rows")
print("=" * 55)

# ── 2. FEATURE ENGINEERING ───────────────────────────────────

# DEPENDENT VARIABLE:
# Systolic BP = average of 3 readings (standard clinical practice)
bpx_sel = bpx[['SEQN', 'BPXSY1', 'BPXSY2', 'BPXSY3',
                'BPXDI1', 'BPXDI2', 'BPXDI3', 'BPXPLS']].copy()

bpx_sel['Systolic_BP']  = bpx_sel[['BPXSY1','BPXSY2','BPXSY3']].mean(axis=1)
bpx_sel['Diastolic_BP'] = bpx_sel[['BPXDI1','BPXDI2','BPXDI3']].mean(axis=1)

bpx_sel = bpx_sel[['SEQN', 'Systolic_BP', 'Diastolic_BP', 'BPXPLS']]
bpx_sel = bpx_sel.rename(columns={'BPXPLS': 'Pulse_Rate'})

# DEMOGRAPHICS: Age (continuous) + Gender (1=Male, 0=Female)
demo_sel = demo[['SEQN', 'RIDAGEYR', 'RIAGENDR']].copy()
demo_sel['Gender'] = demo_sel['RIAGENDR'].map({1.0: 1, 2.0: 0})
demo_sel = demo_sel[['SEQN', 'RIDAGEYR', 'Gender']]
demo_sel = demo_sel.rename(columns={'RIDAGEYR': 'Age'})

# CHOLESTEROL: Total cholesterol in mg/dL (continuous)
tchol_sel = tchol[['SEQN', 'LBXTC']].rename(columns={'LBXTC': 'Cholesterol_mgdL'})

# SMOKING: Ever smoked? (1=Yes, 0=No)
smq_sel = smq[['SEQN', 'SMQ020']].copy()
smq_sel['Smoking'] = smq_sel['SMQ020'].map({1.0: 1, 2.0: 0})
smq_sel = smq_sel[['SEQN', 'Smoking']]

# BP QUESTIONNAIRE:
# High_BP_History          → BPQ020: ever told by doctor (1=Yes, 0=No)
# High_Cholesterol_History → BPQ080: ever told by doctor (1=Yes, 0=No)
bpq_sel = bpq[['SEQN', 'BPQ020', 'BPQ080']].copy()
bpq_sel['High_BP_History'] = bpq_sel['BPQ020'].map(
    {1.0: 1, 2.0: 0, 9.0: np.nan})
bpq_sel['High_Cholesterol_History'] = bpq_sel['BPQ080'].map(
    {1.0: 1, 2.0: 0, 9.0: np.nan, 7.0: np.nan})
bpq_sel = bpq_sel[['SEQN', 'High_BP_History', 'High_Cholesterol_History']]

# ── 3. MERGE ALL FILES ON SEQN ───────────────────────────────
df = bpx_sel.merge(demo_sel,  on='SEQN', how='inner')
df = df.merge(tchol_sel,       on='SEQN', how='inner')
df = df.merge(smq_sel,         on='SEQN', how='inner')
df = df.merge(bpq_sel,         on='SEQN', how='inner')
df = df.drop(columns='SEQN')

print(f"\n✅ After merge          : {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 4. HANDLE MISSING VALUES ─────────────────────────────────
# Drop rows where Y (Systolic_BP) is missing — cannot impute Y
df = df.dropna(subset=['Systolic_BP'])

# Continuous independent vars → impute with median (robust to outliers)
for col in ['Diastolic_BP', 'Pulse_Rate', 'Cholesterol_mgdL']:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)

# Binary vars → impute with mode
for col in ['Smoking', 'High_BP_History', 'High_Cholesterol_History']:
    mode_val = df[col].mode()[0]
    df[col] = df[col].fillna(mode_val)

print(f"✅ After cleaning        : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"✅ Remaining NaNs        : {df.isnull().sum().sum()}")

# ── 5. SAVE RAW (UNNORMALIZED) CSV ───────────────────────────
df.to_csv('blood_pressure_raw.csv', index=False)
print(f"\n✅ Saved → blood_pressure_raw.csv")

# ── 6. NORMALIZE (Min-Max Scaling) ───────────────────────────
# Only continuous independent variables are normalized
# Systolic_BP (Y) is kept in real mmHg — required for regression & MSE
# Binary vars (0/1) need no scaling

df_norm = df.copy()
scaler = MinMaxScaler()
continuous_vars = ['Age', 'Diastolic_BP', 'Pulse_Rate', 'Cholesterol_mgdL']
df_norm[continuous_vars] = scaler.fit_transform(df_norm[continuous_vars])

df_norm.to_csv('blood_pressure_normalized.csv', index=False)
print(f"✅ Saved → blood_pressure_normalized.csv")

# ── 7. FINAL SUMMARY ─────────────────────────────────────────
print("\n" + "=" * 55)
print("           FINAL DATASET SUMMARY")
print("=" * 55)
print(f"  Participants (rows)  : {len(df_norm):,}")
print(f"  Total variables      : {len(df_norm.columns)}")
print(f"\n  Dependent Variable:")
print(f"    Systolic_BP        : {df['Systolic_BP'].min():.1f} – {df['Systolic_BP'].max():.1f} mmHg (not normalized)")
print(f"\n  Independent Variables (normalized where continuous):")
cols_info = {
    'Age':                      'Continuous  | Min-Max normalized',
    'Gender':                   'Binary      | 1=Male, 0=Female',
    'Diastolic_BP':             'Continuous  | Min-Max normalized',
    'Pulse_Rate':               'Continuous  | Min-Max normalized',
    'Cholesterol_mgdL':         'Continuous  | Min-Max normalized',
    'Smoking':                  'Binary      | 1=Yes, 0=No',
    'High_BP_History':          'Binary      | 1=Yes, 0=No',
    'High_Cholesterol_History': 'Binary      | 1=Yes, 0=No',
}
for col, desc in cols_info.items():
    print(f"    {col:<28}: {desc}")
print("=" * 55)
print("\n  Model:")
print("  Systolic_BP ~ Age + Gender + Diastolic_BP + Pulse_Rate")
print("              + Cholesterol_mgdL + Smoking")
print("              + High_BP_History + High_Cholesterol_History")
print("=" * 55)
