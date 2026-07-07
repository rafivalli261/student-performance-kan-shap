import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import warnings
warnings.filterwarnings('ignore')

# Load
df = pd.read_csv('student_university_data.csv')
print(f"Loaded {len(df)} rows x {len(df.columns)} columns")

# Encode
enc = df.copy()

# Binary categorical -> 0/1
enc['gender']              = enc['gender'].map({'Male': 0, 'Female': 1})
enc['part_time_job']       = enc['part_time_job'].map({'No': 0, 'Yes': 1})
enc['relationship_status'] = enc['relationship_status'].map({'Single': 0, 'In a Relationship': 1})

# Ordinal categorical (university_year is already int)
enc['family_income_level'] = enc['family_income_level'].map({'Low': 0, 'Middle': 1, 'High': 2})
enc['internet_quality']    = enc['internet_quality'].map({'Poor': 0, 'Average': 1, 'Good': 2})

# Columns for Pearson correlation matrix
numeric_cols = [
    'age', 'gender', 'university_year',
    'GPA', 'study_hours_per_day', 'class_attendance_percent',
    'sleep_hours', 'screen_time_hours', 'social_media_hours',
    'gaming_hours', 'exercise_hours_per_week',
    'part_time_job', 'relationship_status',
    'family_income_level', 'internet_quality',
    'mental_stress_level', 'AI_tool_usage_hours',
    'exam_preparation_days', 'coffee_consumption_per_day',
    'extracurricular_hours_per_week',
    'final_exam_score', 'assignment_score',
]
analysis_df = enc[numeric_cols].dropna()
print(f"Analysis DataFrame: {analysis_df.shape[0]} rows x {analysis_df.shape[1]} columns")

# Pearson Correlation Matrix
corr_matrix = analysis_df.corr(method='pearson')
corr_matrix.to_csv('correlation_results.csv')
print("\nPearson correlation matrix saved to correlation_results.csv")

# P-value Matrix
n_cols = len(numeric_cols)
pval_matrix = pd.DataFrame(np.ones((n_cols, n_cols)), index=numeric_cols, columns=numeric_cols)

for i, col_a in enumerate(numeric_cols):
    for j, col_b in enumerate(numeric_cols):
        if i < j:
            r, p = stats.pearsonr(analysis_df[col_a], analysis_df[col_b])
            pval_matrix.loc[col_a, col_b] = p
            pval_matrix.loc[col_b, col_a] = p

# Top Correlated Pairs
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
pairs = (
    upper.stack()
    .reset_index()
    .rename(columns={'level_0': 'var_a', 'level_1': 'var_b', 0: 'r'})
)
pairs['abs_r'] = pairs['r'].abs()
pairs['p_value'] = pairs.apply(
    lambda row: pval_matrix.loc[row['var_a'], row['var_b']], axis=1
)
pairs = pairs.sort_values('abs_r', ascending=False)

sep = '-' * 93
print("\n" + sep)
print("Top 25 Correlated Pairs (by |r|)")
print(sep)
print(f"{'Rank':<5} {'Variable A':<30} {'Variable B':<30} {'r':>8} {'p-value':>12} {'Sig':>4}")
print(sep)
for rank, (_, row) in enumerate(pairs.head(25).iterrows(), 1):
    sig = '***' if row['p_value'] < 0.001 else ('**' if row['p_value'] < 0.01 else ('*' if row['p_value'] < 0.05 else '   '))
    print(f"{rank:<5} {row['var_a']:<30} {row['var_b']:<30} {row['r']:>8.4f} {row['p_value']:>12.2e} {sig:>4}")
print(sep)

# Heatmap
fig, ax = plt.subplots(figsize=(18, 15))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    annot_kws={'size': 7},
    ax=ax,
    square=True,
    cbar_kws={'label': 'Pearson r'},
)
ax.set_title('Student University Data - Correlation Matrix', fontsize=16, pad=20)
ax.tick_params(axis='x', rotation=45, labelsize=9)
ax.tick_params(axis='y', rotation=0, labelsize=9)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
print("\nHeatmap saved to correlation_heatmap.png")

# Cramer's V for nominal columns
def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.sum().sum()
    r, k = ct.shape
    phi2 = chi2 / n
    denom = min(k - 1, r - 1)
    return np.sqrt(phi2 / denom) if denom > 0 else 0.0

nominal_cols = ['country', 'major', 'favorite_AI_tool', 'note_taking_method']
print("\n" + sep)
print("Cramer's V for Nominal Categorical Pairs")
print(sep)
print(f"{'Variable A':<25} {'Variable B':<25} {'V':>8}")
print(sep)
for i, col_a in enumerate(nominal_cols):
    for col_b in nominal_cols[i+1:]:
        v = cramers_v(df[col_a].dropna(), df[col_b].dropna())
        print(f"{col_a:<25} {col_b:<25} {v:>8.4f}")

# Cramer's V: nominals vs encoded categoricals
print("\n" + sep)
print("Cramer's V: Nominal vs Encoded Categorical")
print(sep)
encoded_cats = ['gender', 'university_year', 'part_time_job', 'relationship_status',
                'family_income_level', 'internet_quality']
cv_rows = []
for nom in nominal_cols:
    for enc_col in encoded_cats:
        v = cramers_v(df[nom].dropna(), df[enc_col].dropna())
        cv_rows.append({'nominal': nom, 'encoded': enc_col, 'V': v})

cv_df = pd.DataFrame(cv_rows).sort_values('V', ascending=False)
print(f"{'Nominal':<25} {'Encoded Cat':<25} {'V':>8}")
print(sep)
for _, row in cv_df.iterrows():
    print(f"{row['nominal']:<25} {row['encoded']:<25} {row['V']:>8.4f}")

print("\nDone.")
