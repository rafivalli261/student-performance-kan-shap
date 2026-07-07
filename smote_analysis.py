import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTENC
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})

# Categorical palette (fixed order — dataviz skill reference palette)
CLASS_COLORS = {'A': '#2a78d6', 'B': '#1baf7a', 'C': '#eda100', 'D': '#008300'}
GRIDLINE = '#e1e0d9'
MUTED = '#898781'
INK = '#0b0b0b'

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & CLEAN
# ═══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv('student_university_data_categorical_gpa.csv')
df.drop(columns=['student_id'], inplace=True)
print(f"Loaded {len(df)} rows x {len(df.columns)} columns")

# favorite_AI_tool is blank for students who don't use an AI tool
# (confirmed: blank rows have AI_tool_usage_hours ~= 0) -> treat as its own category.
# NB: fill with 'No AI Tool', not 'None' -- pandas' read_csv treats the literal
# string "None" as a null value by default, which would re-blank these rows on reload.
df['favorite_AI_tool'] = df['favorite_AI_tool'].fillna('No AI Tool')

# Merge the near-empty 'E' class (4 rows) into 'D' -- too few samples for SMOTE's k-NN
n_e = (df['GPA'] == 'E').sum()
df['GPA'] = df['GPA'].replace('E', 'D')
print(f"Merged {n_e} 'E' rows into 'D' (GPA classes: {sorted(df['GPA'].unique())})")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. ENCODE
# ═══════════════════════════════════════════════════════════════════════════════
cat_cols = [
    'gender', 'country', 'major', 'part_time_job', 'relationship_status',
    'family_income_level', 'internet_quality', 'favorite_AI_tool', 'note_taking_method'
]
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

le_target = LabelEncoder()
df['GPA'] = le_target.fit_transform(df['GPA'])
class_names = list(le_target.classes_)  # ['A', 'B', 'C', 'D']

feature_cols = [c for c in df.columns if c != 'GPA']
cat_indices = [feature_cols.index(c) for c in cat_cols]

X = df[feature_cols].values.astype(np.float64)
y = df['GPA'].values.astype(np.int64)

counts_before = pd.Series(y).map(dict(enumerate(class_names))).value_counts().reindex(class_names)

# ═══════════════════════════════════════════════════════════════════════════════
# 3. PCA PROJECTION (shared scaler/PCA fit on the ORIGINAL data, reused after SMOTE
#    so before/after points sit in the same 2D space and are directly comparable)
# ═══════════════════════════════════════════════════════════════════════════════
scaler = StandardScaler().fit(X)
pca = PCA(n_components=2, random_state=42).fit(scaler.transform(X))
coords_before = pca.transform(scaler.transform(X))

# ═══════════════════════════════════════════════════════════════════════════════
# 4. APPLY SMOTENC
# ═══════════════════════════════════════════════════════════════════════════════
smote_nc = SMOTENC(categorical_features=cat_indices, sampling_strategy='auto',
                    k_neighbors=5, random_state=42)
X_res, y_res = smote_nc.fit_resample(X, y)

counts_after = pd.Series(y_res).map(dict(enumerate(class_names))).value_counts().reindex(class_names)
coords_after = pca.transform(scaler.transform(X_res))

sep = '-' * 46
print("\n" + sep)
print("GPA class counts — before vs after SMOTENC")
print(sep)
print(f"{'Class':<8}{'Before':>10}{'After':>10}{'Added':>12}")
print(sep)
for cls in class_names:
    b, a = int(counts_before[cls]), int(counts_after[cls])
    print(f"{cls:<8}{b:>10}{a:>10}{a - b:>12}")
print(sep)
print(f"{'Total':<8}{len(y):>10}{len(y_res):>10}{len(y_res) - len(y):>12}")
print(sep)

# ═══════════════════════════════════════════════════════════════════════════════
# 5. VISUALIZE — class distribution before vs after
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, counts, title in zip(axes, [counts_before, counts_after], ['Before SMOTE', 'After SMOTE']):
    bars = ax.bar(class_names, counts.values, color=[CLASS_COLORS[c] for c in class_names],
                   width=0.6)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f'{int(val):,}',
                ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_title(title, fontsize=12, color=INK)
    ax.set_xlabel('GPA class', color=MUTED)
    ax.set_ylabel('Count', color=MUTED)
    ax.set_ylim(0, max(counts_after.values) * 1.15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(GRIDLINE)
    ax.tick_params(colors=MUTED)
    ax.grid(axis='y', color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

fig.suptitle('GPA Class Distribution — Before vs After SMOTENC', fontsize=14, color=INK)
plt.tight_layout()
plt.savefig('smote_class_distribution.png', dpi=150, bbox_inches='tight')
print("\nSaved smote_class_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. VISUALIZE — PCA scatter before vs after
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
labels_before = pd.Series(y).map(dict(enumerate(class_names)))
labels_after = pd.Series(y_res).map(dict(enumerate(class_names)))

for ax, coords, labels, title in zip(
    axes, [coords_before, coords_after], [labels_before, labels_after],
    ['Before SMOTE', 'After SMOTE']
):
    for cls in class_names:
        mask = (labels == cls).values
        ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.5,
                   color=CLASS_COLORS[cls], label=cls, linewidths=0)
    ax.set_title(title, fontsize=12, color=INK)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)', color=MUTED)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)', color=MUTED)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(GRIDLINE)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

axes[1].legend(title='GPA', loc='upper right', frameon=False)
fig.suptitle('PCA Projection of Encoded Features — Before vs After SMOTENC', fontsize=14, color=INK)
plt.tight_layout()
plt.savefig('smote_pca_scatter.png', dpi=150, bbox_inches='tight')
print("Saved smote_pca_scatter.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. SAVE BALANCED DATASET (decode back to original labels)
# ═══════════════════════════════════════════════════════════════════════════════
df_res = pd.DataFrame(X_res, columns=feature_cols)

int_cols = [
    'age', 'university_year', 'class_attendance_percent', 'exam_preparation_days',
    'coffee_consumption_per_day', 'final_exam_score', 'assignment_score',
]
for col in feature_cols:
    if col in cat_cols:
        df_res[col] = encoders[col].inverse_transform(df_res[col].round().astype(int))
    elif col in int_cols:
        df_res[col] = df_res[col].round().astype(int)
    else:
        df_res[col] = df_res[col].round(2)

df_res['GPA'] = le_target.inverse_transform(y_res)
df_res.insert(0, 'student_id', [f'S{i+1:05d}' for i in range(len(df_res))])

out_path = 'student_university_data_categorical_gpa_smote.csv'
df_res.to_csv(out_path, index=False)
print(f"Saved {out_path} ({len(df_res)} rows x {len(df_res.columns)} columns)")
