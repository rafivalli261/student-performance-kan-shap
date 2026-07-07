import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import shap
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})

SAMPLE_IDX   = 5    # which test sample to show in waterfall plots
SHAP_BG      = 100  # background samples for explainer
SHAP_EXPLAIN = 200  # test samples to explain

# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA PREPARATION
# ═══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv('student_university_data_categorical_gpa.csv')
df.drop(columns=['student_id'], inplace=True)

cat_cols = [
    'gender', 'country', 'major', 'part_time_job', 'relationship_status',
    'family_income_level', 'internet_quality', 'favorite_AI_tool', 'note_taking_method'
]
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

le_target   = LabelEncoder()
df['GPA']   = le_target.fit_transform(df['GPA'])
class_names = le_target.classes_          # ['A','B','C','D','E']
n_classes   = len(class_names)

feature_names = [c for c in df.columns if c != 'GPA']
X = df.drop(columns=['GPA']).values.astype(np.float32)
y = df['GPA'].values.astype(np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
y_test_t  = torch.tensor(y_test,  dtype=torch.long).to(device)
n_features = X_train.shape[1]

# ═══════════════════════════════════════════════════════════════════════════════
# 2. TRAIN MLP
# ═══════════════════════════════════════════════════════════════════════════════
class MLP(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),          nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),           nn.BatchNorm1d(32),  nn.ReLU(),
            nn.Linear(32, num_classes),
        )
    def forward(self, x):
        return self.net(x)

mlp       = MLP(n_features, n_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
loader    = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=256, shuffle=True)

print("=" * 60)
print("Training MLP ...")
for epoch in range(1, 101):
    mlp.train()
    for X_b, y_b in loader:
        optimizer.zero_grad()
        criterion(mlp(X_b), y_b).backward()
        optimizer.step()
    scheduler.step()
    if epoch % 20 == 0:
        mlp.eval()
        with torch.no_grad():
            acc = (mlp(X_test_t).argmax(1) == y_test_t).float().mean().item()
        print(f"  Epoch {epoch:3d}/100  Val Acc: {acc:.4f}")
mlp.eval()
print("MLP done.\n")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. TRAIN KAN
# ═══════════════════════════════════════════════════════════════════════════════
from kan import KAN

dataset_kan = {
    'train_input': X_train_t, 'train_label': y_train_t,
    'test_input':  X_test_t,  'test_label':  y_test_t,
}
kan_model = KAN(
    width=[n_features, 16, n_classes],
    grid=5, k=3, seed=42, auto_save=False, device=device,
)

def _train_acc():
    p = torch.argmax(kan_model(dataset_kan['train_input']), dim=1)
    return torch.mean((p == dataset_kan['train_label']).float())

def _test_acc():
    p = torch.argmax(kan_model(dataset_kan['test_input']), dim=1)
    return torch.mean((p == dataset_kan['test_label']).float())

print("Training KAN ...")
kan_model.fit(
    dataset_kan, opt='Adam', steps=200, lr=1e-3,
    loss_fn=nn.CrossEntropyLoss(),
    metrics=(_train_acc, _test_acc),
    display_metrics=['train_loss', 'test_loss', '_train_acc', '_test_acc'],
    batch=256, log=40,
)
kan_model.eval()
print("KAN done.\n")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. COMPUTE SHAP VALUES
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Computing SHAP values ...")

rng     = np.random.default_rng(42)
bg_idx  = rng.choice(len(X_train), SHAP_BG, replace=False)
bg_t    = X_train_t[bg_idx]

X_sub   = X_test[:SHAP_EXPLAIN]          # numpy, for summary_plot
X_sub_t = X_test_t[:SHAP_EXPLAIN]        # tensor, for GradientExplainer

# ── MLP: GradientExplainer ────────────────────────────────────────────────────
print("  MLP -> GradientExplainer ...")
ex_mlp   = shap.GradientExplainer(mlp, bg_t)
sv_mlp   = ex_mlp.shap_values(X_sub_t)           # list[n_classes] of (N, F)
with torch.no_grad():
    base_mlp = mlp(bg_t).cpu().numpy().mean(axis=0)   # (n_classes,) mean logit

# ── KAN: try GradientExplainer, fall back to KernelExplainer ─────────────────
print("  KAN -> GradientExplainer ...")
try:
    ex_kan   = shap.GradientExplainer(kan_model, bg_t)
    sv_kan   = ex_kan.shap_values(X_sub_t)
    with torch.no_grad():
        base_kan = kan_model(bg_t).cpu().numpy().mean(axis=0)
    kan_tag  = 'GradientExplainer'
except Exception as err:
    print(f"  GradientExplainer failed for KAN ({err})")
    print("  KAN -> KernelExplainer (slower) ...")

    def _kan_proba(x_np):
        xt = torch.tensor(x_np, dtype=torch.float32).to(device)
        with torch.no_grad():
            return torch.softmax(kan_model(xt), dim=1).cpu().numpy()

    bg_np    = X_train[bg_idx[:50]]
    ex_kan   = shap.KernelExplainer(_kan_proba, bg_np)
    sv_kan   = ex_kan.shap_values(X_sub[:100])
    base_kan = ex_kan.expected_value
    X_sub    = X_sub[:100]
    X_sub_t  = X_sub_t[:100]
    kan_tag  = 'KernelExplainer'

print(f"  KAN used: {kan_tag}")

# Normalise to always be list[n_classes](n_samples, n_features)
def _ensure_list(sv, nc):
    if isinstance(sv, np.ndarray) and sv.ndim == 3:   # (N, F, C)
        return [sv[:, :, i] for i in range(nc)]
    return sv

sv_mlp = _ensure_list(sv_mlp, n_classes)
sv_kan = _ensure_list(sv_kan, n_classes)

# ── Aggregate: mean|SHAP| across all classes ──────────────────────────────────
def _global_importance(sv_list):
    return np.mean([np.abs(s) for s in sv_list], axis=0).mean(axis=0)

gi_mlp = _global_importance(sv_mlp)   # (n_features,)
gi_kan = _global_importance(sv_kan)

# ── safe scalar base_value extractor ─────────────────────────────────────────
def _base(bv, cls_idx):
    if hasattr(bv, '__len__'):
        return float(bv[cls_idx])
    return float(bv)

print("SHAP computation done.\n")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PLOT 1 — GLOBAL FEATURE IMPORTANCE (horizontal bar)
# ═══════════════════════════════════════════════════════════════════════════════
N_SHOW   = 20
sort_idx = gi_mlp.argsort()[::-1][:N_SHOW]
top_names_disp = [feature_names[i] for i in sort_idx]

fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
fig.suptitle(
    'SHAP — Global Feature Importance\n'
    'Mean |SHAP value| aggregated across all GPA grades (A-E)',
    fontsize=13, fontweight='bold'
)

specs = [
    (gi_mlp, 'MLP',        'Blues_r'),
    (gi_kan, f'KAN ({kan_tag})', 'Oranges_r'),
]
for ax, (gi, title, cmap) in zip(axes, specs):
    vals      = gi[sort_idx][::-1]          # reverse so largest is on top
    bar_clrs  = plt.get_cmap(cmap)(np.linspace(0.35, 0.85, N_SHOW))
    bars      = ax.barh(range(N_SHOW), vals, color=bar_clrs, alpha=0.88)
    ax.set_yticks(range(N_SHOW))
    ax.set_yticklabels(top_names_disp[::-1])
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title(title, fontweight='bold')
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + max(vals) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=8)
    ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('shap_feature_importance.png', bbox_inches='tight')
plt.close()
print("Saved: shap_feature_importance.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. PLOT 2 — BEESWARM SUMMARY (Grade A, one file per model)
# ═══════════════════════════════════════════════════════════════════════════════
for sv, title, fname in [
    (sv_mlp, 'MLP',         'shap_beeswarm_mlp.png'),
    (sv_kan, f'KAN ({kan_tag})', 'shap_beeswarm_kan.png'),
]:
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        sv[0],                  # SHAP for Grade A (index 0)
        X_sub,
        feature_names=feature_names,
        max_display=20,
        plot_type='dot',
        show=False,
    )
    plt.title(
        f'SHAP Beeswarm — {title}\n'
        'Impact on Grade A probability (positive = pushes toward A)',
        fontsize=11, fontweight='bold', pad=12
    )
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. PLOT 3 — WATERFALL (single sample, Grade A, one file per model)
# ═══════════════════════════════════════════════════════════════════════════════
for sv, bv, title, fname in [
    (sv_mlp, base_mlp, 'MLP',              'shap_waterfall_mlp.png'),
    (sv_kan, base_kan, f'KAN ({kan_tag})', 'shap_waterfall_kan.png'),
]:
    exp = shap.Explanation(
        values      = sv[0][SAMPLE_IDX],              # (n_features,)
        base_values = _base(bv, 0),                   # scalar
        data        = X_sub[SAMPLE_IDX],              # (n_features,)
        feature_names = feature_names,
    )
    plt.figure(figsize=(10, 7))
    shap.plots.waterfall(exp, max_display=15, show=False)
    plt.title(
        f'SHAP Waterfall — {title}  |  Sample #{SAMPLE_IDX}\n'
        f'True label: {class_names[y_test[SAMPLE_IDX]]}  '
        f'(Grade A logit decomposition)',
        fontsize=11, fontweight='bold', pad=8
    )
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. PLOT 4 — DEPENDENCE PLOTS (top-3 features, both models)
# ═══════════════════════════════════════════════════════════════════════════════
top3_idx   = gi_mlp.argsort()[::-1][:3]
top3_names = [feature_names[i] for i in top3_idx]

fig, axes = plt.subplots(3, 2, figsize=(14, 14))
fig.suptitle(
    'SHAP Dependence Plots — Top 3 Most Important Features\n'
    'SHAP value for Grade A vs Feature Value (scaled)',
    fontsize=13, fontweight='bold'
)

for row, (fidx, fname_feat) in enumerate(zip(top3_idx, top3_names)):
    for col, (sv, title, color) in enumerate([
        (sv_mlp, 'MLP',         'steelblue'),
        (sv_kan, f'KAN', 'darkorange'),
    ]):
        ax       = axes[row, col]
        feat_val = X_sub[:, fidx]
        shap_val = sv[0][:, fidx]          # Grade A SHAP for this feature

        sc = ax.scatter(feat_val, shap_val, c=shap_val,
                        cmap='RdBu_r', alpha=0.55, s=18, edgecolors='none')
        ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.6)
        ax.set_xlabel(f'{fname_feat}  (standardised)')
        ax.set_ylabel('SHAP value (Grade A)')
        ax.set_title(f'{title}: {fname_feat}', fontweight='bold')
        ax.grid(True, alpha=0.25)
        plt.colorbar(sc, ax=ax, label='SHAP value')

plt.tight_layout()
plt.savefig('shap_dependence.png', bbox_inches='tight')
plt.close()
print("Saved: shap_dependence.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 9. PLOT 5 — CLASS-LEVEL IMPORTANCE HEATMAP (all 5 grades)
# ═══════════════════════════════════════════════════════════════════════════════
top10_idx   = gi_mlp.argsort()[::-1][:10]
top10_names = [feature_names[i] for i in top10_idx]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    'SHAP Class-Level Feature Importance Heatmap\n'
    'Mean |SHAP| per GPA grade — Top 10 Features',
    fontsize=13, fontweight='bold'
)

for ax, sv, title in [
    (axes[0], sv_mlp, 'MLP'),
    (axes[1], sv_kan, f'KAN ({kan_tag})'),
]:
    matrix = np.array([
        np.abs(sv[cls_i][:, top10_idx]).mean(axis=0)   # (10,)
        for cls_i in range(n_classes)
    ])   # (5, 10)

    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(10));  ax.set_xticklabels(top10_names, rotation=45, ha='right')
    ax.set_yticks(range(n_classes)); ax.set_yticklabels([f'Grade {c}' for c in class_names])
    ax.set_title(title, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Mean |SHAP|')

    for i in range(n_classes):
        for j in range(10):
            ax.text(j, i, f'{matrix[i, j]:.3f}',
                    ha='center', va='center', fontsize=7.5,
                    color='black' if matrix[i, j] < matrix.max() * 0.65 else 'white')

plt.tight_layout()
plt.savefig('shap_class_heatmap.png', bbox_inches='tight')
plt.close()
print("Saved: shap_class_heatmap.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("All SHAP visualizations saved:")
print("  shap_feature_importance.png  — global bar chart (all classes)")
print("  shap_beeswarm_mlp.png        — beeswarm, MLP, Grade A")
print("  shap_beeswarm_kan.png        — beeswarm, KAN, Grade A")
print("  shap_waterfall_mlp.png       — waterfall, MLP, single sample")
print("  shap_waterfall_kan.png       — waterfall, KAN, single sample")
print("  shap_dependence.png          — dependence, top 3 features")
print("  shap_class_heatmap.png       — heatmap, all 5 grades x top 10 features")
print("=" * 60)

print("\nTop 5 features by MLP SHAP importance:")
for rank, i in enumerate(gi_mlp.argsort()[::-1][:5], 1):
    print(f"  {rank}. {feature_names[i]:<35} MLP={gi_mlp[i]:.4f}  KAN={gi_kan[i]:.4f}")
