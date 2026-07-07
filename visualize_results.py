import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              roc_curve, auc)
from kan import KAN
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})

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

le_target = LabelEncoder()
df['GPA'] = le_target.fit_transform(df['GPA'])
class_names = le_target.classes_          # ['A', 'B', 'C', 'D', 'E']
n_classes   = len(class_names)

X = df.drop(columns=['GPA']).values.astype(np.float32)
y = df['GPA'].values.astype(np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
X_train_t   = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test_t    = torch.tensor(X_test,  dtype=torch.float32).to(device)
y_train_t   = torch.tensor(y_train, dtype=torch.long).to(device)
y_test_t    = torch.tensor(y_test,  dtype=torch.long).to(device)

n_features  = X_train.shape[1]

# ═══════════════════════════════════════════════════════════════════════════════
# 2. TRAIN MLP
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("Training MLP ...")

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

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t), batch_size=256, shuffle=True
)

EPOCHS = 100
mlp_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

for epoch in range(1, EPOCHS + 1):
    mlp.train()
    total_loss, correct = 0.0, 0
    for X_b, y_b in train_loader:
        optimizer.zero_grad()
        logits = mlp(X_b)
        loss   = criterion(logits, y_b)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_b)
        correct    += (logits.argmax(dim=1) == y_b).sum().item()
    scheduler.step()

    mlp.eval()
    with torch.no_grad():
        val_logits = mlp(X_test_t)
        val_loss   = criterion(val_logits, y_test_t).item()
        val_acc    = (val_logits.argmax(dim=1) == y_test_t).float().mean().item()

    mlp_history['train_loss'].append(total_loss / len(X_train))
    mlp_history['val_loss'].append(val_loss)
    mlp_history['train_acc'].append(correct / len(X_train))
    mlp_history['val_acc'].append(val_acc)

    if epoch % 10 == 0 or epoch == 1:
        print(f"  Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {mlp_history['train_loss'][-1]:.4f} | "
              f"Val Acc: {val_acc:.4f}")

mlp.eval()
with torch.no_grad():
    mlp_logits_np = mlp(X_test_t).cpu().numpy()
mlp_proba  = torch.softmax(torch.tensor(mlp_logits_np), dim=1).numpy()
mlp_pred   = mlp_proba.argmax(axis=1)

# ═══════════════════════════════════════════════════════════════════════════════
# 3. TRAIN KAN
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Training KAN ...")

dataset_kan = {
    'train_input': X_train_t, 'train_label': y_train_t,
    'test_input':  X_test_t,  'test_label':  y_test_t,
}

kan_model = KAN(
    width=[n_features, 16, n_classes],
    grid=5, k=3, seed=42,
    auto_save=False, device=device,
)

def train_acc_kan():
    preds = torch.argmax(kan_model(dataset_kan['train_input']), dim=1)
    return torch.mean((preds == dataset_kan['train_label']).float())

def test_acc_kan():
    preds = torch.argmax(kan_model(dataset_kan['test_input']), dim=1)
    return torch.mean((preds == dataset_kan['test_label']).float())

kan_results = kan_model.fit(
    dataset_kan,
    opt='Adam', steps=200, lr=1e-3,
    loss_fn=nn.CrossEntropyLoss(),
    metrics=(train_acc_kan, test_acc_kan),
    display_metrics=['train_loss', 'test_loss', 'train_acc_kan', 'test_acc_kan'],
    batch=256, log=20,
)

kan_model.eval()
with torch.no_grad():
    kan_logits_np = kan_model(X_test_t).cpu().numpy()
kan_proba = torch.softmax(torch.tensor(kan_logits_np), dim=1).numpy()
kan_pred  = kan_proba.argmax(axis=1)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. COMPUTE METRICS
# ═══════════════════════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred, proba):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                    output_dict=True, zero_division=0)

    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    roc   = {}
    for i, cls in enumerate(class_names):
        if y_bin[:, i].sum() > 0:
            fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
            roc[cls] = (fpr, tpr, auc(fpr, tpr))

    return dict(acc=acc, prec=prec, rec=rec, f1=f1, cm=cm, report=report, roc=roc)

mlp_m = compute_metrics(y_test, mlp_pred, mlp_proba)
kan_m = compute_metrics(y_test, kan_pred, kan_proba)

print("\n" + "=" * 60)
print(f"MLP  -> Acc: {mlp_m['acc']:.4f} | F1: {mlp_m['f1']:.4f}")
print(f"KAN  -> Acc: {kan_m['acc']:.4f} | F1: {kan_m['f1']:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PLOT 1 — CONFUSION MATRICES
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Confusion Matrix — GPA Classification', fontsize=14, fontweight='bold')

for ax, metrics, title in zip(axes,
                               [mlp_m, kan_m],
                               ['MLP', 'KAN (pykan)']):
    cm_norm = metrics['cm'].astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm  = np.divide(cm_norm, row_sums, where=row_sums != 0)

    sns.heatmap(
        cm_norm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor='grey', ax=ax,
        vmin=0, vmax=1,
    )
    # overlay raw counts
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            raw = metrics['cm'][i, j]
            ax.text(j + 0.5, i + 0.72, f'({raw})',
                    ha='center', va='center', fontsize=8, color='dimgray')

    ax.set_title(f'{title}  |  Acc: {metrics["acc"]:.4f}', fontweight='bold')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('Actual Label')

plt.tight_layout()
plt.savefig('viz_confusion_matrix.png', bbox_inches='tight')
print("\nSaved: viz_confusion_matrix.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. PLOT 2 — TRAINING HISTORY
# ═══════════════════════════════════════════════════════════════════════════════
kan_train_loss = kan_results['train_loss']
kan_test_loss  = kan_results['test_loss']
kan_train_acc  = kan_results['train_acc_kan']
kan_test_acc   = kan_results['test_acc_kan']

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle('Training History', fontsize=14, fontweight='bold')

# MLP Loss
ax = axes[0, 0]
ax.plot(mlp_history['train_loss'], label='Train Loss', color='steelblue')
ax.plot(mlp_history['val_loss'],   label='Val Loss',   color='tomato', linestyle='--')
ax.set_title('MLP — Loss'); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
ax.legend(); ax.grid(True, alpha=0.3)

# MLP Accuracy
ax = axes[0, 1]
ax.plot(mlp_history['train_acc'], label='Train Acc', color='steelblue')
ax.plot(mlp_history['val_acc'],   label='Val Acc',   color='tomato', linestyle='--')
ax.set_title('MLP — Accuracy'); ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1); ax.legend(); ax.grid(True, alpha=0.3)

# KAN Loss
ax = axes[1, 0]
ax.plot(kan_train_loss, label='Train Loss', color='darkorange')
ax.plot(kan_test_loss,  label='Val Loss',   color='purple', linestyle='--')
ax.set_title('KAN — Loss'); ax.set_xlabel('Step'); ax.set_ylabel('Loss')
ax.legend(); ax.grid(True, alpha=0.3)

# KAN Accuracy
ax = axes[1, 1]
ax.plot(kan_train_acc, label='Train Acc', color='darkorange')
ax.plot(kan_test_acc,  label='Val Acc',   color='purple', linestyle='--')
ax.set_title('KAN — Accuracy'); ax.set_xlabel('Step'); ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1); ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('viz_training_history.png', bbox_inches='tight')
print("Saved: viz_training_history.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. PLOT 3 — PER-CLASS METRICS
# ═══════════════════════════════════════════════════════════════════════════════
def extract_per_class(report):
    prec_list, rec_list, f1_list = [], [], []
    for cls in class_names:
        prec_list.append(report[cls]['precision'])
        rec_list.append(report[cls]['recall'])
        f1_list.append(report[cls]['f1-score'])
    return prec_list, rec_list, f1_list

mlp_prec, mlp_rec, mlp_f1 = extract_per_class(mlp_m['report'])
kan_prec, kan_rec, kan_f1 = extract_per_class(kan_m['report'])

x      = np.arange(len(class_names))
width  = 0.25
colors = ['steelblue', 'tomato', 'seagreen']

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
fig.suptitle('Per-Class Metrics (Precision / Recall / F1)', fontsize=14, fontweight='bold')

for ax, (p, r, f), title in zip(axes,
                                  [(mlp_prec, mlp_rec, mlp_f1),
                                   (kan_prec, kan_rec, kan_f1)],
                                  ['MLP', 'KAN (pykan)']):
    bars_p = ax.bar(x - width, p, width, label='Precision', color=colors[0], alpha=0.85)
    bars_r = ax.bar(x,          r, width, label='Recall',    color=colors[1], alpha=0.85)
    bars_f = ax.bar(x + width,  f, width, label='F1-Score',  color=colors[2], alpha=0.85)

    for bars in [bars_p, bars_r, bars_f]:
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2., h + 0.01,
                        f'{h:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_title(title, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Grade {c}' for c in class_names])
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.12)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('viz_per_class_metrics.png', bbox_inches='tight')
print("Saved: viz_per_class_metrics.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. PLOT 4 — OVERALL METRIC COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
metric_names = ['Accuracy', 'Precision\n(weighted)', 'Recall\n(weighted)', 'F1-Score\n(weighted)']
mlp_vals = [mlp_m['acc'], mlp_m['prec'], mlp_m['rec'], mlp_m['f1']]
kan_vals = [kan_m['acc'], kan_m['prec'], kan_m['rec'], kan_m['f1']]

x     = np.arange(len(metric_names))
width = 0.32

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle('MLP vs KAN — Overall Metric Comparison', fontsize=14, fontweight='bold')

bars_mlp = ax.bar(x - width / 2, mlp_vals, width, label='MLP',        color='steelblue', alpha=0.85)
bars_kan = ax.bar(x + width / 2, kan_vals, width, label='KAN (pykan)', color='darkorange', alpha=0.85)

for bars in [bars_mlp, bars_kan]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + 0.003,
                f'{h:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.set_ylabel('Score')
ax.set_ylim(0, 1.05)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('viz_model_comparison.png', bbox_inches='tight')
print("Saved: viz_model_comparison.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 9. PLOT 5 — ROC CURVES (One-vs-Rest)
# ═══════════════════════════════════════════════════════════════════════════════
colors_roc = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('ROC Curves — One-vs-Rest (per GPA grade)', fontsize=14, fontweight='bold')

for ax, metrics, title, line_style in zip(
        axes,
        [mlp_m, kan_m],
        ['MLP', 'KAN (pykan)'],
        ['-', '--']):

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.50)')
    for i, (cls, color) in enumerate(zip(class_names, colors_roc)):
        if cls in metrics['roc']:
            fpr, tpr, roc_auc = metrics['roc'][cls]
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f'Grade {cls}  (AUC = {roc_auc:.3f})')
        else:
            ax.plot([], [], color=color, lw=2, label=f'Grade {cls}  (no samples)')

    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('viz_roc_curves.png', bbox_inches='tight')
print("Saved: viz_roc_curves.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 10. SHOW ALL
# ═══════════════════════════════════════════════════════════════════════════════
print("\nAll visualizations saved. Displaying ...")
plt.show()
