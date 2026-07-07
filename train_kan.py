import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
from kan import KAN
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv('student_university_data_categorical_gpa.csv')
df.drop(columns=['student_id'], inplace=True)

# ── 2. Label encode categorical input columns ─────────────────────────────────
cat_cols = [
    'gender', 'country', 'major', 'part_time_job', 'relationship_status',
    'family_income_level', 'internet_quality', 'favorite_AI_tool', 'note_taking_method'
]
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

# ── 3. Encode target (GPA: A=0, B=1, C=2, D=3, E=4) ─────────────────────────
le_target = LabelEncoder()
df['GPA'] = le_target.fit_transform(df['GPA'])
class_names = le_target.classes_

X = df.drop(columns=['GPA']).values.astype(np.float32)
y = df['GPA'].values.astype(np.int64)

# ── 4. Train/test split 80/20 ─────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 5. Standardize features ───────────────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 6. Build PyTorch tensors ──────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
y_test_t  = torch.tensor(y_test,  dtype=torch.long).to(device)

dataset = {
    'train_input': X_train_t, 'train_label': y_train_t,
    'test_input':  X_test_t,  'test_label':  y_test_t,
}

# ── 7. Build KAN model ────────────────────────────────────────────────────────
n_features = X_train.shape[1]
n_classes  = len(np.unique(y))

print("=" * 60)
print("  Kolmogorov-Arnold Network (KAN) — GPA Classification")
print("=" * 60)
print(f"  Device    : {device}")
print(f"  Features  : {n_features}")
print(f"  Classes   : {n_classes} {list(class_names)}")
print(f"  Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"  Architecture: [{n_features}] -> [16] -> [{n_classes}]")
print("=" * 60)

model = KAN(
    width=[n_features, 16, n_classes],
    grid=5,
    k=3,
    seed=42,
    auto_save=False,
    device=device,
)

# ── 8. Accuracy metric closures for pykan ─────────────────────────────────────
def train_acc():
    preds = torch.argmax(model(dataset['train_input']), dim=1)
    return torch.mean((preds == dataset['train_label']).float())

def test_acc():
    preds = torch.argmax(model(dataset['test_input']), dim=1)
    return torch.mean((preds == dataset['test_label']).float())

# ── 9. Train ──────────────────────────────────────────────────────────────────
print("\nTraining KAN (steps=200, Adam, lr=1e-3, batch=256) ...")
print("Progress is logged every 20 steps.\n")

model.fit(
    dataset,
    opt='Adam',
    steps=200,
    lr=1e-3,
    loss_fn=nn.CrossEntropyLoss(),
    metrics=(train_acc, test_acc),
    display_metrics=['train_loss', 'test_loss', 'train_acc', 'test_acc'],
    batch=256,
    log=20,
)

# ── 10. Evaluate on test set ──────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    y_pred = torch.argmax(model(X_test_t), dim=1).cpu().numpy()

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
cm   = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 60)
print("                 KAN — EVALUATION RESULTS")
print("=" * 60)
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}  (weighted)")
print(f"  Recall    : {rec:.4f}  (weighted)")
print(f"  F1-Score  : {f1:.4f}  (weighted)")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

print("  Confusion Matrix (rows = Actual, cols = Predicted):")
cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
print(cm_df)
print("=" * 60)
