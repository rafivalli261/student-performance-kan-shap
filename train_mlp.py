import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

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

# ── 6. Build PyTorch tensors & DataLoader ─────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
y_test_t  = torch.tensor(y_test,  dtype=torch.long).to(device)

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t),
    batch_size=256,
    shuffle=True,
)

# ── 7. Define MLP model ───────────────────────────────────────────────────────
n_features = X_train.shape[1]
n_classes  = len(np.unique(y))

class MLP(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)

model = MLP(n_features, n_classes).to(device)

print("=" * 60)
print("    Multi-Layer Perceptron (MLP) — GPA Classification")
print("=" * 60)
print(f"  Device    : {device}")
print(f"  Features  : {n_features}")
print(f"  Classes   : {n_classes} {list(class_names)}")
print(f"  Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"  Architecture: {n_features} -> 128 -> 64 -> 32 -> {n_classes}")
print(f"  Total params: {sum(p.numel() for p in model.parameters()):,}")
print("=" * 60)

# ── 8. Loss, optimizer, scheduler ────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

# ── 9. Training loop ──────────────────────────────────────────────────────────
EPOCHS = 100

print(f"\nTraining MLP for {EPOCHS} epochs ...\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    correct = 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        correct    += (logits.argmax(dim=1) == y_batch).sum().item()

    scheduler.step()

    if epoch % 10 == 0 or epoch == 1:
        avg_loss  = total_loss / len(X_train)
        train_acc = correct / len(X_train)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_test_t)
            val_loss   = criterion(val_logits, y_test_t).item()
            val_acc    = (val_logits.argmax(dim=1) == y_test_t).float().mean().item()
        model.train()

        print(f"  Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

# ── 10. Evaluate on test set ──────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    y_pred = model(X_test_t).argmax(dim=1).cpu().numpy()

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
cm   = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 60)
print("                 MLP — EVALUATION RESULTS")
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
