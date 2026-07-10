# Environment Setup

This project uses Python 3.12 and PyTorch-based scripts (MLP and KAN models) for
analyzing and explaining student performance data. Follow the steps below to
create an isolated virtual environment and install all required packages.

## Prerequisites

- Python 3.10–3.12 installed and available on your `PATH`
- (Optional) An NVIDIA GPU with CUDA drivers if you want GPU-accelerated
  training. The default setup below installs the CPU-only build of PyTorch,
  which works everywhere.

Check your Python version:

```powershell
python --version
```

## 1. Create a virtual environment

From the project root:

```powershell
python -m venv venv
```

This creates a `venv/` folder containing an isolated Python environment.

## 2. Activate the virtual environment

**PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Command Prompt (cmd.exe):**

```cmd
venv\Scripts\activate.bat
```

**Git Bash / WSL:**

```bash
source venv/Scripts/activate
```

> If PowerShell blocks the activation script with an execution-policy error,
> run this once (in an elevated PowerShell if needed) and try again:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

Once activated, your prompt should be prefixed with `(venv)`.

## 3. Upgrade pip (recommended)

```powershell
python -m pip install --upgrade pip
```

## 4. Install the required packages

```powershell
pip install -r requirements.txt
```

This installs:

| Package | Used for |
|---|---|
| `pandas`, `numpy` | Data loading and manipulation |
| `matplotlib`, `seaborn` | Plotting and visualization |
| `scipy` | Statistical tests (correlation analysis) |
| `scikit-learn` | Preprocessing, train/test split, metrics |
| `imbalanced-learn` | SMOTE-NC class balancing |
| `torch` | Neural network training (MLP, KAN) |
| `pykan` | Kolmogorov-Arnold Network (`KAN`) model |
| `shap` | Model explainability (SHAP values) |

### GPU (CUDA) PyTorch — optional

The `torch` entry in `requirements.txt` installs the standard PyPI build,
which is CPU-only on most systems. If you have an NVIDIA GPU and want CUDA
acceleration, install PyTorch separately **before** running
`pip install -r requirements.txt`, using the command generated for your setup
at https://pytorch.org/get-started/locally/, for example:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Then run `pip install -r requirements.txt` — pip will see `torch` is already
satisfied and skip reinstalling it.

## 5. Verify the installation

```powershell
python -c "import pandas, numpy, matplotlib, seaborn, scipy, sklearn, imblearn, torch, kan, shap; print('All packages imported successfully')"
```

## 6. Run the scripts

With the virtual environment activated:

```powershell
python correlation_analysis.py
python smote_analysis.py
python train_mlp.py
python train_kan.py
python shap_analysis.py
python visualize_results.py
```

## Deactivating

When you're done working:

```powershell
deactivate
```
