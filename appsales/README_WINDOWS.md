# Build the NER model on Windows

The folder `venv/` that ships with this repo was created on **Linux** and will **not** work in Windows PowerShell.

**TensorFlow** (used by `convert_model.py`) supports **Python 3.9–3.12** only. If your default `python` is **3.13 or 3.14**, install **Python 3.12** and use the `py` launcher:

```powershell
py -3.12 --version
```

## One-command setup

1. Install [Python 3.12](https://www.python.org/downloads/release/python-3129/) (or 3.11) and enable **Add Python to PATH** (and the **py launcher**).
2. Open **PowerShell** in this folder (`appsales`).
3. Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\setup_windows.ps1
```

This script will:

- Remove a broken Linux-style `venv` if present
- Create a Windows `venv`
- Install TensorFlow, transformers, etc.
- Run `convert_model.py` → writes `assets/ner_model.tflite` and updates `assets/vocab.txt`

## Flutter

After `assets/ner_model.tflite` exists, add to the project root `pubspec.yaml`:

```yaml
flutter:
  assets:
    - appsales/assets/vocab.txt
    - appsales/assets/ner_model.tflite
```

Then:

```bash
flutter pub get
```

Restart the app fully.
