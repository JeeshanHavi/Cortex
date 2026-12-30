# Setup

## Requirements

- Python 3.11+ (CI tests 3.11/3.12 on Windows & Ubuntu)
- No mandatory third-party deps for the **core safety floor**
  (`core.policy`, `core.contracts`, `core.migrate`, `core.securelog`,
  `core.prefs`, `core.privacy`) — verified by `tests/test_cleanenv.py`
  which blocks torch/flet/numpy/etc.

## CPU-only baseline (verified)

```bash
pip install -r requirements.txt   # or: nothing extra needed for tests
python -m unittest discover -s tests   # ~90s, all offline
```

## Optional backends

| Feature | Package(s) | Verified? |
|---|---|---|
| Local inference (Ollama) | run `ollama serve` — zero pip deps | simulated in CI |
| Cloud providers | any OpenAI-compatible endpoint + key in `DataBase/api.txt` or env | mocked in `provider_compat` |
| GUI | `pip install flet` | runs on Windows; a11y unverified |
| Neural/DNN | `pip install torch` (CPU wheel fine) | CPU-tested; **CUDA unverified** |
| Speech/vision tools | `sounddevice`, `cv2`, `PIL`, `numpy` | device-dependent, manual-tier |

CUDA note: `compute.detector` uses `torch.cuda.is_available()`
honestly — reports `device: cpu` when absent. Nothing claims GPU
support that wasn't measured.

## Configuration

- `DataBase/api.txt` — local secrets file (**gitignored**; never
  shipped in releases — `release.py` excludes `DataBase/`)
- `DataBase/*.json` — runtime config (intents, commands, settings);
  all parsed by `core.config` on load
- `ui/models.json` — UI model preferences
- Everything else has safe defaults; no setup wizard required.

## First run

```bash
python cortex.py            # CLI chat
python app.py               # Flet desktop UI
python devkit.py status     # subsystem health overview
```
