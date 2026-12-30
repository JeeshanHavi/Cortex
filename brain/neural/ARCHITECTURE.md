# Cortex Neural Core — Architecture Audit (Prompt 39)

## Current implementation (verified by reading all 4 files)

Already **PyTorch-based** — no custom tensor/autograd code exists.
Refactoring into a new framework is NOT justified; the spec's own rule
("avoid rewriting a working model") applies.

### Components

| File | Role |
|---|---|
| `deep_neural_network.py` | `DeepNeuralNet(nn.Module)` — 5-layer MLP |
| `train.py` | `ChatDataset`, `preprocess_data`, `train_model`, `save_model`, `load_model`, `predict` |
| `neural_node.py` | `chatbot()`/`predict()` — cached inference path used by app |
| `language_processor.py` | NLTK `word_tokenize` + Porter stemmer + `bag_of_words`; regex fallback |

### DeepNeuralNet architecture
- 4× hidden blocks: `Linear → BatchNorm1d → ReLU → Dropout(0.5)`
- Output: `Linear(hidden→num_classes)` returning **raw logits**
- Init: Kaiming-normal (hidden, relu nonlinearity), Xavier-normal (output)
- Loss: `CrossEntropyLoss` (log-softmax + NLL, numerically stable)
- Optimizer: Adam(lr=0.001), `zero_grad→backward→step`, CPU (cuda unavailable on this machine)
- Gradients: PyTorch autograd — no manual gradient code

### Serialization
`torch.save({"model_state", "input_size", "hidden_size",
"output_size", "all_words", "tags"})` → `DataBase/traindata.pth`;
`torch.load(weights_only=True)` — safe loading already.

### Actual use in app
Intent classification ONLY — `intents.json` tags → tag string via
`neural_node.chatbot()`. Registered in `core/capability.py` as
`neural_intent` (kind=dnn, opt-in via `intent_probe`). NOT wired into
the default chat path — command pipeline handles intents first.

## Issues found (ranked by value)

1. **No checkpoint version field** — `save_model` dict has no `version`;
   future architecture changes can't migrate old `traindata.pth`.
   → FIXED: `CHECKPOINT_VERSION=1` written + tolerated on load.
2. **`train_model` crashes on empty data** — `loss` referenced after
   loop; empty `train_loader` → `UnboundLocalError`. → FIXED: guard.
3. **Dead MNIST example** in `deep_neural_network.py __main__` —
   harmless (torchvision installed) but confusing; left in place per
   "don't rewrite working code" — documented here instead.
4. **`train.predict` duplicates `neural_node.predict`** — legacy path;
   `neural_node` is the live one. Left for compatibility.
5. **`neural_node.chatbot` calls `model.to(device)` every inference** —
   minor; cached model already on CPU, `.to()` is cheap no-op. Not fixed.

## Highest-value improvements (implemented)
- Versioned checkpoints + migration hook
- Empty-data guard in training loop
- Unit tests: shapes, forward, serialization roundtrip, gradients

## Explicitly NOT done
- No new layers — BoW intent classification needs none; spec requires
  concrete use case + eval plan first
- No framework migration — already PyTorch, the right choice
- No rewrite of the training loop — it works; 1000 epochs on ~100
  patterns is fine for intent tags
