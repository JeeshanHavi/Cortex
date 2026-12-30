import numpy as np
import torch

import paths
from brain.neural.language_processor import tokenize, stem, bag_of_words
from brain.neural.train import load_model

_PUNCTUATION = {",", "?", "/", ".", "!"}

# Cached model so it isn't reloaded on every prediction
_model_cache = None


def _load_cached_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = load_model(str(paths.MODEL_PATH))
    return _model_cache


def predict(model, all_words, tags, sentence):
    """Predict the intent tag for a sentence."""
    device = next(model.parameters()).device
    model.eval()

    sentence = tokenize(sentence)
    sentence = [stem(w) for w in sentence if w not in _PUNCTUATION]
    bag = bag_of_words(sentence, all_words)
    bag = torch.from_numpy(np.array(bag, dtype=np.float32)).reshape(1, -1).to(device)

    with torch.no_grad():
        output = model(bag)
    _, predicted = torch.max(output, dim=1)
    return tags[predicted.item()]


def chatbot(user):
    """Classify ``user`` input with the trained intent model and return the tag."""
    model, _, _, _, all_words, tags = _load_cached_model()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return predict(model, all_words, tags, user)
