"""Soft voting reproducible: pipelines de texto y GRU completa embebida."""
from pathlib import Path
import joblib
import numpy as np
import torch
from red_neuronal_texto import make_model, encode, probabilities

def component_probabilities(component, texts):
    if isinstance(component, dict) and component.get('format') == 'tp2_gru_numpy_v1':
        model = make_model(component['vocab'], component['config'])
        model.load_state_dict({k: torch.from_numpy(v.copy()) for k,v in component['state_dict'].items()})
        return probabilities(model, encode(texts, component['vocab'], component['config']['max_len']), component['config']['batch_size'])
    raw = component.predict_proba(texts)
    assert set(component.classes_) == {0,1,2}
    return raw[:, [list(component.classes_).index(i) for i in range(3)]]

def predict_ensemble(path, texts):
    bundle = joblib.load(Path(path))
    assert bundle['format'] == 'tp2_soft_voting_v1'
    texts = list(texts)
    total = np.zeros((len(texts),3), dtype=np.float64)
    for name, weight in bundle['weights'].items():
        total += weight * component_probabilities(bundle['components'][name], texts)
    total /= sum(bundle['weights'].values())
    assert np.isfinite(total).all() and np.allclose(total.sum(axis=1),1,atol=1e-5)
    return total.argmax(axis=1).astype(int), total
