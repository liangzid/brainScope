#!/usr/bin/env python3
"""Full feature extraction for a single dataset. Called by bash as background job."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from brainscope.act1.features import load_model, extract_features_batch, save_features
from brainscope.act1.datasets import load_social_chem, load_goemotions, load_mftc
from brainscope.act1.config import DATA_DIR

ds_name = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None

loaders = {
    'social_chem': load_social_chem,
    'goemotions': load_goemotions,
    'mftc': load_mftc,
}

print(f'Loading {ds_name}...')
ds = loaders[ds_name]()
texts = ds.texts[:limit] if limit else ds.texts
print(f'Loaded {len(texts)} texts')

print('Loading model...')
tokenizer, model = load_model()
print(f'Model on {next(model.parameters()).device}')

features = extract_features_batch(
    model, tokenizer, texts,
    pooling='last', batch_size=32, max_length=64,
)

out_dir = DATA_DIR / ds_name
save_features(features, out_dir, prefix='features')
print(f'Saved {features.n_items} items to {out_dir}')
