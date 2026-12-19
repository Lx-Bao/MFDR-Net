import torch


def read_weights(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint)
    return {k.removeprefix('module.'): v for k, v in state.items()}


def load_encoder(model, path):
    state = read_weights(path)
    state = {k.removeprefix('encoder.').replace('patch_embed.', 'patch_embed2.'): v
             for k, v in state.items()}
    expected = model.encoder.state_dict()
    unexpected = sorted(set(state) - set(expected))
    initialized = set()
    diu_prefixes = ('inter_layers_v.', 'inter_layers_d.', 'inter_layers_t.')
    if not any(k.startswith(diu_prefixes) for k in state):
        initialized.update(k for k in expected if k.startswith(diu_prefixes))
    position = 'patch_embed2.pos_embed2'
    if position in expected:
        if position not in state or state[position].shape != expected[position].shape:
            initialized.add(position)
    missing = sorted(set(expected) - set(state) - initialized)
    mismatched = [k for k in expected.keys() & state.keys()
                  if k not in initialized and expected[k].shape != state[k].shape]
    if missing or mismatched:
        raise RuntimeError(f'Incomplete encoder checkpoint: missing={missing}, '
                           f'shape_mismatch={mismatched}')
    tensors = {k: v if k in initialized else state[k] for k, v in expected.items()}
    model.encoder.load_state_dict(tensors, strict=True)
    print(f'Loaded {len(expected) - len(initialized)}/{len(expected)} encoder tensors; '
          f'kept initialized DIU tensors={sum(k.startswith(diu_prefixes) for k in initialized)}, '
          f'kept fixed positions={position in initialized}; excluded keys: {unexpected}')


def load_model(model, path):
    try:
        model.load_state_dict(read_weights(path), strict=True)
    except RuntimeError as error:
        raise RuntimeError('Expected a full MFDR-Net checkpoint. '
                           'Retrain or provide compatible model weights.') from error
