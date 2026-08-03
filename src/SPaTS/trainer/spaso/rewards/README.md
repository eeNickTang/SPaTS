# SPaSO Reward Functions

Rewards follow the SPaTS paper (SPaSO, Eqs. 8–9).

## Rewards

| Function | Paper | Definition |
|----------|-------|------------|
| `grounding_format_reward` | (gate) | Validates `["label"]` + VT/content count; zeros invalid samples for downstream rewards |
| `patch_generation_reward` | \(r_{\mathrm{gen}}\) | \(\mathrm{HM}(F_1, \mathrm{IoU}_{avg})\); TP = patch in GT set and text within edit-distance threshold |
| `patch_dominance_reward` | \(r_{\mathrm{dom}}\) | Mean over matched steps of \(\|\{g\in G_t:g\in\mathrm{TopK}(p_t,k)\}\|/\|G_t\|\), \(k=\min(10,\|G_t\|)\) |

## Training wiring

Configured in `spaso_train.py` for `stage=pt`:

```python
reward_funcs = [
    grounding_format_reward,   # weight 0.0 (logging / gate only)
    patch_generation_reward,   # weight 0.7
    patch_dominance_reward,    # weight 0.3
]
```

Optional kwargs:
- `match_edit_dist` (default `0.1`): relative edit-distance threshold for TP text match
- `dominance_topk` (default `10`): upper bound for \(k=\min(\texttt{dominance_topk},\|G_t\|)\)
