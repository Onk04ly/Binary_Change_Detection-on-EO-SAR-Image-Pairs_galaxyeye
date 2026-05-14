# EDA Summary

## Dataset Inventory
- Train: 2781 samples | Val: 334 samples | Test: 77 samples
- All pairs balanced: yes

## Label Distribution
- Train  - Change: 1.570% | No-Change: 98.430%
- Val    - Change: 2.200% | No-Change: 97.800%
- Test   - Change: 0.755% | No-Change: 99.245%
- Nominal imbalance ratio: ~1:63 (Change:No-Change)

## Image Properties
- Pre-event shape: (1024, 1024, 3)  dtype: uint8  range: [0, 255]
- Post-event shape: (1024, 1024)  dtype: uint8  range: [0, 255]
- Spatial sizes: uniform 1024x1024 across all splits

## Check 1 - No-Data (Ignore Pixel) Analysis (all train samples)
- Mean ignore ratio    : 7.40%
- Median ignore ratio  : 0.00%
- Max ignore ratio     : 94.93%
- Samples >80% ignore : 46 / 2781 (1.7%)
- Samples >50% ignore : 191 / 2781 (6.9%)
- Fully valid (0% ign): 1068 / 2781 (38.4%)
- Verdict: no-data pixels are isolated - no-data masking still needed but not dominant

## Check 2 - Change Pixel Distribution (all train samples)
- Mean change ratio         : 1.5695%
- Median change ratio       : 0.0000%
- Max change ratio          : 68.5387%
- Samples with 0 change px  : 2068 / 2781 (74.4%)
- Samples with >0 change px : 713 / 2781 (25.6%)
- Effective imbalance (adj) : ~1:109 (accounting for pure No-Change tiles)

## Check 3 - Effective Pixels per Sample
- Total pixels per tile    : 1,048,576
- Mean valid pixels        : 970,991  (92.6% of tile)
- Median valid pixels      : 1,048,572  (100.0%)
- Min valid pixels         : 53,154  (5.1%)
- Max valid pixels         : 1,048,576  (100.0%)

## Key Observations
- Change regions appear as bright/distinct patches in EO-SAR difference
- Pre-event (EO): 3ch RGB optical imagery; Post-event (SAR): 1ch grayscale radar backscatter
- SAR has heavy zero spike (~8% zero pixels from low backscatter / masked regions)
- No-data regions (both EO+SAR zero) present in subset of tiles - masked to ignore_index=255
- Good geographic diversity across 9+ scene IDs (arid, urban, coastal, agricultural)
- Remapping verified: raw {0,1,2,3} remaps cleanly to {0,1}
- 2068 pure No-Change tiles worsen effective imbalance beyond nominal 1:63

## Design Implications
- Loss function: Focal Loss or Weighted BCE (pos_weight=63) - plain BCE blind at 1:63 imbalance
  Effective imbalance ~1:109 after accounting for zero-change tiles
- Normalization: Per-modality mandatory - EO uses ImageNet stats; SAR uses dataset stats (mean=0.257, std=0.166, excl. zeros)
- Architecture: 4-channel input (3ch EO + 1ch SAR) or dual-branch encoder
- No-data masking: ignore_index=255 where both EO+SAR all-zero - loss skips these pixels
- Batch size / LR: loss computed on ~93% of tile pixels on average; factor this into LR scaling
- Evaluation: F1 / IoU / Precision / Recall only - accuracy meaningless at 1:63 imbalance
