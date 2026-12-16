# Member 2 - Data and Sampling

> **Archive only.** The commands, recommendations and results below refer to the earlier experiment. See the [current member handoff](README.md) for Screen v2.

## Completed implementation
- Manifest-backed dataset loader
- Reference and source-balanced sampling
- Grouped dataset splitting
- Duplicate detection and leakage prevention
- 13 synthetic integration tests passed
- Real-data training integration passed

## Primary controlled baseline
- Total images: 778
- Matched original-edited pairs: 389
- Genuine documents: 257
- Edited documents: 257
- Genuine photos: 132
- Edited photos: 132
- Training: 550
- Validation: 116
- Test: 112
- Class balance: 50/50
- Registered group leakage: 0
- Exact hash duplicates: 0

## Training integration
The 560-image document baseline passed real-data
forward propagation, backpropagation and optimizer
update using Member 1's MobileNetV3 implementation.

The expanded 778-image baseline has passed manifest
and archive checks, but not yet a separate training
smoke test.

## Additional candidate datasets
- Generated and genuine photos: 2716
- Generated documents: 531
- External benchmark: 437
- Proposed unseen generator IDs: 5

These remain conditional candidates, not approved
components of the primary baseline.

## Dataset access
The primary baseline is packaged locally as:
Member2_Final_Paired_Baseline_PRIVATE.zip

Raw datasets are not stored in GitHub.
Dataset access and transfer must comply with
publisher terms and individual asset restrictions.

## Limitations
- Restricted noncommercial academic use
- Individual asset rights remain unverified
- No additional human verification claimed
- Pixel-level mask supervision not approved
- Public redistribution not cleared
- Primary baseline covers localized manipulation,
  not fully generated images
- Unseen-generator evaluation remains pending
- Source-related shortcuts and residual near
  duplicates remain possible

## Usage
Use ViewDataset with include_local=False for the
global-only classification baseline.
