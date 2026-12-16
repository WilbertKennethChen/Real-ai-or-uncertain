# Member 4 · Small edits and native features

The [historical crop study](BASELINE.md) recovered candidate regions in 119 training pairs. Both methods achieved 50% balanced accuracy on 38 validation pairs with less than 1% region coverage. Better crop coverage alone did not demonstrate better classification.

**Current path.** [Native context](../../src/forensics.py) combines block-level color inconsistency, texture statistics from four aligned windows and five edge features. These 147 values are shared across the global and local views. [Training](../../scripts/train_screen.py) uses only image labels and takes the maximum over valid views. No approved edit masks or edit-centered inference crops are required.

On the internal originals the binary classifier recognized 70 of 72 edited documents and 206 of 207 edited photos. These counts mix edit sizes. The fresh external set has no edited examples, so it cannot establish generalization to small edits.

**Handoff.** Explain the [detector overlays](../../src/screen.js) as crop responses. Keep any mask-supervised study separate until provenance and supervision are approved. Avoid reporting localization accuracy without verified pixel labels.

[Model card](../MODEL_CARD.md) · [Team guidebook](../TEAM_GUIDEBOOK.md) · [Archived member experiment](BASELINE.md)
