# BinRight

Snap a photo of a waste item. BinRight classifies its likely material (cardboard, glass, metal, paper, plastic, trash) and gives plain-language disposal guidance, with an honest "not sure" when confidence is low.

Built for SLAY HACKS 2026.

## How it works

- **Model**: MobileNetV3-Small (ImageNet-pretrained, frozen backbone) with a small trained classifier head (576 -> 128 -> 6).
- **Data**: [TrashNet](https://github.com/garythung/trashnet) (2,527 photos, 6 classes), MIT License. Please cite that repository if you use the dataset.
- **Training**: stratified 80/10/10 train/val/test split (seed 42). Features extracted once from the frozen backbone; only the head was trained (early stopping on validation accuracy). The dataset is gitignored; re-fetch it from the TrashNet repo to reproduce.
- **Serving**: Flask app (`app.py`), CPU inference, ~8 MB upload limit, abstains below 60% confidence.

## Honest metrics (untouched test split, 253 photos)

Overall test accuracy: **88.1%** (validation: 91.7%).

| class | precision | recall | f1 |
|---|---|---|---|
| cardboard | 0.93 | 0.90 | 0.91 |
| glass | 0.88 | 0.90 | 0.89 |
| metal | 0.81 | 0.95 | 0.88 |
| paper | 0.87 | 0.88 | 0.87 |
| plastic | 0.97 | 0.80 | 0.88 |
| trash | 0.79 | 0.85 | 0.81 |

Abstention behavior on the test split: at the 60% confidence bar the model covers 97% of photos at 89.4% accuracy; at 80% it covers 90% at 92.5%.

Known limits, stated plainly:

- TrashNet photos are studio-lit, one item, on a white background. Real-world photos (clutter, odd lighting, mixed materials) will score worse than 88%.
- The `trash` class is small (13 test photos), so its precision/recall are the least stable.
- Guidance is generic. Local recycling rules differ by city; the app says so on every result.

## Run locally

```bash
pip install -r requirements.txt
python train.py   # optional: reproduce training (needs dataset-resized/ from TrashNet)
python app.py     # serves on :5000
```

## AI assistance disclosure

Built with AI assistance (code drafting and debugging by an AI coding agent under human direction). Dataset and model choices, evaluation, and the honesty/limits sections were reviewed against the actual training outputs in `metrics.json`.
