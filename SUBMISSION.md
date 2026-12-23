# Lab 4 submission notes

**Link to submit:** <https://muhammedcanozkesemen.github.io/unet-segmentation-lab/>
**Submission form (from the handout):** <https://forms.gle/CotHFsuRgDkQEGpT7>

| Handout requirement | Where it is met |
|---|---|
| Download and extract Penn-Fudan with Python | `unet_lab/data.py`, notebook section 2 |
| Show five image-mask pairs and explain mask values | Site "Training examples", notebook sections 2 and 4 |
| Resize to 128×128 with suitable interpolation | `preprocess_image` and `resize_mask` in `unet_lab/data.py` |
| Binary pedestrian/background masks | `load_mask` in `unet_lab/data.py` |
| 70/15/15 split at image level | `splits/`, notebook section 3 |
| U-Net from the handout | `unet_lab/model.py` (7,760,097 parameters) |
| Train 20-30 epochs, record training and validation loss | 30 epochs, `results/*/training_curves.png` |
| At least five test predictions: image, truth, prediction | `results/*/test_predictions.png` (eight per dataset), and live on the site |
| Dice and IoU on the test set, with discussion | `results/*/metrics.json`, `results/*/discussion.md`, site "Test results" |
| Two limitations and one improvement | `results/*/discussion.md`, shown on the site |
| Same model on the liver ultrasound dataset | Site "Liver Ultrasound" |
| Deployed on an open platform, with sample images and visual results | GitHub Pages site; eight test images per dataset |

| Test set | Images | Dice | IoU | Pixel accuracy |
|---|---|---|---|---|
| Pedestrian | 25 | 0.739 | 0.605 | 0.912 |
| Liver | 109 | 0.888 | 0.808 | 0.959 |
