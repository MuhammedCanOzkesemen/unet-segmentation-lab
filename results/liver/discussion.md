### Discussion: Liver Ultrasound

**Result.** On the 109 test images the model reaches a mean Dice of 0.888 and a mean IoU of 0.808. Pixel accuracy is
0.959, against 0.807 for predicting only background. Scores are similar across benign (0.887), malignant (0.890) and
normal (0.877) images, although there are only nine normal ones.

- **Missed liver.** Recall is 0.90. Darker or shadowed parts of the organ are sometimes left out (Malignant/318, Benign/102).
- **False positives.** Precision is 0.89. In the worst cases (Malignant/413, Benign/47, Malignant/122) the liver itself is
  found, but the mask continues past its lower boundary into deeper structures with a similar texture.
- **Boundaries.** Most outlines follow the liver closely. Predictions are smoother than the hand-drawn polygons, whose
  straight edges and sharp corners are partly an annotation artefact.

**Effect of augmentation.** The handout configuration overfits: its best validation loss comes at epoch 13, then training
loss falls to about 0.03 while validation loss climbs to about 0.2. With augmentation the two stay close (0.08 and 0.11 at
epoch 30). The gain in Dice is small: 0.877 against 0.876 on validation, and 0.888 against 0.879 on test.

**Limitations**

1. **No sense of anatomy.** The model relies on local brightness and texture at 128×128, so neighbouring tissue that looks
   like liver is included, sometimes as separate patches.
2. **Unknown patient overlap and coarse labels.** The dataset has no patient ids. Near-identical frames were kept together,
   but different views of one patient may still sit in both training and test sets, which would make these scores
   optimistic. The labels are polygons with few points, which limits how precisely boundaries can be learned or judged.

**Suggested improvement.** Keep only the largest connected region of each prediction, which would remove separate
false-positive patches such as those in Benign/47. Training with a combined binary cross-entropy and Dice loss would also
reward overlap directly.
