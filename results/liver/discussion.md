### Discussion: Liver Ultrasound

**Result.** On the 109 test images the model reaches a mean Dice of 0.879 and a mean IoU of 0.795. Pixel accuracy is
0.957, against 0.807 for predicting only background. Scores are similar across benign (0.864), malignant (0.886) and
normal (0.891) images, although there are only nine normal ones.

- **Missed liver.** Recall is 0.88. Darker or shadowed parts of the organ are sometimes left out (Benign/87, Malignant/318).
- **False positives.** Precision is 0.90. In the worst cases (Benign/47, Malignant/413, Malignant/122) the liver itself is
  found, but the mask continues past a bright boundary into deeper tissue with a similar texture.
- **Boundaries.** Most outlines follow the liver closely. Predictions are smoother than the hand-drawn polygons, whose
  straight edges and sharp corners are partly an annotation artefact.

**Limitations**

1. **Overfitting.** The best validation loss comes at epoch 13. After that, training loss keeps falling to about 0.03 while
   validation loss rises to about 0.2, so the later epochs only memorise the 513 training images.
2. **Unknown patient overlap and coarse labels.** The dataset has no patient ids. Near-identical frames were kept together,
   but different views of one patient may still sit in both training and test sets, which would make these scores
   optimistic. The labels are polygons with few points, which limits how precisely boundaries can be learned or judged.

**Suggested improvement.** Train with a combined binary cross-entropy and Dice loss, plus early stopping, to reward the
overlap directly and stop before overfitting. Keeping only the largest connected region would also remove separate
false-positive patches such as the one in Benign/47.
