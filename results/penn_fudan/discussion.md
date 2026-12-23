### Discussion: Penn-Fudan Pedestrian

**Result.** On the 25 test images the model reaches a mean Dice of 0.739 and a mean IoU of 0.605. Pixel accuracy is
0.912, but predicting only background would already score 0.827, so Dice and IoU are the meaningful numbers here.

- **Missed pedestrians.** Recall is 0.68, so about a third of pedestrian pixels are missed. Large close-up people
  (PennPed00096) and people in dark clothing against dark or blue backgrounds (PennPed00001, PennPed00014) are hit hardest.
- **False positives.** Precision is 0.78. In the worst image (FudanPed00047, Dice 0.361) most of the false-positive area
  is a group of cyclists. They look like people, but the dataset does not label them as pedestrians.
- **Boundaries.** Isolated people are outlined well (FudanPed00013, Dice 0.929). Arms, feet and gaps between legs are
  blurred or merged, and neighbouring people join into one region.

**Limitations**

1. **Very little data.** There are 119 training images. Training loss keeps falling to about 0.10 while validation loss
   levels off near 0.2, which is overfitting. With only 25 test images, the scores also depend noticeably on the split.
2. **Low resolution and incomplete labels.** Resizing to 128×128 removes thin limbs and distant people and distorts the
   aspect ratio. Some visible people, such as cyclists and distant crowds, are unlabelled, so reasonable predictions
   count as errors.

**Suggested improvement.** Replace the encoder with one pretrained on ImageNet, which suits a dataset this small.
Augmentation is a cheaper step: here it gave a lower validation Dice (0.758 against 0.787) but a higher test Dice
(0.773 against 0.739). The two sets disagree, so the evidence is inconclusive with this few images. The deployed model
was chosen on validation, before looking at test scores.
