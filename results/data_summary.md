# PathMNIST data summary

Generated with `python -m data.explore`. Charts: `class_balance.png`, `samples.png`.

## Size
| split | images |
|---|---|
| train | 89,996 |
| val   | 10,004 |
| test  | 7,180 |

Each image is 28x28 RGB, flattened to 2,352 features with values in [0, 1].

## Class balance (training set)
The 9 tissue classes are fairly balanced: each one makes up between 8.8% (normal mucosa)
and 14.3% (tumor epithelium) of the images. Tumor epithelium (class 8) is the largest class.

## Binary task (tumor vs not tumor)
| split | tumor share |
|---|---|
| train | 14.3% |
| val   | 14.3% |
| test  | 17.2% |

When the 9 classes are merged into 2, the data becomes **imbalanced**: about 86% "not tumor".
A model that always answers "not tumor" would already get about 86% accuracy on train and
83% on test, so accuracy alone is a weak measure. We should also report tumor recall and
precision, and consider class weighting.

## Pixel statistics (training set)
- Overall mean 0.660, overall std 0.170.
- Per channel (R, G, B): mean 0.741 / 0.533 / 0.706, std 0.124 / 0.177 / 0.124.
  These are the usual pink/purple colors of H&E-stained tissue.
- The values are useful for normalizing inputs later (subtract the mean, divide by the std).

## Things that look odd
- **The test set comes from a different distribution than train.** Train and val have
  exactly the same class mix, but test differs a lot: for example debris is 11.5% of train
  but only 4.7% of test, and adipose is 10.4% of train but 18.6% of test. Test images are
  also a little more varied in color (higher per-channel std). PathMNIST takes its test set
  from a separate collection of slides, so test accuracy will likely come out lower than
  val accuracy. This also resembles a real hospital receiving data from a new source.
- **The "background" class contains two very different looks**: some images are almost
  white and others are solid dark purple. A simple linear model may find this class
  harder to learn as a single group.
- Some classes look alike at 28x28 resolution (for example cancer stroma and smooth muscle),
  so we should expect some confusion between them in the 9-class version.
- Low-resolution images limit how much detail a simple model can use.
