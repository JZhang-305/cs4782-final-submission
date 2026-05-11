# A Close Look at Deep Learning with Small Data — CS 4782 Final Project

**Jonathan Zhang (jz2357), Wesley Zeng (wrz4) - Cornell University, CS 4782**

---

## Introduction

This repo is a from-scratch PyTorch re-implementation of Brigato & Iocchi (2020), "A Close Look at Deep Learning with Small Data." The paper's main finding is that simpler CNNs can match or outperform larger models like ResNet-20 when training data is scarce, and that basic augmentation can boost accuracy by up to 20%.



## Chosen Result

We reproduced Figure 1 (model complexity vs. accuracy, no augmentation) and Figure 2 (effect of augmentation) from the original paper, and extended both with TinyViT as a fifth model.

![Results from paper](misc/results_from_paper.png)

*Results from paper*



## GitHub Contents

```
code/               # experiments.ipynb, figure_generation.py, model and data modules
data/               # datasets download here automatically on first run
results/            # full_results.csv, figure1.png, figure2.png
poster/             # final poster PDF
report/             # final report PDF
```



## Re-implementation Details

- **Models:** CNN-lc, CNN-mc, CNN-hc (from scratch), ResNet-20 (akamaster repo, training overridden), TinyViT (our extension)
- **Datasets:** CIFAR-10, Fashion-MNIST, SVHN, sub-sampled to N = {10, 20, 40, 80, 160, 320, 640, 1280} per class
- **Metric:** Max test accuracy across checkpoints, averaged over 5 seeds
- **Key modifications:** Evaluation capped at 50 checkpoints per run instead of every epoch (evaluation otherwise dominated runtime at small N), and 5 seeds instead of the paper's 10 due to compute constraints



## Reproduction Steps

**Requirements:** Python 3.10, `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`

```bash
pip install torch torchvision numpy pandas matplotlib
```

**Run experiments:**
Open `code/experiments.ipynb` in Google Colab (GPU recommended) and run all cells. Datasets download automatically on first run. Results are saved to `results/full_results.csv`.

**Generate figures:**
Run from the repo root after experiments complete:

```bash
python code/figure_generation.py
```

Outputs `figure1.png` and `figure2.png` to `results/`.

**Compute:** Colab Pro with a T4 GPU is recommended. Full sweep takes several Colab sessions. The notebook skips already-completed runs on resume.



## Results/Insights

Our results closely match the paper (most differences under 4pp). Simpler CNNs outperform ResNet-20 at low N, augmentation helps complex models most, and TinyViT performs worst across all settings, confirming the trend extends to transformers.

![Figure 1](results/figure1.png)
*Figure 1*

![Figure 2](results/figure2.png)
*Figure 2*


## Conclusion

Simple CNNs are more reliable than larger models when labeled data is scarce. Vision transformers perform the worst of all when trained from scratch without pretraining, extending the paper's thesis beyond ResNets.

---

## References

- Brigato, L., & Iocchi, L. (2020). A close look at deep learning with small data. arXiv. https://doi.org/10.48550/arXiv.2003.12843
- Idelbayev, Y. Proper ResNet implementation for CIFAR10/CIFAR100 in PyTorch. GitHub. https://github.com/akamaster/pytorch_resnet_cifar10

---

## Acknowledgements

This project was completed as part of CS 4782 (Intro to Deep Learning), taught by Professors Kilian Weinberger and Wei-Chiu Ma at Cornell University in Spring 2026. Results were peer-reviewed as part of the course's poster session. We also thank Yerlan Idelbayev for the [pytorch_resnet_cifar10](https://github.com/akamaster/pytorch_resnet_cifar10) reference implementation that our ResNet-20 model is adapted from.
