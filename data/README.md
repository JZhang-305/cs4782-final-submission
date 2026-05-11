# How to load in our data

We use CIFAR-10, Fashion-MNIST, and SVHN. Torchvision pulls them for you on first use. Point `DATA_ROOT` in `code/experiments.ipynb` at wherever you want them (e.g. `./data` locally, or a Drive folder on Colab). The notebook will create the path if it isn’t there yet.

You’ll need internet the first time each dataset is requested. After that it just reads from disk. Budget around a few hundred MB for all three.

The loaders live in `code/data/datasets.py` with `download=True`. CIFAR comes in as the usual `cifar-10-batches-py` tree, Fashion-MNIST under `FashionMNIST/`, SVHN as the `.mat` dumps torchvision expects. Full train/test splits come from the torchvision APIs. We only subsample the training set during experiments.