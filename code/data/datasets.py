import numpy as np
import torchvision.datasets as tvdatasets
from torch.utils.data import Subset


STATS = {
    'CIFAR-10': ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    'FMNIST': ((0.2860,), (0.3530,)),
    'SVHN': ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
}


def subsample(dataset, n_per_class, seed):
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.labels if hasattr(dataset, 'labels') else dataset.targets)
    indices = []
    for cls in range(10):
        cls_indices = np.where(targets == cls)[0]
        indices.extend(rng.choice(cls_indices, n_per_class, replace=False))
    return Subset(dataset, indices)


def load_dataset(name, data_root, train_transform, test_transform):
    if name == 'CIFAR-10':
        train = tvdatasets.CIFAR10(data_root, train=True, download=True, transform=train_transform)
        test = tvdatasets.CIFAR10(data_root, train=False, download=True, transform=test_transform)
    elif name == 'FMNIST':
        train = tvdatasets.FashionMNIST(data_root, train=True, download=True, transform=train_transform)
        test = tvdatasets.FashionMNIST(data_root, train=False, download=True, transform=test_transform)
    elif name == 'SVHN':
        train = tvdatasets.SVHN(data_root, split='train', download=True, transform=train_transform)
        test = tvdatasets.SVHN(data_root, split='test', download=True, transform=test_transform)
    else:
        raise ValueError(f'Unknown dataset: {name}')
    return train, test
