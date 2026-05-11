from torchvision import transforms
from .datasets import STATS


def get_transforms(name):
    mean, std = STATS[name]
    normalize = transforms.Normalize(mean, std)

    if name == 'CIFAR-10':
        base = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
        aug = transforms.Compose([
            transforms.Pad(4),
            transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])

    elif name == 'FMNIST':
        base = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
        aug = transforms.Compose([
            transforms.Pad(2),
            transforms.RandomCrop(28),
            transforms.ToTensor(),
            normalize,
        ])

    elif name == 'SVHN':
        base = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
        aug = transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=(0.2, 2.0)),
            transforms.Pad(4),
            transforms.RandomCrop(32),
            transforms.ToTensor(),
            normalize,
        ])

    else:
        raise ValueError(f'Unknown dataset: {name}')

    return base, aug
