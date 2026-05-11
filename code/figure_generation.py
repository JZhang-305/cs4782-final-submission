import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# INSERT FILE PATH TO YOUR FULL RESULTS
df = pd.read_csv('results/full_results.csv')

N_VALS = [10, 20, 40, 80, 160, 320, 640, 1280]
DATASETS = ['CIFAR-10', 'FMNIST', 'SVHN']

COLORS = {
    'CNN-lc': 'red',
    'CNN-mc': 'green',
    'CNN-hc': 'blue',
    'ResNet-20': 'black',
    'TinyViT': 'purple',
}


def style_ax(ax, title):
    ax.set_xscale('log')
    ax.set_xticks(N_VALS)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlim(8, 1700)
    ax.set_xlabel('Samples/class', fontsize=10)
    ax.set_ylabel('Test Accuracy', fontsize=10)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.grid(True, color='#CCCCCC', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


# Figure 1 generation
fig1_models = ['CNN-lc', 'CNN-mc', 'CNN-hc', 'ResNet-20', 'TinyViT']
fig1_data = df[(df['figure'] == 1) & (df['augmentation'] == False)]
agg1 = fig1_data.groupby(['model', 'dataset', 'n_per_class'])['max_test_accuracy'].agg(['mean', 'std']).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, ds in zip(axes, DATASETS):
    style_ax(ax, ds)
    for model in fig1_models:
        sub = agg1[(agg1['dataset'] == ds) & (agg1['model'] == model)].sort_values('n_per_class')
        if sub.empty:
            continue
        x = sub['n_per_class'].values
        mean = sub['mean'].values
        std = sub['std'].fillna(0).values
        ls = '--' if model == 'TinyViT' else '-'
        ax.plot(x, mean, color=COLORS[model], marker='o', markersize=4,
                linewidth=1.5, linestyle=ls, label=model, zorder=3)
        ax.fill_between(x, mean - std, mean + std, color=COLORS[model], alpha=0.15, zorder=2)

axes[0].legend(fontsize=8.5, framealpha=1.0, loc='upper left', edgecolor='#AAAAAA')
plt.tight_layout()
fig.savefig('results/figure1.png', dpi=200, bbox_inches='tight')
plt.close()
print("Figure 1 saved")


# Figure 2 generation
fig2_data = df[df['figure'] == 2]
agg2 = fig2_data.groupby(['model', 'dataset', 'n_per_class', 'augmentation'])['max_test_accuracy'].agg(['mean', 'std']).reset_index()

LINES = {
    ('CNN-hc', False): ('-', 'blue', 'o', 'CNN-hc w/o aug'),
    ('CNN-hc', True): ('--', 'blue', 'D', 'CNN-hc w/ aug'),
    ('ResNet-20', False): ('-', 'black', 'o', 'ResNet-20 w/o aug'),
    ('ResNet-20', True): ('--', 'black', 'D', 'ResNet-20 w/ aug'),
    ('TinyViT', False): ('-', 'purple', 'o', 'TinyViT w/o aug'),
    ('TinyViT', True): ('--', 'purple', 'D', 'TinyViT w/ aug'),
}

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, ds in zip(axes, DATASETS):
    style_ax(ax, ds)
    for (model, aug), (ls, color, mk, label) in LINES.items():
        sub = agg2[(agg2['dataset'] == ds) & (agg2['model'] == model) & (agg2['augmentation'] == aug)].sort_values('n_per_class')
        if sub.empty:
            continue
        x = sub['n_per_class'].values
        mean = sub['mean'].values
        std = sub['std'].fillna(0).values
        ax.plot(x, mean, color=color, marker=mk, markersize=4,
                linewidth=1.5, linestyle=ls, label=label, zorder=3)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, zorder=2)

axes[0].legend(fontsize=7.5, framealpha=1.0, loc='upper left', edgecolor='#AAAAAA')
plt.tight_layout()
fig.savefig('results/figure2.png', dpi=200, bbox_inches='tight')
plt.close()
print("Figure 2 saved")
