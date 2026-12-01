"""Week 4: compare learning rate x batch size on a 2x100 MLP (config from layer_week3.py)."""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
HIDDEN = [100, 100]  # 2x100
LEARNING_RATES = [0.001, 0.01, 0.1, 1]
BATCHES = {'SGD (1)': 1, 'Mini-batch (16)': 16, 'Full batch': None}  # None = all training data
N_EPOCHS = 200      # SGD (batch 1) is by far the slowest: hours
TARGET_ACC = 0.85


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def softmax(z):
    e = np.exp(z - np.max(z, axis=0))
    return e / np.sum(e, axis=0)


class NeuralNet:
    """784 -> hidden layers (sigmoid) -> 10 (softmax)."""

    def __init__(self, hidden_sizes, n_in=784, n_out=10):
        sizes = [n_in, *hidden_sizes, n_out]
        self.W = [(np.random.rand(sizes[i+1], sizes[i]) - 0.5).astype(np.float32) for i in range(len(sizes) - 1)]
        self.b = [(np.random.rand(sizes[i+1], 1) - 0.5).astype(np.float32) for i in range(len(sizes) - 1)]

    def forward_prop(self, X):
        """Return activations of every layer, input first."""
        A = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = W @ A[-1] + b
            A.append(softmax(z) if i == len(self.W) - 1 else sigmoid(z))
        return A

    def back_prop(self, X, Y, alpha):
        m = len(Y)
        A = self.forward_prop(X)
        dZ = A[-1].copy()
        dZ[Y, np.arange(m)] -= 1  # output - one_hot(Y)
        for i in reversed(range(len(self.W))):
            dW = dZ @ A[i].T
            # one bias gradient per node (layer_week3 summed over all nodes)
            db = dZ.sum(axis=1, keepdims=True)
            if i > 0:  # uses W[i] before its update
                dZ = (self.W[i].T @ dZ) * A[i] * (1 - A[i])
            self.W[i] -= alpha / m * dW
            self.b[i] -= alpha / m * db

    def evaluate(self, X, Y):
        """Return (cross-entropy loss, accuracy)."""
        A2 = self.forward_prop(X)[-1]
        loss = -np.mean(np.log(A2[Y, np.arange(len(Y))] + 1e-12))
        return float(loss), float(np.mean(A2.argmax(axis=0) == Y))

    def fit(self, X, Y, X_val, Y_val, alpha, batch_size, n_epochs):
        m = X.shape[1]
        losses = [self.evaluate(X, Y)[0]]  # loss before training
        epochs_to_target, train_time = None, 0.0
        for epoch in range(1, n_epochs + 1):
            t0 = time.perf_counter()
            order = np.random.permutation(m)
            for start in range(0, m, batch_size):
                idx = order[start:start + batch_size]
                self.back_prop(X[:, idx], Y[idx], alpha)
            train_time += time.perf_counter() - t0  # evaluation not timed
            losses.append(self.evaluate(X, Y)[0])
            acc = self.evaluate(X_val, Y_val)[1]
            if epochs_to_target is None and acc >= TARGET_ACC:
                epochs_to_target = epoch
            if epoch % 10 == 0 or epoch == n_epochs:
                print(f'  epoch {epoch:<4} loss {losses[-1]:.4f} val_acc {acc:.4f} time {train_time:.1f}s', flush=True)
        return {'acc': acc, 'losses': losses, 'epochs': epochs_to_target, 'time': train_time}


def loss_trend(losses):
    """Rough label for the loss curve; check it against loss_curves.png."""
    steps = np.diff(losses)
    if losses[-1] > losses[0]:
        return 'increasing'
    if np.sum(steps > 0.01 * np.array(losses[:-1])) >= 2:  # 2+ rises of more than 1%
        return 'oscillating'
    if losses[-1] > 0.5:
        return 'slow'
    return 'smooth'


def print_table(title, results, cell):
    print(f'\n{title}')
    print(f"{'Batch / alpha':<18}" + ''.join(f'{a:>13}' for a in LEARNING_RATES))
    for name in BATCHES:
        print(f'{name:<18}' + ''.join(f'{cell(results[name, a]):>13}' for a in LEARNING_RATES))


def print_comparison(results):
    """Every run in one table, best accuracy first."""
    print('\n5) All runs compared (best accuracy first)')
    print(f"{'Batch':<18}{'alpha':>7}{'Accuracy':>11}{'Final loss':>12}{'Curve':>13}{'Epochs':>8}{'Time (s)':>11}")
    for (name, alpha), r in sorted(results.items(), key=lambda kv: -kv[1]['acc']):
        print(f"{name:<18}{alpha:>7}{r['acc']:>11.2%}{r['losses'][-1]:>12.4f}{loss_trend(r['losses']):>13}"
              f"{str(r['epochs'] or f'>{N_EPOCHS}'):>8}{r['time']:>11.1f}")


def main():
    data = pd.read_csv(HERE / 'train.csv')
    y = data['label'].to_numpy()
    x = data.drop(columns='label').to_numpy(np.float32) / 255.0
    x_train, x_val, Y, Y_val = train_test_split(x, y, test_size=0.1, random_state=42, stratify=y)
    X, X_val = x_train.T, x_val.T

    # each finished run is saved, so stopping and starting again does not lose hours of work
    cache = HERE / 'week4_results.json'
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    results = {}
    for name, batch in reversed(BATCHES.items()):  # fastest first
        for alpha in LEARNING_RATES:
            key = f'{name}|{alpha}|{N_EPOCHS}'
            if key not in saved:
                print(f'--- {name}, alpha={alpha} ---', flush=True)
                np.random.seed(42)  # same initial weights for every pair
                saved[key] = NeuralNet(HIDDEN).fit(
                    X, Y, X_val, Y_val, alpha, batch or X.shape[1], N_EPOCHS)
                cache.write_text(json.dumps(saved))
            results[name, alpha] = saved[key]

    print(f'\nModel {len(HIDDEN)}x{HIDDEN[0]}, {N_EPOCHS} epochs, train {X.shape[1]}, validation {X_val.shape[1]}')
    print_table('1) Accuracy (validation)', results, lambda r: f"{r['acc']:.2%}")
    print_table('2) Loss curve', results, lambda r: loss_trend(r['losses']))
    print_table('   Final training loss', results, lambda r: f"{r['losses'][-1]:.4f}")
    print_table(f'3) Epochs to reach {TARGET_ACC:.0%} accuracy', results,
                lambda r: str(r['epochs'] or f'>{N_EPOCHS}'))
    print_table('4) Training time (seconds)', results, lambda r: f"{r['time']:.2f}")

    print_comparison(results)

    fig, axes = plt.subplots(1, len(BATCHES), figsize=(15, 4.5))
    for ax, name in zip(axes, BATCHES):
        for alpha in LEARNING_RATES:
            ax.plot(results[name, alpha]['losses'], label=f'alpha={alpha}')
        ax.set(title=name, xlabel='epoch', ylabel='training loss', yscale='log')
        ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / 'loss_curves.png', dpi=150)
    print(f"\nLoss graph saved: {HERE / 'loss_curves.png'}")
    plt.show()


if __name__ == '__main__':
    main()
