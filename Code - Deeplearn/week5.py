"""Week 5: own optimizers (SGD, Momentum, Adam) in NumPy, on a 2x100 MLP with MNIST."""
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # save graphs to file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
HIDDEN = [100, 100]  # 2x100
LEARNING_RATES = [0.001, 0.01, 0.1]
BATCH = 32
N_EPOCHS = 20
TARGET_ACC = 0.90
CHECK_EVERY = 50  # steps between accuracy checks, so "step to 90%" is accurate to 50 steps


class SGD:
    def __init__(self, params, alpha):
        self.params, self.alpha = params, alpha

    def step(self, grads):
        for p, g in zip(self.params, grads):
            p -= self.alpha * g  # in place, so the network sees the new value


class Momentum:
    def __init__(self, params, alpha, beta=0.9):
        self.params, self.alpha, self.beta = params, alpha, beta
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        for p, g, v in zip(self.params, grads, self.v):
            v *= self.beta
            v += g
            p -= self.alpha * v


class Adam:
    def __init__(self, params, alpha, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params, self.alpha = params, alpha
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[:] = self.beta1 * m + (1 - self.beta1) * g
            v[:] = self.beta2 * v + (1 - self.beta2) * g * g
            m_hat = m / (1 - self.beta1 ** self.t)  # bias correction
            v_hat = v / (1 - self.beta2 ** self.t)
            p -= self.alpha * m_hat / (np.sqrt(v_hat) + self.eps)


OPTIMIZERS = {'SGD': SGD, 'Momentum': Momentum, 'Adam': Adam}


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

    def back_prop(self, X, Y):
        """Return (batch loss, gradients in the order W..., b...). Does not change the weights."""
        m = len(Y)
        A = self.forward_prop(X)
        loss = -np.mean(np.log(A[-1][Y, np.arange(m)] + 1e-12))
        dZ = A[-1].copy()
        dZ[Y, np.arange(m)] -= 1  # output - one_hot(Y)
        dW, db = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            dW[i] = dZ @ A[i].T / m
            db[i] = dZ.sum(axis=1, keepdims=True) / m
            if i > 0:
                dZ = (self.W[i].T @ dZ) * A[i] * (1 - A[i])
        return float(loss), dW + db

    def accuracy(self, X, Y):
        return float(np.mean(self.forward_prop(X)[-1].argmax(axis=0) == Y))

    def fit(self, X, Y, X_val, Y_val, optimizer, batch_size, n_epochs):
        m = X.shape[1]
        steps, losses, window = [], [], []
        step, step_to_target, time_to_target, train_time = 0, None, None, 0.0
        for epoch in range(1, n_epochs + 1):
            order = np.random.permutation(m)
            t0 = time.perf_counter()
            for start in range(0, m, batch_size):
                idx = order[start:start + batch_size]
                loss, grads = self.back_prop(X[:, idx], Y[idx])
                optimizer.step(grads)
                step += 1
                window.append(loss)
                if step % CHECK_EVERY == 0:
                    train_time += time.perf_counter() - t0  # evaluation not timed
                    steps.append(step)
                    losses.append(np.mean(window))
                    window = []
                    if step_to_target is None and self.accuracy(X_val, Y_val) >= TARGET_ACC:
                        step_to_target, time_to_target = step, train_time
                    t0 = time.perf_counter()
            train_time += time.perf_counter() - t0
            acc = self.accuracy(X_val, Y_val)
            if epoch % 5 == 0 or epoch == n_epochs:
                print(f'  epoch {epoch:<3} loss {losses[-1]:.4f} val_acc {acc:.4f} time {train_time:.1f}s', flush=True)
        return {'acc': acc, 'steps': steps, 'losses': losses, 'step_to_target': step_to_target,
                'time_to_target': time_to_target, 'time': train_time}


def check_optimizers():
    """First step from w=1 with gradient 2 and alpha 0.1 has a known answer."""
    for name, expected in [('SGD', 0.8), ('Momentum', 0.8), ('Adam', 0.9)]:
        w = np.array([1.0])
        OPTIMIZERS[name]([w], 0.1).step([np.array([2.0])])
        assert np.isclose(w[0], expected), (name, w[0])


def print_table(title, results, cell):
    print(f'\n{title}')
    print(f"{'Optimizer / alpha':<18}" + ''.join(f'{a:>12}' for a in LEARNING_RATES))
    for name in OPTIMIZERS:
        print(f'{name:<18}' + ''.join(f'{cell(results[name, a]):>12}' for a in LEARNING_RATES))


def plot_summary(results):
    """The four result tables as grouped bar charts. A missing bar is marked n/a (90% not reached)."""
    charts = [('Validation accuracy (%)', lambda r: r['acc'] * 100, '%.2f', 'linear'),
              (f'Steps to reach {TARGET_ACC:.0%}', lambda r: r['step_to_target'], '%d', 'log'),
              (f'Seconds to reach {TARGET_ACC:.0%}', lambda r: r['time_to_target'], '%.2f', 'log'),
              ('Total training time (s)', lambda r: r['time'], '%.1f', 'linear')]
    x = np.arange(len(LEARNING_RATES))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (title, value, fmt, scale) in zip(axes.flat, charts):
        for i, name in enumerate(OPTIMIZERS):
            values = [value(results[name, a]) for a in LEARNING_RATES]
            pos = x + (i - 1) * 0.27
            bars = ax.bar(pos, [np.nan if v is None else v for v in values], 0.27, label=name)
            ax.bar_label(bars, labels=['' if v is None else fmt % v for v in values], fontsize=8)
            for p, v in zip(pos, values):
                if v is None:  # x in data units, y as a fraction of the axis height (works on log scale)
                    ax.text(p, 0.02, 'n/a', ha='center', fontsize=8, transform=ax.get_xaxis_transform())
        ax.set(title=title, xlabel='alpha', yscale=scale)
        ax.set_xticks(x, LEARNING_RATES)
        ax.set_xlim(-0.5, len(x) - 0.5)  # NaN bars don't autoscale, keeps n/a inside the axes
        ax.margins(y=0.15)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / 'week5_summary.png', dpi=150)
    print(f"Summary graph saved: {HERE / 'week5_summary.png'}")


def main():
    check_optimizers()
    data = pd.read_csv(HERE / 'train.csv')
    y = data['label'].to_numpy()
    x = data.drop(columns='label').to_numpy(np.float32) / 255.0
    x_train, x_val, Y, Y_val = train_test_split(x, y, test_size=0.1, random_state=42, stratify=y)
    X, X_val = x_train.T, x_val.T

    results = {}
    for name, opt in OPTIMIZERS.items():
        for alpha in LEARNING_RATES:
            print(f'--- {name}, alpha={alpha} ---', flush=True)
            np.random.seed(42)  # same initial weights and batch order for every pair
            net = NeuralNet(HIDDEN)
            results[name, alpha] = net.fit(X, Y, X_val, Y_val, opt(net.W + net.b, alpha), BATCH, N_EPOCHS)

    print(f'\nModel {len(HIDDEN)}x{HIDDEN[0]}, batch {BATCH}, {N_EPOCHS} epochs, '
          f'train {X.shape[1]}, validation {X_val.shape[1]}')
    print_table('1) Accuracy (validation)', results, lambda r: f"{r['acc']:.2%}")
    print_table(f'2) Steps to reach {TARGET_ACC:.0%}', results,
                lambda r: str(r['step_to_target'] or 'not reached'))
    print_table(f'3) Seconds to reach {TARGET_ACC:.0%}', results,
                lambda r: f"{r['time_to_target']:.2f}" if r['step_to_target'] else '-')
    print_table('4) Total training time (seconds)', results, lambda r: f"{r['time']:.2f}")

    fig, axes = plt.subplots(1, len(LEARNING_RATES), figsize=(15, 4.5), sharey=True)
    for ax, alpha in zip(axes, LEARNING_RATES):
        for name in OPTIMIZERS:
            ax.plot(results[name, alpha]['steps'], results[name, alpha]['losses'], label=name)
        ax.set(title=f'alpha={alpha}', xlabel='step', ylabel='training loss', yscale='log')
        ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / 'week5_loss.png', dpi=150)
    print(f"\nLoss graph saved: {HERE / 'week5_loss.png'}")
    plot_summary(results)


if __name__ == '__main__':
    main()
