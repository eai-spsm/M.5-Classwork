import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ========== 1. BASIC PARAMETERS ==========
TRAIN_FILE = "train_alpha.csv"   # csv with a 'label' column + one column per pixel. change to your file
ACTIVATION = "leaky_relu"   # hidden layer function: "relu", "leaky_relu", "sigmoid" or "tanh"
OPTIMIZER = "adam"          # how weights get updated: "sgd", "momentum" or "adam"
LEARNING_RATE = 0.001       # size of each update step (adam: 0.001 to 0.01, sgd: ~0.1)
BATCH_SIZE = 64             # images per update
EPOCHS = 100                # times we go through all training images
CLEAN_DATA = True           # True = drop bad rows (see clean_data), False = use the file as it is
NUM_CLASSES = 26            # A-Z
HIDDEN = 128                # nodes in the hidden layer (10 is too small for 26 letters)

# Labels can be letters ("A".."Z" or "a".."z") or numbers (0..25 or 1..26).
# They are turned into 0..25 below, so A=0, B=1, ... Z=25.
# Notes from main_train.py still apply: each activation uses its own slope,
# softmax is output layer only, relu with a big rate can die (use leaky_relu).


# ========== 2. FUNCTIONS ==========
# names used in the functions:
#   x  = images, shape (pixels, number of images)
#   y  = true letter number (0-25) of each image
#   z  = raw score of neurons, before activation
#   W1 = weights: input -> hidden, shape (HIDDEN, pixels)
#   b1 = bias of the hidden neurons, shape (HIDDEN, 1)
#   W2 = weights: hidden -> output, shape (NUM_CLASSES, HIDDEN)
#   b2 = bias of the output neurons, shape (NUM_CLASSES, 1)

def activate(z):
    if ACTIVATION == "relu":
        return np.maximum(0, z)
    if ACTIVATION == "leaky_relu":
        return np.where(z > 0, z, 0.01 * z)
    if ACTIVATION == "sigmoid":
        return 1 / (1 + np.exp(-z))
    if ACTIVATION == "tanh":
        return np.tanh(z)
    raise ValueError("unknown ACTIVATION: " + ACTIVATION)


def deriv_activate(z):
    if ACTIVATION == "relu":
        return z > 0
    if ACTIVATION == "leaky_relu":
        return np.where(z > 0, 1, 0.01)
    if ACTIVATION == "sigmoid":
        return activate(z) * (1 - activate(z))
    if ACTIVATION == "tanh":
        return 1 - np.tanh(z) ** 2
    raise ValueError("unknown ACTIVATION: " + ACTIVATION)


def softmax(z):
    z = z - np.max(z, axis=0)
    return np.exp(z) / np.sum(np.exp(z), axis=0)


def one_hot(y):
    table = np.zeros((NUM_CLASSES, len(y)))
    table[y, np.arange(len(y))] = 1
    return table


def forward(x, W1, b1, W2, b2):
    Z1 = np.dot(W1, x) + b1
    A1 = activate(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, A2


def predict(x, W1, b1, W2, b2):
    Z1, A1, A2 = forward(x, W1, b1, W2, b2)
    return np.argmax(A2, axis=0)


memory = {}

def step(name, weight, slope):
    if OPTIMIZER == "sgd":
        return weight - LEARNING_RATE * slope

    speed, size, count = memory.get(name, (0, 0, 0))

    if OPTIMIZER == "momentum":
        speed = 0.9 * speed + slope
        memory[name] = (speed, size, count)
        return weight - LEARNING_RATE * speed

    if OPTIMIZER == "adam":
        count = count + 1
        speed = 0.9 * speed + 0.1 * slope
        size = 0.999 * size + 0.001 * slope ** 2
        memory[name] = (speed, size, count)
        speed_fix = speed / (1 - 0.9 ** count)
        size_fix = size / (1 - 0.999 ** count)
        return weight - LEARNING_RATE * speed_fix / (np.sqrt(size_fix) + 1e-8)

    raise ValueError("unknown OPTIMIZER: " + OPTIMIZER)


def update(x, y, W1, b1, W2, b2):
    m = len(y)
    Z1, A1, A2 = forward(x, W1, b1, W2, b2)

    dZ2 = A2 - one_hot(y)
    dW2 = np.dot(dZ2, A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m     # one slope per neuron
    dZ1 = np.dot(W2.T, dZ2) * deriv_activate(Z1)
    dW1 = np.dot(dZ1, x.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m     # one slope per neuron

    W1 = step("W1", W1, dW1)
    b1 = step("b1", b1, db1)
    W2 = step("W2", W2, dW2)
    b2 = step("b2", b2, db2)
    return W1, b1, W2, b2


def to_class_number(labels):
    # letters or numbers -> 0..NUM_CLASSES-1
    if labels.dtype == object or labels.dtype.kind in "US":
        return labels.astype(str).str.upper().map(lambda c: ord(c[0]) - ord('A')).values
    labels = labels.values
    if labels.min() == 1:        # EMNIST letters use 1..26
        labels = labels - 1
    return labels


# drops rows that are not valid. remove a rule = delete its line, remove all = CLEAN_DATA False
def clean_data(data):
    pixel_cols = data.columns.drop('label')
    pixels = data[pixel_cols].apply(pd.to_numeric, errors='coerce').values   # text -> NaN
    labels = data['label'].values

    # number labels: 1..26 files start at 1, so shift down by 1 (same as to_class_number)
    numbers = pd.to_numeric(data['label'], errors='coerce')
    shift = 1 if numbers.min() == 1 else 0

    keep = []                                   # row numbers that pass every check
    for i in range(len(data)):                  # i = current row
        label = labels[i]
        if np.isnan(pixels[i]).any() or pd.isna(label):
            pass                                # rule 1: empty / non-number cell -> drop
        elif pixels[i].min() < 0 or pixels[i].max() > 255:
            pass                                # rule 2: pixel not 0 to 255 -> drop
        elif isinstance(label, str):
            text = label.strip().upper()
            if len(text) == 1 and 'A' <= text <= 'Z':
                keep.append(i)                  # rule 3: letter A-Z -> keep
        elif 0 <= label - shift < NUM_CLASSES:
            keep.append(i)                      # rule 3: number in range -> keep

    clean = data.iloc[keep].reset_index(drop=True)
    clean[pixel_cols] = pixels[keep]
    print(f'clean_data: removed {len(data) - len(clean)} of {len(data)} rows')
    return clean


def letter(n):
    return chr(ord('A') + int(n))


def show_images(x, titles, main_title, side, colors):
    plt.figure(figsize=(10, 9))
    for i in range(90):
        plt.subplot(9, 10, i + 1)
        plt.imshow(x[:, i].reshape(side, side), cmap='gray')
        plt.title(titles[i], fontsize=8, color=colors[i])
        plt.axis('off')
    plt.suptitle(main_title)
    plt.tight_layout()
    plt.show()


# ========== 3. FLOW ==========

# --- load data ---
data = pd.read_csv(TRAIN_FILE)
if CLEAN_DATA:
    data = clean_data(data)
y = to_class_number(data['label'])
x = data.drop('label', axis=1) / 255.0

if y.min() < 0 or y.max() >= NUM_CLASSES:
    raise ValueError(f"labels out of range 0..{NUM_CLASSES - 1}: min {y.min()}, max {y.max()}")

pixels = x.shape[1]
side = int(round(pixels ** 0.5))     # 784 pixels -> 28x28

x_train, x_val, y_train, y_val = train_test_split(
    x, y, test_size=0.1, random_state=42, stratify=y
)

x_train = x_train.values.T
x_val = x_val.values.T

# --- start with random weights, scaled by input size (better than +-0.5 for a bigger layer) ---
W1 = (np.random.rand(HIDDEN, pixels) - 0.5) * np.sqrt(2 / pixels) * 2
b1 = np.zeros((HIDDEN, 1))
W2 = (np.random.rand(NUM_CLASSES, HIDDEN) - 0.5) * np.sqrt(2 / HIDDEN) * 2
b2 = np.zeros((NUM_CLASSES, 1))

# --- train ---
m = len(y_train)

for epoch in range(1, EPOCHS + 1):
    order = np.random.permutation(m)

    for start in range(0, m, BATCH_SIZE):
        pick = order[start:start + BATCH_SIZE]
        W1, b1, W2, b2 = update(x_train[:, pick], y_train[pick], W1, b1, W2, b2)

    if epoch % 10 == 0:
        Z1, A1, A2 = forward(x_train, W1, b1, W2, b2)
        accuracy = np.mean(np.argmax(A2, axis=0) == y_train)   # share of correct guesses
        loss = -np.mean(np.log(A2[y_train, np.arange(m)] + 1e-12))   # how wrong, lower = better
        print(f'Epoch: {epoch} Loss: {loss:.4f} Accuracy: {accuracy}')

# --- check on validation data ---
guess_val = predict(x_val, W1, b1, W2, b2)
val_accuracy = np.mean(guess_val == y_val)
print(f'{ACTIVATION} {OPTIMIZER} Validation Accuracy: {val_accuracy}')

# title shows: true letter [guess]
titles = [f'{letter(y_val[i])} [{letter(guess_val[i])}]' for i in range(90)]
colors = ['green' if guess_val[i] == y_val[i] else 'red' for i in range(90)]   # green = right, red = wrong
show_images(x_val, titles, f'validation accuracy = {val_accuracy*100:.0f} %', side, colors)
