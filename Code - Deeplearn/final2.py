import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ========== 1. BASIC PARAMETERS ==========
# FIXED 1: path was "M.5-Classwork/Code - Deeplearn/dataset.csv", which only works when run
#          from the Temp folder. Now it is built from the folder of this script.
TRAIN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset2.csv")
ACTIVATION = "leaky_relu"   # hidden layer function: "relu", "leaky_relu", "sigmoid" or "tanh"

# Good starting values (measured on the old train.csv before the bias fix, not on dataset2.csv)
# tested with OPTIMIZER "sgd": 20 epochs, one run each:
#   ACTIVATION     LEARNING_RATE   BATCH_SIZE   hidden layers   validation
#   "relu"         0.1             32           1 x 10 nodes    91%
#   "leaky_relu"   0.1             32           1 x 10 nodes    91%
#   "sigmoid"      0.1 to 0.5      32 to 128    1 x 10 nodes    91-92%
#   "tanh"         0.1 to 1        32 to 128    1 x 10 nodes    91%
# Set now: leaky_relu + adam, rate 0.001, batch 32 = 93% after 20 epochs.
# adam and momentum need a smaller rate than sgd (adam: 0.001 to 0.01).
# Bad: relu with rate 1 and batch 32 (40%), sigmoid with rate 0.01 and batch 128 (72%).
# Layers: this file is fixed at 1 hidden layer of 10 nodes, it is not a setting.
# More nodes or layers need code changes (see layer_week3.py).
#
# What clashes (read before swapping):
#   - each function only works with its OWN slope (derivative). relu with sigmoid's
#     slope = wrong learning. here ACTIVATION picks both, so they cannot mix.
#   - softmax is for the OUTPUT layer only, not a choice for ACTIVATION.
#     it compares all 10 neurons together, and the output error (A2 - truth) expects it.
#   - relu / leaky_relu with a big LEARNING_RATE: relu neurons can get stuck at 0
#     forever ("dead relu"). lower the rate, or use leaky_relu.
#   - sigmoid / tanh: slope is almost 0 when score is very big or very small, so
#     they learn slowly, more so with many layers. sigmoid usually the slowest.
OPTIMIZER = "adam"    # how weights get updated: "sgd", "momentum" or "adam"
LEARNING_RATE = 0.001 # size of each update step
BATCH_SIZE = 16      # images per update
EPOCHS = 300          # times we go through all training images
CLEAN_DATA = True  # True = drop bad rows (see clean_data), False = use the file as it is


# ========== 2. FUNCTIONS ==========
# names used in the functions:
#   x  = images, shape (784 pixels, number of images)
#   y  = true digit (0-9) of each image
#   z  = raw score of neurons, before activation
#   W1 = weights: input -> hidden, shape (10, 784)
#   b1 = bias of the 10 hidden neurons, shape (10, 1)
#   W2 = weights: hidden -> output, shape (10, 10)
#   b2 = bias of the 10 output neurons, shape (10, 1)

# pick one with ACTIVATION at the top
def activate(z):
    if ACTIVATION == "relu":
        return np.maximum(0, z)               # 0 to infinity, negative becomes 0
    if ACTIVATION == "leaky_relu":
        return np.where(z > 0, z, 0.01 * z)   # like relu, negative leaks a little
    if ACTIVATION == "sigmoid":
        return 1 / (1 + np.exp(-z))           # 0 to 1
    if ACTIVATION == "tanh":
        return np.tanh(z)                     # -1 to 1
    raise ValueError("unknown ACTIVATION: " + ACTIVATION)


# slope of the same function, used in back propagation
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
    z = z - np.max(z, axis=0)        # avoid very big numbers
    return np.exp(z) / np.sum(np.exp(z), axis=0)   # scores to probabilities


def one_hot(y):
    table = np.zeros((10, len(y)))   # one column per image, one row per digit
    table[y, np.arange(len(y))] = 1  # put 1 at the true digit
    return table


def forward(x, W1, b1, W2, b2):
    Z1 = np.dot(W1, x) + b1          # hidden layer raw score
    A1 = activate(Z1)                 # hidden layer output
    Z2 = np.dot(W2, A1) + b2         # output layer raw score
    A2 = softmax(Z2)                 # probability of each digit
    return Z1, A1, A2


def predict(x, W1, b1, W2, b2):
    Z1, A1, A2 = forward(x, W1, b1, W2, b2)
    return np.argmax(A2, axis=0)     # digit with highest probability


# one update of one weight table. name tells which memory belongs to it
memory = {}

def step(name, weight, slope):
    if OPTIMIZER == "sgd":
        return weight - LEARNING_RATE * slope       # straight down the slope

    speed, size, count = memory.get(name, (0, 0, 0))   # all start at 0

    if OPTIMIZER == "momentum":
        speed = 0.9 * speed + slope                 # keep 90% of old speed
        memory[name] = (speed, size, count)
        return weight - LEARNING_RATE * speed

    if OPTIMIZER == "adam":
        count = count + 1                           # number of updates so far
        speed = 0.9 * speed + 0.1 * slope           # average slope
        size = 0.999 * size + 0.001 * slope ** 2    # average slope squared
        memory[name] = (speed, size, count)
        speed_fix = speed / (1 - 0.9 ** count)      # fix for starting at 0
        size_fix = size / (1 - 0.999 ** count)
        return weight - LEARNING_RATE * speed_fix / (np.sqrt(size_fix) + 1e-8)

    raise ValueError("unknown OPTIMIZER: " + OPTIMIZER)


def update(x, y, W1, b1, W2, b2):
    m = len(y)                       # number of images in this batch
    Z1, A1, A2 = forward(x, W1, b1, W2, b2)

    # back propagation: how wrong is each weight
    dZ2 = A2 - one_hot(y)                    # output error: guess - truth
    dW2 = np.dot(dZ2, A1.T) / m              # slope of W2
    # FIXED 2: was np.sum(dZ2) / m, one number for all 10 neurons. It is always about 0,
    #          so b2 never learned. Now each neuron gets its own slope.
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m   # slope of b2
    dZ1 = np.dot(W2.T, dZ2) * deriv_activate(Z1) # hidden layer error
    dW1 = np.dot(dZ1, x.T) / m               # slope of W1
    # FIXED 3: was np.sum(dZ1) / m, same mistake: all hidden biases moved together.
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m   # slope of b1

    # step the opposite way, how depends on OPTIMIZER
    W1 = step("W1", W1, dW1)
    b1 = step("b1", b1, db1)
    W2 = step("W2", W2, dW2)
    b2 = step("b2", b2, db2)
    return W1, b1, W2, b2


# drops rows that are not valid. remove a rule = delete its line, remove all = CLEAN_DATA False
def clean_data(data):
    pixel_cols = data.columns.drop('Label')
    pixels = data[pixel_cols].apply(pd.to_numeric, errors='coerce').values   # text -> NaN
    labels = pd.to_numeric(data['Label'], errors='coerce').values

    keep = []                                   # row numbers that pass every check
    for i in range(len(data)):                  # i = current row
        if np.isnan(pixels[i]).any() or np.isnan(labels[i]):
            pass                                # rule 1: empty / non-number cell -> drop
        elif pixels[i].min() < 0 or pixels[i].max() > 255:
            pass                                # rule 2: pixel not 0 to 255 -> drop
        elif (pixels[i] % 1 != 0).any():
            pass                                # rule 3: pixel not a whole number (e.g. 127.5) -> drop
        elif labels[i] not in range(10):
            pass                                # rule 4: answer not digit 0 to 9 -> drop
        else:
            keep.append(i)                      # row is good

    clean = data.iloc[keep].reset_index(drop=True)
    clean[pixel_cols] = pixels[keep]
    clean['Label'] = labels[keep].astype(int)
    # FIXED 4: repeated rows were kept, so the same image could be in both train and
    #          validation and make the accuracy look better than it is.
    clean = clean.drop_duplicates().reset_index(drop=True)
    print(f'clean_data: removed {len(data) - len(clean)} of {len(data)} rows')
    return clean


def show_images(x, titles, main_title, colors):
    # x = images to draw, titles = text above each image, main_title = text at top
    plt.figure(figsize=(10, 9))
    # FIXED 5: was range(90), crashed when there are fewer than 90 validation images.
    for i in range(len(titles)):     # i = image number
        plt.subplot(9, 10, i + 1)    # 9 rows, 10 columns
        plt.imshow(x[:, i].reshape(28, 28), cmap='gray')
        plt.title(titles[i], fontsize=8, color=colors[i])
        plt.axis('off')
    plt.suptitle(main_title)
    plt.tight_layout()
    plt.show()


# ========== 3. FLOW ==========

# --- load data ---
# FIXED 6: the first column of dataset2.csv is a row number. Without index_col=0 it was
#          read as a pixel (785 pixels), and rows numbered over 255 were dropped as bad.
data = pd.read_csv(TRAIN_FILE, index_col=0)   # whole table: label + 784 pixels
if CLEAN_DATA:
    data = clean_data(data)
y = data['Label']                                       # answers
x = data.drop('Label', axis=1) / 255.0                  # pixels, from 0-255 to 0-1

# keep 10% aside to test on images the model never saw
# x_train, y_train = images and answers for learning
# x_val, y_val     = images and answers for checking
x_train, x_val, y_train, y_val = train_test_split(
    x, y, test_size=0.1, random_state=42, stratify=y
)

x_train = x_train.values.T    # turn so each column is one image
x_val = x_val.values.T
y_train = y_train.values      # table to plain array
y_val = y_val.values

# --- start with random weights, between -0.5 and 0.5 ---
# FIXED 7: was (10, 720). 720 is the number of rows, W1 needs the number of pixels, 784.
W1 = np.random.rand(10, 784) - 0.5   # input -> hidden weights
b1 = np.random.rand(10, 1) - 0.5     # hidden bias
W2 = np.random.rand(10, 10) - 0.5    # hidden -> output weights
b2 = np.random.rand(10, 1) - 0.5     # output bias

# --- train ---
m = len(y_train)                          # number of training images

for epoch in range(1, EPOCHS + 1):        # epoch = current round
    order = np.random.permutation(m)      # shuffled image numbers

    for start in range(0, m, BATCH_SIZE):         # start = first position of this batch
        pick = order[start:start + BATCH_SIZE]    # image numbers in this batch
        W1, b1, W2, b2 = update(x_train[:, pick], y_train[pick], W1, b1, W2, b2)

    if epoch % 10 == 0:
        Z1, A1, A2 = forward(x_train, W1, b1, W2, b2)
        accuracy = np.mean(np.argmax(A2, axis=0) == y_train)   # share of correct guesses
        loss = -np.mean(np.log(A2[y_train, np.arange(m)] + 1e-12))   # how wrong, lower = better
        print(f'Epoch: {epoch} Loss: {loss:.4f} Accuracy: {accuracy}')

# --- check on validation data ---
guess_val = predict(x_val, W1, b1, W2, b2)     # model guess for each validation image
val_accuracy = np.mean(guess_val == y_val)     # share of correct guesses
print(f'{ACTIVATION} {OPTIMIZER} Validation Accuracy: {val_accuracy}')

# title shows: true digit [guess]
# FIXED 8: show at most 90 images, but no more than the validation set has.
n_show = min(90, len(y_val))
titles = [f'{y_val[i]} [{guess_val[i]}]' for i in range(n_show)]   # text above each image
colors = ['green' if guess_val[i] == y_val[i] else 'red' for i in range(n_show)]   # green = right, red = wrong
show_images(x_val, titles, f'validation accuracy = {val_accuracy*100:.0f} %', colors)
 