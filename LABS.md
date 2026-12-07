# The Labs Explained

[← Back to README](README.md)

## Lab 1a: k-nearest neighbours

**Task:** recognise handwritten digits stored as 8×8 images (64 features each).

![Average training image for each digit](docs/images/digit_samples.png)

*Average training image for each digit.*

k-NN has no training step. To classify an image, it finds the `k` closest training images (Euclidean distance) and takes a majority vote.

```mermaid
flowchart LR
    A[New image] --> B[Distance to every<br>training image]
    B --> C[Keep the k closest]
    C --> D[Majority vote]
    D --> E[Predicted digit]
```

**Choosing k:** the 700 training images per digit are split into 500 for training and 200 for validation. The best `k` on validation is then scored once on the test set (400 images per digit).

![Validation accuracy for each k](docs/images/knn_k_selection.png)

| Setting | Training images per digit | Test accuracy |
|---------|---------------------------|---------------|
| `knn_demo.py`, k = 10 | 700 | 96.15 % |
| `knn_validation.py`, k = 3 | 500 | **96.25 %** |

## Lab 1b: Perceptron

**Task:** find a straight line that separates two classes of 2D points.

For each point, predict `sign(w·x + b)`. If the prediction is wrong, nudge the line using the true label `t` (±1) and learning rate `η`:

```
w ← w + η·t·x
b ← b + η·t
```

Passes over the data repeat until there are no mistakes. This only finishes when the classes are linearly separable.

![Perceptron decision boundary](docs/images/perceptron_boundary.png)

## Lab 2: k-means clustering

**Task:** group unlabelled points into `k` clusters (the visualisation supports up to 4).

```mermaid
flowchart LR
    A[Place k centres<br>at random] --> B[E step:<br>assign each point to<br>its nearest centre]
    B --> C[M step:<br>move each centre to<br>the mean of its points]
    C --> D{Any assignment<br>changed?}
    D -- yes --> B
    D -- no --> F[Done]
```

Distances are squared Euclidean, and a centre with no points stays where it is. The code is in [`lab2-kmeans/`](lab2-kmeans/), in Python (`k_means.py`) and MATLAB (`k_means.m`, run through `k_means_main.m`). Because the starting centres are random, different runs can end in different clusters.

![k-means result with three clusters](docs/images/kmeans_clusters.png)

*Best of 30 runs of `k_means.py` with k = 3 on the 150 points in `data.mat`.*

## Lab 3: Neural network from scratch

**Task:** learn the curve `y = cos(3πx₁) + sin(πx₂) + 2` from 1000 points, where `x₂ = 1 − x₁`.

```mermaid
flowchart LR
    X["Input<br>2"] -- W1 --> H1["Hidden 1<br>256, sigmoid"]
    H1 -- W2 --> H2["Hidden 2<br>256, sigmoid"]
    H2 -- W3 --> Y["Output<br>1, linear"]
```

Each training step runs a **forward pass** to predict, a **backward pass** to get gradients by the chain rule, then an **update** with the Adam optimiser (batch size 50, learning rate 0.01, 550 epochs).

| File | Job |
|------|-----|
| `weighted_sum.py` | `X·W` |
| `activation.py` | sigmoid `1 / (1 + e^(−α))` |
| `activation_gradient.py` | sigmoid slope `h·(1 − h)` |
| `compute_gradient_for_weights_and_one_layer_below.py` | gradients for a layer's weights and its input |
| `feedforward_net_sigmoid.py` | training loop and plot |

![Network fit and training loss](docs/images/neural_net_fit.png)

The network follows the target closely. The loss stays noisy late in training, moving up and down between epochs.
