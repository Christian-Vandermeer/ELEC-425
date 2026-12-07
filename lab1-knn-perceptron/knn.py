import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import mode




def knn(querys, trains, labels, k, distance='euclidean', dist_func=None):
    """
    K-Nearest Neighbors (KNN) classification.

    Args:
    querys (np.ndarray): Query points, shape (n_query, n_dim)
    trains (np.ndarray): Training data points, shape (n_train, n_dim)
    labels (np.ndarray): Labels corresponding to the training data, shape (n_train,)
    k (int): The number of nearest neighbors
    distance (str): The distance function ('euclidean', 'cityblock', etc.)
    dist_func (callable, optional): A user-defined distance function if 'distance' is set to 'user_define'

    Returns:
    pred (np.ndarray): Predicted label for each query, shape (n_query,)
    knn_label (np.ndarray): Labels of the k-nearest neighbors for each query, shape (n_query, k)
    knn_ind (np.ndarray): Indices of the k-nearest neighbors for each query, shape (n_query, k)
    """

    # Determine the distance function to use
    if distance == "user_define" and dist_func is not None:
        dist = dist_func
    else:
        dist = distance

    # Compute pairwise distance matrix between querys and trains
    d = cdist(querys, trains, metric=dist)

    # Find indices of the k smallest distances for each query
    knn_ind = np.argsort(d, axis=1)[:, :k]

    # Get the labels of the k-nearest neighbors
    knn_label = labels[knn_ind]

    # Predict the label by taking the mode of the k nearest labels
    pred, _ = mode(knn_label, axis=1)

    # Return the predicted labels, k-nearest labels, and k-nearest indices
    return pred, knn_label, knn_ind