import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.spatial.distance import cdist


def k_means(X, n_cluster):
    """K-means clustering with a live 2D plot.

    X: (n_sample, n_feat) data matrix. n_cluster: 1 to 4.
    Returns (membership, centres).
    """
    if n_cluster > 4:
        print('You have set too many clusters.')
        print('Set the number of clusters to be 1-4.')
        print('The program and visualization allow for up to 4 clusters.')
        return None, None

    plt.figure(figsize=(8, 6))
    n_sample, n_feat = X.shape
    # Random starting centres within the range of the data
    np.random.seed()
    up_bound = np.max(X, axis=0)
    lw_bound = np.min(X, axis=0)
    centres = lw_bound + (up_bound - lw_bound) * np.random.rand(n_cluster, n_feat)

    print('Start K-means clustering ... ')
    old_membership = np.ones(n_sample, dtype=int)
    show(X, old_membership, n_cluster, centres, 'Cluster centres initialized!')
    while True:
        # Squared Euclidean distance from every point to every centre
        distance = cdist(X, centres, metric='sqeuclidean')

        # E step: assign each point to its closest centre
        membership = np.argmin(distance, axis=1)
        show(X, membership, n_cluster, centres, 'E step finished: Datapoints re-assigned!')

        # M step: move each centre to the mean of its points
        for i in range(n_cluster):
            points_in_cluster = X[membership == i]
            if len(points_in_cluster) > 0:
                centres[i] = np.mean(points_in_cluster, axis=0)
        show(X, membership, n_cluster, centres, 'M step finished: Cluster centers updated!')

        # Stop once no assignment changes
        if np.all(membership == old_membership):
            show(X, membership, n_cluster, centres, 'Done!')
            plt.show()
            return membership, centres
        old_membership = membership


def show(X, c_pred, n_cluster, centres, txt):
    symbol = ['ro', 'gp', 'bd', 'k^', 'r*']
    plt.clf()
    for i in range(n_cluster):
        marker = i % 5
        if i >= 4:
            print('Total number of clusters exceeds 4, some symbols in the plot are reused!')
        plt.plot(X[c_pred == i, 0], X[c_pred == i, 1], symbol[marker])
        plt.plot(centres[i, 0], centres[i, 1], symbol[marker][1], markerfacecolor=symbol[marker][0][0])
    plt.text(4.2, 5.4, txt, fontsize=12)
    plt.draw()
    plt.pause(0.5)


if __name__ == '__main__':
    data = loadmat('data.mat')['data']
    k_means(data, 3)
