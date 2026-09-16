import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from perceptron_explicit_bias import perceptron
import random 

if __name__=="__main__":
    # Load the data
    data = loadmat("2d_points.mat")
    X = data['X']  # Assuming 'X' is the key for the dataset
    y = data['y']

    random.seed(225)

    # Train the model
    w, b, h_w, h_b, ind = perceptron(X, y, 0.005)

    # Visualization of training progress
    n = h_b.shape[1]

    # Create the plot
    plt.figure()
    plt.scatter(X[:30, 0], X[:30, 1], color='red', marker='o')  # Class 1
    plt.scatter(X[30:60, 0], X[30:60, 1], color='blue', marker='.')  # Class -1

    for i in range(n):
        w_current = h_w[:, i]
        b_current = h_b[:,i]

        x_vals = np.arange(-20, 21)
        y_vals = np.divide((-b_current - np.dot(w_current[0], x_vals)), w_current[1])

        # Plot the data points
        plt.clf()
        plt.scatter(X[:30, 0], X[:30, 1], color='red', marker='o')  # Class 1
        plt.scatter(X[30:60, 0], X[30:60, 1], color='blue', marker='.')  # Class -1
        plt.scatter(X[ind[:,i], 0], X[ind[:,i], 1], color='black', marker='*')  # Current misclassified point

        # Plot the decision boundary
        plt.plot(x_vals, y_vals, color='green', label='Decision Boundary')
        plt.xlim(-2, 4)
        plt.ylim(-2, 4)
        plt.legend(loc='upper right')
        plt.draw()
        plt.pause(0.05)

    # Keep the plot open at the end
    plt.show()