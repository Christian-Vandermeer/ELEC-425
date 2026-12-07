import numpy as np
import matplotlib.pyplot as plt
from knn import knn
import scipy.io

if __name__=="__main__":
    # Load data from .mat file
    data = scipy.io.loadmat('a1digits.mat')
    digits_train = data['digits_train']
    digits_test = data['digits_test']

    # Split training and validation sets
    digits_val = digits_train[:, 500:700, :]
    digits_train = digits_train[:, :500, :]

    train_digits = np.transpose(np.reshape(digits_train,(64, 500*10),  order='F'))
    val_digits = np.transpose(np.reshape(digits_val,(64, 200*10),  order='F'))

    # Labels 1-10, grouped by digit
    train_labels = np.repeat(np.arange(1, 11), 500).reshape(-1, 1)
    val_labels = np.repeat(np.arange(1, 11), 200).reshape(-1, 1)

    # Initialize variables
    val_accuracy = []
    ks = [2, 3, 4, 5, 10, 20, 30, 50, 100]

    # Loop over k values, evaluate on validation set
    for k in ks:

        print(f'Training and evaluating with k = {k}...')
        # Predict labels for the validation set
        pred, knn_label, knn_ind = knn(val_digits, train_digits, train_labels, k, distance='euclidean', dist_func=None)

        # Calculate accuracy
        accuracy = np.sum(pred == val_labels) / len(val_labels)
        print(f'The Overall Accuracy on Validation Set Achieved with k = {k}: {accuracy * 100:.2f}%')
        val_accuracy.append(accuracy)

    # Plot the accuracy on the validation set
    plt.plot(np.arange(len(ks)), val_accuracy, '-o')
    plt.title('Accuracy on Validation Set')
    plt.xlabel('Different Values of K')
    plt.ylabel('Accuracy')
    plt.xticks(np.arange(len(ks)), labels=ks)

    # Find best k
    best_k = ks[np.argmax(val_accuracy)]
    print(f'Best k is: {best_k}')

    # Test the model with the best k on the test set
    test_digits = np.transpose(np.reshape(digits_test,(64, 400*10),  order='F'))
    test_labels = np.repeat(np.arange(1, 11), 400).reshape(-1, 1)

    # Step 1: predict the test set using the best k

    pred, knn_label, knn_ind = knn(test_digits, train_digits, train_labels, best_k, distance='euclidean', dist_func=None)

    # Step 2: compute test accuracy
    accuracy = np.sum(pred == test_labels) / len(test_labels)

    # Step 3: report the result
    print(f"The final accuracy on test set is {accuracy * 100:.2f}% which is obtained with k = {best_k}, where k is selected using a validation set.")

    plt.show()

