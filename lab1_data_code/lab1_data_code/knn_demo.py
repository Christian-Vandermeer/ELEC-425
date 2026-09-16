import numpy as np
import scipy.io
import time
from knn import knn




if __name__=="__main__":

    # Load data from .mat file
    data = scipy.io.loadmat('a1digits.mat')
    digits_train = data['digits_train']
    digits_test = data['digits_test']


    train_digits = np.transpose(np.reshape(digits_train,(64, 700*10),  order='F'))
    test_digits = np.transpose(np.reshape(digits_test,(64, 400*10),  order='F'))


    # Create labels: '1'*500, '2'*500, ..., '10'*500
    train_labels = np.repeat(np.arange(1, 11), 700).reshape(-1, 1)
    test_labels = np.repeat(np.arange(1, 11), 400).reshape(-1, 1)

    # Perform k-nearest neighbor classification
    k = 10
    #knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')


    # Training the KNN classifier
    print("Training and Testing your Digits Dataset")
    start_time = time.time()

    # Train the model
    pred, k_min_label, k_min_sample = knn(test_digits, train_digits, train_labels, k, distance='euclidean')

    # Measure elapsed time
    elapsed_time = time.time() - start_time

    # Calculate and show accuracy
    print(np.sum(pred == test_labels))
    accuracy = np.sum(pred == test_labels) / len(test_labels)
    print(f"The Overall Accuracy on Test Set Achieved with k = {k}: {accuracy * 100:.2f}%")
    print(f"Time taken for training and testing: {elapsed_time:.2f} seconds.")




