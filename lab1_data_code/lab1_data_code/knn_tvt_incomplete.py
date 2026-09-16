import numpy as np
import matplotlib.pyplot as plt
from knn import knn
import scipy.io

if __name__=="__main__":
    # Load the dataset (assuming digits_train, digits_val, digits_test, etc. are already loaded)
    # Replace this with actual data loading mechanism if needed (e.g., using scipy.io.loadmat)

    # Load data from .mat file
    data = scipy.io.loadmat('a1digits.mat')
    digits_train = data['digits_train']
    digits_test = data['digits_test']


    # digits_train, digits_test = load_data_from_mat('a1digits.mat')

    # Split training and validation sets
    digits_val = digits_train[:, 500:700, :]
    digits_train = digits_train[:, :500, :]


    train_digits = np.transpose(np.reshape(digits_train,(64, 500*10),  order='F'))
    val_digits = np.transpose(np.reshape(digits_val,(64, 200*10),  order='F'))
    


    # Labels (1 to 10 repeated 500 times for training and 200 times for validation)
    train_labels = np.tile(np.arange(1, 11), 500)
    val_labels = np.tile(np.arange(1, 11), 200)

    train_labels = np.repeat(np.arange(1, 11), 500).reshape(-1, 1)
    val_labels = np.repeat(np.arange(1, 11), 200).reshape(-1, 1)


    # Initialize variables
    val_accuracy = []
    ks = [2, 3, 4, 5, 10, 20, 30, 50, 100]

    
    #%***************** ATTENTION PLEASE! CORE PART HERE *******************
    #%**********************************************************************
    # Loop over k values, evaluate on validation set
    for k in ks:


        print(f'Training and evaluating with k = {k}...')
        '''
        % You need to write just one line below to call our knn function.  
        % "knn(querys, trains, labels, k, distance, dist_func)", 
        % which is implemented in knn.m
        % You need to specify the training set, and then predict on the *validation* set.
        % which has been provided above
        % You should return the "predicted label" (the first returned parameter
        % of the function "knn")
        % and save the returned values to the variable "pred" 

        < The code is incomplete; add one line of code here! >
        '''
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
    plt.xticks(np.arange(len(ks)), labels=ks) #set the ticks to be a

   

    # Find best k
    best_k = ks[np.argmax(val_accuracy)]
    print(f'Best k is: {best_k}')

    # Test the model with the best k on the test set
    # Assuming test_digits and test_labels are loaded from the dataset
    test_digits = np.transpose(np.reshape(digits_test,(64, 400*10),  order='F'))
    test_labels = np.repeat(np.arange(1, 11), 400).reshape(-1, 1)

    '''
    % ********ATTENTION PLEASE WRITE YOUR OWN CODE FOR TESTING HERE***********
    % ************************************************************************
    % fit a knn model with our best k and predict on test set

    % ******** step 1. ********
    % please fit a knn model using training digits, and get predictions on
    % test set, this should be only one line

    % Again you need to write a line below to call our knn function to 
    % apply the best k found on validation set on the test set. 
    % You should return the "predicted label" (the first returned parameter
    % of function knn)
    % and save that to variable "pred" 

    < The code is incomplete; add one line of code here! >

    '''

    pred, knn_label, knn_ind = knn(test_digits, train_digits, train_labels, best_k, distance='euclidean', dist_func=None)

    '''
    % ******** step 2. ********
    % once you get your prediction, please add one line of code to calculate 
    % the accuracy
    < The code is incomplete, add one line of code here! >
    '''
    accuracy = np.sum(pred == test_labels) / len(test_labels)

    '''
    % ******** step 3. ******** 
    % Display the following content in the Command Window, 
    % 'The final accuracy on test set is yyy %, which is obtained with k = xxx, where k is selected using a validation set.'
    % xxx should be replaced by your best k, and yyy is the final accuracy on 
    % the test set achieve by using your best k
    <The code is incomplete; add one line of code here! >
    '''
    print(f"The final accuracy on test set is {accuracy * 100:.2f}% which is obtained with k = {best_k}, where k is selected using a validation set.")

    plt.show()



