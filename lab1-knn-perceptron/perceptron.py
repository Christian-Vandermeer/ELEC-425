import numpy as np
import matplotlib.pyplot as plt

def perceptron(X, t, eta):
    # Initialize weights
    N, dim = X.shape
    w = np.random.rand(dim, 1)  # weights
    b = 0.05  # bias

    error = N
    count = 0  # counts of datapoints being visited
    h_w = np.zeros((dim, 10000))  # stores weight history
    h_b = np.zeros((1, 10000))  # stores bias history
    upd_ind = np.zeros((1, 10000))  # stores updated indices history

    #**********************************************************************
    # Explicite bias: we do not absorb the bias term into W
    #**********************************************************************

    # Training loop

    while error > 0:
        error = 0
        for n in range(N):
            x = np.transpose(X[n, :])
            
            # Using the current w, b to predict the label for x
        
            score = np.dot(np.transpose(w), x) + b
            y_hat = float(np.sign(np.squeeze(score)))
            if y_hat == 0:
                 y_hat = 1

            # If a misclassified point is found, update weights and bias
            t_n = float(np.squeeze(t[n]))
            if y_hat != t_n:
                 w = w + eta * t_n * x.reshape(dim, 1)
                 b = b + eta * t_n
                 error += 1

            # Store current parameters for visualization
            count += 1
            h_w[:, count-1] = np.squeeze(w)
            h_b[0, count-1] = b
            upd_ind[0, count-1] = n

        # Print the message when the error is 0 (training stops)
        if error == 0:
            print("Zero Error Achieved, Training Stop!")
    
    # Remove unused space from history arrays
    h_w = h_w[:, :count]
    h_b = h_b[:, :count]
    upd_ind = upd_ind[:, :count].astype(int)

    return w, b, h_w, h_b, upd_ind
