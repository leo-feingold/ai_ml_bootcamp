import numpy as np
import matplotlib.pyplot as plt
from load_data_prod import load_data
from init_network import initialize_random_weights_and_bias
from feedforward import (
    compute_hidden_nodes,
    compute_ouput_nodes,
    compute_probabilities
)
from backpropagation import (
    compute_deriv_hidden_layer_weights, 
    compute_deriv_output_layer_weights, 
    compute_deriv_hidden_layer_biases, 
    compute_deriv_output_layer_biases, 
    update_weights_hidden_layer, 
    update_weights_output_layer, 
    update_biases_hidden_layer, 
    update_biases_output_layer
)

def main():
    X_train, X_test, y_train, y_test = load_data()
    hidden_layer_components, output_layer_components = initialize_random_weights_and_bias()
    learning_rate = 0.1

    for img_index in range(len(X_train)):

        img = X_train[img_index]
        true_label = y_train[img_index]

        # forward feed 
        hidden_layer_nodes, hidden_layer_components = compute_hidden_nodes(img, hidden_layer_components)
        output_layer_nodes, output_layer_components = compute_ouput_nodes(hidden_layer_nodes, output_layer_components)
        probs = compute_probabilities(output_layer_nodes)

        # compute gradient
        dLdw = compute_deriv_hidden_layer_weights(hidden_layer_nodes, output_layer_nodes, true_label, probs, output_layer_components, img)
        dLdv = compute_deriv_output_layer_weights(hidden_layer_nodes, output_layer_nodes, true_label, probs)

        dLdb_h = compute_deriv_hidden_layer_biases(hidden_layer_nodes, output_layer_nodes, true_label, probs, output_layer_components)
        dLdb_o = compute_deriv_output_layer_biases(output_layer_nodes, true_label, probs)

        # update weights and biases
        hidden_layer_components = update_weights_hidden_layer(hidden_layer_nodes, img, hidden_layer_components, dLdw, learning_rate)
        output_layer_components = update_weights_output_layer(hidden_layer_nodes, output_layer_nodes, output_layer_components, dLdv, learning_rate)

        hidden_layer_components = update_biases_hidden_layer(hidden_layer_nodes, hidden_layer_components, dLdb_h, learning_rate)
        output_layer_components = update_biases_output_layer(output_layer_nodes, output_layer_components, dLdb_o, learning_rate)

        