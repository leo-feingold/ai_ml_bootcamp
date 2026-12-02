import numpy as np
import matplotlib.pyplot as plt


def compute_deriv_hidden_layer_weights(hidden_layer_nodes, output_layer_nodes, true_label, probs, output_layer_components, img):

    dLdw = {}

    for j in range(len(hidden_layer_nodes)):
        total = 0

        for i in range(len(output_layer_nodes)):
            if i == true_label:
                y_i = 1
            else:
                y_i = 0
            
            total += (probs[i] - y_i) * output_layer_components[i][0][j]

        if hidden_layer_nodes[j] <= 0:
            total = 0

        for k in range(len(img)):
            dLdw[(j, k)] = total * img[k]
        
    return dLdw


def compute_deriv_output_layer_weights(hidden_layer_nodes, output_layer_nodes, true_label, probs):

    dLdv = {}

    for i in range(len(output_layer_nodes)):
        for j in range(len(hidden_layer_nodes)):
            if i == true_label:
                deriv = hidden_layer_nodes[j] * (probs[i] - 1)
            else:
                deriv = probs[i] * hidden_layer_nodes[j]

            dLdv[(i, j)] = deriv
    
    return dLdv


def compute_deriv_hidden_layer_biases(hidden_layer_nodes, output_layer_nodes, true_label, probs, output_layer_components):

    dLdb_h = []
 
    for j in range(len(hidden_layer_nodes)):
        total = 0

        for i in range(len(output_layer_nodes)):
            if i == true_label:
                y_i = 1
            else:
                y_i = 0
            
            v_ij = output_layer_components[i][0][j]
            total += (probs[i] - y_i) * v_ij

        if hidden_layer_nodes[j] <= 0:
            total = 0
        
        dLdb_h.append(total)
    
    return dLdb_h


def compute_deriv_output_layer_biases(output_layer_nodes, true_label, probs):

    dLdb_o = []

    for i in range(len(output_layer_nodes)):
        if i == true_label:
            deriv = probs[i] - 1
        else:
            deriv = probs[i]

        dLdb_o.append(deriv)
    
    return dLdb_o


def update_weights_hidden_layer(hidden_layer_nodes, img, hidden_layer_components, dLdw, learning_rate):

    for j in range(len(hidden_layer_nodes)):
        for k in range(len(img)):
            hidden_layer_components[j][0][k] -= learning_rate * dLdw[(j, k)]

    return hidden_layer_components


def update_weights_output_layer(hidden_layer_nodes, output_layer_nodes, output_layer_components, dLdv, learning_rate):

    for i in range(len(output_layer_nodes)):
        for j in range(len(hidden_layer_nodes)):
            output_layer_components[i][0][j] -= learning_rate * dLdv[(i, j)]
    
    return output_layer_components


def update_biases_hidden_layer(hidden_layer_nodes, hidden_layer_components, dLdb_h, learning_rate):
    for j in range(len(hidden_layer_nodes)):
        hidden_layer_components[j][1] -= learning_rate * dLdb_h[j]

    return hidden_layer_components


def update_biases_output_layer(output_layer_nodes, output_layer_components, dLdb_o, learning_rate):
    for i in range(len(output_layer_nodes)):
        output_layer_components[i][1] -= learning_rate * dLdb_o[i]

    return output_layer_components