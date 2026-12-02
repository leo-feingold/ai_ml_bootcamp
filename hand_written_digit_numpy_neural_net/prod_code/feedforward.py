import numpy as np

def compute_hidden_nodes(img, hidden_layer_components):

    hidden_layer_nodes = []

    for element in hidden_layer_components:
        hidden_layer_weights = element[0]
        hidden_layer_bias = element[1]
        next_node = np.dot(img, hidden_layer_weights) + hidden_layer_bias
        next_node = np.maximum(0, next_node)
        hidden_layer_nodes.append(next_node)

    return hidden_layer_nodes, hidden_layer_components


def compute_ouput_nodes(hidden_layer_nodes, output_layer_components):
    output_layer_nodes = []

    for element in output_layer_components:
        output_layer_weights = element[0]
        output_layer_bias = element[1]
        output_node = np.dot(hidden_layer_nodes, output_layer_weights) + output_layer_bias

        output_layer_nodes.append(output_node)

    return output_layer_nodes, output_layer_components


def compute_probabilities(output_layer_nodes):
    scores = np.asarray(output_layer_nodes)
    exponentials = np.exp(scores - np.max(scores))
    return exponentials / np.sum(exponentials)