import numpy as np
from load_data import load_data
import matplotlib.pyplot as plt

def initialize_random_weights_and_bias():
    rng = np.random.default_rng(seed = 42)

    hidden_layer_components = []
    output_layer_components = []

    for i in range(0, 16):
        hidden_layer_weights = rng.uniform(-0.1, 0.1, 784)
        hidden_layer_bias = 0.0
        hidden_layer_element = (hidden_layer_weights, hidden_layer_bias)
        hidden_layer_components.append(hidden_layer_element)
  
    for i in range(0, 10):
        output_layer_weights = rng.uniform(-0.1, 0.1, 16)
        output_layer_bias = 0.0
        output_layer_element = (output_layer_weights, output_layer_bias)
        output_layer_components.append(output_layer_element)

    return hidden_layer_components, output_layer_components

def construct_hidden_layer(img, hidden_layer_components):

    hidden_layer_nodes = []

    for element in hidden_layer_components:
        hidden_layer_weights = element[0]
        hidden_layer_bias = element[1]
        next_node = np.dot(img, hidden_layer_weights) + hidden_layer_bias
        next_node = np.maximum(0, next_node)
        hidden_layer_nodes.append(next_node)

    return hidden_layer_nodes, hidden_layer_components


def construct_ouput_nodes(hidden_layer_nodes, output_layer_components):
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


def display_predicition(output_softmax, img):
    predicted_digit = np.argmax(output_softmax)

    plt.imshow(img.reshape(28, 28), cmap="gray")
    plt.title(f"Predicted digit: {predicted_digit}")
    plt.axis("off")
    plt.show()

    print("Probabilities:", np.round(output_softmax, 3))


def main():
    X_train, X_test, y_train, y_test = load_data()
    img = X_train[0]
    hidden_layer_components, output_layer_components = initialize_random_weights_and_bias()
    hidden_layer_nodes, hidden_layer_components = construct_hidden_layer(img, hidden_layer_components)
    output_layer_nodes, output_layer_components = construct_ouput_nodes(hidden_layer_nodes, output_layer_components)
    probs = compute_probabilities(output_layer_nodes)
    display_predicition(probs, img)

if __name__ == "__main__":
    main()