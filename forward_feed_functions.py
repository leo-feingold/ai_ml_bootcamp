import numpy as np
from load_data import load_data
import matplotlib.pyplot as plt

def construct_hidden_layer(rng, img):
    hidden_layer_nodes = []

    for i in range(0, 16):
        hidden_layer_weights = rng.random(784)
        hidden_layer_bias = rng.random()
        next_node = np.dot(img, hidden_layer_weights) + hidden_layer_bias
        next_node = np.maximum(0, next_node)
        hidden_layer_nodes.append(next_node)

    return hidden_layer_nodes, hidden_layer_weights, hidden_layer_bias

def construct_ouput_nodes(rng, hidden_layer_nodes):
    output_layer_nodes = []

    for i in range(0, 10):
        output_layer_weights = rng.random(16)
        output_layer_bias = rng.random()
        output_node = np.dot(hidden_layer_nodes, output_layer_weights) + output_layer_bias

        output_layer_nodes.append(output_node)

    return output_layer_nodes, output_layer_weights, output_layer_bias
    
def compute_probabilities(output_layer_nodes):
    scores = np.asarray(output_layer_nodes)
    exponentials = np.exp(scores)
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
    img = X_train[81]
    rng = np.random.default_rng(seed = 41)
    hidden_layer_nodes, hidden_layer_weights, hidden_layer_bias = construct_hidden_layer(rng, img)
    output_layer_nodes, output_layer_weights, output_layer_bias = construct_ouput_nodes(rng, hidden_layer_nodes)
    output_softmax = compute_probabilities(output_layer_nodes)
    display_predicition(output_softmax, img)

if __name__ == "__main__":
    main()