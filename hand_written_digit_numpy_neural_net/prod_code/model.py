import numpy as np
import matplotlib.pyplot as plt
import random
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

    rng = np.random.default_rng(seed=42)

    # set hyperparameters
    learning_rate = 0.01
    num_epochs = 15
    num_training_images = 5000

    print("Loading dataset...")
    X_train, X_test, y_train, y_test = load_data()
    print("Begining Training...")
    print(f"Hyperparameters:\nLearning Rate: {learning_rate}\nNumber of Epochs: {num_epochs}\nNumber of Training Images: {num_training_images}")

    hidden_layer_components, output_layer_components = initialize_random_weights_and_bias()

    # train the model
    for epoch in range(num_epochs):

        total_loss = 0
        shuffled_indices = rng.permutation(num_training_images)

        for img_index in shuffled_indices:

            img = X_train[img_index]
            true_label = y_train[img_index]

            # forward feed 
            hidden_layer_nodes, hidden_layer_components = compute_hidden_nodes(img, hidden_layer_components)
            output_layer_nodes, output_layer_components = compute_ouput_nodes(hidden_layer_nodes, output_layer_components)

            # compute the loss for the current image using the previous iterations parameters
            probs = compute_probabilities(output_layer_nodes)
            correct_label_prob = probs[true_label]
            loss = -np.log(max(correct_label_prob, 1e-15))
            total_loss += loss

            # compute gradient
            dLdw = compute_deriv_hidden_layer_weights(hidden_layer_nodes, output_layer_nodes, true_label, probs, output_layer_components, img)
            dLdv = compute_deriv_output_layer_weights(hidden_layer_nodes, output_layer_nodes, true_label, probs)

            dLdb_h = compute_deriv_hidden_layer_biases(hidden_layer_nodes, output_layer_nodes, true_label, probs, output_layer_components)
            dLdb_o = compute_deriv_output_layer_biases(output_layer_nodes, true_label, probs)

            # update weights
            hidden_layer_components = update_weights_hidden_layer(hidden_layer_nodes, img, hidden_layer_components, dLdw, learning_rate)
            output_layer_components = update_weights_output_layer(hidden_layer_nodes, output_layer_nodes, output_layer_components, dLdv, learning_rate)

            # update biases
            hidden_layer_components = update_biases_hidden_layer(hidden_layer_nodes, hidden_layer_components, dLdb_h, learning_rate)
            output_layer_components = update_biases_output_layer(output_layer_nodes, output_layer_components, dLdb_o, learning_rate)

        print(f"Loss on epoch {epoch}: {total_loss/len(X_train[:num_training_images])}")

    # test the model
    correct_count = 0
    incorrect_count = 0

    for img_index in range(len(X_test)):

        img = X_test[img_index]
        true_label = y_test[img_index]

        hidden_layer_nodes, hidden_layer_components = compute_hidden_nodes(img, hidden_layer_components)
        output_layer_nodes, output_layer_components = compute_ouput_nodes(hidden_layer_nodes, output_layer_components)
        probs = compute_probabilities(output_layer_nodes)

        if np.argmax(probs) == true_label:
            correct_count += 1

        else:
            incorrect_count += 1
        
    accuracy = correct_count/(correct_count + incorrect_count)
    print(f"Model Accuracy: {accuracy}")

    # display random images with their predictions and actual labels
    random_indices = random.sample(range(len(X_test)), 5)
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))

    for ax, index in zip(axes, random_indices):
        img = X_test[index]
        true_label = y_test[index]

        hidden_layer_nodes, hidden_layer_components = compute_hidden_nodes(img, hidden_layer_components)
        output_layer_nodes, output_layer_components = compute_ouput_nodes(hidden_layer_nodes, output_layer_components)
        probs = compute_probabilities(output_layer_nodes)
        prediction = np.argmax(probs)

        ax.imshow(img.reshape(28, 28), cmap="gray")
        ax.set_title(f"Predicted: {prediction}\nActual: {true_label}",color="green" if prediction == true_label else "red")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()