import numpy as np

def initialize_random_weights_and_bias():
    rng = np.random.default_rng(seed = 42)

    hidden_layer_components = []
    output_layer_components = []

    for i in range(0, 16):
        hidden_layer_weights = rng.uniform(-0.1, 0.1, 784)
        hidden_layer_bias = 0.0
        hidden_layer_element = [hidden_layer_weights, hidden_layer_bias]
        hidden_layer_components.append(hidden_layer_element)
  
    for i in range(0, 10):
        output_layer_weights = rng.uniform(-0.1, 0.1, 16)
        output_layer_bias = 0.0
        output_layer_element = [output_layer_weights, output_layer_bias]
        output_layer_components.append(output_layer_element)

    return hidden_layer_components, output_layer_components