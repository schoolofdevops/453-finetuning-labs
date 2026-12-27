"""How many weights a LoRA adapter adds. The completed function.

`layers` is a list of the layers that get an adapter, each {"name", "in", "out", "count"}. One adapter on one layer
holds r * (in + out) weights, and every copy of the layer (count) gets its own.
"""


def trainable_weights(layers, r):
    """The number of weights the adapters add to `layers` at rank `r`."""
    total = 0
    for layer in layers:
        total += r * (layer["in"] + layer["out"]) * layer["count"]
    return total
