"""How many weights a LoRA adapter adds.

`layers` is a list of the layers that get an adapter. Each one is a dict:

    {"name": "q_proj", "in": 2048, "out": 2048, "count": 28}

`in` is the number of inputs of the layer, `out` the number of outputs, and `count` how many copies of the layer the
model holds (one per block).

An adapter on one layer is two small matrices. One has `r` rows and `in` columns, the other has `out` rows and `r`
columns. So one adapter holds r * (in + out) weights. `r` is the rank.

Run the three test cases from labs/:  uv run python -m unittest m12/work/test_lora.py
"""


def trainable_weights(layers, r):
    """The number of weights the adapters add to `layers` at rank `r`."""
    total = 0
    for layer in layers:
        pass  # TODO: add the adapter's weights for this layer to total: r * (in + out), once for every copy (count)
    return total
