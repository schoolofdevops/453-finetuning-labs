"""Your memory estimate: how many GB do a model's weights take at a given precision?

`parts` is a list of dicts: {"name": "embedding table", "parameters": 311164928, "quantised": False}.
`precision` is "bf16" (16 bits per weight) or "nf4" (4 bits per weight).
Return GB, where 1 GB is 1,000,000,000 bytes. A weight of n bits takes n / 8 bytes.
"""

BITS = {"bf16": 16, "nf4": 4}


def estimate_gb(parts, precision):
    total_bytes = 0
    for part in parts:
        bits = BITS[precision]
        # WRITE THIS: this starter treats every weight as 4-bit under nf4. Only the parts marked
        # "quantised": True are stored in 4 bits. A part with "quantised": False stays at 16 bits.
        total_bytes += part["parameters"] * bits / 8
    return total_bytes / 1e9
