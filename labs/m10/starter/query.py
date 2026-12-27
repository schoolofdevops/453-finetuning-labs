"""Your search query. The kit gives this function the evidence of one incident and searches the index with
the text it returns.

`items` is a list of dicts: {"id": "E1", "kind": "events", "text": "..."}. Return one string.
"""


def make_query(items):
    # WRITE THIS: this starter searches with every word of every evidence item. Most of those words
    # (names, timestamps, 'Normal' events) say nothing about the fault. Keep only the lines that carry the error.
    return "\n".join(item["text"] for item in items)
