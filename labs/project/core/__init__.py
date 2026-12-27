"""Generic kit code. Nothing here knows about a particular task."""


class KitError(Exception):
    """A problem with the setup or the input, not with a model's answer.

    The `ft` command prints the message and exits with code 2.
    """
