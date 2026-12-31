"""One-device sequence layout, independent of other nodes' distributed state."""

def world_size():
    return 1


def rank():
    return 0


def row_range(n):
    return 0, n


def gather_rows(x):
    return x


seq_to_head = head_to_seq = gather_rows
