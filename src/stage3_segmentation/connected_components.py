"""Manual run-length connected-component labeling."""

import numpy as np


class _UnionFind:
    def __init__(self):
        self.parent = [0]
        self.rank = [0]

    def add(self):
        label = len(self.parent)
        self.parent.append(label)
        self.rank.append(0)
        return label

    def find(self, label):
        root = label
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[label] != label:
            parent = self.parent[label]
            self.parent[label] = root
            label = parent
        return root

    def union(self, first, second):
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return
        if self.rank[root_first] < self.rank[root_second]:
            root_first, root_second = root_second, root_first
        self.parent[root_second] = root_first
        if self.rank[root_first] == self.rank[root_second]:
            self.rank[root_first] += 1


def connected_components(mask, connectivity=8):
    """Label foreground runs with 4- or 8-connectivity.

    Returns an int32 label image (zero is background) and the component count.
    """
    if not isinstance(mask, np.ndarray):
        raise ValueError("mask must be a NumPy array")
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if mask.dtype != np.bool_:
        raise ValueError("mask must have Boolean dtype")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    if height == 0 or width == 0:
        return labels, 0

    union_find = _UnionFind()
    previous_runs = []
    runs_by_row = []
    gap = 0 if connectivity == 4 else 1

    for row in range(height):
        padded = np.empty(width + 2, dtype=bool)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = mask[row]
        transitions = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1) - 1
        current_runs = []

        previous_index = 0
        for start, end in zip(starts.tolist(), ends.tolist()):
            provisional = union_find.add()
            current_runs.append((start, end, provisional))

            while (
                previous_index < len(previous_runs)
                and previous_runs[previous_index][1] < start - gap
            ):
                previous_index += 1

            overlap_index = previous_index
            while (
                overlap_index < len(previous_runs)
                and previous_runs[overlap_index][0] <= end + gap
            ):
                previous_start, previous_end, previous_label = previous_runs[
                    overlap_index
                ]
                if previous_end + gap >= start and end + gap >= previous_start:
                    union_find.union(provisional, previous_label)
                overlap_index += 1

        runs_by_row.append(current_runs)
        previous_runs = current_runs

    compact_labels = {}
    next_label = 1
    for row, row_runs in enumerate(runs_by_row):
        for start, end, provisional in row_runs:
            root = union_find.find(provisional)
            if root not in compact_labels:
                compact_labels[root] = next_label
                next_label += 1
            labels[row, start : end + 1] = compact_labels[root]

    return labels, next_label - 1
