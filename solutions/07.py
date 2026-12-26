"""Split a time series at the target

Given a Python list of observations, a positive history width, a positive horizon and a cut index, return (train, validation). Each list contains (history, target) tuples in chronological order. A history ending at index t predicts index t + horizon. Use targets before cut for training and all later targets for validation. Earlier context may cross the boundary. Incomplete windows are ignored.

Start at the first possible target index and count backward to find the exclusive end of the history.

The first full window ends at width − 1. Its target lies horizon positions ahead. For target index j, the history stops just before j − horizon + 1. Assigning each example by its target time keeps a future observation from becoming a training label.
"""


def split_windows(values, width, horizon, cut):
    train, valid = [], []
    for j in range(width - 1 + horizon, len(values)):
        end = j - horizon + 1
        sample = values[end - width : end], values[j]
        (train if j < cut else valid).append(sample)
    return train, valid


def check(fn):
    train, valid = fn(list(range(7)), 3, 2, 5)
    assert train == [([0, 1, 2], 4)], (
        "Check the horizon relative to the last observed time."
    )
    assert valid == [([1, 2, 3], 5), ([2, 3, 4], 6)], (
        "Split by target index, including the boundary."
    )
    assert fn([8, 3, 9], 1, 1, 3) == ([([8], 3), ([3], 9)], [])
    assert fn([3, 12], 3, 1, 0) == ([], [])
    assert fn([9, 3, 2, 6], 2, 1, 0) == ([], [([9, 3], 2), ([3, 2], 6)])


if __name__ == "__main__":
    check(split_windows)
    print("Reference checks passed for split_windows.")
