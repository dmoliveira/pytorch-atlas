"""Small numerical models for the teaching figures. Only the standard library is needed."""

import inspect
from math import isfinite

FIGURES = {}


def figure(title, control, inputs, start, measure, labels, prompt, *, kind="bars"):
    """Record every allowed input and its values, with a common scale across frames.

    Labels describe the series for bars/curves. For a matrix supply a column count
    instead. Models return a flat sequence in row-major order and a short reading.
    """

    def register(model):
        key = model.__name__
        assert key not in FIGURES, key
        assert kind in {"bars", "curve", "grid"}, key
        settings = list(inputs)
        assert len(set(settings)) == len(settings) >= 2 and start in settings, key
        if kind == "curve":
            assert all(isfinite(x) for x in settings) and settings == sorted(settings)
            assert 1 <= len(labels) <= 3
        frames = []
        for x in settings:
            values, reading = model(x)
            values = list(values)
            assert values and all(isfinite(n) for n in values), (key, x)
            if kind == "grid":
                assert 1 < labels <= 6 and len(values) % labels == 0
            else:
                assert len(values) == len(labels) and all(labels), key
            assert not frames or len(values) == len(frames[0][0]), key
            assert reading.strip() and "\n" not in reading, key
            frames.append([[float(f"{n:.10g}") if n else 0 for n in values], reading])
        assert len({tuple(y) for y, _ in frames}) > 1, key
        FIGURES[key] = dict(
            title=title,
            control=control,
            inputs=settings,
            start=settings.index(start),
            measure=measure,
            labels=labels,
            prompt=prompt,
            kind=kind,
            frames=frames,
            source=model.__module__.rsplit(".", 1)[-1]
            + ".py#L"
            + str(inspect.getsourcelines(model)[1]),
        )
        return model

    return register


def build_figures():
    from . import (
        applications,  # noqa: F401
        architectures,  # noqa: F401
        classical,  # noqa: F401
        foundations,  # noqa: F401
        frontier,  # noqa: F401
        language,  # noqa: F401
        systems,  # noqa: F401
    )

    return FIGURES
