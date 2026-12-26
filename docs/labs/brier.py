"""Score forecasts that make identical decisions

Two forecasters both predict rain every day. One assigns a probability of 0.7 and the other 0.99. Seven out of ten days are wet. Accuracy at a threshold of one half gives them the same score. How should we judge the strength of their claims?

The binary Brier score averages the squared difference between probability and outcome. Log loss penalizes near-certainty on wrong outcomes especially heavily. For a single constant prediction on this sample, the Brier score is the observed fraction times its complement plus the squared distance from that fraction.

Which constant probability minimizes the Brier score on these ten observations?

Use 0.7. The mean outcome minimizes average squared error among constants. Here its Brier score is 0.7 × 0.3 = 0.21.

Add two dry days. Find the new best constant probability and explain why this is an empirical calculation.

The wet fraction is now 7/12, about 0.583. It minimizes the loss on those twelve observations. Forecast performance on future weather requires separate dates and attention to changing conditions.

Does a smaller Brier score by itself prove better calibration?|No, the score also rewards informative separation|Yes, all scores measure only calibration|Yes, if both models use the same threshold

A forecaster can perform well by separating events from non-events. Check agreement between probabilities and observed frequencies separately.

scikit-learn · Probability calibration|https://scikit-learn.org/stable/modules/calibration.html
"""

import numpy as np
from sklearn.metrics import log_loss

weather = np.array([1, 1, 0, 1, 1, 0, 1, 0, 1, 1])
rate = weather.mean()
for p in (0.51, 0.7, 0.9, 0.99):
    prob = np.full(weather.shape, p)
    score = ((prob - weather) ** 2).mean()
    nll = log_loss(weather, prob)
    accuracy = ((prob > 0.5) == weather).mean()
    print(
        f"p={p:.2f}   accuracy={accuracy:.1f}   Brier={score:.3f}   log loss={nll:.3f}"
    )
    np.testing.assert_allclose(score, rate * (1 - rate) + (p - rate) ** 2)
