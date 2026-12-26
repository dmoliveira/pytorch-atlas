"""Beat a constant predictor

A model trained to estimate delivery time needs a point of reference. Mean absolute error measures minutes missed per trip and penalizes a ten-minute error twice as much as a five-minute one. Its best constant on the training data is a median.

Use a fixed validation set for comparison. A line that depends on distance should improve over the median if distance carries information. Inspect residuals by distance before adding complexity. Reserve a separate test set for any final claim.

How many examples are available for fitting and validation? What signal does a median-only predictor ignore?

A quarter of 200 gives 50 validation rows and leaves 150 for fitting. The median predictor ignores x. With a target that increases by two per unit of x plus small noise, the linear model should usually have lower validation MAE.

Insert one very large delay into training and compare the mean and median constants on the same validation rows.

A large outlier moves the mean by its size divided by the training count. The median moves only to a nearby order statistic. Linear regression can also be sensitive to delays.

Which constant minimizes training squared error?|Mean|Median in every case|Maximum

Differentiating the sum of squared deviations gives zero at the arithmetic mean.

scikit-learn · Constant regression strategies|https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html
"""

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(5)
x = rng.uniform(1, 20, (200, 1))
y = 4 + 2 * x[:, 0] + rng.normal(size=200)
a, b, c, d = train_test_split(x, y, test_size=0.25, random_state=1)
for model in (DummyRegressor(strategy="median"), LinearRegression()):
    pred = model.fit(a, c).predict(b)
    print(type(model).__name__, "validation MAE", mean_absolute_error(d, pred))
