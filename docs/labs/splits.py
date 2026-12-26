"""Prevent leakage

A validation example should act like a future arrival. If its value influenced the imputation median or the scaling mean, the evaluation already contains information about that future. Assign rows to partitions before fitting transformations.

A scikit-learn pipeline records training statistics during fit. Transform reuses them. This example sends an extreme reading through the fitted pipeline. A large standardized value is a useful warning that the new distribution differs.

What median will fill the gap between 1 and 3? Estimate the standardized value of the held-out observation 100.

The median is 2. The completed training values have mean 2 and population variance 2/3. Applying those statistics to 100 gives (100 − 2) / √(2/3), roughly 120. A huge value here is a useful warning about the input distribution.

Replace 100 with 10000. Check the scaler mean before and after transform. Then deliberately fit on all rows and measure the change.

Training values become 1, 2, 3 after median imputation and the mean stays 2. A combined fit shifts the median and drags the mean toward the outlier.

Which rows may estimate the imputation median for a validation fold?|Its training rows|Its validation rows|All available rows

Each fold must learn its own preprocessing inside the training boundary.

scikit-learn · Data leakage and preprocessing|https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
"""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train = np.array([[1.0], [np.nan], [3.0]])
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
print(pipe.fit_transform(train))
print(pipe.transform([[100.0]]))
assert pipe[-1].mean_[0] == 2
