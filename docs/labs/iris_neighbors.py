"""Classify Fisher’s iris flowers

A botanist measures sepal and petal length and width. Does a nearby flower tend to have the same species? Use the iris data bundled in scikit-learn. A nearest-neighbor classifier stores reference points and votes among the closest ones. Logistic regression learns linear scores instead.

Hold out the same stratified test rows for both methods. Put standardization inside each pipeline so that validation examples have no influence on training means or scales. Inspect the entire confusion matrix. On a small test set a difference of one flower can look much larger as a percentage.

Which species is likely to be easier to distinguish if its petals are much shorter than those of the other two?

Setosa. The petal measurements put these flowers in a distinct region. Inspect the first row and column of the confusion matrix for errors.

Repeat the comparison using only the first two features. Before doing so, set aside a new validation split inside the training rows for choosing features. Why?

Selecting features by the highest test score turns the test set into training feedback. Compare all four measurements with the sepal-only pair on validation rows, then evaluate one frozen choice on new untouched data.

If petal length is recorded in millimeters instead of centimeters, which step protects distances?|Column standardization fitted on training data|Stratification alone|Renaming the species

Multiplication by ten scales the column mean and standard deviation by ten too. Standardized differences stay the same.

Fisher · Iris dataset (1936), UCI Machine Learning Repository|https://archive.ics.uci.edu/dataset/53/iris
"""

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

flowers = load_iris()
train, test, y, truth = train_test_split(
    flowers.data,
    flowers.target,
    stratify=flowers.target,
    test_size=0.3,
    random_state=22,
)
print("rows true, columns predicted", flowers.target_names)
for model in (KNeighborsClassifier(n_neighbors=5), LogisticRegression(max_iter=500)):
    pipe = make_pipeline(StandardScaler(), model).fit(train, y)
    pred = pipe.predict(test)
    table = confusion_matrix(truth, pred)
    print(type(model).__name__, f"{(truth == pred).mean():.3f}")
    print(table)
    assert table.sum() == 45 and table.trace() == (truth == pred).sum()
