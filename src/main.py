from df import data_to_df
from dfwwingtime import data_to_df_left_cv
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    classification_report,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
import pandas as pd
import matplotlib.pyplot as plt

X, y = data_to_df()

X = pd.DataFrame(X)
y = pd.Series(y)


df = X.copy()
df['label'] = y


print(X.describe())
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

classifiers = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=42
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance"
    ),
    "GaussianNB": GaussianNB(
        var_smoothing=1e-08
    )
}

for name, clf in classifiers.items():
    print(name)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("F1 score:", f1_score(y_test, y_pred, pos_label="PD"))
    print("Classification report:\n", classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_estimator(clf, X_test if name in ["Logistic Regression", "KNN", "GaussianNB"] else X_test, y_test)
    plt.show()