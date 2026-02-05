import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
from ISLP.svm import plot as plot_svm
from sklearn.metrics import RocCurveDisplay
from ISLP import load_data, confusion_table
import sklearn.model_selection as skm
roc_curve = RocCurveDisplay.from_estimator 
from sklearn.model_selection import KFold


np.random.seed(1)

X = np.random.randn(200, 2)
X[:100] += 2        
X[100:150] -= 2      
y = np.array([1]*150 + [2]*50)  

data_fr = pd.DataFrame(X, columns=["x1", "x2"])
data_fr["y"] = y.astype(str)

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cm.coolwarm)
ax.set_title("Simulated Neighborhood Data")
plt.show()

X_train, X_test, y_train, y_test = skm.train_test_split(
    X, y, test_size=0.2, random_state=0
)

svm_rbf = SVC(kernel="rbf", gamma=1, C=1)
svm_rbf.fit(X_train, y_train)

param_grid = {'C': [0.1, 1, 10, 100, 1000],
              'gamma': [0.5, 1, 2, 3, 4]}
grid = GridSearchCV(SVC(), param_grid, cv=5)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Test accuracy:", best_model.score(X_test, y_test))

svm_rbf_highC = SVC(kernel="rbf", gamma=1, C=1e5)
svm_rbf_highC.fit(X_train, y_train)

kfold = KFold(5, random_state=0, shuffle=True)
grid_kfold = GridSearchCV(
    SVC(kernel="rbf", gamma=1),
    {'C': [0.1, 1, 10, 100, 1000],
     'gamma': [0.5, 1, 2, 3, 4]},
    refit=True,
    cv=kfold,
    scoring='accuracy'
)
grid_kfold.fit(X_train, y_train)

final_svm = grid_kfold.best_estimator_
y_hat_test = final_svm.predict(X_test)


cmat = confusion_matrix(y_test, y_hat_test)
print("Confusion Matrix:\n", cmat)


print("Support vectors per class:", final_svm.n_support_)
print("Total support vectors:", final_svm.n_support_.sum())


print("Best parameters:", grid_kfold.best_params_)

misclass_rate = 1 - final_svm.score(X_test, y_test)
print(f"Misclassification Rate: {misclass_rate:.2%}")
