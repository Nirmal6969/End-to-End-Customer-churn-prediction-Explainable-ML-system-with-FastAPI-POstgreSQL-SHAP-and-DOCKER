from preprocessing import preprocess_data

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV

# data
X_train, X_test, y_train, y_test = preprocess_data()

# parameter space
'''params = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear"],
    "class_weight": [None, "balanced"]
}'''
params = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "l1_ratio": [0, 0.5, 1],  # 0 = L2, 1 = L1, 0.5 = ElasticNet
    "solver": ["saga"],  # saga supports l1_ratio
    "class_weight": [None, "balanced"]
}

# search
search = RandomizedSearchCV(
    LogisticRegression(max_iter=2000),
    param_distributions=params,
    n_iter=20,
    cv=5,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1
)



# fit
search.fit(X_train, y_train)

print("Best Parameters:")
print(search.best_params_)

print("\nBest ROC-AUC:")
print(search.best_score_)