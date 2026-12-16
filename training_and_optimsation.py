#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes training and optimisation for task 7

@author: B14 (100464097, 100484344, 100436763, 100434904)
@date:   16/12/2026

"""
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score

from knn import kNNClassifier

SEED = 42

#loads dataset and seperates features from labels
data = pd.read_csv('cleaned_dataset.csv')
X = data.drop(['label', 'encoded_labels'], axis=1)
y = data['encoded_labels']

#split data into 80/20 and stratifies keeping letter class balanced
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
print("Total:", len(X), "| Train:", len(X_train), "| Test:", len(X_test))

#split into five folds for cross validation
cv = StratifiedKFold(n_splits=5)

#set up classifiers and hyberparameter values to test 
models = {
    'Decision Tree': (DecisionTreeClassifier(random_state=SEED),
                      {"criterion": ["gini", "entropy"],
                       "max_depth": [None, 5, 10],
                       "min_samples_split": [2, 5, 10]}),
    'Random Forest': (RandomForestClassifier(random_state=SEED),
                      {"n_estimators": [50, 100], "max_depth": [None, 10, 20]})
}

summary = []
config_means = {}
#train and optimise each classifer
for name, (model, settings) in models.items():
    print("\n", name)

    #measure models accuracy using default setting
    default_cv = cross_val_score(model, X_train, y_train, cv=cv).mean()
    print("Default CV Accuracy:", round(default_cv, 3))
    #test different hyperparameter combinations with 5fold CV
    search = GridSearchCV(model, settings, cv=cv, scoring='accuracy')
    search.fit(X_train, y_train)
    #gets best model and results 
    best_model = search.best_estimator_
    best_std = search.cv_results_['std_test_score'][search.best_index_]
    config_means[name] = list(search.cv_results_['mean_test_score'])

    print("Best Settings:", search.best_params_)
    print("Best CV Accuracy:", round(search.best_score_, 3), "+/-", round(best_std, 3))

    train_acc = accuracy_score(y_train, best_model.predict(X_train))
    predictions = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, predictions)
    #measure accuracy of training data and test data
    print("Training Accuracy:", round(train_acc, 3), "| Test Accuracy:", round(test_acc, 3))
    print(classification_report(y_test, predictions))
    #saves best model 
    with open(name.replace(" ", "_") + ".pkl", 'wb') as file:
        pickle.dump(best_model, file)
    #creates confusion matrix to show prediction errors 
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    plt.title(name)
    plt.tight_layout()
    plt.savefig(name.replace(" ", "_") + "_confusion.png", dpi=150)
    plt.show()
    #adds models results to summary table 
    summary.append((name, default_cv, search.best_score_, train_acc, test_acc))

print("\n kNN")

#convert the data into NumPy arrays fo custom kNN
Xtr, Xte = X_train.to_numpy(), X_test.to_numpy()
ytr, yte = y_train.to_numpy(), y_test.to_numpy()
#creates 5 folds for cross validation
folds = list(cv.split(Xtr, ytr))

#test kNN configuration on all 5 folds
def knn_fold_scores(k, metric):
    scores = []
    for train_idx, val_idx in folds:
        #create and train a new kNN model for this fold 
        knn = kNNClassifier(n_neighbours=k, metric=metric)
        knn.fit(Xtr[train_idx], ytr[train_idx])
        #predicts validation data and measures accuracy
        scores.append(accuracy_score(ytr[val_idx], knn.predict(Xtr[val_idx])))
    return scores

#measure default kNN (k=3, euclidean) 
default_scores = knn_fold_scores(3, "euclidean")
default_cv = sum(default_scores) / len(default_scores)
print("Default CV Accuracy:", round(default_cv, 3))
#test different k values and distances 
all_scores = {}
for metric in ["euclidean", "manhattan"]:
    for k in [1, 3, 5, 7, 9]:
        all_scores[(k, metric)] = knn_fold_scores(k, metric)
        mean = sum(all_scores[(k, metric)]) / 5
        print("k =", k, "metric =", metric, "mean CV accuracy =", round(mean, 3))
#finds knn with highest average accuracy         
best_settings = max(all_scores, key=lambda x: sum(all_scores[x]) / 5)
best_cv = sum(all_scores[best_settings]) / 5
config_means["kNN"] = [sum(s) / 5 for s in all_scores.values()]

print("Best Settings: k =", best_settings[0], "metric =", best_settings[1])
print("Best CV Accuracy:", round(best_cv, 3))
#train best knn using training set 
best_knn = kNNClassifier(n_neighbours=best_settings[0], metric=best_settings[1])
best_knn.fit(Xtr, ytr)
#checking training accuracy 
train_acc = accuracy_score(ytr, best_knn.predict(Xtr))
predictions = best_knn.predict(Xte)
test_acc = accuracy_score(yte, predictions)

print("Training Accuracy:", round(train_acc, 3), "| Test Accuracy:", round(test_acc, 3))
print(classification_report(yte, predictions))
summary.append(("kNN", default_cv, best_cv, train_acc, test_acc))
#saves best kNN model 
with open("kNN.pkl", 'wb') as file:
    pickle.dump(best_knn, file)
#creates kNN confusion matrix to show prediction errors
ConfusionMatrixDisplay.from_predictions(yte, predictions, display_labels=("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
plt.title("kNN")
plt.tight_layout()
plt.savefig("kNN_confusion.png", dpi=150)
plt.show()
#compares the accuracy of different kNN configurations 
plt.figure(figsize=(9, 4.5))
plt.boxplot(list(all_scores.values()), tick_labels=[f"{k}-{m[:3]}" for k, m in all_scores])
plt.xlabel("k - distance")
plt.ylabel("CV accuracy")
plt.title("kNN: CV accuracy per configuration")
plt.tight_layout()
plt.savefig("kNN_cv_boxplot.png", dpi=150)
plt.show()
#print table comparing all three models 
print("\nSummary:")
print(f"{'Model':<15}{'Default CV':>11}{'Best CV':>9}{'Train':>8}{'Test':>8}")

for name, d, b, tr, te in summary:
    print(f"{name:<15}{d:>11.3f}{b:>9.3f}{tr:>8.3f}{te:>8.3f}")


#boxplot of how much each classifers accuracy changes accross settings 
plt.figure(figsize=(6, 4.5))
plt.boxplot(list(config_means.values()), tick_labels=list(config_means.keys()))
plt.ylabel("Mean CV accuracy over all configurations")
plt.title("Sensitivity to hyperparameters")
plt.tight_layout()
plt.savefig("sensitivity_boxplot.png", dpi=150)
plt.show()
