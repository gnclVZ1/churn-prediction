import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     StratifiedKFold)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay)

from models import (logistic_regression as lr,
                    decision_tree as dt,
                    naive_bayes as nb,
                    svm_model as svm,
                    knn_model as knn)


DATA_PATH = 'utils/synthetic_churn_data.csv'
TEST_SIZE = 0.2
RANDOM_STATE = 42

# grids are small — 300-sample dataset, larger grids overfit folds
GRIDS = {
    'Logistic Regression': {
        'estimator': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE,
                                        class_weight='balanced'),
        'grid': {'C': [0.01, 0.1, 1, 10]},
    },
    'Decision Tree': {
        'estimator': DecisionTreeClassifier(random_state=RANDOM_STATE,
                                            class_weight='balanced'),
        'grid': {'max_depth': [3, 5, 7, None],
                 'min_samples_leaf': [1, 5, 10]},
    },
    'Naive Bayes': {
        'estimator': GaussianNB(),
        'grid': {'var_smoothing': np.logspace(-11, -7, 5)},
    },
    'SVM (RBF)': {
        'estimator': SVC(probability=True, random_state=RANDOM_STATE,
                         class_weight='balanced'),
        'grid': {'kernel': ['rbf'],
                 'C': [0.1, 1, 10],
                 'gamma': ['scale', 0.1, 1]},
    },
    'KNN': {
        'estimator': KNeighborsClassifier(),
        'grid': {'n_neighbors': list(range(3, 21, 2)),
                 'weights': ['uniform', 'distance']},
    },
}

RUNNERS = {
    'Logistic Regression': lr.run,
    'Decision Tree':       dt.run,
    'Naive Bayes':         nb.run,
    'SVM (RBF)':           svm.run,
    'KNN':                 knn.run,
}


def build_models(data_path=DATA_PATH, test_size=TEST_SIZE,
                 random_state=RANDOM_STATE, verbose=False):
    """fit all five tuned models on the same train/test split.
    used by app.py for caching. does not print or save figures."""

    df = pd.read_csv(data_path)
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = StandardScaler().fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    fitted = {}
    tuned  = {}
    cv_iter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    for name, spec in GRIDS.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            gs = GridSearchCV(spec['estimator'], spec['grid'],
                              scoring='roc_auc', cv=cv_iter, n_jobs=-1)
            gs.fit(X_train_sc, y_train)
        fitted[name] = gs.best_estimator_
        tuned[name]  = gs.best_params_
        if verbose:
            print(f"  {name:<20} best CV ROC-AUC = {gs.best_score_:.3f}  "
                  f"params = {gs.best_params_}")

    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import roc_auc_score
    metrics = {}
    for name, m in fitted.items():
        y_pred = m.predict(X_test_sc)
        y_prob = m.predict_proba(X_test_sc)[:, 1]
        cv_scores = cross_val_score(m, X_train_sc, y_train,
                                    cv=cv_iter, scoring='roc_auc')
        metrics[name] = {
            'y_test':   y_test.values,
            'y_pred':   y_pred,
            'y_prob':   y_prob,
            'accuracy': (y_pred == y_test.values).mean(),
            'roc_auc':  roc_auc_score(y_test, y_prob),
            'cv_mean':  cv_scores.mean(),
            'cv_std':   cv_scores.std(),
        }

    return {
        'df':        df,
        'X':         X,
        'y':         y,
        'feature_names': list(X.columns),
        'scaler':    scaler,
        'fitted':    fitted,
        'tuned':     tuned,
        'metrics':   metrics,
        'X_test_sc': X_test_sc,
        'y_test':    y_test.values,
    }


def tune(name, X_train_sc, y_train):
    spec = GRIDS[name]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gs = GridSearchCV(spec['estimator'], spec['grid'],
                          scoring='roc_auc', cv=cv, n_jobs=-1)
        gs.fit(X_train_sc, y_train)
    print(f"  {name:<20} best CV ROC-AUC = {gs.best_score_:.3f}  "
          f"params = {gs.best_params_}")
    return gs.best_params_, gs.best_score_


def main():
    print("=" * 65)
    print("  CUSTOMER CHURN — MODEL COMPARISON")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    scaler = StandardScaler().fit(X_train)
    X_train_sc = scaler.transform(X_train)

    print(f"\n  Samples    : {len(df)}")
    print(f"  Churn rate : {y.mean():.1%}")
    print(f"  Train size : {len(X_train)} (stratified 80/20 split)\n")

    print("  hyperparameter tuning (gridsearchcv, 5-fold, scoring=roc_auc)")
    tuned = {}
    for name in GRIDS:
        best_params, _ = tune(name, X_train_sc, y_train)
        tuned[name] = best_params

    print("\n  training each model with tuned hyperparameters")
    results = {}
    for name, runner in RUNNERS.items():
        print(f"\n>>> {name}")
        results[name] = runner(data_path=DATA_PATH,
                               test_size=TEST_SIZE,
                               random_state=RANDOM_STATE,
                               hyperparams=tuned[name],
                               show=False)

    rows = []
    for name, res in results.items():
        rows.append({
            'Model':         name,
            'Accuracy':      res['accuracy'],
            'ROC-AUC':       res['roc_auc'],
            'CV ROC-AUC':    f"{res['cv_mean']:.3f} ± {res['cv_std']:.3f}",
            'Best Params':   str(tuned[name]),
        })
    summary = pd.DataFrame(rows).sort_values('ROC-AUC', ascending=False)

    print("\n" + "=" * 65)
    print("  SUMMARY")
    print("=" * 65)
    with pd.option_context('display.max_colwidth', None, 'display.width', 200):
        print(summary.to_string(index=False))

    _save_comparison_bar(summary)
    _save_confusion_grid(results)

    return summary, results


def _save_comparison_bar(summary):
    fig, ax = plt.subplots(figsize=(9, 5))
    s = summary.sort_values('ROC-AUC')
    colors = ['#4CAF50' if v == s['ROC-AUC'].max() else '#2196F3'
              for v in s['ROC-AUC']]
    ax.barh(s['Model'], s['ROC-AUC'], color=colors, edgecolor='white')
    for i, (v, m) in enumerate(zip(s['ROC-AUC'], s['Model'])):
        ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontweight='bold')
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel('ROC-AUC (test set)')
    ax.set_title('Model Comparison — Customer Churn', fontweight='bold')
    plt.tight_layout()
    plt.savefig('models/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("\n✓ Saved → models/model_comparison.png")


def _save_confusion_grid(results):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()
    for i, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(res['y_test'], res['y_pred'])
        ConfusionMatrixDisplay(cm, display_labels=['No Churn', 'Churn']).plot(
            ax=axes[i], colorbar=False, cmap='Blues')
        axes[i].set_title(f"{name}\nROC-AUC={res['roc_auc']:.3f}",
                          fontweight='bold')
    axes[-1].axis('off')
    plt.suptitle('Confusion Matrices — All Models', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('models/confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("✓ Saved → models/confusion_matrices.png")


if __name__ == '__main__':
    main()
