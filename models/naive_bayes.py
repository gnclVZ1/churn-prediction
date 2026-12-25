import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score, roc_curve)


def run(data_path='utils/synthetic_churn_data.csv', test_size=0.2, random_state=42,
        hyperparams=None, show=True):

    df = pd.read_csv(data_path)
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    print("=" * 55)
    print("  NAIVE BAYES — CHURN PREDICTION")
    print("=" * 55)
    print(f"  Samples   : {len(df)}")
    print(f"  Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # gaussiannb has no class_weight — relies on learned class priors
    cfg = {}
    cfg.update(hyperparams or {})
    model = GaussianNB(**cfg)
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    acc = (y_pred == y_test).mean()
    roc = roc_auc_score(y_test, y_prob)
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring='roc_auc')

    print(f"\n{'=' * 55}")
    print("  RESULTS")
    print(f"{'=' * 55}")
    print(f"  Accuracy        : {acc:.3f}")
    print(f"  ROC-AUC (test)  : {roc:.3f}")
    print(f"  CV ROC-AUC      : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

    # large difference between class means = feature is informative
    print(f"  {'Feature':<18} {'Mean (No Churn)':>16} {'Mean (Churn)':>14} {'Diff':>8}")
    for i, feat in enumerate(X.columns):
        m0 = model.theta_[0][i]
        m1 = model.theta_[1][i]
        print(f"  {feat:<18} {m0:>16.3f} {m1:>14.3f} {abs(m1-m0):>8.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                           display_labels=['No Churn', 'Churn']).plot(
        ax=axes[0], colorbar=False, cmap='Blues')
    axes[0].set_title('Confusion Matrix', fontweight='bold')

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color='steelblue', lw=2, label=f'ROC-AUC = {roc:.3f}')
    axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve', fontweight='bold')
    axes[1].legend()

    means_0 = model.theta_[0]
    means_1 = model.theta_[1]
    x = np.arange(len(X.columns))
    w = 0.35
    axes[2].bar(x - w/2, means_0, w, label='No Churn', color='steelblue', alpha=0.8)
    axes[2].bar(x + w/2, means_1, w, label='Churn',    color='tomato',    alpha=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(X.columns, rotation=45, ha='right', fontsize=8)
    axes[2].set_title('Class-Conditional Means', fontweight='bold')
    axes[2].legend()

    plt.suptitle('Naive Bayes — Churn Prediction', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('models/naive_bayes_results.png', dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    print("\n✓ Saved → models/naive_bayes_results.png")

    return {
        'model':    model,
        'scaler':   scaler,
        'feature_names': list(X.columns),
        'y_test':   y_test.values,
        'y_pred':   y_pred,
        'y_prob':   y_prob,
        'accuracy': acc,
        'roc_auc':  roc,
        'cv_mean':  cv_scores.mean(),
        'cv_std':   cv_scores.std(),
    }


if __name__ == '__main__':
    run()
