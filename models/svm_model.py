import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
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
    print("  SVM (RBF KERNEL) — CHURN PREDICTION")
    print("=" * 55)
    print(f"  Samples   : {len(df)}")
    print(f"  Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # scaling is critical for svm — distances are meaningless otherwise
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    cfg = {'kernel': 'rbf', 'probability': True, 'random_state': random_state,
           'class_weight': 'balanced'}
    cfg.update(hyperparams or {})
    model = SVC(**cfg)
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    acc = (y_pred == y_test).mean()
    roc = roc_auc_score(y_test, y_prob)
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring='roc_auc')

    print(f"\n{'=' * 55}")
    print("  RESULTS (RBF kernel)")
    print(f"{'=' * 55}")
    print(f"  Accuracy        : {acc:.3f}")
    print(f"  ROC-AUC (test)  : {roc:.3f}")
    print(f"  CV ROC-AUC      : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

    # kernel comparison: linear = straight hyperplane, rbf = curved boundary
    print("  KERNEL COMPARISON")
    kernel_results = {}
    for kernel in ['linear', 'rbf', 'poly']:
        m = SVC(kernel=kernel, probability=True, random_state=random_state)
        m.fit(X_train_sc, y_train)
        r = roc_auc_score(y_test, m.predict_proba(X_test_sc)[:, 1])
        kernel_results[kernel] = r
        print(f"  {kernel:<8}: ROC-AUC = {r:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                           display_labels=['No Churn', 'Churn']).plot(
        ax=axes[0], colorbar=False, cmap='Blues')
    axes[0].set_title('Confusion Matrix (RBF)', fontweight='bold')

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color='steelblue', lw=2, label=f'ROC-AUC = {roc:.3f}')
    axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve (RBF)', fontweight='bold')
    axes[1].legend()

    axes[2].bar(kernel_results.keys(), kernel_results.values(),
                color=['#2196F3', '#4CAF50', '#FF9800'], edgecolor='white', alpha=0.85)
    axes[2].set_ylim(0.4, 1.0)
    axes[2].set_title('ROC-AUC by Kernel', fontweight='bold')
    axes[2].set_ylabel('ROC-AUC Score')
    for i, (k, v) in enumerate(kernel_results.items()):
        axes[2].text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')

    plt.suptitle('SVM — Churn Prediction', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('models/svm_results.png', dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    print("\n✓ Saved → models/svm_results.png")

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
