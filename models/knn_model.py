import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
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
    print("  K-NEAREST NEIGHBORS — CHURN PREDICTION")
    print("=" * 55)
    print(f"  Samples   : {len(df)}")
    print(f"  Churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # scaling is critical for knn — distances are meaningless without it
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    if hyperparams is None:
        # find best k via cross-validation
        k_values = range(1, 21)
        k_scores = []
        for k in k_values:
            m = KNeighborsClassifier(n_neighbors=k)
            s = cross_val_score(m, X_train_sc, y_train, cv=5, scoring='roc_auc').mean()
            k_scores.append(s)
        best_k = k_values[np.argmax(k_scores)]
        print(f"\n  Best k: {best_k} (ROC-AUC={max(k_scores):.3f})")
        cfg = {'n_neighbors': best_k}
    else:
        k_values, k_scores, best_k = None, None, hyperparams.get('n_neighbors', 5)
        cfg = dict(hyperparams)

    model = KNeighborsClassifier(**cfg)
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    acc = (y_pred == y_test).mean()
    roc = roc_auc_score(y_test, y_prob)
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring='roc_auc')

    print(f"\n{'=' * 55}")
    print(f"  RESULTS (k={best_k})")
    print(f"{'=' * 55}")
    print(f"  Accuracy        : {acc:.3f}")
    print(f"  ROC-AUC (test)  : {roc:.3f}")
    print(f"  CV ROC-AUC      : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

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

    if k_values is not None:
        axes[2].plot(list(k_values), k_scores, marker='o', color='steelblue', lw=2)
        axes[2].axvline(best_k, color='tomato', linestyle='--', label=f'Best k={best_k}')
        axes[2].set_xlabel('k (number of neighbors)')
        axes[2].set_ylabel('CV ROC-AUC')
        axes[2].set_title('k Selection', fontweight='bold')
        axes[2].legend()
    else:
        axes[2].axis('off')
        axes[2].text(0.5, 0.5, f'Using supplied\nn_neighbors={best_k}',
                     ha='center', va='center', fontsize=12, fontweight='bold')

    plt.suptitle('KNN — Churn Prediction', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('models/knn_results.png', dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    print("\n✓ Saved → models/knn_results.png")

    return {
        'model':    model,
        'scaler':   scaler,
        'feature_names': list(X.columns),
        'y_test':   y_test.values,
        'y_pred':   y_pred,
        'y_prob':   y_prob,
        'best_k':   best_k,
        'accuracy': acc,
        'roc_auc':  roc,
        'cv_mean':  cv_scores.mean(),
        'cv_std':   cv_scores.std(),
    }


if __name__ == '__main__':
    run()
