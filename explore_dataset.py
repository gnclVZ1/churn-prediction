"""
Exploratory Analysis — Real Telecom Churn Dataset
===================================================
This script analyses the real Kaggle dataset distributions
to inform the synthetic data generation step.

Dataset: https://www.kaggle.com/datasets/barun2104/telecom-churn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
df = pd.read_csv('utils/telecom_churn.csv')

print("=" * 60)
print("  REAL DATASET — BASIC INFO")
print("=" * 60)
print(f"  Shape       : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Columns     : {list(df.columns)}")
print(f"  Missing vals: {df.isnull().sum().sum()}")
print(f"  Duplicates  : {df.duplicated().sum()}")

# ─────────────────────────────────────────────
# 2. DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────
features = [c for c in df.columns if c != 'Churn']

print(f"\n{'=' * 60}")
print("  FEATURE STATISTICS")
print(f"{'=' * 60}")
print(f"  {'Feature':<20} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
print("  " + "-" * 55)
for feat in features:
    print(f"  {feat:<20} {df[feat].mean():>8.2f} {df[feat].std():>8.2f} "
          f"{df[feat].min():>8.2f} {df[feat].max():>8.2f}")

print(f"\n{'=' * 60}")
print("  DESCRIPTIVE STATISTICS (full)")
print(f"{'=' * 60}")
print(df.describe().round(3).to_string())

# ─────────────────────────────────────────────
# 3. CHURN DISTRIBUTION
# ─────────────────────────────────────────────
churned  = df['Churn'].sum()
retained = len(df) - churned

print(f"\n{'=' * 60}")
print(f"  CHURN DISTRIBUTION (n={len(df)})")
print(f"{'=' * 60}")
print(f"  Retained : {retained} ({retained/len(df):.1%})")
print(f"  Churned  : {churned}  ({churned/len(df):.1%})")

fig, ax = plt.subplots(figsize=(5, 5))
ax.pie([retained, churned],
       labels=['Retained', 'Churned'],
       colors=['steelblue', 'tomato'],
       autopct='%1.1f%%',
       startangle=90)
ax.set_title('Customer Churn Distribution — Real Dataset', fontweight='bold')
plt.tight_layout()
plt.savefig('churn_distribution.png', dpi=150)
plt.show()
print("✓ Saved → churn_distribution.png")

# ─────────────────────────────────────────────
# 4. FEATURE DISTRIBUTIONS (split by Churn)
# ─────────────────────────────────────────────
n_cols = 3
n_rows = -(-len(features) // n_cols)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
axes = axes.flatten()

for i, feat in enumerate(features):
    ax = axes[i]
    df[df['Churn'] == 0][feat].hist(ax=ax, bins=25, alpha=0.65,
                                     color='steelblue', label='No Churn')
    df[df['Churn'] == 1][feat].hist(ax=ax, bins=25, alpha=0.65,
                                     color='tomato', label='Churn')
    ax.axvline(df[feat].mean(), color='black', linestyle='--',
               linewidth=1.2, label=f'mean={df[feat].mean():.2f}')
    ax.set_title(feat, fontweight='bold')
    ax.legend(fontsize=7)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Feature Distributions by Churn — Real Dataset',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('real_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Saved → real_distributions.png")

# ─────────────────────────────────────────────
# 5. CORRELATION HEATMAP
# ─────────────────────────────────────────────
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, vmin=-1, vmax=1)
plt.title('Correlation Matrix — Real Dataset', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('real_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Saved → real_correlation_heatmap.png")

# ─────────────────────────────────────────────
# 6. CHURN RATE BY KEY FEATURES
# ─────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("  CHURN RATE BY KEY FEATURES")
print(f"{'=' * 60}")

key_features = ['CustServCalls', 'ContractRenewal', 'DataPlan']
fig, axes = plt.subplots(1, len(key_features), figsize=(15, 5))

for ax, feat in zip(axes, key_features):
    churn_rates = df.groupby(feat)['Churn'].mean() * 100
    print(f"\n  {feat}:")
    for val, rate in churn_rates.items():
        print(f"    {feat}={val} → churn rate: {rate:.1f}%")
    churn_rates.plot(kind='bar', ax=ax, color='steelblue',
                     edgecolor='white', alpha=0.85)
    ax.set_title(f'Churn Rate by {feat}', fontweight='bold')
    ax.set_ylabel('Churn Rate (%)')
    ax.set_xlabel(feat)
    ax.tick_params(axis='x', rotation=0)

plt.suptitle('Churn Rate by Key Features — Real Dataset',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('real_churn_rate_by_feature.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✓ Saved → real_churn_rate_by_feature.png")

# ─────────────────────────────────────────────
# 7. DISTRIBUTION SUMMARY (for synthetic generation)
# ─────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("  DISTRIBUTION SUMMARY — USED FOR SYNTHETIC GENERATION")
print(f"{'=' * 60}")
print(f"\n  {'Feature':<18} {'Type':<12} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
print("  " + "-" * 66)

for feat in features:
    if df[feat].nunique() <= 2:
        ftype = 'binary'
    elif df[feat].dtype == int and df[feat].nunique() < 15:
        ftype = 'discrete'
    else:
        ftype = 'continuous'
    print(f"  {feat:<18} {ftype:<12} {df[feat].mean():>8.3f} "
          f"{df[feat].std():>8.3f} {df[feat].min():>8.2f} {df[feat].max():>8.2f}")

print(f"\nExploration complete. Files saved:")
print(f"   → churn_distribution.png")
print(f"   → real_distributions.png")
print(f"   → real_correlation_heatmap.png")
print(f"   → real_churn_rate_by_feature.png")

# ─────────────────────────────────────────────
# 8. SAVE PARAMETERS FOR SYNTHETIC GENERATION
# ─────────────────────────────────────────────
import json

params = {
    'AccountWeeks':    {'type': 'continuous', 'mean': df['AccountWeeks'].mean(),  'std': df['AccountWeeks'].std(),  'min': float(df['AccountWeeks'].min()),  'max': float(df['AccountWeeks'].max())},
    'ContractRenewal': {'type': 'binary',     'p': df['ContractRenewal'].mean()},
    'DataPlan':        {'type': 'binary',     'p': df['DataPlan'].mean()},
    'DataUsage':       {'type': 'bimodal',    'mean': df[df['DataUsage'] > 0]['DataUsage'].mean(), 'std': df[df['DataUsage'] > 0]['DataUsage'].std(), 'min': 0.0, 'max': float(df['DataUsage'].max())},
    'CustServCalls':   {'type': 'poisson',    'lambda': df['CustServCalls'].mean(), 'max': float(df['CustServCalls'].max())},
    'DayMins':         {'type': 'continuous', 'mean': df['DayMins'].mean(),        'std': df['DayMins'].std(),        'min': float(df['DayMins'].min()),        'max': float(df['DayMins'].max())},
    'DayCalls':        {'type': 'continuous', 'mean': df['DayCalls'].mean(),       'std': df['DayCalls'].std(),       'min': float(df['DayCalls'].min()),       'max': float(df['DayCalls'].max())},
    'MonthlyCharge':   {'type': 'continuous', 'mean': df['MonthlyCharge'].mean(),  'std': df['MonthlyCharge'].std(),  'min': float(df['MonthlyCharge'].min()),  'max': float(df['MonthlyCharge'].max())},
    'OverageFee':      {'type': 'continuous', 'mean': df['OverageFee'].mean(),     'std': df['OverageFee'].std(),     'min': float(df['OverageFee'].min()),     'max': float(df['OverageFee'].max())},
}

with open('utils/params.json', 'w') as f:
    json.dump(params, f, indent=4)

print(f"   → utils/params.json")
print(f"\nNext step → synthetic_data.py: generate data mimicking these distributions")
