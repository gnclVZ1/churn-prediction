# synthetic data generation for customer churn
# run explore_dataset.py first to generate utils/params.json

import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

np.random.seed(42)

N = 300  # ~10x number of features

with open('utils/params.json', 'r') as f:
    params = json.load(f)

print("=" * 55)
print("  PARAMETERS LOADED FROM params.json")
print("=" * 55)
for feat, p in params.items():
    print(f"  {feat:<18}: {p}")


def truncnorm_sample(mean, std, low, high, n):
    a, b = (low - mean) / std, (high - mean) / std
    return stats.truncnorm(a, b, loc=mean, scale=std).rvs(n)


# continuous features — truncated normal
account_weeks  = truncnorm_sample(params['AccountWeeks']['mean'],  params['AccountWeeks']['std'],
                                  params['AccountWeeks']['min'],   params['AccountWeeks']['max'],  N).astype(int)
day_mins       = np.round(truncnorm_sample(params['DayMins']['mean'],  params['DayMins']['std'],
                                           params['DayMins']['min'],   params['DayMins']['max'],   N), 1)
day_calls      = truncnorm_sample(params['DayCalls']['mean'],  params['DayCalls']['std'],
                                  params['DayCalls']['min'],   params['DayCalls']['max'],          N).astype(int)
monthly_charge = np.round(truncnorm_sample(params['MonthlyCharge']['mean'], params['MonthlyCharge']['std'],
                                           params['MonthlyCharge']['min'],  params['MonthlyCharge']['max'], N), 2)
overage_fee    = np.round(truncnorm_sample(params['OverageFee']['mean'],  params['OverageFee']['std'],
                                           params['OverageFee']['min'],   params['OverageFee']['max'],    N), 2)

# binary features — bernoulli
contract_renewal = np.random.binomial(1, params['ContractRenewal']['p'], N)
data_plan        = np.random.binomial(1, params['DataPlan']['p'], N)

# custservcalls — poisson (natural fit for count data)
cust_serv_calls = np.clip(
    np.random.poisson(params['CustServCalls']['lambda'], N),
    0, params['CustServCalls']['max']
)

# datausage — bimodal: 0 if no data plan, otherwise truncated normal
data_usage_vals = np.round(truncnorm_sample(params['DataUsage']['mean'], params['DataUsage']['std'],
                                            params['DataUsage']['min'],  params['DataUsage']['max'], N), 2)
data_usage = np.where(data_plan == 0, 0.0, data_usage_vals)

df = pd.DataFrame({
    'AccountWeeks':    account_weeks,
    'ContractRenewal': contract_renewal,
    'DataPlan':        data_plan,
    'DataUsage':       data_usage,
    'CustServCalls':   cust_serv_calls,
    'DayMins':         day_mins,
    'DayCalls':        day_calls,
    'MonthlyCharge':   monthly_charge,
    'OverageFee':      overage_fee,
})

print("\n=== Synthetic Data — Basic Stats ===")
print(df.describe().round(2))
print(f"\nShape: {df.shape}")

# churn probability via logistic function of key risk factors
logit = (
    -3.5
    + 0.6   * cust_serv_calls
    - 1.8   * contract_renewal
    - 0.5   * data_plan
    + 0.08  * overage_fee
    + 0.01  * monthly_charge
    + 0.005 * day_mins
)
churn_prob = 1 / (1 + np.exp(-logit))
churn = np.random.binomial(1, churn_prob)

df['Churn'] = churn

print(f"\n=== Churn Target ===")
print(f"  No churn (0): {(churn == 0).sum()}")
print(f"  Churned  (1): {(churn == 1).sum()}")
print(f"  Churn rate  : {churn.mean():.1%}")

df.to_csv('utils/synthetic_churn_data.csv', index=False)
print("\nSaved → utils/synthetic_churn_data.csv")

features = [c for c in df.columns if c != 'Churn']
n_cols = 3
n_rows = -(-len(features) // n_cols)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 4 * n_rows))
axes = axes.flatten()

for i, feat in enumerate(features):
    df[df['Churn'] == 0][feat].hist(bins=20, ax=axes[i], alpha=0.65,
                                     color='steelblue', label='No Churn')
    df[df['Churn'] == 1][feat].hist(bins=20, ax=axes[i], alpha=0.65,
                                     color='tomato', label='Churn')
    axes[i].set_title(feat, fontweight='bold')
    axes[i].legend(fontsize=8)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Synthetic Feature Distributions by Churn', fontsize=13)
plt.tight_layout()
plt.savefig('synthetic_distributions.png', dpi=150)
plt.show()
print("Saved → synthetic_distributions.png")
print("\nNext step → python -m models.compare_models: train ML models on this data")
