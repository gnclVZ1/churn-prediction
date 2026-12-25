# Customer churn prediction

Predicts which customers of a phone company are likely to leave. It compares five machine learning
models in Python and has a web app where you describe a customer and see the risk.

![The web app with the prediction for one customer](docs/app.png)

This is the second group project of Artificial Intelligence, L.EIC, FEUP, 2025/26. The app is called
ChurnGuard AI because the project plays the part of a small consulting company with a proof of concept.

## Results

The models learn from 240 customers and are tested on 60 others, 8 of whom left.

| Model | ROC-AUC, 5-fold | ROC-AUC, test | Accuracy | Leavers found |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.794 | 0.849 | 0.783 | 6 of 8 |
| KNN | 0.781 | 0.851 | 0.867 | 0 of 8 |
| SVM (RBF) | 0.773 | 0.861 | 0.800 | 6 of 8 |
| Naive Bayes | 0.770 | 0.815 | 0.850 | 2 of 8 |
| Decision tree | 0.704 | 0.775 | 0.733 | 6 of 8 |

- **Accuracy is misleading here.** Only 14% of customers leave. KNN has the best accuracy and finds
  none of them: it answered "stays" for all 60. That is why the models are tuned and compared by
  ROC-AUC, which measures how well they rank customers by risk.
- **We chose logistic regression.** It has the best cross-validation score, it finds 6 of the 8
  leavers, and its coefficients show what raises the risk.

## How it works

The customers are synthetic. The group measured each feature in the
[Telecom Churn dataset](https://www.kaggle.com/datasets/barun2104/telecom-churn) from Kaggle, with
3,333 customers, and generated 300 new ones with similar distributions.

| Step | Command | What it does |
| --- | --- | --- |
| 1 | `python explore_dataset.py` | Studies the real data and saves its parameters in `utils/params.json` |
| 2 | `python synthetic_data.py` | Generates the 300 customers |
| 3 | `python -m models.compare_models` | Tunes the five models with grid search, compares them and saves the figures |
| 4 | `python -m streamlit run app.py` | Opens the web app at `http://localhost:8501` |

Logistic regression, the decision tree and the SVM give more weight to the customers who leave, to
make up for how few there are. Each model can also run alone, for example with
`python -m models.decision_tree`.

## Run it

You need Python 3.11 or newer.

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

The results of steps 1 and 2 are included, so you can start with step 3 or 4. To repeat step 1,
download the dataset from Kaggle and save it as `utils/telecom_churn.csv`. It is not included here
because it belongs to its original authors.

## Known limits

- The test set is small. With only 8 leavers, one customer more or less changes the scores a lot.
- The group wrote the rule that decides which synthetic customers leave. It is a logistic formula,
  which helps logistic regression. The scores do not show how the models would do on real customers.
- The percentages in the app are good for ranking customers, not as exact probabilities. With
  logistic regression, the example customer above gets 43%, while only 14% leave.

## Authors

- [elifakcan](https://github.com/elifakcan)
- [FFrisoni](https://github.com/FFrisoni)
- [gnclVZ1](https://github.com/gnclVZ1)
