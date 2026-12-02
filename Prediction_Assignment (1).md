---
title: "Prediction Assignment Writeup"
---

## Background

The goal is to predict the manner in which six participants performed weightlifting exercises using measurements from sensors on the belt, arm, forearm and dumbbell. The outcome is `classe`, with five possible categories (A–E).

## Data preparation

The training data contain 19,622 observations and the testing data contain 20 observations. I excluded the first seven columns because they contain identifiers, timestamps and window information rather than direct sensor measurements. I retained numeric predictors with no missing training values that also occur in the test data. This left 52 predictors. The same predictor columns were used for both datasets.

## Model and validation

I selected a random forest because it can capture nonlinear relationships and interactions among sensor measurements without requiring feature scaling. The model uses 100 trees and considers the square root of the number of predictors at each split. I used stratified five-fold cross-validation, with a fixed random seed, to estimate performance on unseen rows. Each fold was held out while the model was trained on the other four folds.

## Reproducible code

The following Python code reproduces the analysis using pandas and scikit-learn (1.8.0). Place the two course CSV files in the working directory before running it.

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from pathlib import Path
import sklearn
p=Path('.')
train=pd.read_csv(p/'pml-training.csv',na_values=['#DIV/0!']); test=pd.read_csv(p/'pml-testing.csv',na_values=['#DIV/0!'])
features=[c for c in train.columns[7:] if c!='classe' and c in test and train[c].notna().all() and pd.api.types.is_numeric_dtype(train[c])]
X=train[features]; y=train.classe
model=RandomForestClassifier(n_estimators=100,max_features='sqrt',random_state=42,n_jobs=4)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
scores=cross_val_score(model,X,y,cv=cv,n_jobs=1); model.fit(X,y); pred=model.predict(test[features]); print(scores,pred,len(features))
```

## Results

| Fold | Accuracy |
|---|---:|
| 1 | 99.5669% |
| 2 | 99.4650% |
| 3 | 99.6177% |
| 4 | 99.6432% |
| 5 | 99.6942% |

Mean cross-validation accuracy was **99.5974%**. The estimated out-of-sample classification error was **0.4026%**, calculated as one minus mean accuracy. This estimate applies to randomly held-out observations from the same dataset; it may be optimistic for entirely new participants because observations from the same participant can appear in different folds.

## Test predictions

After validation, the model was fitted to all training observations and applied to the 20 test cases.

| Problem ID | Predicted classe |
|---:|:---:|
| 1 | B |
| 2 | A |
| 3 | B |
| 4 | A |
| 5 | A |
| 6 | E |
| 7 | D |
| 8 | B |
| 9 | A |
| 10 | A |
| 11 | B |
| 12 | C |
| 13 | B |
| 14 | A |
| 15 | E |
| 16 | E |
| 17 | A |
| 18 | B |
| 19 | B |
| 20 | B |

## Conclusion

The random forest achieved high cross-validation accuracy on the available sensor data. The final model produced a predicted exercise category for each of the 20 test cases. The true test labels were not available, so test accuracy cannot be measured here.

## Data sources

- [Training data](https://d396qusza40orc.cloudfront.net/predmachlearn/pml-training.csv)
- [Testing data](https://d396qusza40orc.cloudfront.net/predmachlearn/pml-testing.csv)
