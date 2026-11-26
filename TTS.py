import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE

df = pd.read_csv('covid_data.csv')

df['total_vaccinations'] = df['total_vaccinations'].fillna(0)
df = pd.get_dummies(df, columns=['continent'], drop_first=True)

le = LabelEncoder()
df['iso_code'] = le.fit_transform(df['iso_code'].astype(str))

sc = StandardScaler()
df[['total_deaths', 'total_vaccinations', 'total_cases']] = sc.fit_transform(df[['total_deaths', 'total_vaccinations', 'total_cases']])
df = df.fillna(0)

df['high_cases'] = (df['new_cases'] > 1000).astype(int)

X_reg = df.drop(['high_cases', 'new_cases','date','location'], axis=1)
y_reg = df['new_cases']

X_clf = df.drop(['high_cases', 'new_cases','date','location'], axis=1)
y_clf = df['high_cases']

X_reg = X_reg.select_dtypes(include=[np.number])
X_clf = X_clf.select_dtypes(include=[np.number])

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
X_train_clf,X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

smote = SMOTE(random_state=42)
X_train_clf_smote, y_train_clf_smote = smote.fit_resample(X_train_clf, y_train_clf)

print("До SMOTE:   ", dict(zip(*np.unique(y_train_clf, return_counts=True))))
print("Після SMOTE:", dict(zip(*np.unique(y_train_clf_smote, return_counts=True))))