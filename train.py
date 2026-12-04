# train.py  (commit 2: decision tree)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
 
df = pd.read_csv("data/loans.csv")
X = df.drop(columns="approved")
y = df["approved"]
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
 
# commit 1 used: model = LogisticRegression(max_iter=1000)
model = DecisionTreeClassifier(max_depth=6, random_state=42)
model=LogisticRegression()
model.fit(X_tr, y_tr)
print("validation accuracy:", model.score(X_val, y_val))
