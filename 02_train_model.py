#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import sqlite3
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

conn = sqlite3.connect("churn.db")
df = pd.read_sql("SELECT * FROM clients", conn)
conn.close()

df.head()


# In[2]:


df = df.drop(columns=["customerID"])
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop(columns=["Churn"])
y = df_encoded["Churn"]

with open("columns.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Train:", X_train.shape, "Test:", X_test.shape)


# In[3]:


log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_scaled, y_train)
pred_log = log_reg.predict(X_test_scaled)

print("=== Régression Logistique ===")
print(classification_report(y_test, pred_log))
print("F1-score:", f1_score(y_test, pred_log))


# In[4]:


rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

print("=== Random Forest ===")
print(classification_report(y_test, pred_rf))
print("F1-score:", f1_score(y_test, pred_rf))


# In[5]:


importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Top 10 variables les plus importantes :")
print(importances.head(10))

with open("model.pkl", "wb") as f:
    pickle.dump(rf, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Modèle sauvegardé")


# In[ ]:




