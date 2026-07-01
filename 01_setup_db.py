#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[5]:


import sqlite3


# In[8]:


import matplotlib.pyplot as plt


# In[10]:


df=pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv",sep=";")


# In[11]:


df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])


# In[12]:


conn = sqlite3.connect("churn.db")
df.to_sql("clients", conn, if_exists="replace", index=False)


# In[13]:


print("Base créée avec", len(df), "lignes")


# In[14]:


queries = {
    "Taux de churn global": "SELECT Churn, COUNT(*) as nb FROM clients GROUP BY Churn",
    "Churn par type de contrat": "SELECT Contract, Churn, COUNT(*) as nb FROM clients GROUP BY Contract, Churn",
    "Churn par méthode de paiement": "SELECT PaymentMethod, Churn, COUNT(*) as nb FROM clients GROUP BY PaymentMethod, Churn",
}


# In[15]:


for name, q in queries.items():
    print(f"\n--- {name} ---")
    print(pd.read_sql(q, conn))

conn.close()


# In[ ]:




