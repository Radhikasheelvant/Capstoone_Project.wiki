import numpy as np 

import pandas as pd 

import matplotlib.pyplot as plt 

import seaborn as sns 

import plotly as py

import plotly.graph_objs as go

from sklearn.cluster import KMeans

import warnings 

warnings.filterwarnings("ignore")

df = pd.read_csv('capstoneproject.csv')

df.head()

df['City'].value_counts()

df['Most_Purchased_Product'].value_counts()

df.isna().sum()

X = df.loc[:,["Annual_Revenue", "Spending_Score"]]

inertia = []

k = range(1,20)

for i in k:
    means_k = KMeans(n_clusters=i, random_state=0)

    means_k.fit(X)

    inertia.append(means_k.inertia_)

#Plotting

plt.plot(k , inertia , 'bo-')

plt.xlabel('Number of Clusters') , plt.ylabel('Inertia(WCSS)')

plt.show()

kmeans = KMeans(n_clusters = 5, init = 'k-means++', random_state = 42)

y_kmeans = kmeans.fit_predict(X)

labels = means_k.labels_

centroids = kmeans.cluster_centers_

print(y_kmeans)