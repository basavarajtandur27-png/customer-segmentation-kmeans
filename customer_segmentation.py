# ----------------------------------------
# CUSTOMER SEGMENTATION USING K-MEANS
# ----------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ----------------------------------------
# Load Dataset
# ----------------------------------------
df = pd.read_csv("Mall_Customers.csv")

print("First 5 Rows:")
print(df.head())

# ----------------------------------------
# Select Features
# ----------------------------------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# ----------------------------------------
# Elbow Method
# ----------------------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss)
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# ----------------------------------------
# Apply KMeans (k = 5)
# ----------------------------------------
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

df['Cluster'] = y_kmeans

# ----------------------------------------
# Visualize Clusters
# ----------------------------------------
plt.figure()
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y_kmeans)
plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=200, c='red')

plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.show()

# ----------------------------------------
# Silhouette Score
# ----------------------------------------
score = silhouette_score(X, y_kmeans)
print("Silhouette Score:", score)