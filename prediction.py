import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# load dataset
data = pd.read_csv("Mall_Customers.csv")

# select features
X = data.iloc[:, [3,4]].values

# elbow method
wcss = []
for i in range(1,11):
    kmeans = KMeans(n_clusters=i, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11), wcss)
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.show()

# apply kmeans
kmeans = KMeans(n_clusters=5, n_init=10)
y = kmeans.fit_predict(X)

# plot clusters
plt.scatter(X[:,0], X[:,1], c=y)
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], s=200)
plt.title("Customer Segmentation")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.show()