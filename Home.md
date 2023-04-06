### **K-Means-Clustering-for-iris-dataset **

What Is K-Means Clustering?
    K-means is a centroid-based algorithm or a distance-based algorithm, where we calculate the distances to assign a point to a cluster. In K-Means, each cluster is associated with a centroid.
    
### **How Does K-Means Clustering Work?**

 1.The goal of the K-Means algorithm is to find clusters in the given input data.

 2.There are a couple of ways to accomplish this. 

     * We can use the trial and error method by specifying the value of K (e.g., 3,4, 5). As we progress, we keep changing the value until we get the best clusters.    
     * Another method is to use the Elbow technique to determine the value of K.

 3.Once we get the K's value, the system will assign that many centroids randomly and measure the distance of each of the data points from these centroids. Accordingly, it assigns those points to the corresponding centroid from which the distance is minimum. So each data point will be assigned to the centroid, which is closest to it. Thereby we have a K number of initial clusters.

 4.For the newly formed clusters, it calculates the new centroid position. The position of the centroid moves compared to the randomly allocated   one.
 5.Once again, the distance of each point is measured from this new centroid point.**
 6.If required, the data points are relocated to the new centroids, and the mean position or the new centroid is calculated once again. 
 7.If the centroid moves, the iteration continues indicating no convergence. But once the centroid stops moving (which means that the clustering process has converged), it will reflect the result.


### **Python Implementation of the K-Means Clustering Algorithm**
 
These are the steps you need to take:

    1. Data pre-processing
    2. Finding the optimal number of clusters using the elbow method
    3. Training the K-Means algorithm on the training data set
    4. Visualizing the clusters

CODE

import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns

url='https://vincentarelbundock.github.io/Rdatasets/csv/'

dataname='datasets/iris.csv'

iris=pd.read_csv(url+dataname)

iris=iris.drop('Unnamed: 0',1)

iris.head()

#Exploratory Data Analysis

iris.describe()

iris.info()# checking for Null values and datatypes

iris.corr()

iris.Species.value_counts()

sns.FacetGrid(iris,hue='Species',size=5).map(plt.scatter,'Sepal.Length','Sepal.Width').add_legend() #2D Scatter Plot

#Feature Scaling

from sklearn.preprocessing import LabelEncoder

from sklearn.cluster import KMeans

from sklearn.metrics import classification_report

X=iris.drop('Species',axis=1)

y=iris['Species']

#Changing the Species column(target value) to Numerical Values

y_le=LabelEncoder()

y=y_le.fit_transform(y)

iris['Species']=y

#Running k-means 

#Fitting the input data

kmean_cluster = KMeans(n_clusters=3)

model_value=kmean_cluster.fit(X)

#Predicting

preds=model_value.predict(X)

#Centroid values

centroids = kmean_cluster.cluster_centers_

#Assigning the names for our target values

target_names = ['setosa', 'versicolor','virginica']

print("Checking Clustering Accuracy\n\n")

print(classification_report(y ,kmean_cluster.labels_ ,target_names=target_names))


#Elbow Method

#range(1,15) represents no of clusters k

Error =[]

for i in range(1, 12):

    kmeans = KMeans(i).fit(X)

    Error.append(kmeans.inertia_)

fig,ax=plt.subplots(figsize=(6,4))

ax=plt.plot(range(1, 12), Error,marker='*',ms=10,mec='r',mfc='b')

plt.axvline(x=3, ls='--',color='red')

plt.title('Elbow method')

plt.xlabel('No of clusters k')

plt.ylabel('Sum of Squared Error')

plt.show()

#Scatter plot

sns.scatterplot(data=X, x='Sepal.Length', y='Sepal.Width', hue=preds,legend='auto')

centers_x, centers_y = centroids[:,0], centroids[:,1]

plt.plot(centers_x, centers_y,'*',color='r')

plt.plot()

plt.legend(title="Species",loc='upper left')

plt.show()




