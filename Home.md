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


