# Dataset
The dataset is a set of 2D points own made-up with an [online tool](https://www.librec.net/datagen.html). Let <a href="http://www.codecogs.com/eqnedit.php?latex=X&space;\in&space;\mathbb{R}^{m&space;\times&space;2}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?X&space;\in&space;\mathbb{R}^{m&space;\times&space;2}" title="X \in \mathbb{R}^{m \times 2}" /></a> the matrix that contains all 2d points.

![dataset](https://github.com/mnchapel/machine_learning/blob/master/dimensionality_reduction/principal_component_analysis/images/dataset.png)

# Principal Component Analysis (PCA)

## Notations
- <a href="http://www.codecogs.com/eqnedit.php?latex=m" target="_blank"><img src="http://latex.codecogs.com/gif.latex?m" title="m" /></a>: the number of points.
- <a href="http://www.codecogs.com/eqnedit.php?latex=X&space;\in&space;\mathbb{R}^{m&space;\times&space;2}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?X&space;\in&space;\mathbb{R}^{m&space;\times&space;2}" title="X \in \mathbb{R}^{m \times 2}" /></a>: the matrix that contains all the 2D points.
- <a href="http://www.codecogs.com/eqnedit.php?latex=\widehat{\Sigma}&space;\in&space;\mathbb{R}^{2&space;\times&space;2}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\widehat{\Sigma}&space;\in&space;\mathbb{R}^{2&space;\times&space;2}" title="\widehat{\Sigma} \in \mathbb{R}^{2 \times 2}" /></a>: the covariance matrix of <a href="http://www.codecogs.com/eqnedit.php?latex=X" target="_blank"><img src="http://latex.codecogs.com/gif.latex?X" title="X" /></a>
- <a href="http://www.codecogs.com/eqnedit.php?latex=v&space;\in&space;\mathbb{R}^{2&space;\times&space;2}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?v&space;\in&space;\mathbb{R}^{2&space;\times&space;2}" title="v \in \mathbb{R}^{2 \times 2}" /></a>: the eigenvectors.

## Center data
Before to perform the PCA algorithm, it is necessary to center the data, i.e. subtract the mean of each dimension to the data.

<p align="center"><a href="http://www.codecogs.com/eqnedit.php?latex=X&space;=&space;X&space;-&space;\frac{1}{m}&space;\sum_{i=0}^m&space;X^i" target="_blank"><img src="http://latex.codecogs.com/gif.latex?X&space;=&space;X&space;-&space;\frac{1}{m}&space;\sum_{i=0}^m&space;X^i" title="X = X - \frac{1}{m} \sum_{i=0}^m X^i" /></a></p>

On the image below, the 2D points are centered.

![dataset centered](https://github.com/mnchapel/machine_learning/blob/master/dimensionality_reduction/principal_component_analysis/images/dataset_centered.png)

## Compute the covariance matrix
The covariance matrix is computed as follows:

<p align="center"><a href="http://www.codecogs.com/eqnedit.php?latex=\widehat{\Sigma}&space;=&space;\frac{1}{m}X'X" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\widehat{\Sigma}&space;=&space;\frac{1}{m}X'X" title="\widehat{\Sigma} = \frac{1}{m}X'X" /></a></p>

## Compute eigenvectors
Here, the eigenvectors <a href="http://www.codecogs.com/eqnedit.php?latex=v" target="_blank"><img src="http://latex.codecogs.com/gif.latex?v" title="v" /></a> of the covariance matrix are computed with the Singular Value Decomposition (SVD) algorithm.

The image below shows the two eigenvectors.

![eigenvectors](https://github.com/mnchapel/machine_learning/blob/master/dimensionality_reduction/principal_component_analysis/images/eigenvectors.png)

## Data projection
The projection of the data into the space defined by the eigenvectors is as follows:

<p align="center"><a href="http://www.codecogs.com/eqnedit.php?latex=X_{proj}&space;=&space;v'X'" target="_blank"><img src="http://latex.codecogs.com/gif.latex?X_{proj}&space;=&space;v'X'" title="X_{proj} = v'X'" /></a></p>

On the image below, the data are projected into the eigenspace.

![data projected](https://github.com/mnchapel/machine_learning/blob/master/dimensionality_reduction/principal_component_analysis/images/dataset_projected.png)

# Reference
[1] Jolliffe, Ian T. "Principal component analysis and factor analysis." Principal component analysis. Springer, New York, NY, 1986. 115-128.

## Sources
- http://www.cs.otago.ac.nz/cosc453/student_tutorials/principal_components.pdf