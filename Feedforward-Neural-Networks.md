The code in this repository is inspired by the post [Implementing a Neural Network from Scratch in Python](http://www.wildml.com/2015/09/implementing-a-neural-network-from-scratch/) written by Denny Britz.

# Dataset
![dataset](https://github.com/mnchapel/machine_learning/blob/master/artificial_neural_networks/feedforward_neural_networks/images/dataset.png)

The parameters of this dataset are:
- <a href="http://www.codecogs.com/eqnedit.php?latex=m" target="_blank"><img src="http://latex.codecogs.com/gif.latex?m" title="m" /></a>: the number of training examples (here the number of points).
- <a href="http://www.codecogs.com/eqnedit.php?latex=n" target="_blank"><img src="http://latex.codecogs.com/gif.latex?n" title="n" /></a>: the number of features (here <a href="http://www.codecogs.com/eqnedit.php?latex=n=2" target="_blank"><img src="http://latex.codecogs.com/gif.latex?n=2" title="n=2" /></a>).

# Neural Network and Notations
The image below presents the architecture of the neural network that we used here.

![Neural network architecture](https://github.com/mnchapel/machine_learning/blob/master/artificial_neural_networks/feedforward_neural_networks/images/scheme_neural_network.png)

This network has three layers: the input layer, the output layer and one hidden layer. Each layer contains different number of nodes that are the neurons.

The input layer has 2 nodes because our dataset has 2 features (x and y). The output layer has 2 nodes because we want to separate the data into 2 classes (the blue one and the red one). The number of nodes into the hidden layer (and the number of hidden layer) depends on the complexity of our goal. The more there are nodes, the more we can solve complex problems. But a high number of nodes rises the number of computations for predictions and the number of parameters to learn.

For each node, the superscript number is number of the layer and the subscript number is the number of the node. Thus, <a href="http://www.codecogs.com/eqnedit.php?latex=a^{(2)}_1" target="_blank"><img src="http://latex.codecogs.com/gif.latex?a^{(2)}_1" title="a^{(2)}_1" /></a> is the node 1 in the layer 2.

![Neural network architecture with bias unit](https://github.com/mnchapel/machine_learning/blob/master/artificial_neural_networks/feedforward_neural_networks/images/scheme_neural_network_with_bias_unit.png)

The nodes in the second layer are computed with the nodes in the previous layer and with the weights:

<a href="http://www.codecogs.com/eqnedit.php?latex=a^{(2)}_1&space;=&space;g&space;\left(&space;\Theta^{(1)}_{10}&space;x_0&space;&plus;&space;\Theta^{(1)}_{11}&space;x_1&space;&plus;&space;\Theta^{(1)}_{12}&space;x_2&space;&plus;&space;\Theta^{(1)}_{13}&space;x_3&space;\right)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?a^{(2)}_1&space;=&space;g&space;\left(&space;\Theta^{(1)}_{10}&space;x_0&space;&plus;&space;\Theta^{(1)}_{11}&space;x_1&space;&plus;&space;\Theta^{(1)}_{12}&space;x_2&space;&plus;&space;\Theta^{(1)}_{13}&space;x_3&space;\right)" title="a^{(2)}_1 = g \left( \Theta^{(1)}_{10} x_0 + \Theta^{(1)}_{11} x_1 + \Theta^{(1)}_{12} x_2 + \Theta^{(1)}_{13} x_3 \right)" /></a>

where <a href="http://www.codecogs.com/eqnedit.php?latex=g" target="_blank"><img src="http://latex.codecogs.com/gif.latex?g" title="g" /></a> is the **activation function** and <a href="http://www.codecogs.com/eqnedit.php?latex=\Theta^{(1)}_{10}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\Theta^{(1)}_{10}" title="\Theta^{(1)}_{10}" /></a> is the weight. There are a lot of [activation functions](https://en.wikipedia.org/wiki/Activation_function) and here we choose to use the tanh function which is one of the most popular activation function.

# Feedforward
The objective of the feedforward step is to obtain a prediction <a href="http://www.codecogs.com/eqnedit.php?latex=\widehat{y}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\widehat{y}" title="\widehat{y}" /></a> with a given input data <a href="http://www.codecogs.com/eqnedit.php?latex=x" target="_blank"><img src="http://latex.codecogs.com/gif.latex?x" title="x" /></a>.

<a href="http://www.codecogs.com/eqnedit.php?latex=\\&space;a^{(2)}_1&space;=&space;g&space;\left(&space;\Theta^{(1)}_{10}&space;x_0&space;&plus;&space;\Theta^{(1)}_{11}&space;x_1&space;&plus;&space;\Theta^{(1)}_{12}&space;x_2&space;&plus;&space;\Theta^{(1)}_{13}&space;x_3&space;\right)\\&space;a^{(2)}_2&space;=&space;g&space;\left(&space;\Theta^{(1)}_{20}&space;x_0&space;&plus;&space;\Theta^{(1)}_{21}&space;x_1&space;&plus;&space;\Theta^{(1)}_{22}&space;x_2&space;&plus;&space;\Theta^{(1)}_{23}&space;x_3&space;\right)\\&space;a^{(2)}_3&space;=&space;g&space;\left(&space;\Theta^{(1)}_{30}&space;x_0&space;&plus;&space;\Theta^{(1)}_{31}&space;x_1&space;&plus;&space;\Theta^{(1)}_{32}&space;x_2&space;&plus;&space;\Theta^{(1)}_{33}&space;x_3&space;\right)\\&space;\widehat{y}&space;=&space;a^{(3)}_1&space;=&space;g&space;\left(&space;\Theta^{(2)}_{10}&space;a^{(2)}_0&space;&plus;&space;\Theta^{(2)}_{11}&space;a^{(2)}_1&space;&plus;&space;\Theta^{(2)}_{12}&space;a^{(2)}_2&space;&plus;&space;\Theta^{(2)}_{13}&space;a^{(2)}_3&space;\right)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\\&space;a^{(2)}_1&space;=&space;g&space;\left(&space;\Theta^{(1)}_{10}&space;x_0&space;&plus;&space;\Theta^{(1)}_{11}&space;x_1&space;&plus;&space;\Theta^{(1)}_{12}&space;x_2&space;&plus;&space;\Theta^{(1)}_{13}&space;x_3&space;\right)\\&space;a^{(2)}_2&space;=&space;g&space;\left(&space;\Theta^{(1)}_{20}&space;x_0&space;&plus;&space;\Theta^{(1)}_{21}&space;x_1&space;&plus;&space;\Theta^{(1)}_{22}&space;x_2&space;&plus;&space;\Theta^{(1)}_{23}&space;x_3&space;\right)\\&space;a^{(2)}_3&space;=&space;g&space;\left(&space;\Theta^{(1)}_{30}&space;x_0&space;&plus;&space;\Theta^{(1)}_{31}&space;x_1&space;&plus;&space;\Theta^{(1)}_{32}&space;x_2&space;&plus;&space;\Theta^{(1)}_{33}&space;x_3&space;\right)\\&space;\widehat{y}&space;=&space;a^{(3)}_1&space;=&space;g&space;\left(&space;\Theta^{(2)}_{10}&space;a^{(2)}_0&space;&plus;&space;\Theta^{(2)}_{11}&space;a^{(2)}_1&space;&plus;&space;\Theta^{(2)}_{12}&space;a^{(2)}_2&space;&plus;&space;\Theta^{(2)}_{13}&space;a^{(2)}_3&space;\right)" title="\\ a^{(2)}_1 = g \left( \Theta^{(1)}_{10} x_0 + \Theta^{(1)}_{11} x_1 + \Theta^{(1)}_{12} x_2 + \Theta^{(1)}_{13} x_3 \right)\\ a^{(2)}_2 = g \left( \Theta^{(1)}_{20} x_0 + \Theta^{(1)}_{21} x_1 + \Theta^{(1)}_{22} x_2 + \Theta^{(1)}_{23} x_3 \right)\\ a^{(2)}_3 = g \left( \Theta^{(1)}_{30} x_0 + \Theta^{(1)}_{31} x_1 + \Theta^{(1)}_{32} x_2 + \Theta^{(1)}_{33} x_3 \right)\\ \widehat{y} = a^{(3)}_1 = g \left( \Theta^{(2)}_{10} a^{(2)}_0 + \Theta^{(2)}_{11} a^{(2)}_1 + \Theta^{(2)}_{12} a^{(2)}_2 + \Theta^{(2)}_{13} a^{(2)}_3 \right)" /></a>

Let's simplify the notation by using vectorization version:

<a href="http://www.codecogs.com/eqnedit.php?latex=\\&space;z_2&space;=&space;\Theta^{(1)}x\\&space;a^{(2))}&space;=&space;g(z_2)\\&space;z_3&space;=&space;\Theta^{(2)}a^{(2)}\\&space;a^{(3)}&space;=&space;h(z_3)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\\&space;z_2&space;=&space;\Theta^{(1)}x\\&space;a^{(2))}&space;=&space;g(z_2)\\&space;z_3&space;=&space;\Theta^{(2)}a^{(2)}\\&space;a^{(3)}&space;=&space;h(z_3)" title="\\ z_2 = \Theta^{(1)}x\\ a^{(2))} = g(z_2)\\ z_3 = \Theta^{(2)}a^{(2)}\\ a^{(3)} = h(z_3)" /></a>


# Backpropagation

# Predict