# Dataset

# Naive Bayes Probability Model

Naives Bayes is a classification algorithm based on the Bayes Theorem:

<a href="http://www.codecogs.com/eqnedit.php?latex=P(A|B)&space;=&space;\frac{P(B|A)P(A)}{P(B)}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(A|B)&space;=&space;\frac{P(B|A)P(A)}{P(B)}" title="P(A|B) = \frac{P(B|A)P(A)}{P(B)}" /></a>

where:
- <a href="http://www.codecogs.com/eqnedit.php?latex=P(A|B)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(A|B)" title="P(A|B)" /></a> is a conditional probability: the likelihood of event A occuring given that B is true.
- <a href="http://www.codecogs.com/eqnedit.php?latex=P(B|A)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(B|A)" title="P(B|A)" /></a> is a conditional probability: the likelihood of event B occuring given that A is true.
- <a href="http://www.codecogs.com/eqnedit.php?latex=P(A)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(A)" title="P(A)" /></a> and <a href="http://www.codecogs.com/eqnedit.php?latex=P(B)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(B)" title="P(B)" /></a> are marginal probabilities: the probabilities of observing A and B independently of each other.

Using the Bayesian terminology, the equation above can be rewritten as:

<a href="http://www.codecogs.com/eqnedit.php?latex=posterior&space;=&space;\frac{prior&space;\times&space;likelihood}{evidence}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?posterior&space;=&space;\frac{prior&space;\times&space;likelihood}{evidence}" title="posterior = \frac{prior \times likelihood}{evidence}" /></a>

The probabilistic model for a classifier is the conditional probability:

<a href="http://www.codecogs.com/eqnedit.php?latex=P(C_k|x_1,...,x_n)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(C_k|x_1,...,x_n)" title="P(C_k|x_1,...,x_n)" /></a>

where x is a vector <a href="http://www.codecogs.com/eqnedit.php?latex=x&space;=&space;\{x_1,...,x_n&space;\}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?x&space;=&space;\{x_1,...,x_n&space;\}" title="x = \{x_1,...,x_n \}" /></a> and <a href="http://www.codecogs.com/eqnedit.php?latex=C_k" target="_blank"><img src="http://latex.codecogs.com/gif.latex?C_k" title="C_k" /></a>. Using the Bayes theorem, the conditional probability can be written as:

<a href="http://www.codecogs.com/eqnedit.php?latex=P(C_k|x)&space;=&space;\frac{P(x|C_k)P(C_k)}{P(x)}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(C_k|x)&space;=&space;\frac{P(x|C_k)P(C_k)}{P(x)}" title="P(C_k|x) = \frac{P(x|C_k)P(C_k)}{P(x)}" /></a>

If we take a look at the Baye's theorem equation, we can see that the evidence term is a constant since we know the values of x. Thus:

<a href="http://www.codecogs.com/eqnedit.php?latex=P(C_k|x)&space;\propto&space;p(C_k)p(x|C_k)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(C_k|x)&space;\propto&space;p(C_k)p(x|C_k)" title="P(C_k|x) \propto p(C_k)p(x|C_k)" /></a>

<a href="http://www.codecogs.com/eqnedit.php?latex=P(C_k|x_1,...,x_n)&space;\propto&space;p(C_k)&space;\prod^n_{i=1}&space;p(x_i|C_k)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(C_k|x_1,...,x_n)&space;\propto&space;p(C_k)&space;\prod^n_{i=1}&space;p(x_i|C_k)" title="P(C_k|x_1,...,x_n) \propto p(C_k) \prod^n_{i=1} p(x_i|C_k)" /></a>

# Naive Bayes Classifier

The naive Bayes classifier combines the naive Bayes probability model with a decision rule. Here, we use the Maximum A Posteriori (MAP) decision rule which choose the hypothesis that is the most probable. Our Bayes classifier that assigns a class label <a href="http://www.codecogs.com/eqnedit.php?latex=\widehat{y}&space;=&space;C_k" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\widehat{y}&space;=&space;C_k" title="\widehat{y} = C_k" /></a> for some k is as follows:

<a href="http://www.codecogs.com/eqnedit.php?latex=\widehat{y}&space;=&space;argmax_{(k&space;\in&space;1,...,K)}&space;P(C_k)&space;\prod^n_{i=1}&space;P(x_i|C_k)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?\widehat{y}&space;=&space;argmax_{(k&space;\in&space;1,...,K)}&space;P(C_k)&space;\prod^n_{i=1}&space;P(x_i|C_k)" title="\widehat{y} = argmax_{(k \in 1,...,K)} P(C_k) \prod^n_{i=1} P(x_i|C_k)" /></a>

# References
- https://machinelearningmastery.com/naive-bayes-tutorial-for-machine-learning/