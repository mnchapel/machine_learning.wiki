The code in this repository is inspired by ... 

# Dataset

# Naive Bayes

Naives Bayes is a classification algorithm based on the Bayes Theorem:

<a href="http://www.codecogs.com/eqnedit.php?latex=P(A|B)&space;=&space;\frac{P(B|A)P(A)}{P(B)}" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(A|B)&space;=&space;\frac{P(B|A)P(A)}{P(B)}" title="P(A|B) = \frac{P(B|A)P(A)}{P(B)}" /></a>

where:
- <a href="http://www.codecogs.com/eqnedit.php?latex=P(A|B)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(A|B)" title="P(A|B)" /></a> is a conditional probability: the likelihood of event A occuring given that B is true.
- <a href="http://www.codecogs.com/eqnedit.php?latex=P(B|A)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(B|A)" title="P(B|A)" /></a> is a conditional probability: the likelihood of event B occuring given that A is true.
- <a href="http://www.codecogs.com/eqnedit.php?latex=P(A)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(A)" title="P(A)" /></a> and <a href="http://www.codecogs.com/eqnedit.php?latex=P(B)" target="_blank"><img src="http://latex.codecogs.com/gif.latex?P(B)" title="P(B)" /></a> are marginal probabilities: the probabilities of observing A and B independently of each other.