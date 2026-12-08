# Language Models
Language models are used to process and generate text in natural language. This is typically done by learning the joint distribution over sequences of tokens. This distribution can be decomposed into conditional distributions of the next token given the previous tokens, allowing for next token prediction:

$$p(x_1, \dots, x_L) = \prod_{n=1}^{L} p(x_n \mid x_1, \dots, x_{n-1})$$

where $L$ is the length of the sequence.


## N-Gram Models
N-Gram models learn a probability distribution to predict the next token given the $N-1$ previous tokens, so an N-gram covers $N$ tokens in total (e.g. a bigram uses 1 previous token). 

The problem is that learning these distributions directly is hard, as the size of the tables grows exponentially in $N$, the n-gram size. Specifically, given a vocabulary size $k$, there are $k^{N-1}$ possible contexts, each with $k$ possible next tokens, so the table size will be on the order of $k^N$. To make matters worse, this table is typically very sparse. 

## Decoder Transformers
To fix this problem, we can approximate the distribution with a decoder transformer. 