# Attention 
Attention is the core building block of the transformer, and it allows tokens to be attended to by other tokens. This attention mechanism essentially allows tokens to influence the embedding vector of other tokens, allowing for deeper nuance and context. 


## In General (Cross-Attention)
The general form of attention is cross-attention, which allows one input embedding to attend to another input embedding. It is useful when you want one type of data to give context to another, say images and audio, or text in different languages. This is done using Q (query), K (key), and V (value) matrices. Intuitively, the Q matrix is asking the K matrix which values are relevant. Then, the value matrix gives a weighted mix of these answers. The following is a visual of how this process works:

![attention](./../Images/attention.png)

Note there is a softmax in between, which is applied to every row of the QK matrix individually, normalizing each row to sum to one. This process can be simply represented as such:

$$Y = \text{Softmax}[\frac{QK^T}{\sqrt{D_k}}]V$$

What is special about this operation compared to a standard neural network is that the activations are data-dependent, rather than strictly weight dependent. It is standard to apply a scaling before the softmax using $D_k$, the dimension of the key and query vectors. 


## Self-Attention
In self-attention, there is only one input, thus it attends to itself. This is particularly useful when there is some relation in sequential inputs, such as text. For example, the word "bank" can mean different things, such as a part of a river or a place where money is stored, depending on the other words around it. 

    "I swam to the river bank"
    "I put my money in the bank"

Self-attention allows for tokens in a sequence to attend to each other, giving each greater context. 

This is done using a process largely similar to cross-attention, except the Q, K, and V matrices all come from one input, X:

![self-attention](./../Images/self-attention.png)

To actually obtain the Q, K, and V matrices, X is passed through three learned linear layers, $W^q$, $W^k$, and $W^v$:

$$Q = XW^q \in \mathbb{R}^{N \times D_k}$$
$$K = XW^k \in \mathbb{R}^{N \times D_k}$$
$$V = XW^v \in \mathbb{R}^{N \times D_v}$$

Without this, there is nothing to learn. The rest of the attention is the same. 


## Multi-Head Attention
Multi-Head attention allows an attention block to learn multiple independent attention distributions at the same time. This allows it to capture different relationships in parallel with the same parameter budget. This is done by splitting the learned $W^q$, $W^k$, and $W^v$ into the different heads, $W^q_h$, $W^k_h$, and $W^v_h$. Attention is then run on each of the heads independently:

$$H_h = \text{Attention}(Q_h, K_h, V_h)$$

With all of these values, the final output is obtained by concatenating all the heads and applying an additional linear layer $W^o$ at the end:

$$Y = \text{Concat}[H_1, \dots, H_h]W^o$$


## Permutation Equivariance
An interesting property of self-attention is that the output tokens are equivariant to permutation. This means that the sentences "the food was bad, not good at all" and "the food was good, not bad at all" will produce the same output tokens, just in a different order. Because of this, it is helpful to apply positional encoding to the embeddings, limiting this issue. 


## Causal Attention
In generative models, we typically only have access to the currently given or generated tokens, with the task being to generate the next token. In training, we could simulate this by splitting the sample into steps along generation, but this is inefficient. To fix this, we use causal attention, which only allows a token to attend to the tokens that come before it and itself. To implement this, we use a causal mask:

![causal_mask](./../Images/causal_mask.png)

The red values are set to negative infinity, which results in 0 after the softmax. By using this, training can use an entire sequence at once, as no token is allowed to look ahead and cheat. 