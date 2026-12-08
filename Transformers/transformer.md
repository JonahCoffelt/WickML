# Transformers
Transformers are the core building block of many generative models. They stack multiple self-attention blocks and introduce residual connections and layer normalizations. 

![transformer](./../Images/transformer.png)

Each transformer layer first runs multi-head self-attention, which is then normalized with a residual connection. Then this signal is passed to an MLP, which is then also normalized with a residual connection, producing the layer's output. 

$$Z = \text{LayerNorm}[\text{SelfAttention}(X) + X]$$
$$\tilde{X} = \text{LayerNorm}[\text{MLP}(Z) + Z]$$

Note that the MLP is applied to each token individually. This allows us to use arbitrarily sized sequences with the same model. Additionally, positional encoding is typically used with transformers. 