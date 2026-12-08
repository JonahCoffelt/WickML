# PCA
Principal Component Analysis (PCA) reduces the dimensionality of data by projecting it to a lower dimensional space with **maximal variance** and **minimal reconstruction error**. It is unsupervised and needs no labels.


## Maximizing Variance
Project onto $k$ orthonormal directions $A$ that keep the most variance:

$$A^* = \arg\max_{A^T A = I} \text{trace}(A^T C A), \qquad C = \text{covariance matrix}$$

The solution is the $k$ **eigenvectors of $C$ with the largest eigenvalues**.


## SVD
In practice, PCA is computed with the SVD of the centered data $\tilde{X}$ (mean subtracted), which avoids forming $C$:

$$\tilde{X} = U \Sigma V^T = \sum_i \sigma_i u_i v_i^T$$

Keeping the top $k$ terms gives the best rank-$k$ approximation of $\tilde{X}$.

### SVD vs. Eigendecomposition
They are the same when the matrix is **symmetric positive semi-definite** ($U = V$, singular values = eigenvalues). The covariance matrix $C$ always is.

### $R^T R$ vs. $R R^T$
- **Samples as columns:** the covariance is $RR^T$.
- **Samples as rows:** the covariance is $R^TR$.


## Minimizing Reconstruction Error
Reconstructing from the projection gives exactly the truncated SVD, so PCA also has the **minimum reconstruction error** of any rank-$k$ approximation. This requires centered data.

$$||\tilde{X} - U_k U_k^T \tilde{X}||_F = \sqrt{\sum_{i > k} \sigma_i^2}$$


## Autoencoders
A linear autoencoder ($W^T X$ to encode, $W W^T X$ to decode) trained with squared error learns the same subspace as PCA.
