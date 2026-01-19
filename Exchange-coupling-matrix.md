# Introdunction

Exchange coupling matrix is designed to be a adjective matrix of spins in a magnetic system. It is used to describe the interaction between different place of spins. It is a sparse symmetric matrix, where each element represents the exchange coupling strength between two spins.

For the most common nearest-neighbor Heisenberg model, the non-zero elements of each row (or column) of the exchange coupling matrix correspond to the nearest neighbors of a given spin. The diagonal elements are typically set to zero, as they represent self-interaction, which is not considered in this model.

## Square lattice examples

### Spin chain

We start with a line with $N$ spins. The spins are indexed from $0$ to $N-1$. For spin i, its neighbors are $i-1$ and $i+1$, except for the boundary spins ($0$ and $N-1$) which have only one neighbor each. The adjacency matrix is a $N \times N$, where only subdiagonal and upper diagonal elements are non-zero,
```math
$$
    \text{Jmtx}=\frac12 \begin{pmatrix}
        0 & 1 & 0 & 0 & \cdots & 0 \\
        1 & 0 & 1 & 0 & \cdots & 0 \\
        0 & 1 & 0 & 1 & \cdots & 0 \\
        0 & 0 & 1 & 0 & \cdots & 0 \\
        \vdots & \vdots & \vdots & \vdots & \ddots & 1 \\
        0 & 0 & 0 & 0 & 1 & 0
    \end{pmatrix}.
$$
```
The factor of $\frac12$ is included to avoid double counting the interactions when summing over all pairs of spins.

If we want the two end of the chain to be connected (periodic boundary condition), we can set the elements at (0, N-1) and (N-1, 0) to be 1 as well,
```math    
$$
    \text{Jmtx}=\frac12 \begin{pmatrix}
        0 & 1 & 0 & 0 & \cdots & 1 \\
        1 & 0 & 1 & 0 & \cdots & 0 \\
        0 & 1 & 0 & 1 & \cdots & 0 \\
        0 & 0 & 1 & 0 & \cdots & 0 \\
        \vdots & \vdots & \vdots & \vdots & \ddots & 1 \\
        1 & 0 & 0 & 0 & 1 & 0
    \end{pmatrix}.
$$
```
This matrix is very sparse, with only $2N$ non-zero elements out of a total of $N^2$ elements. We can store it efficiently using sparse matrix formats such as Compressed Sparse Row (CSR) or Coordinate List (COO). Currently, only the COO format is supported.

### square spin film

We can extend the spin chain to a 2D spin film with $N_x$ spins in the x direction and $N_y$ spins in the y direction. The total number of spins is $N_t = N_x \times N_y$. Each spin has up to 4 nearest neighbors (left, right, up, down), except for the boundary spins. The adjacency matrix is a $N_t \times N_t$ matrix, where only the elements corresponding to nearest neighbors are non-zero. When converting the 1D index to 2D coordinates, we could use reshape function with

```[python]
S.reshape(N_y, N_x)
```

In pytorch, converting back to 1D index, we can use

```[python torch]
S.view(-1)
```

We label the spins row by row. For example, the spin at position (i, j) in the 2D grid is labeled as $k = i \times N_x + j$. A $N_x=5$, $N_y=4$ spin film is shown below:

```[plaintext]
  0  1  2  3  4
  5  6  7  8  9
 10 11 12 13 14
 15 16 17 18 19
```

The spin in the i-th row and j-th column is labeled as $p = i \times 5 + j$. Since the adjacency matrix is symmetric, we only need to specify the upper triangular part. The neighbors of this spin are (if not on the boundary):

- Right: $(i, j+1) \rightarrow p+1$
- Down: $(i+1, j) \rightarrow p + N_x$
  
When it refers to the boundary, we only include the valid neighbours. If $p+1$ can be divisible by $N_x$, it means the spin is on the right boundary, so we do not include the right neighbor. Similarly, if $p + N_x$ exceeds $N_t - 1$, it means the spin is on the bottom boundary, so we do not include the down neighbor.

If we want to apply periodic boundary conditions, we can connect the spins on the edges. For spin with index k or coordinates (i, j), the neighbors are:

- <span style="color:red">Right edge</span>: $(i,j-N_x+1) \rightarrow p - (N_x - 1)$
- <span style="color:blue">Bottom edge</span>: $(i - N_y + 1, j) \rightarrow p - (N_y - 1)  N_x$

The matrix plot of a $4\times 5$ square spin film with periodic boundary conditions is shown below (the periodic connections are colored differently):

![Exchange coupling matrix of a 4x5 square spin lattice with periodic boundary conditions](https://github.com/TTSky98/magbox/wiki/images/Jmtx_2D_pd.png)

### 3D square spin lattice

For 3D square spin lattice with $N_x$, $N_y$, and $N_z$ spins in x, y, and z directions respectively, the total number of spins is $N_t = N_x \times N_y \times N_z$. Each spin has up to 6 nearest neighbors (left, right, up, down, front, back), except for the boundary spins. The adjacency matrix is a $N_t \times N_t$ matrix, where only the elements corresponding to nearest neighbors are non-zero.

When converting the 1D index to 3D coordinates, we could use reshape function with

```[python]
S.reshape(N_z, N_y, N_x)
```

In pytorch, converting back to 1D index is the same as before:

```[python torch]
S.view(-1)
```

The labeling of spins is similar to the 2D case, but now we have an additional z dimension. The spin at position $(z,y,x)\rightarrow(i, j, k)$ in the 3D grid is labeled as $p = i \times N_x \times N_y + j \times N_x+k$. For $N_x=5$, $N_y=4$, $N_z=3$ spin lattice, the labeling is shown below:

```[plaintext]
 z=0
  0  1  2  3  4
  5  6  7  8  9
 10 11 12 13 14
 15 16 17 18 19

 z=1
 20 21 22 23 24
 25 26 27 28 29
 30 31 32 33 34
 35 36 37 38 39

 z=2
 40 41 42 43 44
 45 46 47 48 49
 50 51 52 53 54
 55 56 57 58 59
```

The neighbors of this spin are (if not on the boundary):

- Right: $(i, j, k+1) \rightarrow p+1$
- Down: $(i, j+1, k) \rightarrow p + N_x$
- Front: $(i+1, j, k) \rightarrow p + N_x  N_y$
  
For boundary spins, the rules are similar to the 2D case.

- If $p+1$ can be divisible by $N_x$, it means the spin is on the right boundary.
- If $\mod(p,N_x N_y) + N_x$ exceeds $N_x N_y - 1$, it means the spin is on the bottom boundary.
- If $p + N_x N_y$ exceeds $N_t - 1$, it means the spin is on the front boundary.

These spins should not include the corresponding neighbors. With periodic boundary conditions, the neighbors are:

- <span style="color:red">Right edge</span>: $(i,j,k-N_x+1) \rightarrow p - (N_x - 1)$
- <span style="color:blue">Bottom edge</span>: $(i,j - N_y + 1,k) \rightarrow p - (N_y - 1)  N_x$
- <span style="color:green">Front edge</span>: $(i - N_z + 1,j,k) \rightarrow p - (N_z - 1)  N_x  N_y$

The matrix plot of a $3\times 4\times 5$ square spin lattice with periodic boundary conditions is shown below (the periodic connections are colored differently):

![Exchange coupling matrix of a 3x4x5 square spin lattice with periodic boundary conditions](https://github.com/TTSky98/magbox/wiki/images/Jmtx_3D_pd.png)
