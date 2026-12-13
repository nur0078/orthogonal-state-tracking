#heading(numbering: none)[Appendix A. Geometry of the transition maps]

*Checking the hypotheses.* For each bank, begin with the pair $(0,1)$. Repeatedly add $(p(i),p(j))$ for every reached pair $(i,j)$ and generator $p$ until the set stops growing. Each inverse is a positive power, so this computes the group orbit. Its size is $n(n-1)$ in every row below. Each even cycle contributes one alternating eigenvector at $-1$, and odd cycles contribute none. Centering removes only a $+1$ direction. Thus every bank has an obstruction to ordinary Cayley execution at every finite width by Theorem 1.

#align(center)[#table(
  columns: 4, align: (left,right,center,right), stroke: (x: none, y: .45pt + luma(190)), inset: (x: 10pt, y: 5pt),
  [Bank], [Orbit size], [Even cycles by operation], [Rank loss],
  [mod17], [272], [0, 0, 2, 1, 8], [12],
  [mod23], [506], [0, 0, 0, 0, 11], [30],
  [perm23], [506], [2, 0, 1, 1, 1], [0],
  [aff17_7007], [272], [0, 0, 1, 2, 8], [12],
  [perm17_7007], [272], [3, 2, 1, 1, 0], [2],
  [perm23_7007], [506], [1, 1, 2, 1, 3], [2],
)]
Rank loss sums the deficits proved below over the five roots with $norm(A)_2 <= 1$ used for the special orthogonal lift. With $e$ even cycles, the sign coordinate adds one more $-1$ if $e$ is odd, so $k=ceil(e/2)$.

*Coverage.* On real skew matrices, $C(A)=(I-A)^(-1)(I+A)$ is a smooth chart onto the special orthogonal matrices without eigenvalue $-1$. Orthogonality follows by transposition, the determinant by continuity from zero, and the smooth inverse $(R-I)(R+I)^(-1)$ is skew by $R^top=R^(-1)$. Decompose any special orthogonal target $Q$ into fixed axes and rotation planes, pairing the even number of $-1$ directions. Halve each angle $theta in [-pi,pi]$ to obtain a root $R=C(A)$ with $R^2=Q$. On each plane $A$ is a quarter-turn times $tan(theta/4)$, so $norm(A)_2 <= 1$. This also gives coverage by two independent factors $C(A)C(A')$. That map is a submersion everywhere since varying the first factor alone gives a chart followed by right translation.

*Rank of the square.* For a tangent perturbation $R X$ with $X$ skew, the derivative of squaring, translated back by $R^(-2)$ on the left, is
$ X + R^top X R. $
Over the complex numbers choose an eigenbasis $v_i$ of $R^top$ with eigenvalues $lambda_i$. The matrices $v_i v_j^top - v_j v_i^top$ for $i<j$ form a basis of complex skew matrices by invertible congruence. Their derivative multipliers are $1+lambda_i lambda_j$. Complexification preserves nullity. Since $C$ sends $i t$ to $exp(2 i arctan t)$ for real $t$, the bound $norm(A)_2 <= 1$ puts all root eigenangles in $[-pi/2,pi/2]$, so a multiplier vanishes only for two copies of $+i$ or two of $-i$. If $Q$ has $2k$ minus-one directions, conjugacy gives $k$ copies of each. The deficit from $n(n-1)/2$ is therefore $2 binom(k,2)=k(k-1)$. Other branches can add vanishing pairs. For example, a root rotating two planes by $pi/3$ and $2 pi/3$ loses two directions even though its square has no $-1$ eigenvalue. The raw map $M arrow.r M-M^top$ is onto the skew matrices. This local calculation gives no convergence rate or prediction of training success.

*Reflections.* For odd $n$, a product of $n$ hyperplane reflections has negative determinant. Conversely, left multiplication by the reflection normal to $Q e_1-e_1$ sends $Q e_1$ to $e_1$ whenever they differ. Repeat on the orthogonal complement, skipping fixed axes. This reduces $Q$ to identity in at most $n$ reflections. Negative determinant forces odd parity, so identical pairs pad the factorization to $n$. This covers $"diag"(U_a,-det U_a)$ with the same simplex codes. The argument assumes unit normals and exact arithmetic.
