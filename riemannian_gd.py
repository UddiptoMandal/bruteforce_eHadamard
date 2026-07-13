import numpy as np
from scipy.linalg import svd

def gram_schmidt(A):
    """
    Applies the Gram-Schmidt process to the columns of matrix A.
    
    Parameters:
    A (np.ndarray): A 2D array (matrix) whose columns are to be orthogonalized.

    Returns:
    np.ndarray: An orthogonal (orthonormal) matrix Q.
    """
    # Cast to float to prevent in-place integer modification errors
    A = np.array(A, dtype=float)
    
    # Get dimensions: m rows, n columns
    m, n = A.shape
    
    # Initialize an empty matrix Q of the same shape to store the orthogonal columns
    Q = np.zeros((m, n))
    
    for i in range(n):
        # Extract the i-th column of A
        v = A[:, i]
        
        # Subtract the projections onto the previously computed orthogonal columns of Q
        for j in range(i):
            q = Q[:, j]
            v = v - np.dot(v, q) / np.dot(q, q) * q
            
        # Calculate the norm of the resulting vector
        norm = np.linalg.norm(v)
        
        # Check for linear dependence to avoid division by zero
        if norm < 1e-10:
            raise ValueError(f"Column {i} is linearly dependent on previous columns.")
            
        # Normalize the vector and assign it to the i-th column of Q
        Q[:, i] = v / norm
        
    return Q
def calculate_epsilon(Q):
    """
    Calculates the epsilon value for a given orthogonal matrix Q 
    to evaluate its property as an epsilon-Hadamard matrix.
    
    Parameters:
    Q (np.ndarray): An orthogonal matrix (e.g., from Gram-Schmidt).
    
    Returns:
    float: The calculated epsilon value.
    """
    # Ensure Q is a numpy array
    Q = np.array(Q)
    
    # Get the dimension k (assuming a square k x k matrix)
    k = Q.shape[0]
    
    # Apply the formula to find the matrix of epsilon_ij values
    # epsilon_ij = |Q_ij| * sqrt(k) - 1
    epsilon_ij_matrix = np.abs(Q) * np.sqrt(k) - 1
    
    # Find the overall epsilon (maximum absolute deviation)
    epsilon = np.max(np.abs(epsilon_ij_matrix))
    
    # print(f"The calculated \u03B5 (epsilon) for this matrix is: {epsilon}")
    
    return epsilon


def project_orthogonal(M):
    """Nearest orthogonal matrix to M (polar retraction via SVD).
    Uses the 'gesvd' driver instead of numpy's default 'gesdd', which
    occasionally fails to converge on some Windows/BLAS setups."""
    U, _, Vt = svd(M, lapack_driver='gesvd')
    return U @ Vt

def epsilon_hadamard(Q, k):
    """Max relative deviation of |Q_ij| from 1/sqrt(k), per the definition."""
    target = 1 / np.sqrt(k)
    eps_ij = np.abs(Q) / target - 1
    eps = np.max(np.abs(eps_ij))
    return eps

def grad_smooth_objective(Q, k, p):
    """Gradient of sum((|Q_ij| - 1/sqrt(k))^(2p)), a smooth surrogate for max deviation."""
    target = 1 / np.sqrt(k)
    diff = np.abs(Q) - target
    return 2 * p * diff ** (2 * p - 1) * np.sign(Q)

def optimize(A, k, p=4, lr0=1, iters=2000):
    """Riemannian gradient descent on the orthogonal manifold, starting from A."""
    Q_svd = project_orthogonal(A)
    Q = Q_svd.copy()
    for _ in range(iters):
        # lr = lr0 / (1 + _ / (iters / 10))
        lr = lr0
        grad = grad_smooth_objective(Q, k, p)
        # project gradient onto tangent space at Q (standard orthogonal-manifold projection)
        QtG = Q.T @ grad
        sym = 0.5 * (QtG + QtG.T)
        tangent_grad = grad - Q @ sym
        grad_norm = np.linalg.norm(tangent_grad)
        if grad_norm > 1e-12:
            tangent_grad = tangent_grad / grad_norm
        Q = project_orthogonal(Q - lr * tangent_grad)
        if _ % 100 == 0:
            eps = epsilon_hadamard(Q, k)
            print(f"Iteration {_}: epsilon = {eps}")
    eps = epsilon_hadamard(Q, k)
    eps_svd = epsilon_hadamard(Q_svd, k)
    return Q_svd, Q, eps, eps_svd


def find_best(k, restarts=500, p=4, lr = 0.2, iters=10000, seed=0):
   
    """Try several random +/-1 starting matrices, keep the one with lowest epsilon."""
    rng = np.random.default_rng(seed)
    best_Q, best_eps = None, np.inf
    best_Q_svd, best_eps_svd = None, np.inf
    best_Q_gs, best_eps_gs = None, np.inf
    for _ in range(restarts):
        A = rng.choice([-1.0, 1.0], size=(k, k))
        Q_svd, Q, eps, eps_svd = optimize(A, k, p=p, lr0=lr, iters=iters)

       
        if eps < best_eps:
            best_Q, best_eps = Q, eps
        if eps_svd < best_eps_svd:
            best_Q_svd, best_eps_svd = Q_svd, eps_svd

        if np.linalg.matrix_rank(A) >= k:
            Q_gs = gram_schmidt(A)
            eps_gs = calculate_epsilon(Q_gs)
            if eps_gs < best_eps_gs:
                best_Q_gs, best_eps_gs = Q_gs, eps_gs
    return best_Q, best_eps, best_Q_svd, best_eps_svd, best_Q_gs, best_eps_gs


if __name__ == "__main__":
    k = 39
    Q, eps, Q_svd, eps_svd, Q_gs, eps_gs = find_best(k)

    # print(Q)
    upper_bound = 1/(2*np.sqrt(k))
    lower_bound = 1/(2*k)

    print(f"Upper bound for epsilon: {upper_bound}")
    print(f"Lower bound for epsilon: {lower_bound}")
    print("epsilon:", eps)
    print("epsilon_svd:", eps_svd)
    print("epsilon_gs:", eps_gs)

