import numpy as np
from scipy.linalg import svd
from scipy.optimize import minimize_scalar
import itertools
import random
import csv
from sage.all import hadamard_matrix

# =============================================================================
# HYPERPARAMETERS & CONFIGURATION
# =============================================================================

# --- General Parameters ---
K_DIMENSION = 577       # Target Dimension k
RESTARTS = 3          # Number of random initializations to try
P_NORM = 4             # Power used in the smooth surrogate objective
SEED = 0               # Random seed for reproducibility

# --- Riemannian Gradient Descent (RGD) Parameters ---
RGD_LR = 0.2           # Learning rate
RGD_ITERS = 5000       # Total number of gradient descent iterations

# --- Givens Rotations Parameters ---
GIVENS_EPOCHS = 40     # Number of full sweeps through all column pairs (Changed from 5)
GIVENS_TOL = 1e-8      # Early stopping tolerance for max rotation angle

# givens rotations secant parameters
GIVENS_SECANT_EPOCHS = 120  # Number of full sweeps through all column pairs for secant method


# --- Operator Splitting (OS) Parameters ---
# Phase 1: Fast/loose schedule to find a good basin
OS_P1_EPOCHS = 60
OS_P1_INNER_ITERS = 100

# Phase 2: Careful monotone refinement
OS_P2_EPOCHS = 300
OS_P2_INNER_ITERS = 400
OS_MAX_STALL = 40      # Hard stop if no improvement after this many epochs

# =============================================================================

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

# -----------------------------------------------------------------------------
# 1. Riemannian Gradient Descent
# -----------------------------------------------------------------------------
def grad_smooth_objective(Q, k, p):
    """Gradient of sum((|Q_ij| - 1/sqrt(k))^(2p)), a smooth surrogate for max deviation."""
    target = 1 / np.sqrt(k)
    diff = np.abs(Q) - target
    return 2 * p * diff ** (2 * p - 1) * np.sign(Q)

def optimize(A, k, p=P_NORM, lr0=RGD_LR, iters=RGD_ITERS):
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
        if _ % 1000 == 0:
            eps = epsilon_hadamard(Q, k)
            print(f"Iteration {_}: epsilon = {eps}")
    eps = epsilon_hadamard(Q, k)
    eps_svd = epsilon_hadamard(Q_svd, k)
    return Q_svd, Q, eps, eps_svd

# -----------------------------------------------------------------------------
# 2. Givens Rotations
# -----------------------------------------------------------------------------
def givens_objective(theta, qi, qj, target, p):
    """
    Objective function for the 1D line search.
    Evaluates the smooth surrogate (2p-norm) for two columns after a Givens rotation by theta.
    """
    # Simulate the rotation on the two columns
    c, s = np.cos(theta), np.sin(theta)
    new_qi = qi * c - qj * s
    new_qj = qi * s + qj * c
    
    # Calculate the smooth surrogate cost (deviation from target)
    cost = np.sum((np.abs(new_qi) - target) ** (2 * p)) + \
           np.sum((np.abs(new_qj) - target) ** (2 * p))
    return cost

def optimize_givens(A, k, p=P_NORM, epochs=P_NORM):
    """
    Riemannian coordinate descent on the orthogonal manifold via Givens rotations.
    Sweeps through all pairs of columns, applying optimal 2D rotations.
    """
    # Start from a valid point on the orthogonal manifold
    Q_svd = project_orthogonal(A)
    Q = Q_svd.copy()
    target = 1 / np.sqrt(k)
    
    for epoch in range(epochs):
        max_theta = 0.0
        
        # Sweep through all k(k-1)/2 available pairs
        for i in range(k):
            for j in range(i + 1, k):
                qi = Q[:, i]
                qj = Q[:, j]
                
                # 1D Bounded line search for the optimal angle theta.
                # Bounding between [-pi/4, pi/4] is sufficient for local refinements.
                res = minimize_scalar(
                    givens_objective, 
                    args=(qi, qj, target, p), 
                    bounds=(-np.pi/4, np.pi/4), 
                    method='bounded'
                )
                theta = res.x
                max_theta = max(max_theta, abs(theta))
                
                # Apply the Givens rotation intrinsically
                c, s = np.cos(theta), np.sin(theta)
                new_qi = qi * c - qj * s
                new_qj = qi * s + qj * c
                
                Q[:, i] = new_qi
                Q[:, j] = new_qj
                
        if epoch % 5 == 0:
            eps = epsilon_hadamard(Q, k)
            print(f"Epoch {epoch:2d}: epsilon = {eps:.6f} | max |theta| = {max_theta:.6e}")
            
        # Early stopping condition if the matrix has settled
        if max_theta < GIVENS_TOL:
            print(f"Converged early at epoch {epoch}")
            break
            
    eps = epsilon_hadamard(Q, k)
    eps_svd = epsilon_hadamard(Q_svd, k)
    return Q, eps

# -------------------------------------------------------------------------------
# Coordinate descent, givens rotations, non black box (rank paper implementation)
# -------------------------------------------------------------------------------
def secant_1d_minimax(M, u):
    """
    Implements the secant method from Section 4.2 to solve:
    min_v max_i |M_i - v * u_i|
    """
    # 1. Filter out near-zero u to avoid division by zero
    mask = np.abs(u) > 1e-12
    M_f = M[mask].copy()
    u_f = u[mask].copy()
    
    if len(u_f) == 0:
        return 0.0
        
    # 2. W.l.o.g force u > 0 by flipping signs (as described in the paper)
    flip_mask = u_f < 0
    M_f[flip_mask] = -M_f[flip_mask]
    u_f[flip_mask] = -u_f[flip_mask]
    
    # 3. Initialize bounds
    ratios = M_f / u_f
    i1 = np.argmin(ratios)  # Index for the negative slope line
    i2 = np.argmax(ratios)  # Index for the positive slope line
    
    # 4. Secant iteration
    max_iters = 50
    for _ in range(max_iters):
        # Intersect the two lines
        v_c = (M_f[i1] + M_f[i2]) / (u_f[i1] + u_f[i2])
        
        # Compute objective function
        residuals = M_f - u_f * v_c
        abs_residuals = np.abs(residuals)
        
        ia = np.argmax(abs_residuals)
        max_err = abs_residuals[ia]
        current_err = abs_residuals[i1] # which equals abs_residuals[i2]
        
        # Convergence check
        if max_err <= current_err + 1e-9:
            return v_c
            
        # Slope check to update active set
        # Since u > 0, if residual > 0, slope is -u (negative). 
        # If residual < 0, slope is +u (positive).
        if residuals[ia] > 0:
            i1 = ia  # Replace negative slope
        else:
            i2 = ia  # Replace positive slope
            
    return (M_f[i1] + M_f[i2]) / (u_f[i1] + u_f[i2])

def optimize_givens_secant(A, k, epochs=GIVENS_SECANT_EPOCHS):
    Q_svd = project_orthogonal(A)
    Q = Q_svd.copy()
    target = 1 / np.sqrt(k)
    
    best_eps = epsilon_hadamard(Q, k)
    stall_count = 0
    
    for epoch in range(epochs):
        max_theta = 0.0
        
        # --- SECANT PHASE (Exact L-infinity) ---
        for i in range(k):
            for j in range(i + 1, k):
                q1, q2 = Q[:, i], Q[:, j]
                M, u = np.zeros(2 * k), np.zeros(2 * k)
                s1, s2 = np.sign(q1), np.sign(q2)
                
                M[0:k] = np.abs(q1) - target
                u[0:k] = s1 * q2
                M[k:2*k] = np.abs(q2) - target
                u[k:2*k] = -s2 * q1
                
                theta = secant_1d_minimax(M, u)
                theta = np.clip(theta, -np.pi/4, np.pi/4)
                max_theta = max(max_theta, abs(theta))
                
                c, s = np.cos(theta), np.sin(theta)
                Q[:, i] = q1 * c - q2 * s
                Q[:, j] = q1 * s + q2 * c
                
        current_eps = epsilon_hadamard(Q, k)
        
        # --- STALL DETECTION & ESCAPE ---
        if current_eps < best_eps - 1e-6:
            best_eps = current_eps
            stall_count = 0
        else:
            stall_count += 1
            
        # If stuck for 2 epochs, use the smooth 2p-norm to slide out of the corner
        if stall_count >= 2:
            # print(f"  [!] Stalled at {best_eps:.6f} - applying smooth escape kick")
            for i in range(k):
                for j in range(i + 1, k):
                    q1, q2 = Q[:, i], Q[:, j]
                    res = minimize_scalar(
                        givens_objective, args=(q1, q2, target, 4), # p=4
                        bounds=(-np.pi/8, np.pi/8), method='bounded'
                    )
                    theta = res.x
                    c, s = np.cos(theta), np.sin(theta)
                    Q[:, i] = q1 * c - q2 * s
                    Q[:, j] = q1 * s + q2 * c
            
            best_eps = epsilon_hadamard(Q, k) # Update after kick
            stall_count = 0 # Reset stall counter
            
        if epoch % 5 == 0:
            print(f"Epoch {epoch:2d}: epsilon = {current_eps:.6f} | max |theta| = {max_theta:.6e}")
            
    return Q, epsilon_hadamard(Q, k)

# operator splitting parts
# -----------------------------------------------------------------------------
# 3. Operator Splitting
# -----------------------------------------------------------------------------

def project_bounds(M, k, epsilon):
    """Projection onto Set B: Clips matrix entries to strictly obey the epsilon bounds."""
    # bound = (1 + epsilon) / np.sqrt(k)
    # return np.clip(M, -bound, bound)
    
    target = 1.0 / np.sqrt(k)
    
    # Calculate the valid interval for the absolute values
    lower_bound = target * max(0.0, 1.0 - epsilon)
    upper_bound = target * (1.0 + epsilon)
    
    # Preserve the original signs (handling exactly zero to avoid vanishing)
    signs = np.sign(M)
    signs[signs == 0] = 1.0 
    
    # Project absolute magnitudes into [lower_bound, upper_bound]
    M_abs_clipped = np.clip(np.abs(M), lower_bound, upper_bound)
    
    # Reapply signs
    return signs * M_abs_clipped


def optimize_operator_splitting(A, k,
                                 phase1_epochs=OS_P1_EPOCHS, phase1_inner_iters=OS_P1_INNER_ITERS,
                                 phase2_epochs=OS_P2_EPOCHS, phase2_inner_iters=OS_P2_INNER_ITERS,
                                 max_stall_epochs=OS_MAX_STALL):
    """
    Phase 1: fast/loose schedule (uncapped target swings) to rapidly descend
              towards a good basin (typically < 0.3 for k=39).
    Phase 2: monotone, hysteresis-based schedule with escalating-noise restarts
              and a hard stall-stop, used only for fine refinement from a
              already-good starting point (so it's cheap in practice).
    """
    Y = A.copy()
    best_Q = project_orthogonal(A)
    best_eps = epsilon_hadamard(best_Q, k)

    # ---------------- Phase 1: fast descent ----------------
    target_eps = min(0.5, best_eps * 0.96)
    stall_count = 0

    for epoch in range(phase1_epochs):
        for _ in range(phase1_inner_iters):
            PA_Y = project_orthogonal(Y)
            reflect_Y = 2 * PA_Y - Y
            PB_reflect = project_bounds(reflect_Y, k, target_eps)
            Y = Y + PB_reflect - PA_Y

        Q = project_orthogonal(Y)
        actual_eps = epsilon_hadamard(Q, k)

        if actual_eps < best_eps - 1e-9:
            best_eps = actual_eps
            best_Q = Q.copy()
            stall_count = 0
        else:
            stall_count += 1

        if actual_eps <= target_eps * 1.05:
            target_eps = min(target_eps * 0.95, actual_eps * 0.97)
        else:
            target_eps = target_eps + 0.3 * (actual_eps - target_eps)

        if stall_count >= 5:
            Y = best_Q + 0.05 * np.random.default_rng(epoch).standard_normal(best_Q.shape)
            stall_count = 0

        if epoch % 5 == 0:
            print(f"[Phase 1] Epoch {epoch:3d}: best epsilon = {best_eps:.6f} | target epsilon = {target_eps:.6f}")

    print(f"[Phase 1 done] best_eps = {best_eps:.6f} — switching to refinement phase")

    # ---------------- Phase 2: careful monotone refinement ----------------
    # Re-seed Y from the best point found so far, rather than wherever phase 1 left it
    Y = best_Q.copy()
    target_eps = best_eps * 0.97
    shrink_factor = 0.97
    backoff_factor = 0.5
    stall_count = 0
    total_stall_count = 0
    restart_attempts = 0

    for epoch in range(phase2_epochs):
        inner_iters_epoch = min(phase2_inner_iters + epoch * 2, 1200)

        for _ in range(inner_iters_epoch):
            PA_Y = project_orthogonal(Y)
            reflect_Y = 2 * PA_Y - Y
            PB_reflect = project_bounds(reflect_Y, k, target_eps)
            Y = Y + PB_reflect - PA_Y

        Q = project_orthogonal(Y)
        actual_eps = epsilon_hadamard(Q, k)

        improved = actual_eps < best_eps - 1e-9
        if improved:
            best_eps = actual_eps
            best_Q = Q.copy()
            stall_count = 0
            total_stall_count = 0
            restart_attempts = 0
        else:
            stall_count += 1
            total_stall_count += 1

        if actual_eps <= target_eps * 1.02:
            target_eps = best_eps * shrink_factor
        else:
            target_eps = target_eps + backoff_factor * (best_eps - target_eps)
            target_eps = min(target_eps, best_eps * 0.995)

        target_eps = min(target_eps, best_eps * 0.999)
        target_eps = max(target_eps, 1e-6)

        if stall_count >= 5:
            restart_attempts += 1
            noise_scale = min(0.02 * (2 ** (restart_attempts - 1)), 0.3)
            rng = np.random.default_rng(epoch * 1000 + restart_attempts)
            Y = best_Q + noise_scale * rng.standard_normal(best_Q.shape)
            stall_count = 0

        if total_stall_count >= max_stall_epochs:
            print(f"[Phase 2] Epoch {epoch}: no improvement in {max_stall_epochs} epochs "
                  f"(best_eps={best_eps:.6f}) — stopping early.")
            break

        if epoch % 5 == 0:
            print(f"[Phase 2] Epoch {epoch:3d}: best epsilon = {best_eps:.6f} | target epsilon = {target_eps:.6f}")

    return best_Q, best_eps


# -----------------------------------------------------------------------------
# Hadamard loop
# -----------------------------------------------------------------------------
def load_hadamard(filepath):
    """Loads a Hadamard matrix from a text file where '+' is 1 and '-' is -1."""
    with open(filepath, 'r') as f:
        lines = f.read().strip().split('\n')
    
    matrix = []
    for line in lines:
        if not line:
            continue
        row = [1.0 if char == '+' else -1.0 for char in line.strip()]
        matrix.append(row)
    return np.array(matrix)

def find_besties(k, hadamard_filepath, max_iters=20):
    epochs = 5
    
    # Load the base Hadamard matrix
    H = load_hadamard(hadamard_filepath)
    N = H.shape[0]
    
    if N < k:
        raise ValueError(f"Base Hadamard dimension ({N}) must be >= target k ({k}).")
        
    print(f"Loaded {N}x{N} Hadamard matrix. Target is {k}x{k}. Will drop {N-k} rows/cols.")

    # # Generate all ways to choose k rows and k columns
    # row_combs = list(itertools.combinations(range(N), k))
    # col_combs = list(itertools.combinations(range(N), k))
    
    # # Shuffle to ensure we test a varied subset of removals, not just sequential ones
    # rng = random.Random(SEED)
    # rng.shuffle(row_combs)
    # rng.shuffle(col_combs)
    
    # # Create the combinations and limit to max_iters (20)
    # combo_pool = list(itertools.product(row_combs, col_combs))
    # rng.shuffle(combo_pool)
    # combo_pool = combo_pool[:max_iters]

    # Generate the separate combinations (12,720 each, which is tiny and safe)
    row_combs = list(itertools.combinations(range(N), k))
    col_combs = list(itertools.combinations(range(N), k))
    
    rng = random.Random(SEED)
    
    # Randomly sample 'max_iters' pairs instead of building a 161-million item list
    combo_pool = []
    for _ in range(max_iters):
        r = rng.choice(row_combs)
        c = rng.choice(col_combs)
        combo_pool.append((r, c))
    
    best_Q, best_eps = None, np.inf
    best_Q_svd, best_eps_svd = None, np.inf
    best_Q_gs, best_eps_gs = None, np.inf
    best_Q_givens, best_eps_givens = None, np.inf
    best_Q_givens_secant, best_eps_givens_secant = None, np.inf
    best_Q_os, best_es_os = None, np.inf

    for idx, (r_indices, c_indices) in enumerate(combo_pool):
        print(f"\n--- Submatrix Iteration {idx+1}/{len(combo_pool)} ---")
        
        # Create A by keeping only the selected row and column indices (effectively dropping t rows/cols)
        A = H[np.ix_(r_indices, c_indices)]
        
        # 1. Riemannian Gradient Descent
        # Q_svd, Q, eps, eps_svd = optimize(A, k)
        # if eps < best_eps:
        #     best_Q, best_eps = Q, eps
        # if eps_svd < best_eps_svd:
        #     best_Q_svd, best_eps_svd = Q_svd, eps_svd
    
        # 2. Givens Rotations
        # Q_givens, eps_givens = optimize_givens(A, k, p=P_NORM, epochs=GIVENS_EPOCHS)
        # if eps_givens < best_eps_givens:
        #     best_Q_givens, best_eps_givens = Q_givens, eps_givens

        # 2.5. Givens Rotations with Secant Method
        # Q_givens_secant, eps_givens_secant = optimize_givens_secant(A, k)
        # if eps_givens_secant < best_eps_givens_secant:
        #     best_Q_givens_secant, best_eps_givens_secant = Q_givens_secant, eps_givens_secant

        # 3. Gram-Schmidt
        # if np.linalg.matrix_rank(A) >= k:
        #     Q_gs = gram_schmidt(A)
        #     eps_gs = epsilon_hadamard(Q_gs, k)
        #     if eps_gs < best_eps_gs:
        #         best_Q_gs, best_eps_gs = Q_gs, eps_gs

        # 4. Operator Splitting
        Q_os, eps_os = optimize_operator_splitting(A, k)
        if eps_os < best_es_os:
            best_Q_os, best_es_os = Q_os, eps_os

    return best_Q_os, best_es_os

def find_best_hadamards(k, H, max_iters=10):
    """
    Finds best epsilon approximations for target dimension k by dropping
    rows/cols from an existing Hadamard matrix H (numpy.ndarray).
    """
    N = H.shape[0]
    
    if N < k:
        raise ValueError(f"Base Hadamard dimension ({N}) must be >= target k ({k}).")
        
    print(f"Testing target k = {k} (from {N}x{N} Hadamard, t = {N - k})...")

    # Generate the separate row/col combinations
    row_combs = list(itertools.combinations(range(N), k))
    col_combs = list(itertools.combinations(range(N), k))
    
    rng = random.Random(SEED)
    
    # Randomly sample 'max_iters' pairs
    combo_pool = []
    for _ in range(max_iters):
        r = rng.choice(row_combs)
        c = rng.choice(col_combs)
        combo_pool.append((r, c))
    
    best_Q, best_eps = None, np.inf
    best_Q_svd, best_eps_svd = None, np.inf
    best_Q_gs, best_eps_gs = None, np.inf
    best_Q_givens, best_eps_givens = None, np.inf
    best_Q_givens_secant, best_eps_givens_secant = None, np.inf
    best_Q_os, best_es_os = None, np.inf

    for idx, (r_indices, c_indices) in enumerate(combo_pool):
        # Create submatrix A
        A = H[np.ix_(r_indices, c_indices)]
        
        # 1. Riemannian Gradient Descent
        # Q_svd, Q, eps, eps_svd = optimize(A, k)
        # if eps < best_eps:
        #     best_Q, best_eps = Q, eps

        # 2. Givens Rotations
        # Q_givens, eps_givens = optimize_givens(A, k, p=P_NORM, epochs=GIVENS_EPOCHS)
        # if eps_givens < best_eps_givens:
        #     best_Q_givens, best_eps_givens = Q_givens, eps_givens

        # 2.5. Givens Rotations with Secant Method
        # Q_givens_secant, eps_givens_secant = optimize_givens_secant(A, k)
        # if eps_givens_secant < best_eps_givens_secant:
        #     best_Q_givens_secant, best_eps_givens_secant = Q_givens_secant, eps_givens_secant

        # 3. Gram-Schmidt
        # if np.linalg.matrix_rank(A) >= k:
        #     Q_gs = gram_schmidt(A)
        #     eps_gs = epsilon_hadamard(Q_gs, k)
        #     if eps_gs < best_eps_gs:
        #         best_Q_gs, best_eps_gs = Q_gs, eps_gs

        # 4. Operator Splitting
        Q_os, eps_os = optimize_operator_splitting(A, k)
        if eps_os < best_es_os:
            best_Q_os, best_es_os = Q_os, eps_os

    return best_Q_os, best_es_os
# -----------------------------------------------------------------------------
# Main Execution Loop
# -----------------------------------------------------------------------------
def find_best(k):
    # epochs = 40
    epochs = 5
    # givens eppochs
    """Try several random +/-1 starting matrices, keep the one with lowest epsilon."""
    rng = np.random.default_rng(SEED)
    best_Q, best_eps = None, np.inf
    best_Q_svd, best_eps_svd = None, np.inf
    best_Q_gs, best_eps_gs = None, np.inf
    best_Q_givens, best_eps_givens = None, np.inf
    best_Q_givens_secant, best_eps_givens_secant = None, np.inf
    best_Q_os, best_es_os = None, np.inf

    for _ in range(RESTARTS):
        print(f"\n--- Restart {_+1}/{RESTARTS} ---")
        A = rng.choice([-1.0, 1.0], size=(k, k))
        
        # 1. Riemannian Gradient Descent

        Q_svd, Q, eps, eps_svd = optimize(A, k)
        if eps < best_eps:
            best_Q, best_eps = Q, eps
        if eps_svd < best_eps_svd:
            best_Q_svd, best_eps_svd = Q_svd, eps_svd
    
        # 2. Givens Rotations

        Q_givens, eps_givens = optimize_givens(A, k, p=P_NORM, epochs=GIVENS_EPOCHS)
        if eps_givens < best_eps_givens:
            best_Q_givens, best_eps_givens = Q_givens, eps_givens

        # 2.5. Givens Rotations with Secant Method
        Q_givens_secant, eps_givens_secant = optimize_givens_secant(A, k)
        if eps_givens_secant < best_eps_givens_secant:
            best_Q_givens_secant, best_eps_givens_secant = Q_givens_secant, eps_givens_secant

        # 3. Gram-Schmidt

        if np.linalg.matrix_rank(A) >= k:
            Q_gs = gram_schmidt(A)
            eps_gs = epsilon_hadamard(Q_gs, k)
            if eps_gs < best_eps_gs:
                best_Q_gs, best_eps_gs = Q_gs, eps_gs

        # 4. Operator Splitting

        Q_os, eps_os = optimize_operator_splitting(A, k)
        if eps_os < best_es_os:
            best_Q_os, best_es_os = Q_os, eps_os

    return best_Q, best_eps, best_Q_svd, best_eps_svd, best_Q_gs, best_eps_gs, best_Q_givens, best_eps_givens, best_Q_givens_secant, best_eps_givens_secant, best_Q_os, best_es_os

# ------------------------------------------------------------------------------------
# Old loop, change besties to best for the old, random method
# ------------------------------------------------------------------------------------
# if __name__ == "__main__":
#     k = 157
#     hadamard_file = f"had.160.tpal.txt"
#     Q, eps, Q_svd, eps_svd, Q_gs, eps_gs, Q_givens, eps_givens, Q_givens_secant, eps_givens_secant, Q_os, eps_os = find_besties(k, hadamard_file, max_iters=10)

#     # print(Q)
#     upper_bound = 1/(2*np.sqrt(k))
#     lower_bound = 1/(2*k)

#     print(f"Upper bound for epsilon: {upper_bound}")
#     print(f"Lower bound for epsilon: {lower_bound}")
#     print("epsilon:", eps)
#     print("epsilon_svd:", eps_svd)
#     print("epsilon_gs:", eps_gs)
#     print("epsilon_givens_secant:", eps_givens_secant)
#     print("epsilon_givens:", eps_givens)
#     print("epsilon_os:", eps_os)
    
# # saving results
#     filename = f"epsilon_hadamard_new_results_k{k}.txt"
#     with open(filename, 'w') as f:
#         f.write(f"Epsilon-Hadamard Matrix Search Results\n")
#         f.write(f"Target Dimension k: {k}\n")
#         f.write("="*60 + "\n")
#         f.write(f"Upper bound for epsilon: {upper_bound:.8f}\n")
#         f.write(f"Lower bound for epsilon: {lower_bound:.8f}\n")
#         f.write("-" * 60 + "\n")
#         f.write(f"epsilon_svd:    {eps_svd:.8f}\n")
#         f.write(f"epsilon_gs:     {eps_gs:.8f}\n")
#         f.write(f"epsilon_rgd:    {eps:.8f}  (Riemannian Grad Descent)\n")
#         f.write(f"epsilon_givens: {eps_givens:.8f}\n")
#         f.write(f"epsilon_givens_secant: {eps_givens_secant:.8f}\n")
#         f.write(f"epsilon_os:     {eps_os:.8f}  (Operator Splitting)\n")
#         f.write("="*60 + "\n\n")

#         # Helper to neatly format and save the matrices
#         def write_matrix(name, eps_val, mat):
#             if mat is not None:
#                 f.write(f"--- Best {name} Matrix (Epsilon: {eps_val:.8f}) ---\n")
#                 np.savetxt(f, mat, fmt="%10.6f", delimiter="\t")
#                 f.write("\n\n")

#         # Write the top performing matrices
#         write_matrix("Operator Splitting", eps_os, Q_os)
#         write_matrix("Riemannian Gradient Descent", eps, Q)
#         write_matrix("Givens Rotations", eps_givens, Q_givens)
#         write_matrix("Givens Rotations (Secant)", eps_givens_secant, Q_givens_secant)

#     print(f"\n[+] Results successfully saved to {filename}")

# ------------------------------------------------------------------------------------
# new loop, for hadamard plotting
# ------------------------------------------------------------------------------------
if __name__ == "__main__":
    # Specify the range of Hadamard orders 4n to iterate over (e.g., 4n from 8 to 200)
    MIN_4N = 20
    MAX_4N = 200
    MAX_SUBMATRIX_ITERS = 10  # Number of random row/col deletion pairs to try

    # Output file paths for t = 1, t = 2, t = 3
    file_names = {
        1: "results_t1.csv",
        2: "results_t2.csv",
        3: "results_t3.csv"
    }

    # Cleaned CSV headers targeting only Operator Splitting
    headers = ["k", "4n", "t", "lower_bound", "upper_bound", "eps_os"]

    # Initialize CSV files with headers
    for t_val, fname in file_names.items():
        with open(fname, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    print(f"[+] Starting sweep over Hadamard dimensions 4n from {MIN_4N} to {MAX_4N}...")

    # Loop over all valid Hadamard dimensions 4n
    for dim_4n in range(MIN_4N, MAX_4N + 1, 4):
        print(f"\n==================================================")
        print(f" Fetching {dim_4n}x{dim_4n} Hadamard Matrix via SageMath...")
        print(f"==================================================")
        
        try:
            # Construct Hadamard matrix using SageMath and convert to numpy array
            sage_H = hadamard_matrix(dim_4n)
            H = np.array(sage_H, dtype=float)
        except Exception as e:
            print(f"[-] Could not retrieve {dim_4n}x{dim_4n} Hadamard matrix from SageMath: {e}")
            continue

        # Evaluate for t = 1, 2, 3
        for t in [1, 2, 3]:
            k = dim_4n - t
            if k <= 0:
                continue

            # --- Theoretical Bounds Calculations ---
            lower_bound = 1.0 / (2.0 * k)

            if t == 1:
                upper_bound = 1.0 / (2.0 * np.sqrt(k))
            elif t == 2:
                upper_bound = 2.0 / np.sqrt(k)
            elif t == 3:
                upper_bound = 4.0 / np.sqrt(k)

            # --- Run Operator Splitting ---
            best_Q_os, eps_os = find_best_hadamards(k, H, max_iters=MAX_SUBMATRIX_ITERS)

            # --- Save to corresponding CSV file ---
            row_data = [k, dim_4n, t, lower_bound, upper_bound, eps_os]

            csv_file = file_names[t]
            with open(csv_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row_data)

            print(f"[+] t={t} (k={k}): Lower={lower_bound:.6f} | Upper={upper_bound:.6f} | eps_os={eps_os:.6f} -> Saved to {csv_file}")

    print("\n[+] All dimension searches complete! Results saved in 'results_t1.csv', 'results_t2.csv', and 'results_t3.csv'.")