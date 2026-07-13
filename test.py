import numpy as np
from scipy.linalg import svd, expm

def project_orthogonal(M):
    U, _, Vt = svd(M, lapack_driver='gesvd')
    return U @ Vt

def epsilon_hadamard(Q, k):
    target = 1 / np.sqrt(k)
    return np.max(np.abs(np.abs(Q) / target - 1))

def grad_smooth_objective(Q, k, p):
    target = 1 / np.sqrt(k)
    diff = np.abs(Q) - target
    return 2 * p * diff ** (2 * p - 1) * np.sign(Q)

def tangent_project(Q, G):
    QtG = Q.T @ G
    return G - Q @ (0.5 * (QtG + QtG.T))

def random_orthogonal_perturbation(Q, k, strength):
    """
    Geodesic kick of fixed length `strength` on SO(k), independent of k.
    S is a random unit-norm skew-symmetric matrix; expm(strength * S) is
    an orthogonal matrix at geodesic distance `strength` from identity.
    """
    S = np.random.randn(k, k)
    S = (S - S.T) / 2                  # skew-symmetric
    S = S / np.linalg.norm(S, 'fro')   # unit geodesic step
    return expm(strength * S) @ Q

def local_descent(Q, k, p=8, lr=0.05, iters=3000):
    """Plain Riemannian GD with decaying lr. Returns (Q, eps, grad_norm)."""
    for t in range(1, iters + 1):
        lr_t = lr / (1 + t / 500)
        grad = grad_smooth_objective(Q, k, p)
        tgrad = tangent_project(Q, grad)
        Q = project_orthogonal(Q - lr_t * tgrad)
    grad_norm = np.linalg.norm(tangent_project(Q, grad_smooth_objective(Q, k, p)), 'fro')
    return Q, epsilon_hadamard(Q, k), grad_norm

def basin_hopping(A, k, p=8, lr=0.05, local_iters=3000,
                  hops=50, perturb_strength=0.5, verbose=False):
    """
    Basin hopping on the orthogonal manifold.
    - local_descent finds a local minimum quickly (grad_norm -> 0)
    - random_orthogonal_perturbation kicks out of it by a fixed geodesic distance
    - best Q across all hops is kept
    
    perturb_strength controls how far the kick goes (in radians on SO(k)).
    Too small: stays in same basin. Too large: fully randomizes (like a restart).
    ~0.3-0.8 is a reasonable range.
    """
    Q = project_orthogonal(A)
    best_Q, best_eps = Q.copy(), epsilon_hadamard(Q, k)

    for hop in range(hops):
        Q, eps, grad_norm = local_descent(Q, k, p=p, lr=lr, iters=local_iters)

        if eps < best_eps:
            best_eps = eps
            best_Q = Q.copy()

        if verbose:
            print(f"  hop {hop+1:3d}: eps={eps:.6f}  grad_norm={grad_norm:.2e}  best={best_eps:.6f}")

        # kick out of this basin; always restart from best known Q
        Q = random_orthogonal_perturbation(best_Q, k, perturb_strength)

    return best_Q, best_eps

def find_best(k, restarts=5, p=8, lr=0.05, local_iters=3000,
              hops=50, perturb_strength=0.5, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    best_Q, best_eps = None, np.inf
    for r in range(restarts):
        A = rng.choice([-1.0, 1.0], size=(k, k))
        Q, eps = basin_hopping(A, k, p=p, lr=lr, local_iters=local_iters,
                               hops=hops, perturb_strength=perturb_strength,
                               verbose=verbose)
        print(f"restart {r+1}/{restarts}: eps={eps:.6f}")
        if eps < best_eps:
            best_Q, best_eps = Q, eps
    return best_Q, best_eps

if __name__ == "__main__":
    k = 39
    print(f"k={k}  lower={1/(2*k):.4f}  upper={1/(2*np.sqrt(k)):.4f}\n")
    Q, eps = find_best(k, restarts=3, hops=50, local_iters=3000, verbose=True)
    print(f"\nBest epsilon: {eps:.6f}")