

# def optimize_operator_splitting(A, k, epochs=50, inner_iters=40):
    # """
    # Operator Splitting using Douglas-Rachford with a cooling schedule.
    # Alternates between the Orthogonal manifold and the entry-wise Infinity Norm bounded space.
    # """
    # Y = A.copy()
    
    # # Initialize best found to the standard SVD projection
    # best_Q = project_orthogonal(A)
    # best_eps = epsilon_hadamard(best_Q, k)
    
    # # Target epsilon cooling parameter
    # target_eps = min(0.5, best_eps*0.96)
    
    # for epoch in range(epochs):
    #     # Douglas-Rachford Inner Loop for a fixed epsilon intersection
    #     for _ in range(inner_iters):
    #         PA_Y = project_orthogonal(Y)
    #         reflect_Y = 2 * PA_Y - Y
    #         PB_reflect = project_bounds(reflect_Y, k, target_eps)
    #         # DRS Update step
    #         Y = Y + PB_reflect - PA_Y
            
    #     # Check actual orthogonality compliance
    #     Q = project_orthogonal(Y)
    #     actual_eps = epsilon_hadamard(Q, k)
        
    #     # Save if it's the tightest valid intersection found so far
    #     if actual_eps < best_eps:
    #         best_eps = actual_eps
    #         best_Q = Q.copy()
            
    #     # Cooling Schedule: Shrink the target to push the intersection tighter
    #     target_eps =target_eps * 0.95

    #     if epoch % 5 == 0:
    #         print(f"Epoch {epoch:2d}: best epsilon = {best_eps:.6f} | target epsilon = {target_eps:.6f}")
        
    # return best_Q, best_eps


# def optimize_operator_splitting(A, k, epochs=1000, inner_iters=800):
#     Y = A.copy()

#     best_Q = project_orthogonal(A)
#     best_eps = epsilon_hadamard(best_Q, k)

#     target_eps = min(0.5, best_eps * 0.96)
#     stall_count = 0

#     for epoch in range(epochs):
#         inner_iters_epoch = inner_iters + epoch * 2  # linearly increase
#         for _ in range(inner_iters_epoch):
#             PA_Y = project_orthogonal(Y)
#             reflect_Y = 2 * PA_Y - Y
#             PB_reflect = project_bounds(reflect_Y, k, target_eps)
#             Y = Y + PB_reflect - PA_Y

#         Q = project_orthogonal(Y)
#         actual_eps = epsilon_hadamard(Q, k)

#         if actual_eps < best_eps - 1e-9:
#             best_eps = actual_eps
#             best_Q = Q.copy()
#             stall_count = 0
#         else:
#             stall_count += 1

#         # Adaptive cooling: only push target below what we're actually achieving
#         if actual_eps <= target_eps * 1.05:
#             # we're hitting (or nearly hitting) the target -> safe to tighten further
#             target_eps = min(target_eps * 0.95, actual_eps * 0.97)
#         else:
#             # target is infeasible right now -> ease off instead of tightening blindly
#             target_eps = target_eps + 0.3 * (actual_eps - target_eps)

#         # Reset Y if stalled for too long, to escape the fixed point
#         if stall_count >= 5:
#             Y = best_Q + 0.05 * np.random.default_rng(epoch).standard_normal(best_Q.shape)
#             stall_count = 0

#         if epoch % 5 == 0:
#             print(f"Epoch {epoch:2d}: best epsilon = {best_eps:.6f} | target epsilon = {target_eps:.6f}")

#     return best_Q, best_eps


# def optimize_operator_splitting(A, k, epochs=1000, inner_iters=800):
#     Y = A.copy()
#     best_Q = project_orthogonal(A)
#     best_eps = epsilon_hadamard(best_Q, k)

#     # target is always defined relative to best_eps, never allowed above it
#     target_eps = best_eps * 0.96
#     stall_count = 0
#     shrink_factor = 0.97   # how aggressively we push past best_eps when succeeding
#     backoff_factor = 0.5   # how far back we retreat toward best_eps when failing (fraction of the gap)

#     for epoch in range(epochs):
#         inner_iters_epoch = inner_iters + epoch * 2

#         for _ in range(inner_iters_epoch):
#             PA_Y = project_orthogonal(Y)
#             reflect_Y = 2 * PA_Y - Y
#             PB_reflect = project_bounds(reflect_Y, k, target_eps)
#             Y = Y + PB_reflect - PA_Y

#         Q = project_orthogonal(Y)
#         actual_eps = epsilon_hadamard(Q, k)

#         improved = actual_eps < best_eps - 1e-9
#         if improved:
#             best_eps = actual_eps
#             best_Q = Q.copy()
#             stall_count = 0
#         else:
#             stall_count += 1

#         # --- Monotone target update, always anchored to best_eps ---
#         if actual_eps <= target_eps * 1.02:
#             # DR satisfied (or nearly satisfied) the current target: push a bit past best_eps
#             target_eps = best_eps * shrink_factor
#         else:
#             # DR failed to satisfy the target: retreat, but NEVER above best_eps
#             # blend between current target and best_eps (not actual_eps, which can be
#             # corrupted by a bad perturbed restart)
#             target_eps = target_eps + backoff_factor * (best_eps - target_eps)
#             target_eps = min(target_eps, best_eps * 0.995)  # hard ceiling: stay <= best_eps

#         # Hard safety clamp regardless of branch taken
#         target_eps = min(target_eps, best_eps * 0.999)
#         target_eps = max(target_eps, 1e-6)

#         # Perturbation restart on stall — seed from best_Q, keep target tight (don't reset it upward)
#         if stall_count >= 5:
#             rng = np.random.default_rng(epoch)
#             noise_scale = 0.02  # smaller than before, so we don't kick far from a good basin
#             Y = best_Q + noise_scale * rng.standard_normal(best_Q.shape)
#             stall_count = 0
#             # keep target_eps as-is; do NOT let it jump back up

#         if epoch % 5 == 0:
#             print(f"Epoch {epoch:2d}: best epsilon = {best_eps:.6f} | target epsilon = {target_eps:.6f}")

#     return best_Q, best_eps
# def optimize_operator_splitting(A, k, epochs=1000, inner_iters=800, max_stall_epochs=100):
#     Y = A.copy()
#     best_Q = project_orthogonal(A)
#     best_eps = epsilon_hadamard(best_Q, k)

#     target_eps = best_eps * 0.96
#     stall_count = 0            # epochs since last improvement (for perturb-restart)
#     total_stall_count = 0      # epochs since last improvement (for hard stop / big kicks)
#     shrink_factor = 0.97
#     backoff_factor = 0.5
#     restart_attempts = 0        # counts how many times we've kicked without improvement

#     for epoch in range(epochs):
#         inner_iters_epoch = min(inner_iters + epoch * 2, 1500)

#         for _ in range(inner_iters_epoch):
#             PA_Y = project_orthogonal(Y)
#             reflect_Y = 2 * PA_Y - Y
#             PB_reflect = project_bounds(reflect_Y, k, target_eps)
#             Y = Y + PB_reflect - PA_Y

#         Q = project_orthogonal(Y)
#         actual_eps = epsilon_hadamard(Q, k)

#         improved = actual_eps < best_eps - 1e-9
#         if improved:
#             best_eps = actual_eps
#             best_Q = Q.copy()
#             stall_count = 0
#             total_stall_count = 0
#             restart_attempts = 0
#         else:
#             stall_count += 1
#             total_stall_count += 1

#         if actual_eps <= target_eps * 1.02:
#             target_eps = best_eps * shrink_factor
#         else:
#             target_eps = target_eps + backoff_factor * (best_eps - target_eps)
#             target_eps = min(target_eps, best_eps * 0.995)

#         target_eps = min(target_eps, best_eps * 0.999)
#         target_eps = max(target_eps, 1e-6)

#         # --- Escalating perturbation restart ---
#         if stall_count >= 5:
#             restart_attempts += 1
#             # grow noise geometrically each failed attempt: 0.02, 0.04, 0.08, 0.16, capped
#             noise_scale = min(0.02 * (2 ** (restart_attempts - 1)), 0.3)
#             rng = np.random.default_rng(epoch * 1000 + restart_attempts)  # vary seed properly
#             Y = best_Q + noise_scale * rng.standard_normal(best_Q.shape)
#             stall_count = 0

#         # --- Hard stop: give up on this chain if truly stuck ---
#         if total_stall_count >= max_stall_epochs:
#             print(f"Epoch {epoch}: no improvement in {max_stall_epochs} epochs "
#                   f"(best_eps={best_eps:.6f}) — stopping early.")
#             break

#         if epoch % 5 == 0:
#             print(f"Epoch {epoch:2d}: best epsilon = {best_eps:.6f} | target epsilon = {target_eps:.6f}")

#     return best_Q, best_eps

