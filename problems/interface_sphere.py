from src import *
import scipy.sparse as sparse
import scipy.sparse.linalg as splinalg

def generate_sphere_interface(N, R=0.5):
    theta, phi = sp.symbols('theta phi', real=True)

    x_sym = R * sp.sin(phi) * sp.cos(theta)
    y_sym = R * sp.sin(phi) * sp.sin(theta)
    z_sym = R * sp.cos(phi)

    manifold_p = Manifold([theta, phi], [x_sym, y_sym, z_sym])
    manifold_p.compute()
    
    manifold_m = Manifold([theta, phi], [x_sym, y_sym, z_sym])
    manifold_m.compute()

    A = 4 * np.pi * R**2 # area of the surface
    L = 2 * np.pi * R # length of interface

    num_interface = int(np.sqrt(L**2 * N / A))
    num_interior = (N - num_interface) // 2

    # sample interface
    theta_if = np.random.uniform(0, 2*np.pi, size=num_interface)
    phi_if = np.full(num_interface, np.pi/2)
    params_if = np.column_stack([theta_if, phi_if])
    
    x_if = R * np.sin(phi_if) * np.cos(theta_if)
    y_if = R * np.sin(phi_if) * np.sin(theta_if)
    z_if = R * np.cos(phi_if)
    points_if = np.column_stack([x_if, y_if, z_if])

    thres = 0.0
    # M+: phi \in (0, pi/2)
    manifold_p.sample([(0, 2*np.pi), (0 + thres, np.pi/2 - thres)], num_interior)
    
    # M-: phi \in (pi/2, pi)
    manifold_m.sample([(0, 2*np.pi), (np.pi/2 + thres, np.pi - thres)], num_interior)

    # share interface points
    for mf, params_int, points_int in zip(
        [manifold_p, manifold_m], 
        [manifold_p.params, manifold_m.params], 
        [manifold_p.points, manifold_m.points]
    ):
        mf.params = np.vstack([params_int, params_if])
        mf.points = np.vstack([points_int, points_if])
        mf.id_interior = np.arange(num_interior)
        mf.id_interface = np.arange(num_interior, num_interior + num_interface)
        mf.build_tree()

    n_vecs_if = np.zeros((num_interface, 3))
    n_vecs_if[:, 2] = 1.0 

    return manifold_p, manifold_m, n_vecs_if

def get_mms_data(manifold, u_sym, c, sigma=1.0):
    u_lap_sym = manifold.get_laplacian(u_sym)
    u_grad_sym = manifold.get_gradient(u_sym)
    f_sym = -c * u_lap_sym + sigma * u_sym

    theta, phi = manifold.xi
    u_func = sp.lambdify((theta, phi), u_sym, 'numpy')
    f_func = sp.lambdify((theta, phi), f_sym, 'numpy')
    u_grad_func = sp.lambdify((theta, phi), u_grad_sym, 'numpy')

    tt = manifold.params[:, 0]
    pp = manifold.params[:, 1]

    u_vals = u_func(tt, pp)
    f_vals = f_func(tt, pp)
    
    u_grad_vals = u_grad_func(tt, pp)
    if u_grad_vals.ndim == 3:
        u_grad_vals = u_grad_vals.squeeze()
    if u_grad_vals.shape[0] == 3:
        u_grad_vals = u_grad_vals.T

    return u_vals, f_vals, u_grad_vals

def compute_mms_interface(manifold_p, manifold_m, n_vecs_if, c_p, c_m, sigma=1.0):
    R_val = 0.5
    theta, phi = manifold_p.xi
    
    x_sym = R_val * sp.sin(phi) * sp.cos(theta)
    y_sym = R_val * sp.sin(phi) * sp.sin(theta)
    z_sym = R_val * sp.cos(phi)

    u_p_sym = x_sym * y_sym * sp.sin(4 * sp.pi * z_sym)
    u_m_sym = x_sym * y_sym * sp.cos(4 * sp.pi * z_sym)

    u_p, f_p, u_grad_p = get_mms_data(manifold_p, u_p_sym, c_p, sigma)
    u_m, f_m, u_grad_m = get_mms_data(manifold_m, u_m_sym, c_m, sigma)

    id_if_p = manifold_p.id_interface
    id_if_m = manifold_m.id_interface

    q_vals = u_p[id_if_p] - u_m[id_if_m]
    
    flux_p = np.sum(n_vecs_if * u_grad_p[id_if_p], axis=1)
    flux_m = np.sum(n_vecs_if * u_grad_m[id_if_m], axis=1)
    psi_vals = c_p * flux_p - c_m * flux_m

    return u_p, u_m, f_p, f_m, q_vals, psi_vals

def build_operators(manifold, n_vecs_if, K, l, K_bd, l_bd, is_plus=True):
    N = len(manifold.points)
    L = sparse.lil_matrix((N, N))
    D_n = sparse.lil_matrix((N, N))

    for i_id in manifold.id_interior:
        fetcher = lambda k: manifold.get_in_stencil(i_id, k)
        lap_kwargs = {
            'tangent_basis': manifold.get_local_basis(manifold.params[i_id])[0],
            'operator': 'lap', 'l': l
        }
        weights, stencil = get_stable_weights(fetcher, lap_kwargs, K, -1, 'qp', 3.0, max_retries=35)
        L[i_id, stencil] = weights

    for i, b_id in enumerate(manifold.id_interface):
        n_vec = n_vecs_if[i] # [0, 0, 1]
        
        enhance_dir = n_vec if is_plus else -n_vec
        enhanced_tree = manifold.build_enhanced_tree(b_id, enhance_direction=enhance_dir)
        
        fetcher = lambda k: manifold.get_bd_stencil(b_id, k, method='restricted', enhanced_tree=enhanced_tree)
        grad_kwargs = {
            'tangent_basis': manifold.get_local_basis(manifold.params[b_id])[0],
            'operator': 'dn', 'n_vec': n_vec, 'l': l_bd
        }
        weights, stencil = get_stable_weights(fetcher, grad_kwargs, K_bd, 1, 'qp', 3.0, max_retries=15)
        D_n[b_id, stencil] = weights

    return L, D_n

def solve_interface_system(manifold_p, manifold_m, L_p, D_n_p, L_m, D_n_m, 
                           f_p, f_m, q_vals, psi_vals, c_p, c_m, sigma=1.0):
    """
    Solves the interface problem utilizing the Schur complement reduction methodology
    by eliminating interface nodes to solve only for the interior nodes.
    """
    # Extract indices
    id_int_p = manifold_p.id_interior
    id_if_p = manifold_p.id_interface
    id_int_m = manifold_m.id_interior
    id_if_m = manifold_m.id_interface

    Ni_p = len(id_int_p)
    Ni_m = len(id_int_m)
    
    # Cast to CSR format to allow efficient double-slicing
    L_p_csr = L_p.tocsr()
    D_n_p_csr = D_n_p.tocsr()
    L_m_csr = L_m.tocsr()
    D_n_m_csr = D_n_m.tocsr()

    # Partition blocks for M+
    L_p_II = L_p_csr[id_int_p, :][:, id_int_p]
    L_p_IF = L_p_csr[id_int_p, :][:, id_if_p]
    D_p_FI = D_n_p_csr[id_if_p, :][:, id_int_p]
    D_p_FF = D_n_p_csr[id_if_p, :][:, id_if_p]

    # Partition blocks for M-
    L_m_II = L_m_csr[id_int_m, :][:, id_int_m]
    L_m_IF = L_m_csr[id_int_m, :][:, id_if_m]
    D_m_FI = D_n_m_csr[id_if_m, :][:, id_int_m]
    D_m_FF = D_n_m_csr[id_if_m, :][:, id_if_m]

    # Interface matrix computation
    Lambda = c_p * D_p_FF - c_m * D_m_FF
    # Lambda is diagonal
    Lambda_inv = sparse.diags(1.0 / Lambda.diagonal(), format='csc')

    # Interface forcing vectors
    g_m = Lambda_inv.dot(psi_vals - c_p * D_p_FF.dot(q_vals))
    g_p = g_m + q_vals

    # Construct the identity matrices for interior equations
    I_p = sparse.eye(Ni_p, format='csr') * sigma
    I_m = sparse.eye(Ni_m, format='csr') * sigma

    # Build matrix blocks for the reduced interior system
    # Row block 1 (M+ Interior Equation)
    A_pp = -c_p * L_p_II + I_p + (c_p**2) * L_p_IF.dot(Lambda_inv).dot(D_p_FI)
    A_pm = -c_p * c_m * L_p_IF.dot(Lambda_inv).dot(D_m_FI)
    RHS_p = f_p[id_int_p] + c_p * L_p_IF.dot(g_p)

    # Row block 2 (M- Interior Equation)
    A_mp = c_m * c_p * L_m_IF.dot(Lambda_inv).dot(D_p_FI)
    A_mm = -c_m * L_m_II + I_m - (c_m**2) * L_m_IF.dot(Lambda_inv).dot(D_m_FI)
    RHS_m = f_m[id_int_m] + c_m * L_m_IF.dot(g_m)

    # Assemble global reduced sparse matrix and combined RHS
    A_reduced = sparse.bmat([[A_pp, A_pm], [A_mp, A_mm]], format='csr')
    F_reduced = np.concatenate([RHS_p, RHS_m])

    # Direct solve for interior domains
    U_int_global = splinalg.spsolve(A_reduced, F_reduced)
    
    # Extract interior segments
    U_p_I = U_int_global[0:Ni_p]
    U_m_I = U_int_global[Ni_p:Ni_p+Ni_m]

    # Recover the interface node values via backward substitution
    U_m_F = Lambda_inv.dot(-c_p * D_p_FI.dot(U_p_I) + c_m * D_m_FI.dot(U_m_I)) + g_m
    U_p_F = U_m_F + q_vals

    # Reconstruct continuous full vectors sequentially (interior indices precede interface indices)
    U_p_num = np.concatenate([U_p_I, U_p_F])
    U_m_num = np.concatenate([U_m_I, U_m_F])

    return U_p_num, U_m_num

def interface_sphere(N=6400, l=4, K=25, l_bd=4, K_bd=30, seed=None, vis=False):
    # params: 
    # l=4, K=25, l_bd=4, K_bd=35
    # l=3, K=20, l_bd=2, K_bd=25

    if seed is not None:
        np.random.seed(seed)

    c_p = 1.0
    c_m = 10.0
    sigma = 1.0

    manifold_p, manifold_m, n_vecs_if = generate_sphere_interface(N)

    u_p, u_m, f_p, f_m, q_vals, psi_vals = compute_mms_interface(
        manifold_p, manifold_m, n_vecs_if, c_p, c_m, sigma
    )

    L_p, D_n_p = build_operators(manifold_p, n_vecs_if, K, l, K_bd, l_bd, is_plus=True)
    L_m, D_n_m = build_operators(manifold_m, n_vecs_if, K, l, K_bd, l_bd, is_plus=False)

    U_p_num, U_m_num = solve_interface_system(
        manifold_p, manifold_m, L_p, D_n_p, L_m, D_n_m,
        f_p, f_m, q_vals, psi_vals, c_p, c_m, sigma
    )

    u_exact_global = np.concatenate([u_m, u_p])
    U_num_global = np.concatenate([U_m_num, U_p_num])
    
    N_T = len(u_exact_global)

    ie_global = np.abs(U_num_global - u_exact_global)

    ie_global_l2 = np.sqrt(np.sum(ie_global**2) / N_T)

    if vis:
        pts_global = np.vstack([manifold_m.points, manifold_p.points])
        return pts_global, U_num_global, ie_global,
    return ie_global_l2

if __name__ == "__main__":
    ie = interface_sphere(N=6400, seed=0)
    print(f"ie: {ie:.3e}")