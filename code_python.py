import numpy as np

# =================================================================
# ÉTAPE 1 : Définition des données et marges
# On définit le point de départ x0 et les paramètres de contrôle
# =================================================================
x0 = np.array([3.0, 2.0])  # point initial
mu0 = 1.0                  # paramètre de la barrière
theta = 0.5                # facteur de réduction de mu

def calculer_marges(x):
    """
    Calcule les valeurs des contraintes gi(x) pour x donné.
    Les contraintes doivent rester positives pour être dans le domaine strict.
    """
    g1 = x[0] + x[1] - 3       # x1 + x2 >= 3
    g2 = 3*x[0] + x[1] - 6     # 3x1 + x2 >= 6
    g3 = x[0]                   # x1 >= 0
    g4 = x[1]                   # x2 >= 0
    return np.array([g1, g2, g3, g4])

def est_faisable_strict(x):
    """
    Vérifie que toutes les contraintes sont strictement positives.
    """
    return np.all(calculer_marges(x) > 0)

print(f"Étape 1 - Marges au point initial x0: {calculer_marges(x0)}")
print(f"Étape 1 - Faisabilité stricte: {est_faisable_strict(x0)}")

# =================================================================
# ÉTAPE 2 : Fonction barrière phi_mu
# =================================================================
def phi_mu(x, mu):
    """
    Fonction objectif modifiée avec barrière logarithmique.
    """
    f = x[0] + 4*x[1]         # fonction objectif f(x)
    g = calculer_marges(x)    # contraintes
    return f - mu * np.sum(np.log(g))

print(f"Étape 2 - Valeur phi_mu au point initial x0: {phi_mu(x0, mu0)}")

# =================================================================
# ÉTAPE 3 : Gradient de la fonction barrière
# =================================================================
def gradient_phi_mu(x, mu):
    """
    Calcul analytique du gradient de phi_mu.
    """
    g = calculer_marges(x)
    grad_f = np.array([1.0, 4.0])          # gradient de f(x)
    grad_g = np.array([[1, 1], [3, 1], [1, 0], [0, 1]])  # gradients des contraintes

    term_barriere = np.zeros(2)
    for i in range(len(g)):
        term_barriere += (mu / g[i]) * grad_g[i]
    
    return grad_f - term_barriere

print(f"Étape 3 - Gradient au point initial x0: {gradient_phi_mu(x0, mu0)}")

# =================================================================
# ÉTAPE 4 : Hessienne de la fonction barrière
# =================================================================
def hessienne_phi_mu(x, mu):
    """
    Calcul analytique de la Hessienne de phi_mu.
    """
    g = calculer_marges(x)
    grad_g = np.array([[1, 1], [3, 1], [1, 0], [0, 1]])
    H = np.zeros((2, 2))

    for i in range(len(g)):
        H += (mu / g[i]**2) * np.outer(grad_g[i], grad_g[i])
    
    return H

print(f"Étape 4 - Hessienne au point initial x0:\n{hessienne_phi_mu(x0, mu0)}")

# =================================================================
# ÉTAPE 5 : Direction de Newton
# =================================================================
def direction_newton(x, mu):
    """
    Calcule la direction de Newton en résolvant H d = -grad.
    """
    H = hessienne_phi_mu(x, mu)
    grad = gradient_phi_mu(x, mu)
    return np.linalg.solve(H, -grad)

d0 = direction_newton(x0, mu0)
print(f"Étape 5 - Direction de Newton d0: {d0}")

# =================================================================
# ÉTAPE 6 : Choix d'un pas admissible
# =================================================================
def alpha_maximal_strict(x, d):
    """
    Trouve le pas maximal alpha pour rester dans le domaine strict.
    """
    alpha = 1.0
    while not est_faisable_strict(x + alpha * d):
        alpha *= 0.8
    return alpha

def choisir_alpha(x, d):
    """
    Ajuste alpha pour rester sûr tout en avançant.
    """
    a_max = alpha_maximal_strict(x, d)
    # Arrondi à un multiple de 0.1
    alpha = np.floor(a_max * 10) / 10
    return max(0.1, alpha)

# =================================================================
# ÉTAPE 7 : Boucle interne Newton
# =================================================================
def newton_interne(x, mu, nb_iter):
    """
    Effectue plusieurs itérations de Newton pour un mu fixé.
    """
    x_courant = x
    for k in range(nb_iter):
        d = direction_newton(x_courant, mu)
        alpha = choisir_alpha(x_courant, d)
        x_courant = x_courant + alpha * d
        
        # Affichage de suivi
        print(f"   Iteration Newton {k+1}: x={x_courant}, phi={phi_mu(x_courant, mu):.3f}, f={x_courant[0]+4*x_courant[1]:.3f}")
    return x_courant

# =================================================================
# ÉTAPE 8 : Algorithme complet de la méthode barrière
# =================================================================
def methode_barriere(x0, mu0, theta, inner_iters, outer_iters):
    """
    Boucle externe sur le paramètre mu, appelant la boucle Newton interne.
    """
    x = x0
    mu = mu0

    for i in range(outer_iters):
        print(f"\n--- Boucle Externe {i+1} (mu = {mu}) ---")
        x = newton_interne(x, mu, inner_iters)
        mu = theta * mu  # réduction progressive de mu

    return x

print("\n=== DÉMARRAGE DE LA MÉTHODE BARRIÈRE ===")
solution_finale = methode_barriere(x0, mu0, theta, inner_iters=3, outer_iters=4)
print(f"\nSolution finale: x = {solution_finale}")
