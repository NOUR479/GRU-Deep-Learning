"""
gru_explained.py — Comprendre le GRU de A à Z
==============================================
Ce script explique le GRU (Gated Recurrent Unit) en 4 parties, sans framework :

  1. Le GRU codé à la main avec NumPy (équations commentées)
  2. Un pas de temps déroulé étape par étape sur un petit exemple
  3. Vérification : notre GRU == nn.GRU de PyTorch (même résultat)
  4. Pourquoi le GRU existe : le problème du gradient qui disparaît (RNN vs GRU)

Lancer :  python gru_explained.py
Dépendances : numpy, torch
"""
import numpy as np
import torch
import torch.nn as nn

np.set_printoptions(precision=3, suppress=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# PARTIE 1 — Le GRU en NumPy (convention PyTorch)
# ---------------------------------------------------------------------------
class GRUNumpy:
    """
    Équations (une séquence, un pas de temps t) :
        r_t = sigmoid(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)      porte de RESET
        z_t = sigmoid(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)      porte d'UPDATE
        n_t = tanh   (W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))   CANDIDAT
        h_t = (1 - z_t) * n_t + z_t * h_{t-1}                     NOUVEL ÉTAT
    Les poids sont stockés "empilés" comme dans PyTorch : [reset | update | candidat].
    """

    def __init__(self, n_in, n_hidden, seed=0):
        rng = np.random.default_rng(seed)
        k = 1.0 / np.sqrt(n_hidden)
        self.n_in, self.n_hidden = n_in, n_hidden
        self.W_ih = rng.uniform(-k, k, (3 * n_hidden, n_in))      # entrée -> portes
        self.W_hh = rng.uniform(-k, k, (3 * n_hidden, n_hidden))  # état précédent -> portes
        self.b_ih = rng.uniform(-k, k, 3 * n_hidden)
        self.b_hh = rng.uniform(-k, k, 3 * n_hidden)

    def step(self, x, h_prev, verbose=False):
        H = self.n_hidden
        gi = self.W_ih @ x + self.b_ih          # ce qui vient de l'entrée
        gh = self.W_hh @ h_prev + self.b_hh     # ce qui vient de la mémoire
        i_r, i_z, i_n = gi[:H], gi[H:2 * H], gi[2 * H:]
        h_r, h_z, h_n = gh[:H], gh[H:2 * H], gh[2 * H:]

        r = sigmoid(i_r + h_r)                  # reset : "quelle part du passé utiliser ?"
        z = sigmoid(i_z + h_z)                  # update: "quelle part du passé conserver ?"
        n = np.tanh(i_n + r * h_n)              # candidat : nouvelle info proposée
        h = (1 - z) * n + z * h_prev            # mélange ancien état / candidat

        if verbose:
            print(f"  x_t          = {x}")
            print(f"  h_(t-1)      = {h_prev}")
            print(f"  reset  r_t   = {r}")
            print(f"  update z_t   = {z}")
            print(f"  candidat n_t = {n}")
            print(f"  nouvel h_t   = (1-z)*n + z*h_prev = {h}")
        return h, r, z

    def forward(self, X):
        """X : (T, n_in) -> états cachés (T, n_hidden)."""
        h = np.zeros(self.n_hidden)
        out = []
        for x in X:
            h, _, _ = self.step(x, h)
            out.append(h)
        return np.array(out)


# ---------------------------------------------------------------------------
# PARTIE 2 — Un pas de temps déroulé
# ---------------------------------------------------------------------------
def demo_step():
    print("=" * 70)
    print("PARTIE 2 — Déroulé de 3 pas de temps (2 entrées, 4 unités cachées)")
    print("=" * 70)
    gru = GRUNumpy(n_in=2, n_hidden=4, seed=1)
    X = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    h = np.zeros(4)
    for t, x in enumerate(X, 1):
        print(f"\n--- Pas de temps t={t} ---")
        h, _, _ = gru.step(x, h, verbose=True)
    print("\nÀ retenir : z proche de 1 => l'unité recopie son ancien état (mémoire longue);")
    print("            z proche de 0 => l'unité se remplace par le candidat (mise à jour).")


# ---------------------------------------------------------------------------
# PARTIE 3 — Vérification contre PyTorch
# ---------------------------------------------------------------------------
def verify_against_torch():
    print("\n" + "=" * 70)
    print("PARTIE 3 — Notre GRU NumPy == nn.GRU de PyTorch ?")
    print("=" * 70)
    n_in, n_h, T = 5, 8, 20
    ours = GRUNumpy(n_in, n_h, seed=3)
    ref = nn.GRU(n_in, n_h, batch_first=True).double()
    with torch.no_grad():                       # on copie NOS poids dans PyTorch
        ref.weight_ih_l0.copy_(torch.from_numpy(ours.W_ih))
        ref.weight_hh_l0.copy_(torch.from_numpy(ours.W_hh))
        ref.bias_ih_l0.copy_(torch.from_numpy(ours.b_ih))
        ref.bias_hh_l0.copy_(torch.from_numpy(ours.b_hh))

    X = np.random.default_rng(0).normal(size=(T, n_in))
    out_ours = ours.forward(X)
    with torch.no_grad():
        out_ref = ref(torch.from_numpy(X)[None])[0][0].numpy()
    diff = np.abs(out_ours - out_ref).max()
    print(f"Écart maximal sur {T} pas de temps : {diff:.2e}")
    print("✅ Identique (à la précision machine)." if diff < 1e-9 else "❌ Différence !")


# ---------------------------------------------------------------------------
# PARTIE 4 — Pourquoi les portes ? Le gradient qui disparaît
# ---------------------------------------------------------------------------
def gradient_experiment(cell_cls, seq_len, n_in=8, n_h=32, n_trials=5):
    """Norme du gradient de la sortie finale par rapport à la PREMIÈRE entrée."""
    norms = []
    for s in range(n_trials):
        torch.manual_seed(s)
        net = cell_cls(n_in, n_h, batch_first=True)
        x = torch.randn(1, seq_len, n_in, requires_grad=True)
        out, _ = net(x)
        out[:, -1].sum().backward()
        norms.append(x.grad[0, 0].norm().item())
    return float(np.mean(norms))


def demo_vanishing_gradient():
    print("\n" + "=" * 70)
    print("PARTIE 4 — Le gradient atteint-il le début de la séquence ?")
    print("=" * 70)
    print("Norme du gradient de la sortie finale par rapport à la 1re entrée")
    print("(plus c'est proche de 0, moins le réseau peut apprendre des infos lointaines)\n")
    print(f"{'Longueur':>10} | {'RNN simple':>12} | {'GRU':>12}")
    print("-" * 42)
    for L in [10, 25, 50, 100, 200]:
        g_rnn = gradient_experiment(nn.RNN, L)
        g_gru = gradient_experiment(nn.GRU, L)
        print(f"{L:>10} | {g_rnn:>12.2e} | {g_gru:>12.2e}")
    print("\nLecture : le gradient diminue exponentiellement avec la longueur dans les DEUX")
    print("cas (poids aléatoires, avant entraînement), mais le GRU le conserve des ordres de")
    print("grandeur au-dessus du RNN simple. Le terme z_t * h_(t-1) crée un chemin direct ;")
    print("pendant l'entraînement, le GRU apprend à pousser z vers 1 sur les unités à mémoire")
    print("longue, ce qui préserve encore mieux le gradient.")


if __name__ == "__main__":
    demo_step()
    verify_against_torch()
    demo_vanishing_gradient()
