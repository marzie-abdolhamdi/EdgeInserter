import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# --- CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")


# --- PHYSICS ENGINE ---
class PhysicsEngine(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('eye', torch.eye(4))
        self.register_buffer('off_diag', torch.ones(4, 4) - torch.eye(4))

    def jc69_matrix(self, t):
        t = torch.clamp(t, min=1e-6)
        t = t.view(-1, 1, 1)
        decay = torch.exp(-1.333333 * t)
        return (0.25 + 0.75 * decay) * self.eye + (0.25 - 0.25 * decay) * self.off_diag

    def compute_edge_likelihood(self, clv_u, clv_v, leaf_seq, rho, b, edge_len):
        batch_size = clv_u.shape[0]
        t_u, t_v = rho * edge_len, (1.0 - rho) * edge_len
        P_u, P_v, P_b = self.jc69_matrix(t_u), self.jc69_matrix(t_v), self.jc69_matrix(b)

        msg_u = torch.einsum('bsi,bij->bsj', clv_u, P_u)
        msg_v = torch.einsum('bsi,bij->bsj', clv_v, P_v)
        leaf_expanded = leaf_seq.unsqueeze(0).expand(batch_size, -1, -1)
        msg_b = torch.einsum('bsi,bij->bsj', leaf_expanded, P_b)

        combined = msg_u * msg_v * msg_b
        site_probs = torch.sum(combined, dim=2)
        return torch.mean(torch.log(site_probs + 1e-10), dim=1)


# --- NEURAL NETWORK ---
class VariationalInferenceNet(nn.Module):
    def __init__(self, seq_len, hidden_dim=64):
        super().__init__()
        input_dim = 2 * 4 * seq_len
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        self.rho_mu = nn.Linear(hidden_dim, 1)
        self.rho_sigma = nn.Linear(hidden_dim, 1)
        self.branch_alpha = nn.Linear(hidden_dim + 1, 1)
        self.branch_beta = nn.Linear(hidden_dim + 1, 1)

        # Initialization
        nn.init.constant_(self.rho_mu.bias, 0.0);
        nn.init.normal_(self.rho_mu.weight, std=0.001)
        nn.init.constant_(self.branch_alpha.bias, 2.0);
        nn.init.constant_(self.branch_beta.bias, 3.5)
        nn.init.normal_(self.branch_alpha.weight, std=0.001);
        nn.init.normal_(self.branch_beta.weight, std=0.001)

    def forward(self, clv_u, clv_v):
        x = torch.cat([clv_u.view(clv_u.shape[0], -1), clv_v.view(clv_v.shape[0], -1)], dim=1)
        features = self.encoder(x)

        raw_mu = torch.clamp(self.rho_mu(features), -10, 10)
        sigma_rho = F.softplus(torch.clamp(self.rho_sigma(features), -10, 10)) + 1e-5
        rho = torch.sigmoid(raw_mu + sigma_rho * torch.randn_like(raw_mu))

        feat_rho = torch.cat([features, rho], dim=1)
        alpha = F.softplus(torch.clamp(self.branch_alpha(feat_rho), -10, 10)) + 1.0
        beta = F.softplus(torch.clamp(self.branch_beta(feat_rho), -10, 10)) + 1.0
        b = torch.distributions.Gamma(alpha, beta).rsample()

        return rho.squeeze(-1), b.squeeze(-1), (raw_mu.squeeze(-1), sigma_rho.squeeze(-1)), (alpha.squeeze(-1),
                                                                                             beta.squeeze(-1))


# --- TREE MANAGER ---
class Node:
    def __init__(self, id, is_leaf=False, sequence=None, name=None):
        self.id, self.is_leaf, self.sequence, self.name, self.edges = id, is_leaf, sequence, name, []


class TreeManager:
    def __init__(self, sequences):
        self.nodes, self.next_id = {}, 0
        keys = list(sequences.keys())
        self.init_star_tree(sequences, keys[:3])
        self.remaining_taxa = keys[3:]

    def get_new_id(self):
        self.next_id += 1; return self.next_id - 1

    def init_star_tree(self, all_seqs, taxa_keys):
        root = Node(self.get_new_id())
        self.nodes[root.id] = root
        for k in taxa_keys:
            leaf = Node(self.get_new_id(), is_leaf=True, sequence=all_seqs[k], name=k)
            self.nodes[leaf.id] = leaf
            l_start = torch.tensor(0.1, device=device)
            root.edges.append([leaf, l_start]);
            leaf.edges.append([root, l_start])

    def get_candidate_edges(self):
        candidates, seen = [], set()
        for u_id, node_u in self.nodes.items():
            for neighbor, length in node_u.edges:
                edge_key = tuple(sorted((u_id, neighbor.id)))
                if edge_key not in seen:
                    candidates.append((node_u, neighbor, length));
                    seen.add(edge_key)
        return candidates

    def apply_insertion(self, u, v, seq, rho, b, name):
        for i, (n, l) in enumerate(u.edges):
            if n.id == v.id: old_l = l; u.edges.pop(i); break
        for i, (n, l) in enumerate(v.edges):
            if n.id == u.id: v.edges.pop(i); break

        w = Node(self.get_new_id());
        self.nodes[w.id] = w
        new_leaf = Node(self.get_new_id(), is_leaf=True, sequence=seq, name=name);
        self.nodes[new_leaf.id] = new_leaf

        l_u, l_v, l_b = (rho * old_l).detach(), ((1 - rho) * old_l).detach(), b.detach()
        u.edges.append([w, l_u]);
        w.edges.append([u, l_u])
        v.edges.append([w, l_v]);
        w.edges.append([v, l_v])
        w.edges.append([new_leaf, l_b]);
        new_leaf.edges.append([w, l_b])
        print(f"  -> Inserted {name} (rho={rho.item():.2f}, b={b.item():.4f})")


# --- DATA LOADING & HELPER ---
def load_data_from_fasta(filename):
    print(f"Loading {filename}...")
    raw_seqs = {}
    with open(filename, 'r') as f:
        name = None
        for line in f:
            if line.startswith(">"):
                name = line.strip()[1:]
            elif name:
                raw_seqs[name] = raw_seqs.get(name, "") + line.strip().upper()
    L = len(next(iter(raw_seqs.values())))
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    tensor_seqs = {k: torch.tensor([[1.0 if c == base else 0.0 for base in mapping] for c in v]).to(device) for k, v in
                   raw_seqs.items()}
    return tensor_seqs, L


def get_clvs_for_edge(u, v, physics):
    def traverse(node, parent):
        if node.is_leaf: return node.sequence.unsqueeze(0)
        total_clv = None
        for neighbor, length in node.edges:
            if neighbor.id == parent.id: continue
            msg = torch.einsum('bsi,bij->bsj', traverse(neighbor, node), physics.jc69_matrix(length.view(1)))
            total_clv = msg if total_clv is None else total_clv * msg
        return total_clv if total_clv is not None else torch.ones(1, u.sequence.shape[0], 4).to(device)

    return traverse(u, v), traverse(v, u)


# --- EXPERIMENT ---
def run_synthetic_experiment():
    filename = "data/synthetic_data.fasta"
    if not os.path.exists(filename):
        print("❌ synthetic_data.fasta not found. Run the generator script first!")
        return

    tensor_seqs, L = load_data_from_fasta(filename)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("results", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    all_nll, all_elbo, all_kl_rho, all_kl_b = [], [], [], []
    final_rho_samples, final_b_samples = [], []

    print("\n--- Starting Synthetic Experiment ---")
    tree = TreeManager(tensor_seqs)
    physics = PhysicsEngine().to(device)
    vi_net = VariationalInferenceNet(L, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(vi_net.parameters(), lr=0.005)

    for i, taxon_name in enumerate(tree.remaining_taxa):
        new_leaf_seq = tensor_seqs[taxon_name]
        candidates = tree.get_candidate_edges()

        batch_u, batch_v, batch_l = [], [], []
        for u, v, l in candidates:
            c_u, c_v = get_clvs_for_edge(u, v, physics)
            batch_u.append(c_u);
            batch_v.append(c_v);
            batch_l.append(l)

        t_u = torch.cat(batch_u, 0)
        t_v = torch.cat(batch_v, 0)
        t_l = torch.stack(batch_l).to(device)

        for epoch in range(100):
            optimizer.zero_grad()
            rho, b, (mu, sig), (alpha, beta) = vi_net(t_u, t_v)
            log_lik = physics.compute_edge_likelihood(t_u, t_v, new_leaf_seq, rho, b, t_l)

            rho_safe = torch.clamp(rho, 1e-6, 1.0 - 1e-6)
            b_safe = torch.clamp(b, min=1e-6)

            # Beta(2,2) Prior for Rho
            z = torch.logit(rho_safe)
            log_abs_J = torch.log(rho_safe * (1 - rho_safe))
            log_q_z = -0.5 * np.log(2 * np.pi) - torch.log(sig) - 0.5 * ((z - mu) / sig) ** 2
            kl_rho = (log_q_z - log_abs_J) - torch.distributions.Beta(2.0, 2.0).log_prob(rho_safe)

            # Gamma(2,20) Prior for Branch (Mean 0.1)
            dist_q_b = torch.distributions.Gamma(alpha, beta)
            dist_p_b = torch.distributions.Gamma(2.0, 20.0)  # Matches generator mean 0.1
            kl_b = dist_q_b.log_prob(b_safe) - dist_p_b.log_prob(b_safe)

            total_kl = (kl_rho + kl_b) / L
            elbo = torch.logsumexp(log_lik - total_kl, dim=0)
            loss = -elbo

            if torch.isnan(loss): continue
            loss.backward()
            optimizer.step()

            all_nll.append(-torch.mean(log_lik).item())
            all_elbo.append(elbo.item())
            all_kl_rho.append(torch.mean(kl_rho).item())
            all_kl_b.append(torch.mean(kl_b).item())

            if i == len(tree.remaining_taxa) - 1 and epoch == 99:
                with torch.no_grad():
                    final_rho_samples = rho.cpu().numpy().flatten()
                    final_b_samples = b.cpu().numpy().flatten()

        # Sampling Step
        with torch.no_grad():
            rho, b, _, _ = vi_net(t_u, t_v)
            log_lik = physics.compute_edge_likelihood(t_u, t_v, new_leaf_seq, rho, b, t_l)
            probs = F.softmax(log_lik * L, dim=0)
            idx = torch.multinomial(probs, 1).item()
            best_u, best_v, _ = candidates[idx]
            tree.apply_insertion(best_u, best_v, new_leaf_seq, rho[idx], b[idx], taxon_name)

    # --- PLOTTING ---
    print("Generating Plots...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('LAIPI Synthetic Data Experiment', fontsize=16)

    axes[0, 0].plot(all_nll, color='orange');
    axes[0, 0].set_title('Negative Log-Likelihood');
    axes[0, 0].set_xlabel('Steps')
    axes[0, 1].plot(all_elbo, color='blue');
    axes[0, 1].set_title('ELBO');
    axes[0, 1].set_xlabel('Steps')
    axes[1, 0].plot(all_kl_rho, label='Rho', alpha=0.7);
    axes[1, 0].plot(all_kl_b, label='Branch', alpha=0.7)
    axes[1, 0].set_title('KL Divergence');
    axes[1, 0].legend()

    sns.kdeplot(final_rho_samples, ax=axes[1, 1], fill=True, color='green', label=r'Rho $\rho$')
    ax2 = axes[1, 1].twiny()
    sns.kdeplot(final_b_samples, ax=ax2, fill=True, color='purple', label=r'Branch $b$')
    axes[1, 1].set_title('Final Parameter Distributions')

    plot_path = os.path.join(output_dir, "synthetic_metrics.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"✅ Plot saved to {plot_path}")


if __name__ == "__main__":
    run_synthetic_experiment()