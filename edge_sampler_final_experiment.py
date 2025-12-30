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
        p_ii = 0.25 + 0.75 * decay
        p_ij = 0.25 - 0.25 * decay
        return p_ii * self.eye + p_ij * self.off_diag

    def compute_edge_likelihood(self, clv_u, clv_v, leaf_seq, rho, b, edge_len):
        batch_size, seq_len, _ = clv_u.shape
        t_u = rho * edge_len
        t_v = (1.0 - rho) * edge_len
        P_u, P_v, P_b = self.jc69_matrix(t_u), self.jc69_matrix(t_v), self.jc69_matrix(b)

        msg_u = torch.einsum('bsi,bij->bsj', clv_u, P_u)
        msg_v = torch.einsum('bsi,bij->bsj', clv_v, P_v)
        leaf_expanded = leaf_seq.unsqueeze(0).expand(batch_size, -1, -1)
        msg_b = torch.einsum('bsi,bij->bsj', leaf_expanded, P_b)

        combined = msg_u * msg_v * msg_b
        site_probs = torch.sum(combined, dim=2)
        # Mean log-likelihood per site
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
        # Softplus ensures sigma > 0
        sigma_rho = F.softplus(torch.clamp(self.rho_sigma(features), -10, 10)) + 1e-5

        # Sampling
        epsilon = torch.randn_like(raw_mu)
        z = raw_mu + sigma_rho * epsilon
        rho = torch.sigmoid(z)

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

    def export_newick(self):
        root = self.nodes[0]

        def build_string(node, parent_id):
            if node.is_leaf: return node.name if node.name else f"Taxon_{node.id}"
            children_strs = []
            for neighbor, length_tensor in node.edges:
                if neighbor.id != parent_id:
                    child_str = build_string(neighbor, node.id)
                    children_strs.append(f"{child_str}:{length_tensor.item():.4f}")
            if not children_strs: return f"Node_{node.id}"
            return "(" + ",".join(children_strs) + ")"

        return build_string(root, -1) + ";"


# --- LOADERS ---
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


# --- MAIN EXPERIMENT ---
def run_full_experiment(num_epochs=100, num_samples=1):
    # --- TOGGLE DATA HERE ---
    use_synthetic = True  # Set to False for Real DS1 data

    if use_synthetic:
        filename = "data/synthetic_data.fasta"
    else:
        filename = "data/DS1_addition_order.fasta"

    if not os.path.exists(filename):
        print(f"❌ File {filename} not found. Please check path or generate synthetic data.")
        return

    tensor_seqs, L = load_data_from_fasta(filename)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("results", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # Metrics containers
    metrics = {'nll': [], 'elbo': [], 'kl_rho': [], 'kl_b': []}
    step_metrics = {'nll': [], 'elbo': []}  # List of lists for per-step plotting

    final_rho_samples, final_b_samples = [], []

    print(f"\n--- Starting Experiment ({num_epochs} Epochs, {num_samples} Samples) ---")
    tree = TreeManager(tensor_seqs)
    physics = PhysicsEngine().to(device)
    vi_net = VariationalInferenceNet(L, hidden_dim=64).to(device)

    # NOTE: To reset optimizer per sample or not depends on design.
    # Assuming 'num_samples' means building *multiple trees* completely (like sampling posteriors),
    # then you should wrap the entire tree construction loop inside a sample loop.
    # However, your prompt implies plotting metrics over training.
    # If num_samples means "number of independent trees to build", let's loop it.

    all_trees = []

    # Outer loop for multiple samples
    for sample_idx in range(num_samples):
        print(f"\n=== Generating Tree Sample {sample_idx + 1}/{num_samples} ===")

        # Reset Tree & Optimizer for each independent sample to explore posterior
        tree = TreeManager(tensor_seqs)
        # Optionally re-init network weights here if you want training from scratch each time,
        # but typically VI trains ONCE and samples MANY times.
        # Based on your previous code logic (training while building),
        # let's assume you train freshly for each tree construction to see convergence.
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

            current_step_nll = []
            current_step_elbo = []

            for epoch in range(num_epochs):  # <--- USER DEFINED EPOCHS
                optimizer.zero_grad()
                rho, b, (raw_mu, sig), (alpha, beta) = vi_net(t_u, t_v)
                log_lik = physics.compute_edge_likelihood(t_u, t_v, new_leaf_seq, rho, b, t_l)

                rho_safe = torch.clamp(rho, 1e-6, 1.0 - 1e-6)
                b_safe = torch.clamp(b, min=1e-6)

                # KL Calculation (Numerically Stable)
                z = torch.logit(rho_safe)
                log_abs_J = torch.log(rho_safe * (1 - rho_safe))
                log_q_z = -0.5 * np.log(2 * np.pi) - torch.log(sig) - 0.5 * ((z - raw_mu) / sig) ** 2
                log_q_rho = log_q_z - log_abs_J

                # Beta(2,2) Prior
                dist_p_rho = torch.distributions.Beta(torch.tensor(2.0).to(device), torch.tensor(2.0).to(device))
                log_p_rho = dist_p_rho.log_prob(rho_safe)

                # Gamma(2,20) Prior
                dist_q_b = torch.distributions.Gamma(alpha, beta)
                dist_p_b = torch.distributions.Gamma(2.0, 20.0)
                log_p_b = dist_p_b.log_prob(b_safe)

                # Safe KL (relu prevents negative spikes)
                kl_rho = torch.relu(log_q_rho - log_p_rho)
                kl_b = torch.relu(dist_q_b.log_prob(b_safe) - log_p_b)

                total_kl = (kl_rho + kl_b) / L
                elbo = torch.logsumexp(log_lik - total_kl, dim=0)
                loss = -elbo

                if torch.isnan(loss): continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vi_net.parameters(), 1.0)
                optimizer.step()

                # Tracking (only for the first sample to keep plots clean)
                if sample_idx == 0:
                    nll_val = -torch.mean(log_lik).item()
                    elbo_val = elbo.item()

                    metrics['nll'].append(nll_val)
                    metrics['elbo'].append(elbo_val)
                    metrics['kl_rho'].append(torch.mean(kl_rho).item())
                    metrics['kl_b'].append(torch.mean(kl_b).item())

                    current_step_nll.append(nll_val)
                    current_step_elbo.append(elbo_val)

                    # Capture distribution at last step of last insertion
                    if i == len(tree.remaining_taxa) - 1 and epoch == num_epochs - 1:
                        with torch.no_grad():
                            final_rho_samples = rho.cpu().numpy().flatten()
                            final_b_samples = b.cpu().numpy().flatten()

            if sample_idx == 0:
                step_metrics['nll'].append(current_step_nll)
                step_metrics['elbo'].append(current_step_elbo)

            # Sampling
            with torch.no_grad():
                rho, b, _, _ = vi_net(t_u, t_v)
                log_lik = physics.compute_edge_likelihood(t_u, t_v, new_leaf_seq, rho, b, t_l)
                probs = F.softmax(log_lik * L, dim=0)  # Scaled softmax
                idx = torch.multinomial(probs, 1).item()
                best_u, best_v, _ = candidates[idx]
                chosen_rho = torch.clamp(rho[idx], 1e-6, 1.0 - 1e-6)
                chosen_b = torch.clamp(b[idx], min=1e-6)
                tree.apply_insertion(best_u, best_v, new_leaf_seq, chosen_rho, chosen_b, taxon_name)

        all_trees.append(tree.export_newick())

    # Save Nexus
    with open(os.path.join(output_dir, "laipi_samples.nexus"), "w") as f:
        f.write("#NEXUS\nBEGIN TREES;\n")
        for idx, t in enumerate(all_trees): f.write(f"tree sample_{idx + 1} = {t}\n")
        f.write("END;\n")

    # --- IMPROVED PLOTTING (Only for the first sample run) ---
    print("Generating Improved Plots...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f'LAIPI Experiment Results ({filename})\nEpochs: {num_epochs}, Samples: {num_samples}', fontsize=16)

    # 1. Global NLL
    axes[0, 0].plot(metrics['nll'], color='orange', linewidth=1)
    axes[0, 0].set_title('Global NLL History (First Sample)')
    axes[0, 0].set_xlabel('Total Epochs');
    axes[0, 0].set_ylabel('NLL')

    # 2. Per-Step Convergence (Overlay)
    for step_idx, step_data in enumerate(step_metrics['elbo']):
        norm_data = np.array(step_data) - step_data[0]
        axes[0, 1].plot(norm_data, alpha=0.5, label=f'Step {step_idx + 1}')
    axes[0, 1].set_title('Per-Insertion ELBO Convergence (Normalized)')
    axes[0, 1].set_xlabel(f'Epochs (0-{num_epochs})');
    axes[0, 1].set_ylabel('Change in ELBO')

    # 3. KL Divergence
    axes[1, 0].plot(metrics['kl_rho'], label='KL(Rho)', alpha=0.7)
    axes[1, 0].plot(metrics['kl_b'], label='KL(Branch)', alpha=0.7)
    axes[1, 0].set_title('KL Divergence (Regularization)')
    axes[1, 0].legend()

    # 4. Final Distributions
    if len(final_rho_samples) > 0:
        sns.kdeplot(final_rho_samples, ax=axes[1, 1], fill=True, color='green', label=r'Rho $\rho$')
        ax2 = axes[1, 1].twiny()
        sns.kdeplot(final_b_samples, ax=ax2, fill=True, color='purple', label=r'Branch $b$')
        axes[1, 1].set_title('Learned Parameter Distributions')
        axes[1, 1].legend(loc='upper left');
        ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "final_metrics.png"))
    print(f"✅ Plots saved to {output_dir}")


if __name__ == "__main__":
    # YOU CAN CHANGE THESE VALUES HERE
    run_full_experiment(num_epochs=200, num_samples=50)