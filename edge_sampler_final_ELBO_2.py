import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta as scipy_beta
from scipy.stats import gamma as scipy_gamma
from datetime import datetime
from edge_lengths_ml import estimate_3taxon_branches
import matplotlib
matplotlib.use("Agg")

# --- 1. CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")


# --- 2. PHYSICS ENGINE ---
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
        P_u = self.jc69_matrix(t_u)
        P_v = self.jc69_matrix(t_v)
        P_b = self.jc69_matrix(b)

        msg_u = torch.einsum('bsi,bij->bsj', clv_u, P_u)
        msg_v = torch.einsum('bsi,bij->bsj', clv_v, P_v)
        leaf_expanded = leaf_seq.unsqueeze(0).expand(batch_size, -1, -1)
        msg_b = torch.einsum('bsi,bij->bsj', leaf_expanded, P_b)

        combined = msg_u * msg_v * msg_b
        site_probs = torch.sum(combined, dim=2)
        log_likelihood_per_site = torch.mean(torch.log(site_probs + 1e-10), dim=1)
        return log_likelihood_per_site


# --- 3. NEURAL NETWORK ---
class VariationalInferenceNet(nn.Module):
    """
    Change 1:
      - Add `sample` flag.
      - During training (sample=False): use deterministic means (no epsilon noise, no Gamma sampling).
      - During inference/sampling (sample=True): keep your stochastic reparameterized sampling.
    """
    def __init__(self, seq_len, hidden_dim=64):
        super().__init__()
        input_dim = 2 * 4 * seq_len
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.rho_mu = nn.Linear(hidden_dim, 1)
        self.rho_sigma = nn.Linear(hidden_dim, 1)
        self.branch_alpha = nn.Linear(hidden_dim + 1, 1)
        self.branch_beta = nn.Linear(hidden_dim + 1, 1)

        nn.init.constant_(self.rho_mu.bias, 0.0)
        nn.init.normal_(self.rho_mu.weight, std=0.001)
        nn.init.constant_(self.branch_alpha.bias, 2.0)
        nn.init.constant_(self.branch_beta.bias, 3.5)
        nn.init.normal_(self.branch_alpha.weight, std=0.001)
        nn.init.normal_(self.branch_beta.weight, std=0.001)

    def forward(self, clv_u, clv_v, sample: bool = True):
        batch_size = clv_u.shape[0]
        flat_u = clv_u.view(batch_size, -1)
        flat_v = clv_v.view(batch_size, -1)
        x = torch.cat([flat_u, flat_v], dim=1)
        features = self.encoder(x)

        # Rho (LogitNormal params)
        raw_mu = torch.clamp(self.rho_mu(features), -10, 10)       # [E,1]
        raw_sigma = torch.clamp(self.rho_sigma(features), -10, 10) # [E,1]
        sigma_rho = F.softplus(raw_sigma) + 1e-5                   # [E,1]

        if sample:
            eps = torch.randn_like(raw_mu)
            rho = torch.sigmoid(raw_mu + sigma_rho * eps)          # sample rho
        else:
            rho = torch.sigmoid(raw_mu)                            # deterministic mean-ish

        # Branch (Gamma params)
        feat_rho = torch.cat([features, rho], dim=1)
        raw_alpha = torch.clamp(self.branch_alpha(feat_rho), -10, 10)
        raw_beta  = torch.clamp(self.branch_beta(feat_rho),  -10, 10)
        alpha = F.softplus(raw_alpha) + 1.0
        beta  = F.softplus(raw_beta)  + 1.0

        if sample:
            q_b = torch.distributions.Gamma(alpha, beta)
            b = q_b.rsample()
        else:
            # Gamma mean = alpha / beta
            b = alpha / beta

        return (rho.squeeze(-1), b.squeeze(-1),
                (raw_mu.squeeze(-1), sigma_rho.squeeze(-1)),
                (alpha.squeeze(-1), beta.squeeze(-1)))


# --- 4. TREE MANAGER ---
class Node:
    def __init__(self, id, is_leaf=False, sequence=None, name=None):
        self.id = id
        self.is_leaf = is_leaf
        self.sequence = sequence
        self.name = name
        self.edges = []


class TreeManager:
    def __init__(self, sequences):
        self.nodes = {}
        self.next_id = 0
        keys = list(sequences.keys())

        l1, l2, l3 = estimate_3taxon_branches(sequences, keys[:3])
        initial_lengths = [l1, l2, l3]

        self.init_star_tree(sequences, keys[:3], initial_lengths)
        self.remaining_taxa = keys[3:]

    def get_new_id(self):
        self.next_id += 1
        return self.next_id - 1

    def init_star_tree(self, all_seqs, taxa_keys, lengths):
        root = Node(self.get_new_id())
        self.nodes[root.id] = root

        for i, k in enumerate(taxa_keys):
            leaf = Node(self.get_new_id(), is_leaf=True, sequence=all_seqs[k], name=k)
            self.nodes[leaf.id] = leaf
            l_val = torch.tensor(lengths[i], device=device, dtype=torch.float32)
            root.edges.append([leaf, l_val])
            leaf.edges.append([root, l_val])

    def get_candidate_edges(self):
        candidates = []
        seen = set()
        for u_id, node_u in self.nodes.items():
            for neighbor, length in node_u.edges:
                edge_key = tuple(sorted((u_id, neighbor.id)))
                if edge_key not in seen:
                    candidates.append((node_u, neighbor, length))
                    seen.add(edge_key)
        return candidates

    def apply_insertion(self, u_node, v_node, new_leaf_seq, rho, b, taxon_name):
        old_len = None
        for i, (n, l) in enumerate(u_node.edges):
            if n.id == v_node.id:
                old_len = l
                u_node.edges.pop(i)
                break
        for i, (n, l) in enumerate(v_node.edges):
            if n.id == u_node.id:
                v_node.edges.pop(i)
                break

        if old_len is None:
            raise RuntimeError(f"CRITICAL: Edge ({u_node.id}, {v_node.id}) not found during insertion!")

        w = Node(self.get_new_id())
        self.nodes[w.id] = w
        new_leaf = Node(self.get_new_id(), is_leaf=True, sequence=new_leaf_seq, name=taxon_name)
        self.nodes[new_leaf.id] = new_leaf

        len_u = (rho * old_len).clone()
        len_v = ((1 - rho) * old_len).clone()
        len_b = b.clone()

        u_node.edges.append([w, len_u])
        w.edges.append([u_node, len_u])
        v_node.edges.append([w, len_v])
        w.edges.append([v_node, len_v])
        w.edges.append([new_leaf, len_b])
        new_leaf.edges.append([w, len_b])

    def export_newick(self, filename="final_tree.nwk"):
        root = self.nodes[0]

        def build_string(node, parent_id):
            if node.is_leaf:
                return node.name if node.name else f"Taxon_{node.id}"
            children_strs = []
            for neighbor, length_tensor in node.edges:
                if neighbor.id != parent_id:
                    child_str = build_string(neighbor, node.id)
                    dist = length_tensor.item()
                    children_strs.append(f"{child_str}:{dist:.4f}")
            if not children_strs:
                return f"Node_{node.id}"
            return "(" + ",".join(children_strs) + ")"

        newick_str = build_string(root, -1) + ";"
        if filename:
            with open(filename, "w") as f:
                f.write(newick_str)
        return newick_str


# --- 5. DATA LOADER ---
def load_data_from_fasta(filename):
    print(f"Loading data from {filename}...")
    raw_seqs = {}
    with open(filename, 'r') as f:
        name = None
        for line in f:
            if line.startswith(">"):
                name = line.strip()[1:]
                raw_seqs[name] = ""
            elif name:
                raw_seqs[name] += line.strip().upper()

    lengths = [len(s) for s in raw_seqs.values()]
    if not lengths:
        raise ValueError("File is empty.")
    if len(set(lengths)) != 1:
        raise ValueError("Sequences not aligned.")
    L = lengths[0]
    print(f"Loaded {len(raw_seqs)} sequences (L={L})")

    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    tensor_seqs = {}
    for name, seq in raw_seqs.items():
        t = torch.zeros(L, 4, device=device)
        for i, char in enumerate(seq):
            if char in mapping:
                t[i, mapping[char]] = 1.0
            else:
                t[i, :] = 0.25
        tensor_seqs[name] = t
    return tensor_seqs, L


# --- 6. HELPER ---
def get_clvs_for_edge(u, v, physics):
    def find_seq_len(start_node):
        stack = [start_node]
        seen = set()
        while stack:
            n = stack.pop()
            if n.id in seen:
                continue
            seen.add(n.id)
            if n.is_leaf and n.sequence is not None:
                return n.sequence.shape[0]
            for nb, _ in n.edges:
                stack.append(nb)
        raise RuntimeError("Could not find a leaf node to infer sequence length.")

    seq_len = find_seq_len(u)

    def traverse(node, parent_id, visited):
        if node.id in visited:
            return torch.ones(1, seq_len, 4, device=device)
        visited.add(node.id)

        if node.is_leaf:
            return node.sequence.unsqueeze(0)

        total_clv = None
        for neighbor, length in node.edges:
            if neighbor.id == parent_id:
                continue
            incoming = traverse(neighbor, node.id, visited)
            P = physics.jc69_matrix(length.view(1))
            msg = torch.einsum('bsi,bij->bsj', incoming, P)
            total_clv = msg if total_clv is None else (total_clv * msg)

        if total_clv is None:
            total_clv = torch.ones(1, seq_len, 4, device=device)
        return total_clv

    return traverse(u, v.id, set()), traverse(v, u.id, set())


# --- 7. MLL ESTIMATION ---
def estimate_final_mll(vi_net, physics, tensor_seqs, L, num_samples=100):
    """
    Kept stochastic (sample=True) for posterior sampling / IS estimate.
    """
    print(f"\n--- Estimating Marginal Likelihood (K={num_samples}) ---")
    log_weights = []
    generated_trees = []

    beta_prior = torch.distributions.Beta(2.0, 2.0)
    gamma_prior = torch.distributions.Gamma(2.0, 20.0)

    vi_net.eval()
    with torch.no_grad():
        for k in range(num_samples):
            temp_tree = TreeManager(tensor_seqs)
            total_log_lik = 0.0
            total_log_prior = 0.0
            total_log_q = 0.0

            for i, taxon_name in enumerate(temp_tree.remaining_taxa):
                new_leaf_seq = tensor_seqs[taxon_name]
                candidates = temp_tree.get_candidate_edges()

                batch_u, batch_v, batch_l = [], [], []
                for u, v, l in candidates:
                    c_u, c_v = get_clvs_for_edge(u, v, physics)
                    batch_u.append(c_u)
                    batch_v.append(c_v)
                    batch_l.append(l)

                t_u = torch.cat(batch_u, 0)
                t_v = torch.cat(batch_v, 0)
                t_l = torch.stack(batch_l).to(device)

                rho, b, (mu, sig), (alpha, beta) = vi_net(t_u, t_v, sample=True)
                rho_safe = torch.clamp(rho, 1e-6, 1.0 - 1e-6)
                b_safe = torch.clamp(b, min=1e-6)

                edge_log_lik = physics.compute_edge_likelihood(t_u, t_v, new_leaf_seq, rho_safe, b_safe, t_l)

                z = torch.logit(rho_safe)
                log_abs_J = torch.log(rho_safe * (1 - rho_safe))
                log_q_z = -0.5 * np.log(2*np.pi) - torch.log(sig) - 0.5 * ((z - mu) / sig) ** 2
                log_q_rho = log_q_z - log_abs_J
                log_p_rho = beta_prior.log_prob(rho_safe)

                q_b = torch.distributions.Gamma(alpha, beta)
                log_q_b = q_b.log_prob(b_safe)
                log_p_b = gamma_prior.log_prob(b_safe)

                kl_rho = log_q_rho - log_p_rho
                kl_b = log_q_b - log_p_b
                score = (edge_log_lik * L) - (kl_rho + kl_b)

                probs = F.softmax(score, dim=0)
                idx = torch.multinomial(probs, 1).item()

                chosen_rho = rho_safe[idx]
                chosen_b = b_safe[idx]
                chosen_loglik = (edge_log_lik[idx] * L).item()

                log_p_edge = -np.log(len(candidates))
                total_log_lik += chosen_loglik
                total_log_prior += (log_p_edge + log_p_rho[idx].item() + log_p_b[idx].item())
                total_log_q += (torch.log(probs[idx] + 1e-10).item() + log_q_rho[idx].item() + log_q_b[idx].item())

                best_u, best_v, _ = candidates[idx]
                temp_tree.apply_insertion(best_u, best_v, new_leaf_seq, chosen_rho, chosen_b, taxon_name)

            nwk = temp_tree.export_newick(filename=None).strip()
            generated_trees.append(nwk)
            weight = total_log_lik + total_log_prior - total_log_q
            log_weights.append(weight)

            if (k + 1) % 10 == 0:
                print(f"Sample {k+1}/{num_samples}...")

    log_weights_tensor = torch.tensor(log_weights, device=device, dtype=torch.float32)
    mll_estimate = torch.logsumexp(log_weights_tensor, dim=0) - np.log(num_samples)
    print(f"\nFinal MLL Estimate (IS, K={num_samples}): {mll_estimate.item():.4f}")
    return mll_estimate.item(), generated_trees


# --- 8. PLOTTING ---
def plot_step_dashboard(step_i, taxon_name, metrics, rho_samples, b_samples, output_dir):
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(f'Insertion Step {step_i+1}: {taxon_name}', fontsize=16)
    gs = fig.add_gridspec(2, 2)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(metrics['nll'], color='orange')
    ax1.set_title('Negative Log-Likelihood')
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(metrics['elbo'], color='blue')
    ax2.set_title('Objective (Expected Score)')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(metrics['kl_rho'], label='KL(Rho)', alpha=0.7)
    ax3.plot(metrics['kl_b'], label='KL(Branch)', alpha=0.7)
    ax3.set_title('KL Divergence')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 1])
    if len(rho_samples) > 0:
        sns.kdeplot(rho_samples, ax=ax4, fill=True, color='green', label='Rho', alpha=0.3)
        x = np.linspace(0, 1, 200)
        y_prior_rho = scipy_beta.pdf(x, 2.0, 2.0)
        ax4.plot(x, y_prior_rho, color='darkgreen', linestyle='--', label='Prior Rho')

        ax4_twin = ax4.twiny()
        sns.kdeplot(b_samples, ax=ax4_twin, fill=True, color='purple', label='b', alpha=0.3)
        x_b = np.linspace(0, 0.5, 200)
        y_prior_b = scipy_gamma.pdf(x_b, a=2.0, scale=1/20.0)
        ax4_twin.plot(x_b, y_prior_b, color='indigo', linestyle='--', label='Prior b')

        ax4.set_title('Posterior Samples (Final Epoch)')
        lines, labels = ax4.get_legend_handles_labels()
        lines2, labels2 = ax4_twin.get_legend_handles_labels()
        ax4.legend(lines + lines2, labels + labels2, loc='upper right')

    plt.tight_layout()
    filename = os.path.join(output_dir, f"step_{step_i+1}_{taxon_name}.png")
    plt.savefig(filename)
    plt.close()
    print(f"   --> Plot saved: {filename}")


# --- 9. EXPERIMENT ---
def run_sampling_experiment(num_samples=50, num_epochs=200, num_taxa_to_use=None, kl_warmup_epochs=80):
    filename = "data/synthetic_data.fasta"
    if os.path.exists(filename):
        tensor_seqs, L = load_data_from_fasta(filename)
    else:
        print("Using Dummy Data")
        return

    if num_taxa_to_use is not None:
        if num_taxa_to_use < 3:
            raise ValueError("Minimum 3 taxa required.")
        keys = list(tensor_seqs.keys())
        keys_to_keep = keys[:num_taxa_to_use]
        tensor_seqs = {k: tensor_seqs[k] for k in keys_to_keep}
        print(f"⚠️ LIMITING DATA: Using only the first {num_taxa_to_use} taxa.")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("results", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    print(f"📂 Output directory: {output_dir}")

    insertion_confidence = []
    insertion_steps = []
    all_trees_newick = []

    print(f"\n=== Training Model ({num_epochs} epochs per step) ===")
    tree = TreeManager(tensor_seqs)
    physics = PhysicsEngine().to(device)
    vi_net = VariationalInferenceNet(L, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(vi_net.parameters(), lr=0.005)

    for step_i, taxon_name in enumerate(tree.remaining_taxa):
        print(f"Insertion {step_i+1}/{len(tree.remaining_taxa)}: {taxon_name}")
        new_leaf_seq = tensor_seqs[taxon_name]
        candidates = tree.get_candidate_edges()

        batch_clv_u, batch_clv_v, batch_lens = [], [], []
        for u, v, length in candidates:
            c_u, c_v = get_clvs_for_edge(u, v, physics)
            batch_clv_u.append(c_u)
            batch_clv_v.append(c_v)
            batch_lens.append(length)

        t_clv_u = torch.cat(batch_clv_u, dim=0)
        t_clv_v = torch.cat(batch_clv_v, dim=0)
        t_lens = torch.stack(batch_lens).to(device)

        step_metrics = {'nll': [], 'elbo': [], 'kl_rho': [], 'kl_b': []}
        step_rho_samples = []
        step_b_samples = []

        # -----------------------
        # Change 2 + 3:
        #   - deterministic training (sample=False)
        #   - KL warmup (annealing)
        #   - replace logsumexp by expected-score objective
        # -----------------------
        vi_net.train()
        for epoch in range(num_epochs):
            optimizer.zero_grad()

            beta_kl = min(1.0, (epoch + 1) / max(1, kl_warmup_epochs))

            rho_det, b_det, (mu, sig), (alpha, beta) = vi_net(t_clv_u, t_clv_v, sample=False)
            rho_safe = torch.clamp(rho_det, 1e-6, 1.0 - 1e-6)
            b_safe = torch.clamp(b_det, min=1e-6)

            log_lik_mean = physics.compute_edge_likelihood(t_clv_u, t_clv_v, new_leaf_seq, rho_safe, b_safe, t_lens)

            # log q(rho) for LogitNormal
            z = torch.logit(rho_safe)
            log_abs_J = torch.log(rho_safe * (1 - rho_safe))
            log_q_z = -0.5 * np.log(2 * np.pi) - torch.log(sig) - 0.5 * ((z - mu) / sig) ** 2
            log_q_rho = log_q_z - log_abs_J
            log_p_rho = torch.distributions.Beta(2.0, 2.0).log_prob(rho_safe)
            kl_rho = log_q_rho - log_p_rho

            # Gamma KL sample-based (at b_safe)
            dist_q_b = torch.distributions.Gamma(alpha, beta)
            dist_p_b = torch.distributions.Gamma(2.0, 20.0)
            kl_b = dist_q_b.log_prob(b_safe) - dist_p_b.log_prob(b_safe)

            score = (log_lik_mean * L) - beta_kl * (kl_rho + kl_b)

            # Expected score objective (stable)
            probs = F.softmax(score.detach(), dim=0)
            loss = -(probs * score).sum()

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(vi_net.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                step_metrics['nll'].append(-torch.mean(log_lik_mean).item())
                step_metrics['elbo'].append(-loss.item())
                step_metrics['kl_rho'].append(torch.mean(kl_rho).item())
                step_metrics['kl_b'].append(torch.mean(kl_b).item())

                # For plotting: capture *stochastic* samples at the last epoch
                if epoch == num_epochs - 1:
                    rho_s, b_s, *_ = vi_net(t_clv_u, t_clv_v, sample=True)
                    step_rho_samples = rho_s.detach().cpu().numpy().flatten()
                    step_b_samples = b_s.detach().cpu().numpy().flatten()

        plot_step_dashboard(step_i, taxon_name, step_metrics, step_rho_samples, step_b_samples, output_dir)

        # -----------------------
        # Insertion decision:
        # keep stochastic sampling, but score consistently
        # -----------------------
        vi_net.eval()
        with torch.no_grad():
            rho, b, (mu, sig), (alpha, beta) = vi_net(t_clv_u, t_clv_v, sample=True)
            rho_safe = torch.clamp(rho, 1e-6, 1.0 - 1e-6)
            b_safe = torch.clamp(b, min=1e-6)

            log_lik = physics.compute_edge_likelihood(t_clv_u, t_clv_v, new_leaf_seq, rho_safe, b_safe, t_lens)

            z = torch.logit(rho_safe)
            log_abs_J = torch.log(rho_safe * (1 - rho_safe))
            log_q_z = -0.5 * np.log(2*np.pi) - torch.log(sig) - 0.5 * ((z - mu) / sig) ** 2
            log_q_rho = log_q_z - log_abs_J
            log_p_rho = torch.distributions.Beta(2.0, 2.0).log_prob(rho_safe)
            kl_rho = log_q_rho - log_p_rho

            dist_q_b = torch.distributions.Gamma(alpha, beta)
            dist_p_b = torch.distributions.Gamma(2.0, 20.0)
            kl_b = dist_q_b.log_prob(b_safe) - dist_p_b.log_prob(b_safe)

            score = (log_lik * L) - (kl_rho + kl_b)
            probs = F.softmax(score, dim=0)

            idx = torch.multinomial(probs, 1).item()
            chosen_prob = probs[idx].item()
            insertion_confidence.append(chosen_prob)
            insertion_steps.append(taxon_name)

            best_u, best_v, _ = candidates[idx]
            tree.apply_insertion(best_u, best_v, new_leaf_seq, rho_safe[idx], b_safe[idx], taxon_name)

    # Summary bar plot
    plt.figure(figsize=(12, 6))
    plt.bar(insertion_steps, insertion_confidence, color='teal', alpha=0.7)
    plt.ylim(0, 1.05)
    plt.ylabel('Probability')
    plt.title('Insertion Confidence per Step')
    for j, v in enumerate(insertion_confidence):
        plt.text(j, v + 0.02, f"{v:.2f}", ha='center', fontsize=9)
    plt.savefig(os.path.join(output_dir, "final_confidence.png"))
    plt.close()

    # Posterior sampling / MLL estimate
    mll, estimation_trees = estimate_final_mll(vi_net, physics, tensor_seqs, L, num_samples=num_samples)

    training_nwk = tree.export_newick("temp.nwk").strip()
    all_trees_newick.append(f"tree training_sample = {training_nwk}")
    for i, nwk in enumerate(estimation_trees):
        all_trees_newick.append(f"tree sample_{i+1} = {nwk}")

    with open(os.path.join(output_dir, "laipi_posterior_samples.nexus"), "w") as f:
        f.write("#NEXUS\nBEGIN TREES;\n")
        for line in all_trees_newick:
            f.write(line + "\n")
        f.write("END;\n")


if __name__ == "__main__":
    run_sampling_experiment(num_samples=100, num_epochs=200, num_taxa_to_use=10, kl_warmup_epochs=80)