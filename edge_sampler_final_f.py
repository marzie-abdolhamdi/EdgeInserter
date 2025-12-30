import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime
# Ensure edge_lengths_ml.py is in the same directory
from edge_lengths_ml import estimate_3taxon_branches

# --- 1. CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")


# --- 2. PHYSICS ENGINE (JC69 - Differentiable) ---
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

        # Mean Log-Likelihood (per site) for stability
        log_likelihood_per_site = torch.mean(torch.log(site_probs + 1e-10), dim=1)
        return log_likelihood_per_site


# --- 3. NEURAL NETWORK ---
class VariationalInferenceNet(nn.Module):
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

        # Smart Initialization
        nn.init.constant_(self.rho_mu.bias, 0.0)
        nn.init.normal_(self.rho_mu.weight, std=0.001)
        nn.init.constant_(self.branch_alpha.bias, 2.0)
        nn.init.constant_(self.branch_beta.bias, 3.5)
        nn.init.normal_(self.branch_alpha.weight, std=0.001)
        nn.init.normal_(self.branch_beta.weight, std=0.001)

    def forward(self, clv_u, clv_v):
        batch_size = clv_u.shape[0]
        flat_u = clv_u.view(batch_size, -1)
        flat_v = clv_v.view(batch_size, -1)
        x = torch.cat([flat_u, flat_v], dim=1)
        features = self.encoder(x)

        # Rho (LogitNormal)
        raw_mu = torch.clamp(self.rho_mu(features), -10, 10)
        raw_sigma = torch.clamp(self.rho_sigma(features), -10, 10)
        sigma_rho = F.softplus(raw_sigma) + 1e-5
        epsilon = torch.randn_like(raw_mu)
        rho = torch.sigmoid(raw_mu + sigma_rho * epsilon)

        # Branch (Gamma)
        feat_rho = torch.cat([features, rho], dim=1)
        raw_alpha = torch.clamp(self.branch_alpha(feat_rho), -10, 10)
        raw_beta = torch.clamp(self.branch_beta(feat_rho), -10, 10)
        alpha = F.softplus(raw_alpha) + 1.0
        beta = F.softplus(raw_beta) + 1.0
        q_b = torch.distributions.Gamma(alpha, beta)
        b = q_b.rsample()

        return (rho.squeeze(-1), b.squeeze(-1),
                (raw_mu.squeeze(-1), sigma_rho.squeeze(-1)),
                (alpha.squeeze(-1), beta.squeeze(-1)))


# --- 4. TREE MANAGER (With Names) ---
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

        # --- NEW: Estimate lengths ---
        l1, l2, l3 = estimate_3taxon_branches(sequences, keys[:3])
        initial_lengths = [l1, l2, l3]

        # Pass the calculated lengths to the init function
        self.init_star_tree(sequences, keys[:3], initial_lengths)
        self.remaining_taxa = keys[3:]

    def get_new_id(self):
        self.next_id += 1
        return self.next_id - 1

    # --- UPDATED DEFINITION: Now accepts 'lengths' ---
    def init_star_tree(self, all_seqs, taxa_keys, lengths):
        root = Node(self.get_new_id())
        self.nodes[root.id] = root

        for i, k in enumerate(taxa_keys):
            leaf = Node(self.get_new_id(), is_leaf=True, sequence=all_seqs[k], name=k)
            self.nodes[leaf.id] = leaf

            # Use the specific estimated length for this leaf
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
        old_len = 0.1
        for i, (n, l) in enumerate(u_node.edges):
            if n.id == v_node.id:
                old_len = l
                u_node.edges.pop(i)
                break
        for i, (n, l) in enumerate(v_node.edges):
            if n.id == u_node.id:
                v_node.edges.pop(i)
                break
        w = Node(self.get_new_id())
        self.nodes[w.id] = w
        new_leaf = Node(self.get_new_id(), is_leaf=True, sequence=new_leaf_seq, name=taxon_name)
        self.nodes[new_leaf.id] = new_leaf

        len_u = (rho * old_len).detach().clone()
        len_v = ((1 - rho) * old_len).detach().clone()
        len_b = b.detach().clone()

        u_node.edges.append([w, len_u])
        w.edges.append([u_node, len_u])
        v_node.edges.append([w, len_v])
        w.edges.append([v_node, len_v])
        w.edges.append([new_leaf, len_b])
        new_leaf.edges.append([w, len_b])

    def export_newick(self, filename="final_tree.nwk"):
        root = self.nodes[0]

        def build_string(node, parent_id):
            if node.is_leaf: return node.name if node.name else f"Taxon_{node.id}"
            children_strs = []
            for neighbor, length_tensor in node.edges:
                if neighbor.id != parent_id:
                    child_str = build_string(neighbor, node.id)
                    dist = length_tensor.item()
                    children_strs.append(f"{child_str}:{dist:.4f}")
            if not children_strs: return f"Node_{node.id}"
            return "(" + ",".join(children_strs) + ")"

        newick_str = build_string(root, -1) + ";"
        if filename:
            with open(filename, "w") as f: f.write(newick_str)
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
                raw_seqs[name] = ""  # Initialize empty string
            elif name:
                raw_seqs[name] += line.strip().upper()  # Accumulate lines

    lengths = [len(s) for s in raw_seqs.values()]
    if not lengths: raise ValueError("File is empty.")
    if len(set(lengths)) != 1: raise ValueError("Sequences not aligned.")
    L = lengths[0]
    print(f"Loaded {len(raw_seqs)} sequences (L={L})")

    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    tensor_seqs = {}
    for name, seq in raw_seqs.items():
        t = torch.zeros(L, 4)
        for i, char in enumerate(seq):
            if char in mapping:
                t[i, mapping[char]] = 1.0
            else:
                t[i, :] = 0.25
        tensor_seqs[name] = t.to(device)
    return tensor_seqs, L


# --- 6. HELPER ---
def get_clvs_for_edge(u, v, physics):
    def traverse(node, parent_node):
        if node.is_leaf: return node.sequence.unsqueeze(0)
        total_clv = None
        for neighbor, length in node.edges:
            if neighbor.id == parent_node.id: continue
            incoming = traverse(neighbor, node)
            P = physics.jc69_matrix(length.view(1))
            msg = torch.einsum('bsi,bij->bsj', incoming, P)
            if total_clv is None:
                total_clv = msg
            else:
                total_clv = total_clv * msg
        return total_clv if total_clv is not None else torch.ones(1, u.sequence.shape[0], 4).to(device)

    return traverse(u, v), traverse(v, u)


# --- 7. MLL ESTIMATION (NEW FUNCTION) ---

def estimate_final_mll(vi_net, physics, tensor_seqs, L, num_samples=100):
    print(f"\n--- Estimating Marginal Likelihood (K={num_samples}) ---")

    log_weights = []
    generated_trees = []  # <--- NEW: List to store the trees

    with torch.no_grad():
        for k in range(num_samples):
            # 1. Reset tree for a fresh sample
            temp_tree = TreeManager(tensor_seqs)

            total_log_lik = 0.0
            total_log_prior = 0.0
            total_log_q = 0.0

            # 2. Sequential Insertion Loop
            for i, taxon_name in enumerate(temp_tree.remaining_taxa):
                new_leaf_seq = tensor_seqs[taxon_name]
                candidates = temp_tree.get_candidate_edges()

                # Prepare Batch
                batch_u, batch_v, batch_l = [], [], []
                for u, v, l in candidates:
                    c_u, c_v = get_clvs_for_edge(u, v, physics)
                    batch_u.append(c_u);
                    batch_v.append(c_v);
                    batch_l.append(l)

                t_u = torch.cat(batch_u, 0)
                t_v = torch.cat(batch_v, 0)
                t_l = torch.stack(batch_l).to(device)

                # Forward Pass
                rho, b, (mu, sig), (alpha, beta) = vi_net(t_u, t_v)

                # 3. SAMPLE
                edge_log_lik = physics.compute_edge_likelihood(t_u, t_v, new_leaf_seq, rho, b, t_l)
                logits = edge_log_lik * L
                probs = F.softmax(logits, dim=0)
                idx = torch.multinomial(probs, 1).item()

                # 4. Accumulate Terms
                # (Same logic as before...)
                total_log_lik += edge_log_lik[idx].item() * L

                chosen_rho = torch.clamp(rho[idx], 1e-6, 1 - 1e-6)
                chosen_b = torch.clamp(b[idx], min=1e-6)
                log_p_rho = torch.distributions.Beta(2.0, 2.0).log_prob(chosen_rho)
                log_p_b = torch.distributions.Gamma(2.0, 20.0).log_prob(chosen_b)
                log_p_edge = -np.log(len(candidates))
                total_log_prior += (log_p_rho + log_p_b + log_p_edge).item()

                z = torch.logit(chosen_rho)
                log_abs_J = torch.log(chosen_rho * (1 - chosen_rho))
                log_q_z = -0.5 * np.log(2 * np.pi) - torch.log(sig[idx]) - 0.5 * ((z - mu[idx]) / sig[idx]) ** 2
                log_q_rho = log_q_z - log_abs_J
                log_q_b = torch.distributions.Gamma(alpha[idx], beta[idx]).log_prob(chosen_b)
                log_q_edge = torch.log(probs[idx] + 1e-10)

                total_log_q += (log_q_rho + log_q_b + log_q_edge).item()

                # Update Tree
                best_u, best_v, _ = candidates[idx]
                temp_tree.apply_insertion(best_u, best_v, new_leaf_seq, chosen_rho, chosen_b, taxon_name)

            # --- NEW: Save this sample tree ---
            nwk = temp_tree.export_newick(filename=None).strip()
            generated_trees.append(nwk)

            # Calculate Weight
            weight = total_log_lik + total_log_prior - total_log_q
            log_weights.append(weight)

            if (k + 1) % 10 == 0: print(f"Sample {k + 1}/{num_samples}...")

    # LogSumExp
    log_weights_tensor = torch.tensor(log_weights)
    mll_estimate = torch.logsumexp(log_weights_tensor, dim=0) - np.log(num_samples)

    print(f"\nFinal MLL Estimate (IS, K={num_samples}): {mll_estimate.item():.4f}")

    # Return BOTH the score and the trees
    return mll_estimate.item(), generated_trees


# --- 8. DIAGNOSTICS PLOT ---
def plot_diagnostics(rho_history, b_history, edge_probs_history, taxon_name, output_dir):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    axs[0].plot(rho_history, label='Avg Rho')
    axs[0].plot(b_history, label='Avg Branch (b)')
    axs[0].set_title(f"Parameter Convergence: {taxon_name}")
    axs[0].legend()

    final_probs = edge_probs_history[-1]
    axs[1].bar(range(len(final_probs)), final_probs)
    axs[1].set_title("Final Edge Probabilities (Sharpened)")

    max_probs = [np.max(p) for p in edge_probs_history]
    axs[2].plot(max_probs, color='green')
    axs[2].set_title("Confidence Evolution")

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"diagnostics_{taxon_name}.png")
    plt.savefig(save_path)
    plt.close()


# --- 9. SAMPLING EXPERIMENT ---
# UPDATED ARGUMENTS: Added num_taxa_to_use
def run_sampling_experiment(num_samples=50, num_epochs=200, num_taxa_to_use=None):
    filename = "data/synthetic_data.fasta"
    if os.path.exists(filename):
        tensor_seqs, L = load_data_from_fasta(filename)
    else:
        print("Using Dummy Data")
        return

    # --- NEW: LIMIT NUMBER OF TAXA ---
    if num_taxa_to_use is not None:
        if num_taxa_to_use < 3:
            raise ValueError("Minimum 3 taxa required.")

        # Slice dictionary to keep only the first N taxa
        keys = list(tensor_seqs.keys())
        keys_to_keep = keys[:num_taxa_to_use]
        tensor_seqs = {k: tensor_seqs[k] for k in keys_to_keep}
        print(f"⚠️ LIMITING DATA: Using only the first {num_taxa_to_use} taxa.")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("results", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    print(f"📂 Output directory: {output_dir}")

    # --- TRACKING METRICS ---
    global_metrics = {
        'nll': [], 'elbo': [], 'kl_rho': [], 'kl_b': []
    }
    insertion_confidence = []
    insertion_steps = []

    final_rho_samples = []
    final_b_samples = []
    all_trees_newick = []

    print(f"\n=== Training Model ({num_epochs} epochs) ===")
    tree = TreeManager(tensor_seqs)
    physics = PhysicsEngine().to(device)
    vi_net = VariationalInferenceNet(L, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(vi_net.parameters(), lr=0.005)

    for i, taxon_name in enumerate(tree.remaining_taxa):
        print(f"Insertion {i + 1}/{len(tree.remaining_taxa)}: {taxon_name}")
        new_leaf_seq = tensor_seqs[taxon_name]
        candidates = tree.get_candidate_edges()

        batch_clv_u, batch_clv_v, batch_lens = [], [], []
        for u, v, length in candidates:
            c_u, c_v = get_clvs_for_edge(u, v, physics)
            batch_clv_u.append(c_u);
            batch_clv_v.append(c_v);
            batch_lens.append(length)

        t_clv_u = torch.cat(batch_clv_u, dim=0)
        t_clv_v = torch.cat(batch_clv_v, dim=0)
        t_lens = torch.stack(batch_lens).to(device)

        # Training Loop
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            rho, b, (mu, sig), (alpha, beta) = vi_net(t_clv_u, t_clv_v)
            log_lik_mean = physics.compute_edge_likelihood(t_clv_u, t_clv_v, new_leaf_seq, rho, b, t_lens)

            rho_safe = torch.clamp(rho, 1e-6, 1.0 - 1e-6)
            b_safe = torch.clamp(b, min=1e-6)

            z = torch.logit(rho_safe)
            log_abs_J = torch.log(rho_safe * (1 - rho_safe))
            log_q_z = -0.5 * np.log(2 * np.pi) - torch.log(sig) - 0.5 * ((z - mu) / sig) ** 2
            log_q_rho = log_q_z - log_abs_J
            log_p_rho = torch.distributions.Beta(2.0, 2.0).log_prob(rho_safe)
            kl_rho = log_q_rho - log_p_rho

            dist_q_b = torch.distributions.Gamma(alpha, beta)
            dist_p_b = torch.distributions.Gamma(2.0, 20.0)
            kl_b = dist_q_b.log_prob(b_safe) - dist_p_b.log_prob(b_safe)

            total_kl = (kl_rho + kl_b) / L
            loss = -torch.logsumexp(log_lik_mean - total_kl, dim=0)

            if torch.isnan(loss): continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vi_net.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                global_metrics['nll'].append(-torch.mean(log_lik_mean).item())
                global_metrics['elbo'].append(-loss.item())
                global_metrics['kl_rho'].append(torch.mean(kl_rho).item())
                global_metrics['kl_b'].append(torch.mean(kl_b).item())

                if i == len(tree.remaining_taxa) - 1 and epoch == num_epochs - 1:
                    final_rho_samples = rho.cpu().numpy().flatten()
                    final_b_samples = b.cpu().numpy().flatten()

        # --- SAMPLING & CONFIDENCE TRACKING ---
        with torch.no_grad():
            rho, b, _, _ = vi_net(t_clv_u, t_clv_v)
            log_lik = physics.compute_edge_likelihood(t_clv_u, t_clv_v, new_leaf_seq, rho, b, t_lens)
            probs = F.softmax(log_lik * L, dim=0)  # Probabilities of all edges

            idx = torch.multinomial(probs, 1).item()

            # Record the probability of the edge we actually picked
            chosen_prob = probs[idx].item()
            insertion_confidence.append(chosen_prob)
            insertion_steps.append(taxon_name)

            best_u, best_v, _ = candidates[idx]
            tree.apply_insertion(best_u, best_v, new_leaf_seq, rho[idx], b[idx], taxon_name)

    # === PLOTTING THE DASHBOARD ===
    import seaborn as sns
    from scipy.stats import beta as scipy_beta
    from scipy.stats import gamma as scipy_gamma

    print("Generating Experiment Dashboard...")
    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(3, 2)

    # 1. NLL
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(global_metrics['nll'], color='orange')
    ax1.set_title('Negative Log-Likelihood History')

    # 2. ELBO
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(global_metrics['elbo'], color='blue')
    ax2.set_title('ELBO History')

    # 3. KL Divergence
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(global_metrics['kl_rho'], label='KL(Rho)', alpha=0.7)
    ax3.plot(global_metrics['kl_b'], label='KL(Branch)', alpha=0.7)
    ax3.set_title('KL Divergence')
    ax3.legend()

    # 4. Parameter Distributions vs. PRIOR
    ax4 = fig.add_subplot(gs[1, 1])
    if len(final_rho_samples) > 0:
        # A. Plot Learned Rho (Green)
        sns.kdeplot(final_rho_samples, ax=ax4, fill=True, color='green', label='Learned Rho', alpha=0.3)

        # B. Plot Prior Rho (Dashed Green) - Beta(2,2)
        x = np.linspace(0, 1, 100)
        y_prior_rho = scipy_beta.pdf(x, 2.0, 2.0)
        ax4.plot(x, y_prior_rho, color='darkgreen', linestyle='--', label='Prior Rho (Beta 2,2)')

        # C. Plot Learned Branch (Purple)
        ax4_twin = ax4.twiny()
        sns.kdeplot(final_b_samples, ax=ax4_twin, fill=True, color='purple', label='Learned Branch', alpha=0.3)

        # D. Plot Prior Branch (Dashed Purple) - Gamma(2, 20)
        # Note: Gamma(2, 20) means alpha=2, beta=20 -> scale=1/20=0.05
        x_b = np.linspace(0, 0.5, 100)
        y_prior_b = scipy_gamma.pdf(x_b, a=2.0, scale=1 / 20.0)
        ax4_twin.plot(x_b, y_prior_b, color='indigo', linestyle='--', label='Prior Branch (Gamma 2,20)')

        ax4.set_title('Learned Posterior vs. Prior Assumptions')

        # Combine legends
        lines, labels = ax4.get_legend_handles_labels()
        lines2, labels2 = ax4_twin.get_legend_handles_labels()
        ax4.legend(lines + lines2, labels + labels2, loc='upper right')

    # 5. INSERTION CONFIDENCE
    ax5 = fig.add_subplot(gs[2, :])
    ax5.bar(insertion_steps, insertion_confidence, color='teal', alpha=0.7)
    ax5.set_ylim(0, 1.05)
    ax5.set_ylabel('Probability')
    ax5.set_title('Insertion Confidence per Step')
    for j, v in enumerate(insertion_confidence):
        ax5.text(j, v + 0.02, f"{v:.2f}", ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "experiment_dashboard.png"))
    print(f"✅ Dashboard saved to {output_dir}/experiment_dashboard.png")

    # === ESTIMATION & SAVING ===
    mll, estimation_trees = estimate_final_mll(vi_net, physics, tensor_seqs, L, num_samples=num_samples)

    training_nwk = tree.export_newick("temp.nwk").strip()
    all_trees_newick.append(f"tree training_sample = {training_nwk}")
    for i, nwk in enumerate(estimation_trees):
        all_trees_newick.append(f"tree sample_{i + 1} = {nwk}")

    with open(os.path.join(output_dir, "laipi_posterior_samples.nexus"), "w") as f:
        f.write("#NEXUS\nBEGIN TREES;\n")
        for line in all_trees_newick: f.write(line + "\n")
        f.write("END;\n")


if __name__ == "__main__":
    # EXAMPLE: Run with only the first 10 taxa from the file
    run_sampling_experiment(num_samples=100, num_epochs=400, num_taxa_to_use=4)