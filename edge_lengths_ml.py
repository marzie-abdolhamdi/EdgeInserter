import torch
import numpy as np

def jc69_distance(seq1, seq2, eps=1e-6):
    """
    JC69 distance using only unambiguous one-hot sites.

    seq1, seq2: (L,4) one-hot, or torch tensors.
    Ambiguous sites (e.g. 0.25,0.25,0.25,0.25) are ignored.
    """
    if isinstance(seq1, torch.Tensor):
        seq1 = seq1.detach().cpu().numpy()
    if isinstance(seq2, torch.Tensor):
        seq2 = seq2.detach().cpu().numpy()

    # Identify strict one-hot rows: max==1 and sum==1
    s1_max = np.max(seq1, axis=1)
    s2_max = np.max(seq2, axis=1)
    s1_sum = np.sum(seq1, axis=1)
    s2_sum = np.sum(seq2, axis=1)

    mask = (np.isclose(s1_max, 1.0) & np.isclose(s2_max, 1.0) &
            np.isclose(s1_sum, 1.0) & np.isclose(s2_sum, 1.0))

    # If nothing informative, return tiny distance
    if mask.sum() == 0:
        return eps

    idx1 = np.argmax(seq1[mask], axis=1)
    idx2 = np.argmax(seq2[mask], axis=1)

    p = np.mean(idx1 != idx2)

    # Clamp for numerical safety near 0.75
    p = min(p, 0.75 - 1e-8)

    if p <= 0.0:
        return eps

    return -0.75 * np.log(1.0 - (4.0 / 3.0) * p)

def estimate_3taxon_branches(seqs_dict, taxa_keys, eps=1e-6):
    """
    Estimates star-tree branch lengths for 3 taxa under JC69 distance.
    Returns positive lengths (clamped).
    """
    if len(taxa_keys) != 3:
        raise ValueError("Must provide exactly 3 taxa.")

    s1 = seqs_dict[taxa_keys[0]]
    s2 = seqs_dict[taxa_keys[1]]
    s3 = seqs_dict[taxa_keys[2]]

    d12 = jc69_distance(s1, s2, eps=eps)
    d13 = jc69_distance(s1, s3, eps=eps)
    d23 = jc69_distance(s2, s3, eps=eps)

    l1 = 0.5 * (d12 + d13 - d23)
    l2 = 0.5 * (d12 + d23 - d13)
    l3 = 0.5 * (d13 + d23 - d12)

    l1 = max(l1, eps)
    l2 = max(l2, eps)
    l3 = max(l3, eps)

    print(f"Initialized 3-taxon tree with lengths: {l1:.4f}, {l2:.4f}, {l3:.4f}")
    return l1, l2, l3