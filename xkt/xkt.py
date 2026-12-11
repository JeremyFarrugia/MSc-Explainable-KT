import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.selective_perception import SelectivePerception
from modules.multi_feature_embedding import MultiFeatureEmbedding
from modules.ability_memory_processing import AbilityMemoryProcessing
from modules.knowledge_memory_processing import KnowledgeMemoryProcessing
from modules.mirt_predictor import MIRTPredictor

class XKT(nn.Module):
    def __init__(self, num_questions, num_concepts, num_concept_combos, embed_dim, state_dim,
                 d_k: int = 64, n_heads: int = 4, d_c: int = 64, d_a: int = 128,
                 attr_dim: int = 0, kmp_window: int = 18, c_theta: float = 1.0,
                 softmax_slp: bool = False, normalise_slp: bool = False
        ) -> None:
        """
        Args:
            num_questions:      M — total number of questions.
            num_concepts:       N — number of original knowledge concepts.
                                Used for the M^c memory matrix and c^m_t.
            num_concept_combos: N' — number of unique concept combinations.
                                Count from your dataset (see MultiFeatureEmbedding).
            embed_dim:          d_q — question embedding dimension (64 in experiments).
            state_dim:          d_m — knowledge memory dimension   (128 in experiments).
            d_k:                Per-head projection dim for SP-ATT  (Eq. 6).
            n_heads:            Number of attention heads           (d_head in Eq. 6).
            d_c:                Concept combination embedding dim   (64 in experiments).
            d_a:                Interaction activity embedding dim  (128 in experiments).
            attr_dim:           Dimension of pre-processed attribute features e_t (Eq. 2).
                                Set to 0 when no attribute features are used.
            kmp_window:         Sliding window size W for computing d_t in KMP (Eq. 13).
                                Counts how many times each concept appeared in the last W
                                steps.  The paper reports W=18 as optimal on KDD
                                (Section V-F, Fig. 14(a)); varies by dataset.
            c_theta:            Scaling factor for student ability (Eq. 15).  Default is 1.0.
                                Higher values increase the influence of ability on RT prediction.
            softmax_slp:        Whether to apply a softmax to the selective perception (default False).
            normalise_slp:      Whether to normalise the SP-ATT scores ρ_t to have zero mean and unit variance before applying the exponential activation (default False).
        """
        super(XKT, self).__init__()
        self.num_concepts = num_concepts
        self.state_dim = state_dim
        self.kmp_window = kmp_window
        self.c_theta = c_theta

        # Multi-Feature Embedding (Section IV-B, Eq. 1–4)
        # Encodes the question, its concept combination, the student response,
        # and optional attribute features into dense vectors for downstream modules.
        self.mfe = MultiFeatureEmbedding(
            num_questions=num_questions,
            num_concept_combos=num_concept_combos,
            d_q=embed_dim,
            d_c=d_c,
            d_a=d_a,
            attr_dim=attr_dim,
        )
        
        # Selective Perception (Section IV-C.1, Eq. 5–6)
        # Grounded in Information Processing Theory: models the student focusing
        # selectively on a subset of knowledge concepts when answering a question.
        # q_dim  = embed_dim  (d_q in the paper, dimension of the question embedding)
        # mem_dim = state_dim (d_m in the paper, dimension of each M^c row)
        # d_k / n_heads are the per-head projection dim and number of heads (d_head)
        self.selective_perception = SelectivePerception(embed_dim, state_dim, d_k, n_heads, use_softmax=softmax_slp, normalise_p=normalise_slp)
        
        # Ability Memory Processing (Section IV-C.2, Eq. 7–10)
        # Grounded in Problem-Solving Theory and Information Processing Theory:
        # models the student's ability to retrieve and apply knowledge from
        # memory when answering a question.  Maintains two coupled hidden states:
        #   v_t — output hidden state          (analogous to a GRU hidden state)
        #   a_t — ability memory cell state    (analogous to an LSTM cell state)
        # The `qid` term in Eq. 8 is supplied as q_hat = Prembed(qid) from MFE,
        # providing the AMP gates with an unentangled question-identity channel.
        # amp_hidden_dim (256 in experiments) is the dimension of both v_t and a_t.
        self.amp = AbilityMemoryProcessing(
            num_questions=num_questions,
            d_q=embed_dim,
            d_a=d_a,
            num_concepts=num_concepts,
            hidden_dim=256,
        )
        
        # Knowledge Memory Processing (Section IV-C.3, Eq. 11–14)
        # Grounded in Constructive Learning Theory: models how students build and
        # refine understanding over time via internalization and forgetting.
        # amp_hidden_dim must match self.amp.hidden_dim (256 in experiments).
        # state_dim = d_m, the dimension of each row of M^c (128 in experiments).
        self.kmp = KnowledgeMemoryProcessing(
            amp_hidden_dim=256,
            state_dim=state_dim,
        )

        # M^c — concept-wise knowledge memory matrix (Eq. 11, Section IV-C.3).
        # Each row M^c_i ∈ R^{d_m} is the latent state for concept c_i.
        # Stored as a learnable parameter so the model can learn a good initial
        # memory state shared across all students; cloned and expanded per batch
        # at the start of each forward pass.
        self.M_c = nn.Parameter(torch.randn(num_concepts, state_dim))
        
        # MIRT-based Neural Predictor (Section IV-D, Eq. 15–17)
        # Combines a Cueing Retrieval Network and an Item Difficulty Network to
        # predict P(r̃_t = 1 | θ_t) from M^c_{t-1}, β_t, ρ_t, and question features.
        # Receives M^c_{t-1} (pre-update memory) per Algorithm 1, line 7.
        self.mirt = MIRTPredictor(
            state_dim=state_dim,
            num_concepts=num_concepts,
            d_q=embed_dim,
            attr_dim=attr_dim,
            c_theta=c_theta
        )

    def forward(self, q_ids, responses, concept_dists, co_indices,
                time_intervals, attrs=None):
        """
        Args:
            q_ids:          Question IDs.                        Shape: [B, T]
            responses:      Binary student responses r_t.        Shape: [B, T]
            concept_dists:  Multi-hot concept vectors c^m_t.     Shape: [B, T, N]
                            Used by Selective Perception and the MIRT predictor.
            co_indices:     Concept-combination indices.         Shape: [B, T]
                            Integer index of the unique concept-set for each
                            question (Toint(c^o_t), precomputed from dataset).
            time_intervals: Time between interactions (for forgetting). Shape: [B, T]
            attrs:          Pre-processed attribute features e_t. Shape: [B, T, attr_dim]
                            Pass None when no attribute features are available.
        """
        batch_size, seq_len = q_ids.size()
        device = q_ids.device

        # AMP recurrent states (Eq. 9): initialised to zeros before the sequence.
        #   v_prev — output hidden state v_{t-1}        Shape: [B, amp_hidden_dim]
        #   a_prev — ability memory cell state a_{t-1}  Shape: [B, amp_hidden_dim]
        amp_hidden_dim = self.amp.hidden_dim
        v_prev = torch.zeros(batch_size, amp_hidden_dim, device=device)
        a_prev = torch.zeros(batch_size, amp_hidden_dim, device=device)

        # M^c initialised from the learnable parameter, expanded to batch size.
        # M_t is updated each step by KMP and carries M^c_{t-1} into the next.
        M_t = self.M_c.unsqueeze(0).expand(batch_size, -1, -1).clone()  # [B, N, d_m]

        # Rolling window buffer for d_t (concept recency counts, Eq. 13).
        # concept_window[b, t_idx, n] = 1 if concept n appeared at relative step t_idx.
        # We keep the last kmp_window steps as a circular buffer, summed to get d_t.
        # Initialised to zero: no prior concept history before the sequence.
        concept_window = torch.zeros(
            batch_size, self.kmp_window, self.num_concepts, device=device
        )  # [B, W, N]

        all_probs = []
        for t in range(seq_len):

            #-----------------------Multi-feature Embedding-----------------------

            # Eq. 1–4: compute question embedding q_t and interaction embedding qa_t.
            #
            # q_t    = q̃_t ⊕ q̂_t  (Eq. 3) — used by Selective Perception and AMP
            # q̃_t              (Eq. 3) — for item difficulty network (Eq. 17)
            # q̂_t              (Eq. 3) — for item difficulty network (Eq. 17)
            # qa_t              (Eq. 4) — concatenated into ι̃^w_t for AMP (Eq. 8)
            #
            # e_t is sliced from attrs if attribute features are provided.
            e_t = attrs[:, t] if attrs is not None else None
            q_t, q_tilde, q_hat, qa_t = self.mfe(
                q_id=q_ids[:, t],
                co_idx=co_indices[:, t],
                response=responses[:, t],
                e_t=e_t,
            )
            
            #-----------------------Cognition processing Network-----------------------

            # Selective Perception (Section IV-C.1, Eq. 5–6)
            # Uses q_e (question embedding) to query M_t (the knowledge memory from
            # the *previous* step, representing M^c_{t-1}) and produces:
            #   beta_t — masked weights for annotated concepts only  (used in KMP Eq. 12
            #             and as α_t in the MIRT predictor Eq. 16)
            #   rho_t  — unmasked weights for all N concepts          (used in KMP
            #             forgetting Eq. 13 and item difficulty Eq. 17)
            # concept_dists[:, t] is assumed to be the multi-hot concept vector
            # c^m_t ∈ {0,1}^N for the current question.  Shape: [B, N]
            beta_t, rho_t = self.selective_perception(q_t, M_t, concept_dists[:, t])

            #-----------------------MIRT-Based Neural Predictor-----------------

            # Eq. 15–17: predict P(r̃_t = 1 | θ_t) from the PRE-update memory.
            # Per Algorithm 1 (line 7), mirt-pred is called with M^c_{t-1} — the
            # knowledge memory from the previous step, BEFORE KMP writes the
            # current interaction into it.  At this point in the loop M_t still
            # holds M^c_{t-1}, so the temporal ordering is correct.
            p_t = self.mirt(
                M_t=M_t,
                beta_t=beta_t,
                c_m_t=concept_dists[:, t],
                q_t=q_t,
                q_hat=q_hat,
                rho_t=rho_t,
                e_t=e_t,
            )   # p_t: [B] — P(r̃_t=1|θ_t), collected for loss computation
            all_probs.append(p_t)
            
            #-----------------------Ability Memory Processing-----------------------

            # Eq. 7–10: AMP takes q_t, qa_t, and q_hat (the Prembed(qid) component
            # of q_t, returned separately by MFE) as inputs.  q_hat serves as the
            # explicit `qid` channel in Eq. 8, giving the gating mechanisms a clean
            # question-identity signal separate from the entangled q_t = q̃_t ⊕ q̂_t.
            # v_prev and a_prev carry the hidden state across time steps.
            iota_w_t, v_prev, a_prev = self.amp(
                q_t=q_t,
                qa_t=qa_t,
                q_hat=q_hat,
                rho_t=rho_t,
                v_prev=v_prev,
                a_prev=a_prev,
            )   # iota_w_t: [B, amp_hidden_dim] — forwarded to KMP (Eq. 11)

            #-----------------------Knowledge Memory Processing------------------

            # Compute d_t: count of each concept's appearances within the last
            # kmp_window steps (Eq. 13 — concept recency indicator).
            # We use a circular buffer: write the current multi-hot concept vector
            # into slot (t % W), overwriting the oldest entry, then sum the buffer.
            # Shape of concept_dists[:, t]: [B, N], values in {0, 1}.
            slot = t % self.kmp_window
            concept_window[:, slot, :] = concept_dists[:, t].float()
            # d_t[b, n] = number of times concept n appeared in the last W steps.
            # Unsqueeze to [B, N, 1] for broadcasting in KMP (Eq. 13).
            d_t = concept_window.sum(dim=1, keepdim=False).unsqueeze(-1)  # [B, N, 1]

            # Eq. 11–14: KMP updates the concept-wise memory matrix M^c_t.
            # Inputs:  iota_w_t (AMP output),  beta_t (internalization gate),
            #          rho_t (forgetting weights),  d_t (recency counts).
            # Output:  M_t replaces M_prev for the next time step.
            M_t = self.kmp(
                M_prev=M_t,
                iota_w_t=iota_w_t,
                beta_t=beta_t,
                rho_t=rho_t,
                d_t=d_t,
            )   # M_t: [B, N, d_m] — M^c_t forwarded to next step's Selective Perception
            
        return torch.stack(all_probs, dim=1)