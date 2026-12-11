import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.selective_perception import SelectivePerception
from modules.multi_feature_embedding import MultiFeatureEmbedding
from modules.ability_memory_processing import AbilityMemoryProcessing
from modules.knowledge_memory_processing import KnowledgeMemoryProcessing
from modules.mirt_predictor import MIRTPredictor
from modules.engagement import EngagementModule
from modules.time_predictor import AuxTimePredictor


def inferred_recency_step(
    history: list[torch.Tensor],
    alpha_t: torch.Tensor,
    expert_mask_t: torch.Tensor,
    window: int,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Append scaled live attention and return the current rolling KC counts."""
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}.")
    expert_tag_count = expert_mask_t.float().sum(dim=1).view(-1, 1, 1)
    contribution = alpha_t * expert_tag_count
    updated_history = [*history, contribution][-window:]
    recency = torch.stack(updated_history, dim=0).sum(dim=0)
    return updated_history, recency


class XKT(nn.Module):
    def __init__(self, num_questions, num_concepts, num_concept_combos, embed_dim, state_dim,
                 d_k: int = 64, n_heads: int = 4, d_c: int = 64, d_a: int = 128,
                 attr_dim: int = 0, kmp_window: int = 18,
                 use_engagement: bool = True,
                 use_aux_time: bool = True,
                 use_rt_in_amp: bool = True,
                 eng_hidden_dim: int = 64,
                 c_theta: float = 1.0,
                 use_dina: bool = False,
                 use_item_disc: bool = True,
                 guess_ceiling: float = 0.15,
                 rpe_gradient_policy: str = "detached",
                 forgetting_mode: str = "global",
                 forgetting_gradient_policy: str = "detached",
                 tanh_difficulty: bool = False,
                 kc_attention_mode: str = "hard",
                 kc_recency_mode: str = "expert",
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
            use_engagement:     Whether to include the EngagementModule (ε_t).
            use_aux_time:       Whether to include the AuxTimePredictor (rt̂_t).
            use_rt_in_amp:      Whether to append rt_t to ι̃^w_t in AMP.
            eng_hidden_dim:     d_e — engagement hidden state dimension (64).
            c_theta:            Scaling factor for student ability (Eq. 15).  Default is 1.0.
            use_dina:          Whether to use DINA-style guess/slip parameters in MIRTPredictor.
            use_item_disc:     Whether to learn a separate item discrimination
                                slope in MIRTPredictor.
            guess_ceiling:     Maximum item-level guessing probability.
            rpe_gradient_policy: ``detached`` preserves historical ART-only GRU
                                training; ``correctness`` enables A4b routing.
            forgetting_mode:    ``global`` uses KMP's learned scalar gamma;
                                ``rpe`` learns a per-step RPE forgetting gate.
            forgetting_gradient_policy: Whether correctness gradients from the
                                forgetting gate stop before the RPE state.
            tanh_difficulty:    Whether to use tanh activation for difficulty FFN. Uses sigmoid by default.  Tanh allows difficulty to be in (−1, 1) rather than (0, 1),
                                which aligns with the mastery θ_t range and improves interpretability.
        """
        super(XKT, self).__init__()
        self.num_concepts    = num_concepts
        self.state_dim       = state_dim
        self.kmp_window      = kmp_window
        self.use_engagement  = use_engagement
        self.use_aux_time    = use_aux_time
        self.d_a             = d_a
        self.d_q             = embed_dim
        self.eng_hidden_dim  = eng_hidden_dim if use_engagement else 0
        self.c_theta         = c_theta
        self.use_dina        = use_dina
        self.use_item_disc   = use_item_disc
        self.guess_ceiling   = float(guess_ceiling)
        self.rpe_gradient_policy = rpe_gradient_policy
        if forgetting_mode not in EngagementModule.FORGETTING_MODES:
            raise ValueError(
                "forgetting_mode must be one of "
                f"{sorted(EngagementModule.FORGETTING_MODES)}, got {forgetting_mode!r}."
            )
        if forgetting_mode == "rpe" and not use_engagement:
            raise ValueError("forgetting_mode='rpe' requires use_engagement=True.")
        self.forgetting_mode = forgetting_mode
        if forgetting_gradient_policy not in EngagementModule.GRADIENT_POLICIES:
            raise ValueError(
                "forgetting_gradient_policy must be one of "
                f"{sorted(EngagementModule.GRADIENT_POLICIES)}, got "
                f"{forgetting_gradient_policy!r}."
            )
        if forgetting_mode != "rpe" and forgetting_gradient_policy != "detached":
            raise ValueError(
                "forgetting_gradient_policy='correctness' requires "
                "forgetting_mode='rpe'."
            )
        self.forgetting_gradient_policy = forgetting_gradient_policy
        self.use_engagement  = use_engagement
        self.tanh_difficulty = tanh_difficulty
        if kc_attention_mode not in {"hard", "soft"}:
            raise ValueError(
                "kc_attention_mode must be 'hard' or 'soft', "
                f"got {kc_attention_mode!r}."
            )
        if kc_recency_mode not in {"expert", "inferred"}:
            raise ValueError(
                "kc_recency_mode must be 'expert' or 'inferred', "
                f"got {kc_recency_mode!r}."
            )
        if kc_recency_mode == "inferred" and kc_attention_mode != "soft":
            raise ValueError("kc_recency_mode='inferred' requires kc_attention_mode='soft'.")
        self.kc_attention_mode = kc_attention_mode
        self.kc_recency_mode = kc_recency_mode

        # Multi-Feature Embedding
        self.mfe = MultiFeatureEmbedding(
            num_questions=num_questions,
            num_concept_combos=num_concept_combos,
            d_q=embed_dim,
            d_c=d_c,
            d_a=d_a,
            attr_dim=attr_dim,
        )

        # Selective Perception
        self.selective_perception = SelectivePerception(
            embed_dim,
            state_dim,
            d_k,
            n_heads,
            kc_attention_mode=kc_attention_mode,
        )

        # Ability Memory Processing
        self.amp = AbilityMemoryProcessing(
            num_questions=num_questions,
            d_q=embed_dim,
            d_a=d_a,
            num_concepts=num_concepts,
            hidden_dim=256,
            use_rt_in_amp=use_rt_in_amp,
        )

        # Knowledge Memory Processing
        self.kmp = KnowledgeMemoryProcessing(
            amp_hidden_dim=256,
            state_dim=state_dim,
        )

        # Learnable initial knowledge memory
        self.M_c = nn.Parameter(torch.randn(num_concepts, state_dim))

        # MIRT-based Neural Predictor
        self.mirt = MIRTPredictor(
            state_dim=state_dim,
            num_concepts=num_concepts,
            d_q=embed_dim,
            attr_dim=attr_dim,
            c_theta=c_theta,
            use_dina=use_dina,
            use_engagement=use_engagement,
            use_item_disc=use_item_disc,
            guess_ceiling=guess_ceiling,
            tanh_difficulty=tanh_difficulty,
            kc_attention_mode=kc_attention_mode,
        )

        # Engagement Module (ε5, DESIGN.md) — optional
        if use_engagement:
            self.engagement = EngagementModule(
                d_a=d_a,
                d_q=embed_dim,
                hidden_dim=eng_hidden_dim,
                gradient_policy=rpe_gradient_policy,
                forgetting_mode=forgetting_mode,
                forgetting_gradient_policy=forgetting_gradient_policy,
            )
        else:
            self.engagement = None
            eng_hidden_dim = 0  # effectively remove engagement inputs by setting its dimension to 0

        # Auxiliary RT Predictor (§6, DESIGN.md) — optional
        if use_aux_time:
            self.time_predictor = AuxTimePredictor(
                d_q=embed_dim, num_concepts=num_concepts, d_e=eng_hidden_dim
            )
        else:
            self.time_predictor = None

    def forward(self, q_ids, responses, concept_dists, co_indices,
                time_intervals, attrs=None, rt_seq=None,
                return_diagnostics: bool = False):
        """
        Args:
            q_ids:          Question IDs.                        Shape: [B, T]
            responses:      Binary student responses r_t.        Shape: [B, T]
            concept_dists:  Multi-hot concept vectors c^m_t.     Shape: [B, T, N]
            co_indices:     Concept-combination indices.         Shape: [B, T]
            time_intervals: Time between interactions.           Shape: [B, T]
            attrs:          Attribute features e_t.              Shape: [B, T, attr_dim] or None
            rt_seq:         Per-interaction normalised RT.        Shape: [B, T] or None
                            0.0 = missing sentinel (normalised in data.py).
            return_diagnostics:
                            If True, also return interpretable intermediate
                            tensors used for regularisation/inspection.

        Returns:
            probs:    Predicted response probabilities.          Shape: [B, T]
            rt_preds: Predicted normalised RT (or zeros).        Shape: [B, T]
        """
        batch_size, seq_len = q_ids.size()
        device = q_ids.device

        # AMP recurrent states
        amp_hidden_dim = self.amp.hidden_dim
        v_prev = torch.zeros(batch_size, amp_hidden_dim, device=device)
        a_prev = torch.zeros(batch_size, amp_hidden_dim, device=device)

        # Knowledge memory
        M_t = self.M_c.unsqueeze(0).expand(batch_size, -1, -1).clone()  # [B, N, d_m]

        # Concept recency buffer for d_t
        concept_window = torch.zeros(
            batch_size, self.kmp_window, self.num_concepts, device=device
        )
        inferred_recency_history: list[torch.Tensor] = []

        # Engagement recurrent states (zero-init → ε_0 ≈ 0.5)
        if self.use_engagement:
            eng_h_prev = torch.zeros(batch_size, self.eng_hidden_dim, device=device)
        rt_prev  = torch.zeros(batch_size, 1, device=device)  # [B, 1]
        r_prev   = torch.zeros(batch_size, 1, device=device)  # [B, 1]  previous correctness
        qa_prev  = torch.zeros(batch_size, self.d_a, device=device)  # [B, d_a]
        q_prev   = torch.zeros(batch_size, self.d_q, device=device)  # [B, d_q]

        all_probs    = []
        all_rt_preds = []
        all_item_disc = []
        all_difficulty = []
        all_kc_tag_mass = []
        all_expert_tag_count = []

        for t in range(seq_len):

            # ── Step 1: Engagement ─────────────────────────────────────────────
            # Uses rt_{t-1}, r_{t-1}, qa_{t-1}, q_{t-1}: leakage-safe.
            # h_e_t keeps live gradients for RT loss -> GRU backprop.
            # g_slip/g_intern follow the configured RPE gradient policy.
            # g_forget is always None — KMP uses its learnable gamma scalar.
            # g_guess is computed item-level in MIRTPredictor.
            if self.use_engagement:
                h_e_t, g_slip_t, g_intern_t, g_forget_t = self.engagement(
                    rt_prev, r_prev, qa_prev, q_prev, eng_h_prev
                )
                eng_h_prev = h_e_t          # thread hidden state
            else:
                # h_e_t doesn't get used, but is still needed as an input to the time predictor when use_aux_time=True, so we set it to zeros with the correct shape.
                # the predictor ignores it internally
                h_e_t      = torch.zeros(batch_size, self.eng_hidden_dim, device=device)  # [B, d_e]
                g_slip_t   = None
                g_intern_t = None
                g_forget_t = None

            # ── Step 2: Multi-Feature Embedding ───────────────────────────────
            e_t = attrs[:, t] if attrs is not None else None
            q_t, q_tilde, q_hat, qa_t = self.mfe(
                q_id=q_ids[:, t],
                co_idx=co_indices[:, t],
                response=responses[:, t],
                e_t=e_t,
            )

            # ── Step 3: Selective Perception ──────────────────────────────────
            beta_t, rho_t = self.selective_perception(q_t, M_t, concept_dists[:, t])
            concept_mask_t = concept_dists[:, t].float()
            expert_tag_count_t = concept_mask_t.sum(dim=1)
            kc_tag_mass_t = (
                beta_t.squeeze(-1) * concept_mask_t
            ).sum(dim=1)
            if return_diagnostics:
                all_kc_tag_mass.append(kc_tag_mass_t)
                all_expert_tag_count.append(expert_tag_count_t)

            # ── Step 4: MIRT prediction ──────────────────────────────────────
            # Uses pre-update M_t (= M^c_{t-1}): prediction before memory update.
            # g_guess is computed internally in MIRT from q_t (item-level base rate).
            # g_slip injects DINA slip from engagement (session-level RT signal).
            mirt_outputs = self.mirt(
                M_t=M_t,
                beta_t=beta_t,
                c_m_t=concept_dists[:, t],
                q_t=q_t, 
                q_hat=q_hat, 
                rho_t=rho_t, 
                e_t=e_t,
                g_slip=g_slip_t,
                return_difficulty=return_diagnostics,
            )
            if return_diagnostics:
                p_t, ability_flat, _, _, item_disc_t, difficulty_t = mirt_outputs
                all_difficulty.append(difficulty_t)
            else:
                p_t, ability_flat, _, _, item_disc_t = mirt_outputs
            all_probs.append(p_t)
            all_item_disc.append(item_disc_t)

            # ── Step 5: Auxiliary RT prediction ──────────────────────────────
            # h_e_t with live gradients -> primary training signal for the GRU.
            if self.use_aux_time:
                rho_flat = rho_t.squeeze(-1)               # [B, N]
                rt_hat_t = self.time_predictor(
                    ability_flat=ability_flat,
                    q_hat=q_hat,
                    rho_flat=rho_flat,
                    h_e=h_e_t,
                )
            else:
                rt_hat_t = torch.zeros_like(p_t)
            all_rt_preds.append(rt_hat_t)
            
            # ── Step 6: AMP (engagement removed) ─────────────────────────────
            # Ability estimation stays clean — no engagement modulation.
            rt_t = rt_seq[:, t].unsqueeze(-1) if rt_seq is not None else None  # [B,1]
            iota_w_t, v_prev, a_prev = self.amp(
                q_t=q_t,
                qa_t=qa_t,
                q_hat=q_hat,
                rho_t=rho_t,
                v_prev=v_prev,
                a_prev=a_prev,
                rt_t=rt_t,
            )

            # ── Step 7: d_t update (circular buffer) ───────────────────────────
            if self.kc_recency_mode == "expert":
                slot = t % self.kmp_window
                concept_window[:, slot, :] = concept_mask_t
                d_t = concept_window.sum(dim=1, keepdim=False).unsqueeze(-1)
            else:
                inferred_recency_history, d_t = inferred_recency_step(
                    inferred_recency_history,
                    beta_t,
                    concept_mask_t,
                    self.kmp_window,
                )

            # ── Step 8: KMP memory update ───────────────────────────────────
            # g_intern (engagement) replaces scalar alpha for internalisation.
            # g_forget=None → KMP uses its learnable gamma scalar for decay.
            M_t = self.kmp(
                M_prev=M_t,
                iota_w_t=iota_w_t,
                beta_t=beta_t,
                rho_t=rho_t,
                d_t=d_t,
                g_intern=g_intern_t,
                g_forget=g_forget_t,
            )

            # ── Step 9: Engagement state update ─────────────────────────────
            # Store rt_t, r_t and qa_t for the NEXT step's engagement input.
            if self.use_engagement:
                if rt_seq is not None:
                    rt_prev = rt_seq[:, t].unsqueeze(-1)   # [B, 1]
                else:
                    rt_prev = torch.zeros(batch_size, 1, device=device)
                r_prev  = responses[:, t].unsqueeze(-1).float()  # [B, 1]
                qa_prev = qa_t                             # [B, d_a]
                q_prev = q_t                               # [B, d_q]
        probs = torch.stack(all_probs, dim=1)
        rt_preds = torch.stack(all_rt_preds, dim=1)
        if return_diagnostics:
            kc_tag_mass = torch.stack(all_kc_tag_mass, dim=1)
            expert_tag_count = torch.stack(all_expert_tag_count, dim=1)
            positive_tag_mask = expert_tag_count > 0
            kc_alignment_loss = torch.where(
                positive_tag_mask,
                -torch.log(kc_tag_mass.clamp_min(1e-8)),
                torch.zeros_like(kc_tag_mass),
            )
            return probs, rt_preds, {
                "item_disc": torch.stack(all_item_disc, dim=1),
                "difficulty": torch.stack(all_difficulty, dim=1),
                "kc_tag_mass": kc_tag_mass,
                "kc_off_tag_mass": (1.0 - kc_tag_mass).clamp(0.0, 1.0),
                "kc_alignment_loss": kc_alignment_loss,
                "expert_tag_count": expert_tag_count,
            }
        return probs, rt_preds
