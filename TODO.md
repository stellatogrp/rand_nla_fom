# Inexact proximal methods: next steps

Updated December 16, 2026, after the meeting with Pranav, Liza, and Bart.

Build the paper around the [seven-page proximal point method (PPM) note](tex/ppm.tex). Start with smooth convex minimization and deterministic inner solves. Finish the proofs before writing the introduction. Use the [operator manuscript](tex/General_inexactness.tex) for Pranav's course report. Keep the [mixed outline](tex/skeleton.tex) for reference.

## Next meetings

All times are Eastern.

- [ ] **Thu, Dec 17.** Liza reads the PPM note and sends comments. If useful, Liza and Pranav can talk around 9 a.m.
- [ ] **Fri, Dec 18, 3:30 p.m.** Pranav walks Bart through every proof in the note, including Liza's questions. Liza may join. Record unresolved steps by lemma or theorem.
- [ ] **Wed, Jan 6, 2027, 9 a.m.** All three meet. Suggested topics include remaining proof gaps, the main contribution, and which figures to include.

## Pranav's PPM draft and proof walkthrough

- [ ] **Algorithm 1.** Label the inner and outer steps. Define the center $x_k$, the candidate $w_k^\ell$, both initial values, and the warm start $w_{k+1}^0=w_k$. Reset and increment $\ell$ explicitly. Show one generic inner step per failed check ($s=1$). Give gradient descent (GD) as an example.
- [ ] **Stopping tests.** Return $w$ if $\|\nabla f(w)\|\leq\delta$. Otherwise, take the outer step if $\|w+\gamma\nabla f(w)-x_k\|\leq\sigma\|w-x_k\|$. If both fail, keep $x_k$ fixed and continue the inner solve. Explain why the relative test alone can loop forever.
- [ ] **Theorem 2.1, first check.** The draft takes a step before checking. [Python](code/numerical_experiments/ppm.py) and [Lean](lean/Paper/InnerDefs.lean) allow zero steps. Either test the initial candidate or revise the bound in (10). Count the terminal solve in both cases.

  To check (10), take $f(x)=x^2/2$, $x_0=w_0^0=1/12$, $\gamma=\delta=s=L=1$, $\sigma=1/2$, and $\eta=2/3$. With $C_0=4$, $\beta_0=1/4$. The bound gives zero, but the draft takes one step and stops at $1/36$.

- [ ] **Section 1.** Remove leftover operator variables. Check the signs and factors of $\gamma$ in Lemma 1.3. Use convexity to derive the objective gap, then telescope to prove the function-value and stopping bounds in Theorem 1.1.
- [ ] **Section 2.** Check GD scaling and squared contraction factors. Supply the accelerated GD proof or an exact reference. Trace the warm start through the per-solve and total bounds. Preserve the $\gamma\delta$ cutoff from Liza's October feedback. Handle zero initial residual and specify where $0<\sigma<1$ is needed.
- [ ] **Lean.** Give all ten PPM results stable labels, including Theorem 2.1. Keep their statements and proofs separate from the operator results in a subfolder of `formal/`. Update the note, `Challenge.lean`, and `Solution.lean` together. Match names, hypotheses, stopping order, and conclusions, including the objective-gap bound.
- [ ] **Verification.** Review each statement and its definitions against the note. Build the proofs, audit axioms, and record the results by label and revision following the [Lean guide](https://github.com/stellatogrp/paper-writing/blob/main/references/lean-proofs.md).

## Once the proofs are settled

- [ ] Open with the cost of a proximal step. Show how warm starts give a term proportional to the outer count plus a single logarithm. Compare with multiplying worst-case inner and outer counts. Adapt the [November abstract](https://stellato.zulipchat.com/#narrow/channel/635692-rand_nla_fom/topic/general.20chat/near/643019001) to the claims proved here.
- [ ] Work through one stepsize example. For GD on $\gamma f(w)+\|w-x_k\|^2/2$, use $\eta=2/(\gamma L+2)$. Fix the solver and $\sigma$, minimize the total-work bound over $\gamma$, and compare the prediction with a numerical sweep.
- [ ] Check Catalyst and ORI-PPA against the original statements. Compare computable stopping tests, oracle access, and explicit finite-accuracy inner costs. Cite the exact results before claiming novelty.
- [ ] Reuse the [Huber study](code/numerical_experiments/run_ppm_huber.py) and [per-step plot](results/numerical_experiments/ppm_huber/per_step.pdf). Compare with plain GD at matched accuracy by cumulative gradient evaluations and time. Show when the predicted $\sigma$ helps and when it hurts.
- [ ] Check which [October comparisons](https://stellato.zulipchat.com/#narrow/channel/635692-rand_nla_fom/topic/general.20chat/near/636166232) are still missing. Prioritize warm versus cold starts, accelerated GD or L-BFGS, a tuned fixed inner budget, and decreasing tolerances.

## Parallel work

- [ ] **Course report.** Polish the operator manuscript. If experiments stay out, remove unsupported empirical claims, placeholders, and dangling references. Reconcile the manuscript hash with the [proof ledger](lean/PROOF_LEDGER.md). Coauthor review and sandboxed Comparator replay remain open.
- [ ] **OSQP timing.** Separate solve time from setup plus solve time. Compare the proposed rule, fixed parameters, and the best grid point per instance. Report the full grid search cost separately. Distinguish the hindsight winner from the reference distance used in [earlier studies](code/numerical_experiments/cluster_experiments/studies_v4/README.md).
- [ ] **QPLIB figures.** Pair the same instances within each system type. Separate Schur and KKT panels, define the baseline, and count failures and timeouts. Plot the cost relative to the best grid point and explain that lower is better.
- [ ] **Spectra.** Distinguish conditioning of the data from conditioning of the system solved. Compare the full spectra and condition numbers of the actual systems before and after tuning $(\rho,\tau)$. Check whether eigenvalues cluster and whether that predicts savings.
- [ ] **Numerical stability.** Reproduce the reported stalls near final tolerance $10^{-12}$ against $10^{-8}$. Document the stepsize safeguard and check which failures it resolves, especially for Kaczmarz++.

## Revisit later

Decide where the operator and randomized extensions fit after the deterministic paper is clear. Reuse the [Nyström PCG](code/numerical_experiments/cluster_experiments/studies_v2/LAUNCH_STATUS.md) and [block Kaczmarz](code/numerical_experiments/cluster_experiments/studies_v3/LAUNCH_STATUS.md) runs. Keep GPU-scale comparisons, batched checks, and nonsmooth extensions for later. Set aside the mixed-integer performance estimation problem.

## Earlier work

The [September checklist](PROOF_FIXES.md) refers to the original splitting draft. Consult it for Schur warm starts and solver-specific contraction assumptions. The [paper vision](PAPER_VISION.md) lists the original research questions. The [December ablations](code/numerical_experiments/cluster_experiments/studies_v4_ablation_v2/LAUNCH_STATUS.md) record setup costs and the differences between Schur and KKT solves.
