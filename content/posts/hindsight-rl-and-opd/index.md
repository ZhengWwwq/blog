---
title: "From Hindsight Credit Assignment to On-Policy Distillation: Unifying RL, GiGPO, and Self-Distillation"
date: 2026-12-05
draft: false
tags: ["Reinforcement Learning", "LLM Post-Training", "Credit Assignment", "On-Policy Distillation", "HCA"]
summary: "A single application of Bayes' rule unifies policy gradients, Hindsight Credit Assignment (HCA), GiGPO, and On-Policy Distillation (OPD/OPSD/SDPO)—and explains why exact HCA breaks on LLMs while OPD succeeds through three pragmatic compromises."
math: true
ShowToc: true
TocOpen: true
---

In LLM post-training, **On-Policy Distillation** (OPD, OPSD, SDPO) has rapidly emerged as a sample-efficient, low-variance alternative to trajectory-level RL algorithms like GRPO. Meanwhile, classical reinforcement learning long ago studied **Hindsight Credit Assignment (HCA)**—conditioning on future outcomes to assign fine-grained credit without learning a forward value function.

At first glance, one looks like heuristic distillation and the other like strictly unbiased policy-gradient RL. Yet if you push the policy gradient theorem two lines further with Bayes' rule, a striking picture appears:

> **On-Policy Distillation is what you get when exact Hindsight Credit Assignment becomes intractable on LLMs—and you make three specific engineering compromises.**
> And surprisingly, if instead of learning the hindsight posterior you estimate it by **in-group empirical counts**, HCA collapses algebraically into **GiGPO**.

This post walks through that unified derivation, diagnoses the three structural walls that break exact HCA on large language models, proves the exact identity with GiGPO, explains why Forward KL and Reverse KL split across OPD variants, and asks whether we can buy back what OPD compromised.

---

## 1. One Bayes Step Unifies Policy Gradients, HCA, and Distillation

Start from the standard policy gradient theorem, written explicitly as a sum over vocabulary tokens $a \in \mathcal{V}$:

$$\nabla_\theta J(\theta) = \mathbb{E}_{s}\!\left[ \sum_{a \in \mathcal{V}} \pi_\theta(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s)\, Q^\pi(s, a) \right]$$

Suppose each trajectory terminates in an observed execution outcome $o$ (e.g., unit-test results, tool outputs, or final correctness) with scalar return $R(o)$, so $Q^\pi(s, a) = \sum_o P^\pi(o \mid s, a)\, R(o)$.

Define the **exact hindsight posterior** $h^*(a \mid s, o) \triangleq P^\pi(a \mid s, o)$—the probability that the policy took action $a$ at state $s$ *given* that outcome $o$ later occurred. By Bayes' rule:

$$P^\pi(o \mid s, a) = P^\pi(o \mid s) \cdot \frac{h^*(a \mid s, o)}{\pi_\theta(a \mid s)}$$

Substituting this into $Q^\pi(s, a)$ makes the denominator $\pi_\theta(a \mid s)$ **cancel identically**:

$$\nabla_\theta J(\theta) = \mathbb{E}_{s, o}\!\left[ R(o) \sum_{a \in \mathcal{V}} h^*(a \mid s, o)\, \nabla_\theta \log \pi_\theta(a \mid s) \right]$$

Because $\sum_{a \in \mathcal{V}} \pi_\theta(a \mid s)\nabla_\theta \log \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = 0$, subtracting $\pi_{\text{old}}(a \mid s)$ at the on-policy point $\pi_\theta = \pi_{\text{old}}$ adds zero bias and immediately yields two equivalent forms of **Outcome-HCA**:

1. **All-Actions Outcome-HCA (Full-Vocabulary Forward KL $\times R$)**:
   $$\nabla_\theta J(\theta) = \mathbb{E}_{s, o}\!\left[ R(o) \sum_{a \in \mathcal{V}} \big(h^*(a \mid s, o) - \pi_{\text{old}}(a \mid s)\big)\, \nabla_\theta \log \pi_\theta(a \mid s) \right] = -\mathbb{E}_{s, o}\!\left[ R(o)\,\nabla_\theta \mathrm{KL}\!\Big(\mathrm{sg}(h^*)\,\Big\|\,\pi_\theta\Big) \right]$$
2. **Return-HCA (1-Sample Importance Sampling)**: If we avoid summing over the vocabulary and estimate the expectation with the single sampled token $a_t \sim h^*(\cdot \mid s, o)$, we multiply and divide by $h^*(a_t \mid s, o)$:
   $$\nabla_\theta J(\theta) = \mathbb{E}_{s, o,\, a_t \sim h^*}\!\left[ \left(1 - \frac{\pi_\theta(a_t \mid s)}{h^*(a_t \mid s, o)}\right) R(o)\, \nabla_\theta \log \pi_\theta(a_t \mid s) \right]$$

Now place **All-Actions Outcome-HCA** next to **On-Policy Distillation (OPD / OPSD / SDPO)**:

$$-\nabla_\theta \mathcal{L}_{\text{OPD}} = -\mathbb{E}_{s, f}\!\left[ \nabla_\theta D\!\Big(\pi_\theta(\cdot \mid s)\,\Big\|\,\mathrm{sg}\big(q(\cdot \mid s, f)\big)\Big) \right]$$

They share the exact same mathematical skeleton—matching the student $\pi_\theta(\cdot \mid s)$ against a privileged conditional distribution—differing along just **three knobs**:

1. **Distribution semantics**: an *inverse posterior* $h^*(a \mid s, o)$ ("how did the policy produce $o$?") vs. a *forward privileged teacher* $q(a \mid s, f)$ ("given privileged context $f$, what should be generated now?").
2. **Outcome polarity**: multiplying by signed $R(o)$ (pull toward $h^*$ when $R>0$, push away when $R<0$) vs. dropping $R(o)$ and always pulling $\pi \to q$.
3. **Divergence & sampling distribution**: Forward KL ($h - \pi$ full-vocab, or $1 - \pi/h$ under $a \sim h^*$) vs. Forward or Reverse KL under student sampling $a \sim \pi$.

![Unified taxonomy of Policy Gradients, HCA, GiGPO, OPD/SDPO, and OPPO](taxonomy.svg)

---

## 2. Why Exact HCA Breaks on LLMs: Three Structural Walls

If All-Actions HCA is strictly unbiased and requires no forward value critic, why doesn't everyone just train $h_\psi(a \mid s, o)$ on LLMs and call it a day? In practice, exact HCA hits three hard walls.

### Wall 1: Learning the Inverse Posterior Is Harder Than Solving the Task (Especially on Failures)

Conditioning $h_\psi$ on "all tests passed" is already nontrivial. Conditioning on a **mixed or failing execution trace**—e.g., *"passes test cases 1–3, outputs `6` instead of `5` on test case 4, and hits TLE on test case 5"*—asks $h_\psi$ to generate code that **succeeds on specific cases while failing in a precise way on others**. That inverse problem is often *harder* than writing a correct solution.

Worse, because $\pi_\theta$ shifts every optimization step, maintaining a separate LLM-sized posterior $h_\psi$ doubles memory and compute while introducing persistent **Actor-Critic lag**: by the time $h_\psi$ adapts to the current policy, $\pi_\theta$ has already moved on.

### Wall 2: The Long-Horizon Information–Variance Deadlock

Even with an oracle $h^*$, **an action that causes a rich feedback trace $f$ is not necessarily an action that caused the failure $R(f) < 0$**.

Consider a multi-step trajectory where step 1 takes a **completely good** action $a_1$ (producing intermediate result $o_1$) and step 2 makes a fatal bug $a_2$ (producing error $o_2$ and terminal reward $R = -1$). If we feed the full trace $f = (o_1, o_2, R=-1)$ into $h^*$:

- At step 1, because $o_1 \in f$ was caused by $a_1$, the posterior assigns $h^*(a_1 \mid s_1, f) \gg \pi(a_1 \mid s_1)$.
- Multiplying by $R(f) = -1$ gives the **innocent good action $a_1$ a large negative gradient** on this trajectory.
- In the extreme limit where $f$ is rich enough to uniquely identify $a_1$, we get $h^*(a_1 \mid s_1, f) \to 1$. Both $(h^* - \pi)R$ and $(1 - \pi/h^*)R$ collapse to $(1 - \pi)R$—**vanilla REINFORCE with zero credit assignment**.

This is the fundamental **information–variance tradeoff** of hindsight conditioning (Mesnard et al., ICML 2021): too little information in $f$ (a 1-bit scalar $R$) makes $h$ hard to learn; too much task-irrelevant detail in $f$ causes $h \to 1$ and collapses credit assignment back to high-variance REINFORCE.

### Wall 3: The $1/h$ Convexity Trap on 150k Vocabularies

In single-sample Return-HCA, let $x_t = \log \frac{\pi(a_t \mid s_t)}{h_\psi(a_t \mid s_t, o)}$. Exact Return-HCA relies on the zero-mean invariant $\mathbb{E}_{a_t \sim h^*}[1 - \pi/h^*] = 0$.

For any imperfect neural approximation $h_\psi \neq h^*$, Jensen's inequality on the strictly convex exponential gives:

$$\mathbb{E}\!\left[\frac{\pi}{h_\psi}\right] = \mathbb{E}[e^{x_t}] \approx 1 + \mathbb{E}[x_t] + \frac{1}{2}\mathrm{Var}(x_t)$$

Across a 150k-token vocabulary, even when $h_\psi$ genuinely beats $\pi$ in negative log-likelihood ($\mathbb{E}[x_t] < 0$), a tiny second-order variance term $\frac{1}{2}\mathrm{Var}(x_t) > |\mathbb{E}[x_t]|$ systematically pushes $\mathbb{E}[\pi/h_\psi] > 1$, flipping $\mathbb{E}[1 - \pi/h_\psi] < 0$. Passing trajectories receive net negative advantages, failing trajectories receive net positive advantages, and training collapses.

---

## 3. A Surprise Identity: Nonparametric Group HCA *Is* GiGPO

A natural reaction to Wall 1 is: *"Why train a neural $h_\psi$ at all? In group-based RL like GiGPO, multiple trajectories pass through the same anchor state $s$. Can't we just estimate $\hat{h}(a \mid s, R)$ by counting in-group frequencies?"*

Let's do the exact algebra. Suppose $M$ trajectories pass through an anchor state $s$, yielding pairs $\{(a^{(i)}, R^{(i)})\}_{i=1}^M$, with $M_R$ trajectories achieving outcome $R$. Define the empirical group posterior and empirical policy:

$$\hat{h}(a \mid s, R) = \frac{N(s, a, R)}{M_R}, \qquad \hat{\pi}(a \mid s) = \frac{N(s, a)}{M}$$

Plug $\hat{h}$ and $\hat{\pi}$ into **All-Actions HCA** and average over the $M$ trajectories in the group:

$$\begin{aligned}
\frac{1}{M}\sum_{i=1}^M R^{(i)} \sum_{a} \Big(\hat{h}(a \mid s, R^{(i)}) - \hat{\pi}(a \mid s)\Big) \nabla_\theta \log \pi_\theta(a \mid s)
&= \frac{1}{M}\sum_R M_R \cdot R \sum_a \frac{N(s, a, R)}{M_R}\nabla_\theta \log \pi_\theta(a \mid s) - \bar{R}_s \cdot \frac{1}{M}\sum_{i=1}^M \nabla_\theta \log \pi_\theta(a^{(i)} \mid s) \\
&= \frac{1}{M}\sum_{i=1}^M \big(R^{(i)} - \bar{R}_s\big)\, \nabla_\theta \log \pi_\theta(a^{(i)} \mid s)
\end{aligned}$$

The $M_R$ factors cancel identically—**nonparametric group HCA is algebraically identical to GiGPO!** (The same holds for single-sample Return-HCA with $R \in \{0, 1\}$, where $1 - \hat{\pi}/\hat{h} = 1 - \hat{V}(s)/\hat{Q}(s,a)$, and weighting by $\hat{Q}(s,a)$ recovers $\hat{Q}(s,a) - \hat{V}(s)$.)

What if we keep the *true* LLM probability $\pi(a \mid s)$ in the numerator while using empirical counts $\hat{h}(a \mid s, R)$ in the denominator? On small groups it breaks immediately: if $M_+ = 5$ passing trajectories each emit a distinct action ($N=1$), then $\hat{h} = 1/5 = 0.2$; a confident good token with $\pi(a \mid s) = 0.9$ gets $1 - 0.9/0.2 = -3.5$, violently penalizing a winning action.

This identity clarifies the exact boundary of group-based credit assignment: **GiGPO is nonparametric HCA**, which buys you zero learned critics and zero $1/h$ blow-up—at the cost of requiring exact state collisions and large group sizes, which rarely happen in open-ended long-chain text.

---

## 4. OPD, OPSD, and SDPO as Pragmatic Engineering Compromises

Because parametric $h_\psi$ hits Walls 1–3 and nonparametric $\hat{h}$ requires state collisions, the On-Policy Distillation family makes **three deliberate compromises** that trade strict RL unbiasedness for dramatic practical efficiency:

1. **Replace the inverse posterior $h$ with a forward privileged teacher $q$**: Instead of learning how to reproduce bugs, leverage the pretrained LLM's strong in-context refinement or a stronger teacher's weights.
2. **Relax causality on $f$**:
   - **OPD**: $f$ lives inside a stronger teacher model's weights (e.g., an RL-trained or larger model $\pi_T$).
   - **OPSD**: $f$ is an external ground-truth solution $y^*$.
   - **SDPO**: $f$ is execution feedback, or even an independent successful sibling rollout $y'$ on the same prompt.

   *Note the theoretical break*: in exact HCA, an external reference $y^*$ or an independent rollout $y'$ is conditionally independent of the current trajectory's action $a$ given $s$, so the true Bayesian posterior $P^\pi(a \mid s, y') = \pi(a \mid s)$ and the HCA gradient vanishes to zero. OPD/OPSD/SDPO work precisely because they abandon the Bayesian posterior and treat $f$ as a privileged hint that induces $q \neq \pi$.
3. **Drop the outcome sign $R(o)$ and pick a divergence matched to the teacher gap**.

### The Forward KL vs. Reverse KL Spectrum

A subtle point often glossed over is why **exact HCA** derives Forward KL, **OPSD** (and full-logit SDPO implementations) often thrive with **Forward KL**, while **heterogeneous or single-sample OPD** defaults to **Reverse KL**.

Under student sampling $a \sim \pi$, write $r = q(a)/\pi(a)$. Three single-sample advantages correspond to minimizing three $f$-divergences (all sharing the same global optimum $\pi = q$):

| Single-sample advantage ($a \sim \pi$) | Minimized divergence | Behavior |
|---|---|---|
| $\log r = \log \frac{q(a)}{\pi(a)}$ | **Reverse KL** $\mathrm{KL}(\pi \| q)$ | Mode-seeking, low variance, zero importance ratio |
| $r - 1 = \frac{q(a)}{\pi(a)} - 1$ | **Forward KL** $\mathrm{KL}(q \| \pi)$ | Explodes whenever $\pi(a) \ll q(a)$ |
| $1 - \frac{1}{r} = 1 - \frac{\pi(a)}{q(a)}$ | **Pearson $\chi^2$** $\frac{1}{2}\chi^2(\pi \| q)$ | Same $1/q$ convexity explosion as Return-HCA |

This explains the entire empirical spectrum in one rule—**how far the teacher distribution sits from the student's own support**:

- **Exact HCA**: $h^*(\cdot \mid s, o)$ is $\pi$'s own posterior, so $\pi(a) = 0 \implies h^*(a) = 0$ (perfect support compatibility). Full-vocab Forward KL ($h - \pi$) is completely natural.
- **Same-weight self-distillation (OPSD / full-logit top-$K$ SDPO)**: $q$ shares weights with $\pi$ (differing only by privileged context $f$). Here full-vocab Forward KL is soft-label cross-entropy with bounded logit gradient $q - \pi \in [-1, 1]$—stable and entropy-preserving, whereas full-vocab Reverse KL can trigger premature entropy collapse.
- **Heterogeneous strong-teacher OPD / single-sample OPD**: When $\pi_T$ is a far stronger model (or when only 1-sample scalar log-probs are passed without top-$K$ logits), $\pi_T$ has severe capacity and support mismatch with $\pi$. Mode-covering Forward KL either destabilizes training or explodes via $q/\pi$, forcing the practical compromise to mode-seeking **Reverse KL** ($\log(\pi_T/\pi)$).

---

## 5. Can We Buy Back What OPD Compromised?

OPD's compromises are not free: dropping $R(o)$ blindly assumes $q$ is always better than $\pi$ (which fails on weak/base models or hard exploration tasks where the model cannot self-correct from feedback), and isolated per-token distillation ignores trajectory state.

Looking back across our unified map, three concrete directions stand out for buying back true RL credit assignment without paying the full cost of training a separate $h_\psi$:

1. **Trajectory-Aware Bayesian Recursion (OPPO, NeurIPS 2026)**: Keep OPD's zero-critic single extra forward pass $\log \hat{\lambda}_t = \log(q/\pi)$, but accumulate it in log-odds space along the trajectory:
   $$\ell_t = \ell_0 + \sum_{j < t} \log \hat{\lambda}_j, \qquad A_t = \sigma(\ell_t + \log \hat{\lambda}_t) - \sigma(\ell_t) \approx V_t(1 - V_t)\,\log \hat{\lambda}_t$$
   This turns isolated token distillation back into a bounded $Q_t - V_t \in (-1, 1)$ advantage—automatically silencing gradient noise once a trajectory is already won ($V_t \to 1$) or lost ($V_t \to 0$) and concentrating credit on pivotal decision points ($V_t \approx 0.5$).
2. **Reward-Gated / Bidirectional Self-Distillation**: Bring $R(o)$ verification back into SDPO so teacher updates are gated by actual outcome improvement—preventing weak models from distilling hallucinated fixes.
3. **Breaking GiGPO's State-Collision Bottleneck**: Instead of hard state hashing, bridge nonparametric HCA to open-ended reasoning via **hidden-state kernel smoothing** (soft grouping), **Empirical Bayes shrinkage** of $\hat{h}$ toward the known prior $\pi$, or **fixed-budget high-entropy prefix trees** that manufacture exact state overlaps precisely where the policy is most uncertain.

---

### Takeaway

RL policy gradients, Hindsight Credit Assignment, GiGPO, and On-Policy Distillation are not unrelated recipes. They live on one mathematical continuum governed by how we approximate the hindsight posterior $h^*(a \mid s, o)$—with parametric models (HCA), empirical group counts (GiGPO), privileged teachers (OPD/OPSD/SDPO), or recursive Bayesian log-odds (OPPO). Understanding which compromises each method makes tells you immediately where it will shine, where it will break, and what to fix next.
