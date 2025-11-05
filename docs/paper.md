Self-Supervised Goal-Reaching Results in Multi-Agent Cooperation and Exploration
Chirayu Nimonkar∗, Shlok Shah∗, Catherine Ji, Benjamin Eysenbach Princeton University
{chirayu, shlokshah, cj7280, eysenbach}@princeton.edu ∗Equal contribution
Abstract
For groups of autonomous agents to achieve a particular goal, they must engage in coordination and long-horizon reasoning. However, designing reward functions to elicit such behavior is challenging. In this paper, we study how self-supervised goal-reaching techniques can be leveraged to enable agents to cooperate. The key idea is that, rather than have agents maximize some scalar reward, agents aim to maximize the likelihood of visiting a certain goal. This problem setting enables human users to specify tasks via a single goal state rather than implementing a complex reward function. While the feedback signal is quite sparse, we will demonstrate that self-supervised goal-reaching techniques enable agents to learn from such feedback. On MARL benchmarks, our proposed method outperforms alternative approaches that have access to the same sparse reward signal as our method. While our method has no explicit mechanism for exploration, we observe that self-supervised multi-agent goal-reaching leads to emergent cooperation and exploration in settings where alternative approaches never witness a single successful trial.1
1 Introduction
Figure 1: In the multi-agent goal-reaching prob-lem, a collection of agents cooperates to maximize the likelihood of visiting a certain state. In this example, four agents coordinate to control an ant-like robot; each agent controls one leg (2 joints/leg). The goal is to coordinate so that the ant moves to a specific position (×). No rewards are given; no distance metrics are required.
Reinforcement learning (RL) has the potential to find novel strategies that solve complex tasks. From con-trolling fleets of autonomous vehicles to swarms of drones [7, 4], cooperative multi-agent RL [48, 36] has the potential to find strategies that are more robust, scalable, and efficient than single-agent strategies. However, finding novel strategies requires that human users do not pigeon-hole agents into known solutions with dense rewards. Learning from sparse rewards remains a key open problem in multi-agent RL.
In the area of single-agent RL, prior work has demon-strated that agents can learn from sparse rewards — or no reward at all — by leveraging self-supervised tech-niques [43, 1, 47, 18, 14]. Goal-reaching is a canon-ical example: a human user provides the agent with a goal observation, and the agent attempts to reach that goal as quickly as possible [25, 6, 10, 11, 45]. As the agent receives only a sparse reward upon reaching the goal, it is free to explore and experiment with different strategies for reaching the goal, including strategies that the human designer may not have envisioned. Importantly, prior work in this area has used self-supervised learning to make such sparse reward problems tractable [12, 25, 27, 44].
1Project website with code and videos: https://chirayu-n.github.io/gcmarl
The main aim of this paper is to study how self-supervised RL techniques can enable groups of agents to cooperate. We will focus on the problem of goal-conditioned multi-agent RL, where a single observation of a desired outcome specifies the task. This problem statement is appealing from a practitioner’s perspective (it removes the need for reward design). To study the efficacy of self-supervised learning, we combine insights from recent work on goal reaching in single-agent settings [16] and independent learning for MARL (IPPO [48]). Our algorithm specifies a shared goal and treats each agent as an independent (self-supervised) learner (with parameter sharing).
The key contribution of this paper is a demonstration that self-supervised goal-reaching is a tractable method for solving complex multi-agent tasks. In experiments, our proposed method achieves substantially higher performance than prior MARL algorithms. All algorithms are given the same sparse feedback. Ours is the only method to get nonzero reward in four environments, and almost triples the win-rate in the fifth. We find that our algorithm explores different coordination strategies over the course of learning, even in settings such as the StarCraft II Multi-Agent Challenge (2s3z, 8m, 6h v 8z, and 3s v 5z), where prior methods never observe a single success.
2 Related Work
Our work builds on prior work in goal-conditioned RL and independent learning for multi-agent RL [9]. In contrast to previous work in unsupervised and sparse-reward MARL, the bulk of which has focused on task-agnostic skill learning [23, 52] and explicit exploration mechanisms [34, 22, 30], our method learns and explores in a fully end-to-end fashion.
Independent Learning (IL) in MARL. Multi-agent reinforcement learning presents a fundamental choice for training: should agents learn together or separately? In independent learning, agents develop their policies without sharing information with each other [46]. Each agent sees only part of the environment and cannot observe what other agents are doing or “thinking” during training. Independent learning is different from centralized training approaches (CTDE), where agents share information during training. Methods like COMA and QMIX give agents access to the full environment state and let them share their policies and experiences [9, 17, 40]. After training ends, the agents still execute independently with only partial observations, but they benefit from the shared learning.
Our approach resembles Independent PPO, which takes a middle ground [48]. Agents learn inde-pendently but share the same actor and critic neural networks. This means all agents learn identical policies and value functions. The key difference from fully centralized methods is that the value function only uses each agent’s partial observations rather than the complete environment state. Surprisingly, this limitation actually helps performance. Independent PPO outperforms the fully centralized Multi-Agent PPO on complex StarCraft II benchmarks [48, 53]. Agents learn to co-operate without needing a centralized value function. This decentralized approach scales better to larger environments as well because it avoids the computational burden of processing global information [48].
Our method builds upon earlier work where agents learned independently while receiving rewards based on their estimated progress toward individual goals [33]. However, that work hand-designed easier sub-goals and rewards to help learning, while we tackle a single difficult goal directly.
Sparse Reward Methods in MARL. Prior sparse reward methods in MARL typically use intrinsic motivation and domain-guided search to generate interesting agent behavior in the absence of an explicit reward signal [22, 28, 30, 32, 24, 51]. MASER, for example, generates sub-goals for individual agents from a replay buffer [22]. CMAE instead commands collective goals by searching for infrequently visited states in projected space to encourage exploration [30]. LAIES provides intrinsic motivation for causally-meaningful actions, defined using domain knowledge in the cooperative setting [28]. More recently, methods have maximized diversity between successive joint policies [49] or maintained a set of joint policies that effectively spans large regions of the environment [50]. In contrast to these methods, our method does not implement any intrinsic motivation beyond the single commanded target goal. In addition, our method does not require separate domain-specific knowledge or intermediate sub-goals.
Goal-Conditioned Reinforcement Learning. Our work builds on a long line of prior goal-conditioned RL (GCRL) research [35, 25, 18], wherein a reinforcement learning agent attempts
2
to reach a commanded goal state. While sparse, the goal-conditioned setting is appealing from a user’s perspective because it lifts much of the burden of reward function design [19, 13]: instead of hand-designing and implementing a reward function, a user simply gives one example of the desired outcome. Prior self-supervised techniques for goal-reaching can tackle long-horizon sparse-reward problems [27, 15, 8, 16, 3, 29]. Our work extends these self-supervised techniques and observations to the multi-agent setting. Perhaps the most related work is LAGMA [34], which uses goal-conditioned trajectories as an intermediate step when maximizing an extrinsic reward; although our setting will be different as no extrinsic rewards will be provided.
3 Preliminaries
Before presenting the goal-conditioned multi-agent framing, we establish the necessary background in multi-agent RL and goal-conditioned learning.
Multi-agent RL (MARL). We consider a multi-agent RL problem with n agents. At each timestep t, each agent receives a local observation o
(i) t and outputs an action a
(i) t . Let s(i)t denote the
state of agent i, with observations generated according to an agent-specific observation function o (i) t ∼ Oi(o
(i) t | s(i)t ). The environment transitions according to the stochastic transition function
p(s (1:n) t+1 | st, a(1:n)t ) with initial state distribution p0(s
(1:n) 0 ). At each timestep, the agents collectively
receive a reward r(o(1:n)t , a (1:n) t ). The overall objective is to maximize the expected discounted sum
of these rewards:
max π(a
(i) t |o(i)t )
E
[ ∞∑ t=0
γtr(o (1:n) t , a
(1:n) t )
] . (1)
Following the IPPO paper [48], we will treat each agent as an independent policy π(a(i)t | o(i)t ) that takes actions based on its local observation o(i)t . The parameters are shared across the agents (i.e., each agent has an identical policy). We define a local Q-function for each agent:
Q(o (i) t , a
(i) t ) ≜ E
[ ∞∑ t′=t
γt ′−tr(o
(1:n) t , a
(1:n) t ) | o(i)t , a
(i) t
] . (2)
Here, the expectation is taken over the future actions of all agents.
Goal-Conditioned Reinforcement Learning (GCRL). We now introduce goal-conditioned RL in a single-agent setting, which will form the foundation for our multi-agent goal-reaching approach. In a goal-conditioned MDP, the initial state is sampled from some distribution s0 ∼ p0(s0) and following states are sampled from the environmental dynamics st+1 ∼ p(· | st, at). The algorithm learns a goal-conditioned policy π(at | st, s∗) given a target goal-state s∗. We can then define the discounted state occupancy measure [16, 38, 29, 20]:
ρπγ (sf ) ≜ (1− γ)
∞∑ t=0
γtpπt (st = sf ), (3)
where pπt (st = sf ) represents the probability of the agent being in state sf at time t. Following prior work [29], the objective is to maximize the probability of reaching the target goal state s∗:
max π
ρπγ (sk = s∗). (4)
This objective is equivalent to a standard discounted reward objective with r(st, at) = 1(st = s∗) in discrete settings and r(st, at) = p(s′ = s∗ | st, at) in continuous settings. Intuitively, this objective corresponds to maximizing the time spent in the goal state s∗. The corresponding critic is the conditional discounted state occupancy measure:
Q(st, at, g) ≜ ρπγ (st+ = s∗ | st, at).
3
4 Re-framing MARL as a Goal-Reaching Problem
We now define the multi-agent goal-reaching problem, building on the Dec-POMDP formalism from prior work [36, 48, 23, 34] and the GCRL framework [25, 35, 18]. Whereas the Dec-POMDP is typically defined in terms of a reward function, we will omit the rewards and instead include a space of goals.
We start by introducing the goals. Let G be a space of goals and let m(1:N) g : O(1:N) → G be a
mapping from the observation space of all agents to the collective goal space. Goals are defined in this way because the objective is typically not to reach a particular state, but rather to reach any state that satisfies a desired property (e.g., any state where the agents have successfully shot a basketball into a hoop).
Let pg(g) denote the distribution over goals used for data collection and evaluation. Many of our experiments will use pg(g) = δ(g = g∗), a Dirac distribution at one particular goal of interest (e.g., when all opponents have been defeated). Crucially, this choice of goal distribution eliminates the need to pre-define or adapt a goal curriculum, as done in prior work [30, 22, 34].
We command the agents to reach an element of the goal space and consider the objective achieved if the agents occupy a state that corresponds to the goal. As in the GCRL framework, the optimization objective is to maximize the probability of reaching the goal state, where the goal is a function of observations m(1:N)
g (o(1:N)) = g. Note that such mappings from full observations to relevant subsets of the observation for the goal are standard in problem settings from various prior works [27, 5, 30]. We explore relaxing this setting within Section D.1.
To cast the goal-reaching setting as a reinforcement learning problem, we define the reward as
r(o (1:N) t , a
(1:N) t ) =
{ 1 if m(1:N)
g (o (1:N) t ) = g
0 otherwise . (5)
This reward definition does not make sense in settings with continuous states, as hitting the goal would be a measure-0 event. Thus, for generality, we define the reward function as the likelihood of hitting the goal at the next time step:
r(o (1:N) t , a
(1:N) t ) = p(mg(o
(1:N) t+1 ) = g | o(1:N)
t , a (1:N) t ). (6)
These two reward functions are equivalent in expectation and thus result in equivalent optimization objectives (Eq. 1) [16]. In summary, the overall objective is:
max π(a(i)|o(i),g)
Epg(g),π(τ(1:N)|g)
[ ∞∑ t=0
γtr(o (1:N) t , a
(1:N) t )
] = max π(a(i)|o(i),g)
Epg(g)[ρ π γ (g)] (7)
where τ (i) is the sequence of observations and actions seen by agent i, π(τ (i)|g) refers to the probability of sampling such a sequence given policy π and goal g, and ρπγ (g) is the discounted state occupancy measure (Eq. 3). We note that using such a sparse, task-specific reward function is not new in MARL, and has been previously considered in a non-goal-conditioned setting [30, 51, 50]. However, the approach for solving this problem, which we present in the next section, differs from prior work by avoiding additional goal search, goal sampling, or use of task-specific goal knowledge [22, 28, 51].
5 Method: Independent CRL
We introduce an actor-critic algorithm for multi-agent goal reaching. Following prior work [48, 46], we will address the multi-agent setting by learning decentralized policies and Q-functions.
Critic objective. We will use a variant of contrastive RL (CRL) [16] to learn the Q-function, which is defined using a sparse goal-reaching reward (Eq. 6). CRL is a goal-conditioned RL (GCRL) method that uses a temporal contrastive objective to learn representations without requiring an external reward signal. At a high level, the aim of this method is to learn representations from data which capture the relatedness of state-action pairs and goals in the given multi-agent environment. The
4
core of this method consists of two learnable encoders ϕ(o, a) and ψ(g) that capture control-relevant temporal correlations between (o, a) and g. At optimum, the learned representations parameterize the conditional discounted state occupancy measure ρπ(g | o, a) (Eq. 3); this is our critic in the goal-conditioned setting. Intuitively, these representations should enable agents to perform exploration directed toward a goal even when that goal has never been achieved. Note that for environments with discrete actions, we use a variant of the Gumbel-Softmax trick (see Appendix C).
Formally, the (scaled) Q-function can be modeled as the exponential of the distance between two representations. Formally, we define the distance function as:
fϕ,ψ(o (i) t , a
(i) t , g) = −∥ϕ(o(i)t , a
(i) t )− ψ(g)∥2.
We learn these representations by optimizing the symmetric InfoNCE loss [5, 39], which reformulates the problem of learning relative probabilities as a classification task between different distributions. The symmetric InfoNCE loss (Eq. 8) relies on a batch of samples B with pairs (oi, ai), gi as positive examples and pairs (oi, ai), gj and (oj , aj), gi as negative examples, where gi are future states en-
countered after (oi, ai). Upon convergence, the classifier Cϕ,ψ((o, a), g) = log (
exp(fϕ,ψ(o,a,g))∑ exp(fϕ,ψ(o,a,g))
) learns temporal relationships between the underlying (o, a) and g. The full symmetric InfoNCE loss is as follows:
min ϕ,ψ
EB
[ −
∑|B|
i=1 log
( efϕ,ψ(oi,ai,gi)∑K j=1 e
fϕ,ψ(oi,ai,gj)
) −
∑|B|
i=1 log
( efϕ,ψ(oi,ai,gi)∑K j=1 e
fϕ,ψ(oj ,aj ,gi)
) + 0.01 ·R(ϕ, ψ)
] ,
(8)
where R(ϕ, ψ) ≜ log (∑K
j=1 efϕ,ψ(oi,ai,gj)
) + log
(∑K
j=1 efϕ,ψ(oj ,aj ,gi)
) .
The multi-agent setting involves multiple interacting agents’ states, observations, actions, and goals, thus admitting many different sampling schemes in the InfoNCE loss. Here, we choose to sample positive observation-action pairs and goal examples from the experiences of the same randomly-chosen agent. Negative samples are drawn uniformly at random over all agents’ goals, irrespective of identity. In other words, the trained critic prioritizes learning features that help agents distinguish goals encountered in their own futures from the randomly-drawn futures of all agents.
Mathematically, a classifier Cϕ,ψ trained over these distributions converges to an averaged Q-function over agents (see Eq. 2):
C∗ ϕ,ψ((o, a), g) ∝ ρmix
γ (mg(ot+) = g | ot, at),
where ρmix γ denotes the γ-discounted state occupancy measure (“local critic”) averaged over agents i
(“mixed critic”):
ρmix γ (mg(ot+) = g | ot, at) ≜
1
N
∑ i
ρ(i)γ (mg(o (i) t+) = g | o(i)t , a
(i) t ).
Thus, correctly learning this classifier enables any individual agent to choose actions that maximize the mixed probability of occupying a goal state, an approximation to the full goal-reaching objective (Eq. 7). Importantly, we assume that the overall goal g can be approximated as a function of local observations o(i). While not true in the general MARL setting, we found that this assumption leads to strong empirical performance in complex collaborative benchmarks.
Actor objective. We use a neural network policy πθ(a (i) t | o(i)t , g) that takes individual observations
oit and goal as input. We assume the agents are homogeneous, so the same policy is used for modeling all agents (i.e., we employ parameter sharing). Non-homogeneous tasks can be made homogeneous by including the agent index or type as part of the observation space.
Following single-agent CRL methods [16], we train the policy by maximizing the (marginal-weighted) expected critic over states and goals sampled from the replay buffer:
max π
E (o
(i) t ,g(i))∼B
a (i) t ∼π(a(i)t |o(i)t ,g(i))
[−∥ϕ(o(i)t , a (i) t )− ψ(g(i))∥2]. (9)
The policy should pick actions such that the current state-action pair is close to the goal state in representation space. Once again, observations and future goals are sampled from the trajectories of
5
Algorithm 1 Independent CRL is an actor-critic algorithm for multi-agent goal reaching.
Initialize policy πθ(a (i) t | o(i)t , g), decentralized critic fϕ,ψ(s
(i) t , a
(i) t , g) = ∥ϕ(o(i)t , a
(i) t ) − ψ(g)∥2, and
replay buffer B. while not converged do
Sample goal g ∼ pg(g) from the commanded goal distribution pg(g) = δg(g). Collect episode using (independent) policies π(a(i)t | o(i)t , g). Store episode {o(1:n)0 , a
(1:n) 0 , o
(1:n) 1 , a
(1:n) 1 , · · · } in buffer B.
Sample observations o(i)t , actions a(i)t , and achieved future goals g(i) from B. Update critic fϕ,ψ with temporal contrastive learning (Eq. 8). Update policy πθ(a
(i) t | o(i)t , g
(i) t ) to maximize the critic (Eq. 10).
end while return policy πθ(a
(i) t | s(i)t , g).
the same randomly-chosen agent, an approximation of the full MARL observations and actions over all agents. We show that maximizing this objective is equivalent to maximizing a lower bound on the full contrastive actor objective over all agents; further details are in Section E.
5.1 Algorithm Summary
We now summarize our complete algorithm, INDEPENDENT CRL, and provide pseudocode in Alg. 1. Independent CRL works in the online setting, alternating between collecting data and updating the actor and the critic. In order to update the actor and critic, a batch of state-action pairs are sampled from the replay buffer. We implement Independent CRL on top of JaxGCRL [5]. Code to reproduce our experiments is available in a code repository.2
6 Experiments
In this section, we aim to answer the following questions:
(Q1) How does the performance of Independent CRL compare to known MARL baselines, especially as the number of cooperating agents grows?
(Q2) How does Independent CRL perform in long-horizon tasks? (Q3) Do Independent CRL agents exhibit specialization? (Q4) How does the performance of Independent CRL compare to other MARL algorithms that
were specifically engineered to tackle the challenge of sparse rewards? (Q5) How does Independent CRL explore to solve these sparse learning tasks? (Q6) How does Independent CRL perform on continuous control tasks? (Q7) Does reframing a goal-reaching task as multi-agent make it harder or easier?
Figure 2: Multi-agent environments. MPE Tag [41], SMAX (SMAC) [41, 42], and multi-agent Ant [41].
We present all results with ±1σ error bars. The experiments (5 seeds per baseline per experiment) required 0.5-3 hours (ICRL, IPPO, and MAPPO) and 16 hours (MASER) per seed on a Tesla V100 GPU (32 GB). All exper-iments were run on an internal cluster. See Appendix A for a summary of all experiments and Appendix B for addi-tional experimental details.
6.1 Didactic Experiment: Teamwork on MPE Tag
Our first experiment aims to study whether our algorithm ICRL works at all. To test this, we choose a simple task where prior methods are known to work.
2https://github.com/Chirayu-N/gc-marl
6
0 10M 20M
Environment Steps
0
1000
5000
M ea
n E
pi so
de R
et ur
ns
3-Agent Tag
0 10M 20M
Environment Steps
0
3000
15000
6-Agent Tag
ICRL IPPO
Figure 3: “Tag” as a goal-reaching problem. We com-pare ICRL (ours) to IPPO on the Multi-Particle Agent Tag FACMAC Environment, including both the 3-agent setting (Left) and the 6-agent setting (Right). We observe that our method learns faster in both settings and reaches higher asymptotic returns in the 6-agent setting.
In the MPE Tag environment, predator agents must collide with (or “tag”) a faster prey. The environment is partially observed: if agents or landmarks are outside a fixed view radius, their observation gets masked with a placeholder value. We use the FACMAC (Factored Multi-Agent Centralized Policy Gradients) variant, where the prey uses a simple heuristic policy, so the environment is a fully cooperative Dec-POMDP [41, 37]. We use a modified version of MPE Tag FACMAC with 3 and 6 agents, no col-lisions, one prey, and two landmarks. We made these modifications to isolate the effects of scal-ing the number of predators. We do not modify the reward function as it is already sparse (+10 for every tag with the prey). We frame the goal as: set the distance of the nearest (observed) predator to the prey to zero. Mathematically, we set mg(o
(i) t ) as the distance between the closest
predator and prey, and estimate the goal g equal to the scalar 0. If the prey is not visible, this is set to an arbitrarily large value. The results are summarized in Figure 3.
Our results demonstrate that Independent CRL (ICRL) consistently performs well against baseline methods. On the MPE Tag task, Independent CRL matched or beat the performance of IPPO both qualitatively (via interesting formations and strategies) and quantitatively (gaining more rewards at its peak). While Independent CRL matched performance on the 3-agent environment, it exceeded the IPPO baseline on 6 agents, converging to an effective policy much more quickly.
6.2 Long-Horizon Cooperation While the MPE Tag experiments confirm performance on tasks where agents observe the goal-state frequently, intuitively, it is unclear whether this method should work on long-horizon tasks where the goal-state is only observed once after many (e.g. 50-100) steps. Can agents explore effectively for long periods without any feedback?
0 2M 4M 6M 8M 10M
Environment Steps
0.0
0.1
0.2
0.3
0.4
0.5
0.6
M ea
n W
in R
at e
SMACv2 5 Units
0 2M 4M 6M 8M 10M
Environment Steps
0.0
0.1
0.2
0.3
0.4
0.5
0.6
SMACv2 10 Units
ICRL (Ours) IPPO MAPPO
Figure 4: We compare ICRL (ours) to IPPO and MAPPO on the randomized 5-agent and 10-agent SMACv2 environments. Our approach learns faster than both baselines, achieving higher asymptotic returns than IPPO. IPPO’s win rate is effectively zero.
To answer this question, we evaluate the perfor-mance of ICRL on the StarCraft Multi-Agent Challenge (SMAC), a common benchmark in prior MARL work that pits a team of units against an enemy team [42]. Units have the abil-ity to move and shoot at enemies of their choice by selecting actions from a discrete space. For our experiments, we use SMAX, a JAX imple-mentation of a SMAC-like environment [41]. We test five classic SMAC environments: 3m, 2s3z, 6h v 8z, 8m, 3s v 5z, as well as an en-vironment featuring SMACv2 random position and unit type generation, which pits 5 agents against 5 enemies. We compare Independent CRL with the multi-agent baselines IPPO and MAPPO, both of which have been previously found to be effective on a variety of SMAC en-vironments [53]. We frame the goal as: reduce the sum of enemy healths to zero. Mathematically, this means that mg(0
(i) t ) is the sum of the enemy healths and the goal g is the scalar 0. If an enemy is
not observed, its full health is added to the sum. To ensure fair comparison with our goal-conditioned method, we provide the reward-driven baselines with a sparse reward (namely, a reward of 1 is given upon winning a battle).
We empirically observe (Figure 5) that results are very inconsistent for the non-goal conditioned methods on the SMAC environments, which often fail to see a single success throughout the entirety of a training run. Sometimes, as we see for MAPPO on the 3m environment, lucky successes may lead to enough signal to learn interesting behavior; however, in the absence of dense rewards, we
7
0 1 2 3 4 Environment Steps 1e7
0.0
0.2
0.4
0.6
0.8
1.0
3m
0 1 2 3 4 Environment Steps 1e7
0.0
0.2
0.4
0.6
0.8
1.0
2s3z
0 1 2 3 4 Environment Steps 1e7
0.0
0.2
0.4
0.6
0.8
1.0
6h_v_8z
0 1 2 3 4 Environment Steps 1e7
0.0
0.2
0.4
0.6
0.8
1.0
8m
0 1 2 3 4 Environment Steps 1e7
0.0
0.2
0.4
0.6
0.8
1.0
3s_v_5z
ICRL IPPO MAPPO
M ea
n W
in R
at e
Figure 5: Efficient learning on the StarCraft Multi-Agent Challenge (SMAX). We compare ICRL (our method) to IPPO and MAPPO on five settings from the SMAX benchmark. On the 3m setting, our method achieves a win rate that is ∼ 3× higher than MAPPO, while the IPPO baseline has a win rate of zero. On the 2s3z, 6h v 8z, 8m, and 3s v 5z settings, only our method achieves a non-zero win rate.
find that their exploration is very inconsistent. On the other hand, we find that Independent CRL is consistently able to identify successful policies early on in the training process, suggesting that the use of goal-conditioned representation learning enables it to perform effective multi-agent exploration with minimal supervision (a finding we will later validate qualitatively in Sec. 6.5).
As shown in Figure 4, on the 5-agent and 10-agent SMACv2 environments, we again find that our method is able to consistently learn how to coordinate to defeat the enemy, although with lower success than on the other environments. We see that our method is consistently able to learn more quickly than both IPPO and MAPPO—likely due to its directed exploration. While, for the 5-agent environment, MAPPO converges to a more successful policy on average, ICRL achieves a higher overall win-rate for the more challenging 10-agent version. Interestingly, we find that the reward-driven algorithms are better able to navigate the challenge of sparse reward learning on this environment than they do on the standard SMAC environments, even though the SMACv2 environments are generally thought to be more challenging. While IPPO fails to get even a single success on 3m, 2s3z, or 6h v 8z, it gets a non-trivial success rate on the SMACv2 environment. We suspect that the inherent stochasticity present in this environment may naturally encourage agents to explore more widely.
2s3z SMACv2 (5 units) SMACv2 (10 units) 0.0
0.5
1.0
Av er
ag e
W in
ra te
0.89
0.67
0.50
0.66 0.61
0.45
0.00 0.09
0.00
Self + Teammates Only Teammates None
Figure 6: Agents specialize in SMAC, using informa-tion about their player type to make decisions. Win rates decline as unit type information is progressively removed from agent observations: baseline (self + team-mate types), partial ablation (teammate types only), and full ablation (no type information).
A statistical significance test located in Ap-pendix D.2 shows that the probability of im-provement for ICRL compared to MAPPO is on average 94%.
6.3 Do Agents Specialize? Given that all agents use identical policy net-work architectures with unit type as the only distinguishing observation feature, one might expect uniform policy learning across different unit types. Yet prior research demonstrates that role specialization improves performance in co-operative multi-agent tasks [42, 48, 53]. Does our method learn to specialize?
To investigate this, we conduct an ablation study where we systematically remove unit type in-formation from agent observations. We com-pare three conditions: agents observing both their own and teammates’ unit types (baseline), agents observing only teammates’ unit types, and agents observing no unit type information. If ICRL relies on unit type specialization, we expect performance to degrade as this information is removed. Figure 6 demonstrates this expected performance decline on 2s3z and the SMACv2 5-unit and 10-unit environments (these are the only environments which include heterogeneous unit types).
8
Figure 8: How does ICRL learn to play StarCraft? We visualize the exploration strategies of (Top Row) ICRL (our method) and (Bottom Row) IPPO on the SMAX (2s3z) environment over 50 million training environment steps. We observe that the ICRL algorithm explores different coordination strategies over the course of learning.
Interestingly, there is a significantly smaller drop in performance when removing an agent’s own unit type from its observation, implying that information about the distribution of unit types across teammates is more relevant to task performance. The 0% win rate on 2s3z when removing all unit type information may seem counterintuitive, especially since the teammate unit type distribution does not provide extra information beyond agent’s unit type in this environment. We hypothesize that this outcome arises because the policy network was only exposed to a single team unit type configuration during training, and thus does not behave as expected under altered inputs.
6.4 Are hierarchical methods needed for high performance in sparse-rewards?
0 1M 2M 3M 4M 5M
Environment Steps
0
0.2
0.4
0.6
0.8
M ea
n W
in R
at e
Sparse-Reward Baseline on SMAC
ICRL (Ours) MASER
Figure 7: ICRL (Ours) vs. MASER on SMAC (2s3z), using sparse rewards. Our method achieves 60% win-rate by step 5M while MASER’s win-rate is negligible.
A long line of prior work suggests that hierarchi-cal approaches–methods that decompose long-horizon tasks into a sequence of shorter/easier problems–are crucial for solving long-horizon tasks, such as those in SMAC. Indeed, prior work [22] has found such designs highly effec-tive in the multi-agent setting. Our next exper-iment studies whether these design ingredients are required. To do this, we compare ICRL– which does not include any subgoals or intrinsic rewards–to MASER, a SOTA method that tack-les the challenge of sparse rewards by generating and assigning subgoals.
For fair comparison, both methods receive the same sparse rewards (+1 if win, 0 otherwise); this is sparser reward than presented in the original paper, which gives individual enemy reward bonuses and penalty for ally health loss. Again for fair comparison, we use feedforward networks for both methods. As shown in Fig. 7, ICRL achieves earlier wins with fewer samples, as well as an asymptotically higher win rate.
6.5 Emergent Exploration As shown so far in previous experiments, our method performs well in long-horizon tasks where there is no signal until the end of the episode. For this to occur, agents must explore effectively in the interim before receiving any signal about which methods actually lead to the goal. How does exploration occur before the algorithm has even observed a single success? By visualizing learned policies at various points along training, we can see how exploration emerges in training and what, if any, unique skills are learned.
Previous work discussed emergent self-directed exploration in the single-agent setting, showing that giving a single goal leads to effective exploration [29]. That paper demonstrates contrastive
9
representations are critical to learning useful skills before a single success is observed (a monolithic critic does not show directed exploration) [29]. By extension to the multi-agent setting, we suspect that commanding a single goal to independent CRL agents will also enable such directed exploration. We empirically find that the learned curriculum of skills from ICRL surpasses subgoal-generating MASER, mirroring results in the single-agent setting [29]. In general, we conclude, similar to previous work [29], that emergent exploration occurs under the following circumstances/conditions: (1) Environmental dynamics are learned in contrastive representations, (2) we command a single long-horizon goal for CRL (rather than many human-picked subgoals).
We use the 2s3z environment (Figure 8) to illustrate emergent exploration. We observe that agents learn basic skills (e.g., movement, attacking) and slowly pick up more advanced strategies. Initially, agents flee from the enemy units and get eliminated when they hit the boundary. We see agents explore moving directly away and downwards before learning to stay still and shoot the incoming enemy. Just before seeing 2 million environment steps, before the agents have seen the goal-state even once, agents have explored various fleeing strategies before exploring staying stationary and attacking. At step 4 million, we observe common StarCraft unit micromanagement techniques: units learn unique skills such as “kiting” (distracting an enemy by moving around just outside its shooting radius) and focus-fire (shooting consistently at the same unit) [41]. In 8 million steps, we see more optimized flocking behaviors such as splitting groups to more easily eliminate them. Units also learn to specialize by their unit type: despite training with shared parameters, the policy network learns unique behaviors (for example, staying back as a long-range stalker or closer melee as a zealot unit). By the end of training, the agents not only retain the most successful skills, but they also sync movements and focus-fire all at the same target. This is in contrast to behaviors that we observe are learned by non-goal conditioned methods, such as IPPO, which find it difficult to perform directed exploration without much signal. We instead see that during entire training runs, IPPO policies remain qualitatively similar and behave essentially randomly.
6.6 Tasks with Continuous Actions
0 1 2 3 4 5 6 Environment Steps 1e6
0
50
100
150
200
250
300
350
M ea
n E
pi so
de S
uc ce
ss es
Multi-Agent Ant
ICRL IPPO
Figure 9: Can ICRL solve continuous control tasks? We compare ICRL (ours) to IPPO for controlling a 4-legged robot: each leg’s joints are controlled by a sep-arate agent [41]. IPPO makes no progress, perhaps be-cause the sparse reward signal makes exploration chal-lenging.
The tasks we have investigated so far have featured straightforward control mechanisms. Many real-world tasks, however, have an orthog-onal dimension of complexity: manipulation of the agent in the physical world.
Multi-Agent MuJuCo factorizes classic control tasks such as ant and half-cheetah, giving each agent control over only a subset of the available joints and observability of only the nearest other agents [37]. Multi-Agent BRAX implements five of the Multi-Agent MuJuCo tasks [41]; we will use the Ant task (see Fig. 1).
We define the goal as controlling the Ant so that its center of mass is at the desired goal. We de-fine mg(o
(i) t ) to extract the Ant’s (x, y) position
and sample goals g ∈ R2 uniformly on a disk of radius 10m. The reason we chose this specific distribution is that it is used by the JaxGCRL benchmark [5] as the default goal distribution for the Ant task, making for a challenging but reasonable goal so that agents have to learn a non-trivial walking policy. For evaluation purposes, a success is measured as a time-step (out of a total 1000) when the agent is within 0.5 meters of the goal. While our method does not require rewards (it simply maximizes the likelihood of an event), the baselines use this success metric as a sparse reward.
The results, shown in Figure 9, show that our method is able to consistently reach the commanded goal on the sparse reward setting. IPPO struggles to get non-zero reward, likely because the sparsity of the task makes exploration challenging.
6.7 Reframing Single-Agent Problems as Multi-Agent Problems
10
0 1 2 3 4 5 6 Environment Steps 1e6
0
50
100
150
200
250
300
350
M ea
n E
pi so
de S
uc ce
ss es
Multi-Agent Ant
ICRL CRL
Figure 10: Is multi-agent RL harder than single-agent RL? For controlling a 4-legged robot [41], we compare (blue) controlling each of the 4 legs with a sep-arate agent to (green) controlling the legs with a single agent. Casting this as a multi-agent problem allows the agent to learn faster, highlighting how multi-agent prob-lems are not always more challenging than single-agent problems.
While multi-agent reinforcement learning (MARL) is typically viewed as an extension of single-agent RL—with multi-agent tasks consid-ered strictly harder versions of their single-agent counterparts—MARL can also be understood as making independence assumptions that cre-ate more structured search spaces. These inde-pendence structures, which enable more data-efficient learning and better generalization in other areas of machine learning [26], motivate us to turn the standard MARL problem on its head: Does treating a single-agent RL problem as a multi-agent problem allow us to learn more efficiently?
We compare our method versus contrastive RL [16] on the same ant task, summarized in Fig-ure 10. This helps answer: Does multi-agent cooperation pose another challenge on top of goal-conditioned policy learning?
Surprisingly, we observe that Independent CRL initially outperforms CRL. While it may seem that the factored and partially-observed multi-agent version of the task is necessarily more difficult, we find this is not the case. It appears that factoring the robot into various independently-controlled agents actually reduces the hypothesis space: instead of searching over all policies involving eight joints in the four legs, each agent can focus on controlling just two joints in its corresponding leg. This would imply trading off low variance (leading to faster learning and convergence) with higher bias (leading to worse overall performance). We empirically observe this exact trade-off: Independent CRL starts achieving success in 1 million steps (versus 2 million for CRL) but levels off while CRL continues improving.
7 Conclusion
In this paper, we have studied the problem of goal-reaching in multi-agent settings, a problem statement designed to lift the human burden of reward engineering. While this problem entails very sparse feedback, our experiments demonstrate that the proposed method can make progress on solving these tasks. We do not claim that our method is anywhere near the maximum possible performance, but rather offer these experiments as evidence that multi-agent goal-reaching is a tractable problem statement. Our hope is to encourage future work to study this appealing problem setting.
One intriguing observation, which we intend to study in future work, is that our independent CRL method appears to do effective exploration despite not having an explicit exploration mechanism. The fact that some prior methods never make any learning progress suggests that the good performance of our method cannot solely be explained by effective learning from successes, but also must partially be explained by a capacity to explore. This observation is in line with prior work in the single-agent setting [29], yet, to the best of our knowledge, there is still no theoretical explanation for why these self-supervised goal-reaching algorithms exhibit “emergent” exploration.
Limitations. Although formulating a problem as goal-reaching allows the task to be specified more easily via a single goal rather than a reward function, it may not always be clear how to specify certain tasks as goals. It is also possible for there to be different choices of G and mg that may be equally valid in expressing the goal, yet result in slightly different learning behaviors. See discussion in Appendix D.1.
Acknowledgments. Thanks to Colin Lu and Seth Karten for discussions about MARL. The experiments in this paper were done with the help of Princeton Research Computing, a consortium of groups led by the Princeton
11
Institute for Computational Science and Engineering (PICSciE) and the Office of Information Technology’s Research Computing at Princeton University.
References [1] Achiam, J., Edwards, H., Amodei, D., and Abbeel, P. (2018). Variational option discovery algorithms. arXiv
preprint arXiv:1807.10299.
[2] Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., and Bellemare, M. G. (2022). Deep reinforcement learning at the edge of the statistical precipice.
[3] Andrychowicz, M., Wolski, F., Ray, A., Schneider, J., Fong, R., Welinder, P., McGrew, B., Tobin, J., Pieter Abbeel, O., and Zaremba, W. (2017). Hindsight experience replay. Advances in neural information processing systems, 30.
[4] Baldazo, D., Parras, J., and Zazo, S. (2019). Decentralized Multi-Agent Deep Reinforcement Learning in Swarms of Drones for Flood Monitoring. In 2019 27th European Signal Processing Conference (EUSIPCO), pages 1–5. ISSN: 2076-1465.
[5] Bortkiewicz, M., Pałucki, W., Myers, V., Dziarmaga, T., Arczewski, T., Kuciński, L., and Eysenbach, B. (2024). Accelerating Goal-Conditioned RL Algorithms and Research. arXiv:2408.11052 [cs].
[6] Boyan, J. and Moore, A. (1994). Generalization in reinforcement learning: Safely approximating the value function. Advances in neural information processing systems, 7.
[7] Cao, Y., Yu, W., Ren, W., and Chen, G. (2012). An Overview of Recent Progress in the Study of Distributed Multi-agent Coordination. arXiv:1207.3231 [math].
[8] Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., and Mordatch, I. (2021). Decision transformer: Reinforcement learning via sequence modeling. Advances in neural information processing systems, 34:15084–15097.
[9] Claus, C. and Boutilier, C. (1998). The dynamics of reinforcement learning in cooperative multiagent systems. In Proceedings of the Fifteenth National/Tenth Conference on Artificial Intelligence/Innovative Applications of Artificial Intelligence, AAAI ’98/IAAI ’98, page 746–752, USA. American Association for Artificial Intelligence.
[10] Dayan, P. and Hinton, G. E. (1992). Feudal reinforcement learning. In Hanson, S., Cowan, J., and Giles, C., editors, Advances in Neural Information Processing Systems, volume 5. Morgan-Kaufmann.
[11] Dietterich, T. G. (1998). The maxq method for hierarchical reinforcement learning. In Proceedings of the Fifteenth International Conference on Machine Learning, ICML ’98, page 118–126, San Francisco, CA, USA. Morgan Kaufmann Publishers Inc.
[12] Ding, Y., Florensa, C., Abbeel, P., and Phielipp, M. (2019). Goal-conditioned imitation learning. Advances in neural information processing systems, 32.
[13] Dulac-Arnold, G., Mankowitz, D., and Hester, T. (2019). Challenges of real-world reinforcement learning. arXiv preprint arXiv:1904.12901.
[14] Eysenbach, B., Gupta, A., Ibarz, J., and Levine, S. (2019). Diversity is all you need: Learning skills without a reward function. In International Conference on Learning Representations.
[15] Eysenbach, B., Salakhutdinov, R., and Levine, S. (2021). C-learning: Learning to achieve goals via recursive classification. In International Conference on Learning Representations.
[16] Eysenbach, B., Zhang, T., Levine, S., and Salakhutdinov, R. (2022). Contrastive learning as goal-conditioned reinforcement learning. In Oh, A. H., Agarwal, A., Belgrave, D., and Cho, K., editors, Advances in Neural Information Processing Systems.
[17] Foerster, J., Farquhar, G., Afouras, T., Nardelli, N., and Whiteson, S. (2017). Counterfactual Multi-Agent Policy Gradients. arXiv:1705.08926 [cs].
[18] Ghosh, D., Gupta, A., Reddy, A., Fu, J., Devin, C. M., Eysenbach, B., and Levine, S. (2021). Learning to reach goals via iterated supervised learning. In International Conference on Learning Representations.
[19] Hadfield-Menell, D., Milli, S., Abbeel, P., Russell, S. J., and Dragan, A. (2017). Inverse reward design. Advances in neural information processing systems, 30.
12
[20] Ho, J. and Ermon, S. (2016). Generative adversarial imitation learning. Advances in neural information processing systems, 29.
[21] Jang, E., Gu, S., and Poole, B. (2016). Categorical reparameterization with gumbel-softmax. arXiv preprint arXiv:1611.01144.
[22] Jeon, J., Kim, W., Jung, W., and Sung, Y. (2022). Maser: Multi-agent reinforcement learning with subgoals generated from experience replay buffer. In International conference on machine learning, pages 10041–10052. PMLR.
[23] Jiang, Y., Shao, J., He, S., Zhang, H., and Ji, X. (2022). Spd: Synergy pattern diversifying oriented unsupervised multi-agent reinforcement learning. In Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., and Oh, A., editors, Advances in Neural Information Processing Systems, volume 35, pages 20661–20674. Curran Associates, Inc.
[24] Jo, Y., Lee, S., Yeom, J., and Han, S. (2024). Fox: formation-aware exploration in multi-agent reinforcement learning. In Proceedings of the Thirty-Eighth AAAI Conference on Artificial Intelligence. AAAI Press.
[25] Kaelbling, L. P. (1993). Learning to achieve goals. In IJCAI, volume 2, pages 1094–8. Citeseer.
[26] Koller, D. and Friedman, N. (2009). Probabilistic Graphical Models - Principles and Techniques. MIT Press.
[27] Lin, X., Baweja, H. S., and Held, D. (2019). Reinforcement learning without ground-truth state. arXiv preprint arXiv:1905.07866.
[28] Liu, B., Pu, Z., Pan, Y., Yi, J., Liang, Y., and Zhang, D. (2023). Lazy agents: A new perspective on solving sparse reward problem in multi-agent reinforcement learning. In Proceedings of the 40th International Conference on Machine Learning, volume 202 of Proceedings of Machine Learning Research, pages 21937– 21950. PMLR.
[29] Liu, G., Tang, M., and Eysenbach, B. (2024). A Single Goal is All You Need: Skills and Exploration Emerge from Contrastive RL without Rewards, Demonstrations, or Subgoals. arXiv:2408.05804 [cs].
[30] Liu, I.-J., Jain, U., Yeh, R. A., and Schwing, A. G. (2021). Cooperative exploration for multi-agent deep reinforcement learning. ArXiv, abs/2107.11444.
[31] Maddison, C. J., Mnih, A., and Teh, Y. W. (2016). The concrete distribution: A continuous relaxation of discrete random variables. arXiv preprint arXiv:1611.00712.
[32] Mahajan, A., Rashid, T., Samvelyan, M., and Whiteson, S. (2019). Maven: Multi-agent variational exploration. volume 32.
[33] Matarić, M. J. (1997). Reinforcement learning in the multi-robot domain. Autonomous Robots, 4(1):73–83.
[34] Na, H. and Moon, I.-C. (2024). Lagma: Latent goal-guided multi-agent reinforcement learning. In International Conference on Machine Learning, pages 37122–37140. PMLR.
[35] Newell, A., Shaw, J. C., and Simon, H. A. (1959). Report on a general problem solving program. In IFIP congress, volume 256, page 64. Pittsburgh, PA.
[36] Oliehoek, F. A., Amato, C., et al. (2016). A concise introduction to decentralized POMDPs, volume 1. Springer.
[37] Peng, B., Rashid, T., Witt, C. A. S. d., Kamienny, P.-A., Torr, P. H. S., Böhmer, W., and Whiteson, S. (2021). FACMAC: Factored Multi-Agent Centralised Policy Gradients. arXiv:2003.06709 [cs].
[38] Puterman, M. L. (1994). Markov Decision Processes: Discrete Stochastic Dynamic Programming. John Wiley & Sons, Inc., USA, 1st edition.
[39] Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al. (2021). Learning transferable visual models from natural language supervision. In International conference on machine learning, pages 8748–8763. PMLR.
[40] Rashid, T., Samvelyan, M., Witt, C. S. d., Farquhar, G., Foerster, J., and Whiteson, S. (2018). QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning. arXiv:1803.11485 [cs].
13
[41] Rutherford, A., Ellis, B., Gallici, M., Cook, J., Lupu, A., Ingvarsson, G., Willi, T., Hammond, R., Khan, A., Witt, C. S. d., Souly, A., Bandyopadhyay, S., Samvelyan, M., Jiang, M., Lange, R. T., Whiteson, S., Lacerda, B., Hawes, N., Rocktaschel, T., Lu, C., and Foerster, J. N. (2024). JaxMARL: Multi-Agent RL Environments and Algorithms in JAX. arXiv:2311.10090 [cs].
[42] Samvelyan, M., Rashid, T., Witt, C. S. d., Farquhar, G., Nardelli, N., Rudner, T. G. J., Hung, C.-M., Torr, P. H. S., Foerster, J., and Whiteson, S. (2019). The StarCraft Multi-Agent Challenge. arXiv:1902.04043 [cs].
[43] Shelhamer, E., Mahmoudieh, P., Argus, M., and Darrell, T. (2016). Loss is its own reward: Self-supervision for reinforcement learning. arXiv preprint arXiv:1612.07307.
[44] Sun, H., Li, Z., Liu, X., Zhou, B., and Lin, D. (2019). Policy continuation with hindsight inverse dynamics. Advances in Neural Information Processing Systems, 32.
[45] Sutton, R. S. (1995). Generalization in reinforcement learning: Successful examples using sparse coarse coding. Advances in neural information processing systems, 8.
[46] Tan, M. (1993). Multi-agent reinforcement learning: independent versus cooperative agents. In Proceedings of the Tenth International Conference on International Conference on Machine Learning, ICML’93, pages 330–337, San Francisco, CA, USA. Morgan Kaufmann Publishers Inc.
[47] Touati, A., Rapin, J., and Ollivier, Y. (2022). Does zero-shot reinforcement learning exist? arXiv preprint arXiv:2209.14935.
[48] Witt, C. S. d., Gupta, T., Makoviichuk, D., Makoviychuk, V., Torr, P. H. S., Sun, M., and Whiteson, S. (2020). Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge? arXiv:2011.09533 [cs].
[49] Xu, P., Zhang, J., and Huang, K. (2023a). Exploration via joint policy diversity for sparse-reward multi-agent tasks. In Elkind, E., editor, Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence, IJCAI-23, pages 326–334. International Joint Conferences on Artificial Intelligence Organization. Main Track.
[50] Xu, P., Zhang, J., and Huang, K. (2024). Population-based diverse exploration for sparse-reward multi-agent tasks. In Larson, K., editor, Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence, IJCAI-24, pages 283–291. International Joint Conferences on Artificial Intelligence Organization. Main Track.
[51] Xu, P., Zhang, J., Yin, Q., Yu, C., Yang, Y., and Huang, K. (2023b). Subspace-aware exploration for sparse-reward multi-agent tasks. Proceedings of the AAAI Conference on Artificial Intelligence, 37(10):11717– 11725.
[52] Yang, M., Yang, Y., Lu, Z., Zhou, W., and Li, H. (2023). Hierarchical multi-agent skill discovery. In Oh, A., Naumann, T., Globerson, A., Saenko, K., Hardt, M., and Levine, S., editors, Advances in Neural Information Processing Systems, volume 36, pages 61759–61776. Curran Associates, Inc.
[53] Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., and Wu, Y. (2022). The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games. arXiv:2103.01955 [cs].
14
A Main Experimental Results
Restatement (Experimental Setup). All experiments use sparse 0/1 rewards: +1 when in the goal state, 0 otherwise. For SMAX environments, the goal is to reduce enemy health to zero. For continuous control, the goals are spatial positions. We compare against IPPO, MAPPO, and MASER baselines using identical sparse reward signals.
Table 1 summarizes the main experimental results:
Environment (Metric) Task Approach Result
MPE Tag (Mean Episode Return)
3 Agents ICRL (Ours) 4704.62 ± 850.18 IPPO [48] 3643.21 ± 82.01
6 Agents ICRL (Ours) 16293.59 ± 2204.55 IPPO 5158.75 ± 1759.75
Multi-Agent Control (Mean Success Rate)
Ant ICRL (Ours) 270.63 ± 30.02 IPPO 6.94 ± 8.94
StarCraft Multi-Agent Challenge (SMAX) (Mean Win Rate)
3m ICRL (Ours) 0.94 ± 0.06 IPPO 0.00 ± 0.00 MAPPO [53] 0.36 ± 0.49
2s3z
ICRL (Ours) 0.95 ± 0.02 IPPO 0.00 ± 0.00 MAPPO 0.00 ± 0.00 MASER [22] 0.01 ± 0.02
6h v 8z ICRL (Ours) 1.00 ± 0.00 IPPO 0.00 ± 0.00 MAPPO 0.00 ± 0.00
8m ICRL (Ours) 0.84 ± 0.07 IPPO 0.00 ± 0.00 MAPPO 0.00 ± 0.00
3s v 5z ICRL (Ours) 0.95 ± 0.03 IPPO 0.00 ± 0.00 MAPPO 0.00 ± 0.00
Table 1: Maximum performance across environments. We report episode returns for MPE Tag, success rate for Multi-Agent Control, and win-rate for SMAX tasks. All values are reported as the maximum result ±1σ at the timestep the maximum result is achieved.
A.1 Addressing Low Baseline Performance on Sparse Rewards
To ensure fair comparisons in our goal-conditioned setting (where an agent only gets reward signal when in the goal state), we give all methods access to the same sparse rewards: +1 if in the goal state (e.g., win state in SMAX or the goal position in MABRAX Ant) and 0 otherwise.
The goal-conditioned 0/1 reward specification is a natural choice for any task-specific objective, where the successful completion of the task is a function of agent observations. Notably, the goal-conditioned reward does not need any domain-specific knowledge beyond the specification of the task itself. Unlike LAIES [28], we do not need to specify external states in fully cooperative settings, which would require domain-specific knowledge for different tasks. Furthermore, this 0/1 reward specification is not new and has been previously used to benchmark methods: other papers such as
15
CMAE [30] and LAIES [28] also use such a setting for their method comparisons, and find similarly low performance in their tested baselines (though the compared methods are different).
To address the concern that the IPPO and MAPPO baselines are not representative of the current SOTA in sparse reward settings (such as the goal-conditioned setting), we directly compare our method to MASER [22], a MARL algorithm designed for sparse reward that has shown superior performance to state-of-the-art MARL algorithms including QMIX [40], MAVEN [32], and COMA [17] without further signal from expert domain knowledge. ICRL outperforms MASER in the 0/1 reward setting (Figure 7). We believe at least one of the reasons for ICRL’s high relative performance on such sparse-signal environments is the method’s ability to explore effectively. This emergent exploration is discussed further in Section 6.5.
B Experimental Details
Restatement (Independent CRL Method). Our method treats each agent as an independent contrastive learner with shared parameters. The critic learns representations ϕ(o, a) and ψ(g) using the symmetric InfoNCE loss, while the actor maximizes E[−∥ϕ(o(i)t , a
(i) t ) − ψ(g)∥2] to
output actions that are close to the goal in representation space.
Code and hyperparameters for reproducing all experiments can be found in a code repository.3 We highlight some key hyperparameters in Table 2.
Hyperparameter Value Total Environment Steps 50,000,000 # Epochs 500 # Environments 256 (64) # Eval Environments 64
Actor LR 3e-4 Critic LR 3e-4 Alpha LR 3e-4
Batch Size 256 (64) Gamma 0.99 LogSumExp Penalty Coefficient 0.1
Max Replay Size 5,000 Min Replay Size 1,000 Unroll Length 62
Table 2: Independent CRL Hyperparameter Values for the MPE Tag, MABRAX, and SMAX environments. Note for the 6h v 8z SMAX environments, we needed to reduce environments and batch size (listed in parentheses) to avoid out-of-memory errors.
We found our method to be fairly robust: we did not perform any hyperparameter tuning across the various environments. One exception was for the larger SMAX environments, where we reduced the number of environments and batch size to avoid out-of-memory errors. For all experiments, we test all algorithms without RNNs. For our SMAX experiments, we use the available action mask for all algorithms.
3https://github.com/Chirayu-N/gc-marl
16
C Handling Discrete Actions
In our experiments, we use both environments with continuous actions and environments with discrete actions. For the discrete action tasks, we train the policy network with the Straight-Through Gumbel-Softmax trick [21, 31] for backpropagating gradients through the sampling of the discrete action. We make an unconventional choice by parameterizing our critic as a function of the soft actor output rather than the discrete action itself; empirically, we found that this slightly speeds up learning for our algorithm. By using the soft outputs in both the forward and backward pass during actor/critic optimization, we avoid approximating any gradients. Please refer to the code block below for further clarification.
hard_actions = jax.nn.one_hot(jax.nn.argmax(logits), num_actions) soft_actions = jax.nn.softmax(logits, axis=-1)
# CRITIC LOSS loss = critic_loss(obs, soft_actions, achieved_goals) # ours # loss = critic_loss(obs, hard_actions, achieved_goals) # conventional
# ACTOR LOSS loss = f(obs, soft_actions, achieved_goals) # ours # loss = f(obs, (hard_actions - soft_actions).detach() + # soft_actions, achieved_goals) # conventional
D Additional Experiments
D.1 Robustness to Not Specifying Goal-Space G and Goal-Mapping mg
Restatement (Multi-Agent Goal-Conditioned RL Problem). We consider a multi-agent RL problem where agents cooperate to reach a commanded goal state g ∈ G, with mapping mg : O → G from observations to goals. The goal-conditioned reward is defined as (for continuous states):
r(o (1:n) t , a
(1:n) t ) = P (mg(o
(1) t+1) = g | o(1:n)t , a
(1:n) t ),
with the overall objective being:
max π(a(i)|o(i),g)
Epg(g),π(τ(1:n)|g)
[ ∞∑ t=0
γtr(o (1:n t , a
(1:n) t )
]
In order to address the concern that picking a goal space G and mapping function mg requires user specification and, therefore, provides the method additional information, we test our method by using uninformative and non-task dependent choices of G and mg. We run our ablation experiment for the SMAX 2s3z environment. Relative to the other tested benchmarks, MPE Tag FACMAC and MABRAX, the SMAX implementation involves the most nontrivial mg: the mapping computes the sum over enemy healths, as opposed to a simple observation truncation (MABRAX) or translation of task reward into goal (MPE Tag). Thus, we believe the results presented here generalize over to other benchmarks.
We let G = O (the full observation space) and let mg = I (the identity map), and provide the method a single goal, commanding a state where every enemy health is 0 while filling out the remaining values using an arbitrary state from a previously collected trajectory. As seen in Figure 11, ICRL achieves non-trivial performance on this task—in fact, our method performs even better than it did with a human-selected choice of mg that isolates the enemy’s health. This shows that ICRL is robust to the choice of mg in a complex cooperative MARL benchmark and, in fact, may not need this specification at all to complete challenging tasks.
17
One hypothesis for why we observe these results is that the full observation provides additional contextual information that may be relevant to goal-reaching. While a manually-designed mg can help reduce dimensionality and focus learning on intuitive task-relevant observation features, it may inadvertently remove information that is useful in learning more complex environmental dynamics and coordination strategies.
Note that specifying mg naturally reflects that the goal is a property of observations, rather than a specific observation. For instance, although ICRL only receives a single example of the goal in this SMAX experiment, that example still overspecifies the goal: the real objective is to eliminate enemies, not to eliminate enemies and reach a randomly-specified state with goal-irrelevant observations. Thus, although the results in Figure 11 suggest mg is not necessary for ICRL’s performance, we keep the goal-mapping function so that our formulation aligns with the nature of real tasks.
0 2 4 6 8 Environment Steps 1e6
0.0
0.2
0.4
0.6
0.8
1.0
M ea
n W
in R
at e
Effect of Not Specifying mg (SMAX 2s3z)
specifying mg (original) uninformative mg
Figure 11: Specifying mg is not necessary for good performance. ±1σ error bars.
D.2 Probability of Improvement
In order to determine the statistical significance of our results, we use the probability of improvement, which is the chance that, in a randomly selected environment, a given algorithm performs better than another [2]. We compute the probability of improvement for ICRL compared to MAPPO over all SMAX environments using the max win rate across a training run as the measure of performance, and obtain an estimate of 0.94 with a 95% bootstrapped confidence interval of [0.85, 0.99]. When using the final episode win rate instead, we obtain an estimate of 0.86 with a 95% bootstrapped confidence interval of [0.73, 0.95]. In both cases, the probability of improvement compared to IPPO is 1.0.
E Details on Sampling Scheme
Restatement (Actor Objective). The Independent CRL actor objective is as follows:
max π
E o (i) t ,g(i)∼B
a (i) t ∼π(a(i)t |o(i)t ,g(i))
[−∥ϕ(o(i)t , a (i) t )− ψ(g(i))∥2]. (10)
where observations and future goals are sampled from the trajectories of the same randomly-chosen agent.
18
While the actor objective in Eq. 10 samples local observations, actions, and goals as opposed to multi-agent observations, actions, and goals, we can still use this objective as a proxy for the full CRL actor objective.
Concretely, we show here that a modification of Eq. 10 gives a lower bound on the full contrastive actor objective for a given buffer of multi-agent trajectories B, where the sampled goal is a function of all agent observations. The following is a generic statement for multi-agent replay buffers of the form B = {τ (1:N)}, where trajectories are defined over the full multi-agent observation space O(1:N) = ON and full action space A(1:N) = AN . Assumption E.1 (Actor independence). The joint policy π takes the form
π(a (1:N) t | o(1:N)
t , g) = ∏ i
π(a (i) t | o(i)t , g).
In words, each individual agent executes actions based on local observations. Assumption E.2 (Agent index). Agent index i is included in observation o(i), as is true in empirics. Lemma E.3. Let a modified version of the Independent CRL actor objective sample goals g that are a function of all agents’ collective observations o(1:N):
JπICRL, mod ≜ max π
E o (i) t ,g∼B
a (i) t ∼π(a(i)t |o(i)t ,g)
[−∥ϕ(o(i)t , a (i) t )− ψ(g)∥2]. (11)
where changes to Independent CRL (ICRL) are highlighted in teal.
We show that the modified ICRL is a lower bound on the full contrastive actor objective Eq. 12:
Jπfull ≜ max π
E o (1:N) t ,g∼B
a (1:N) t ∼π(a(1:N)
t |o(1:N) t ,g)
[−∥ϕfull(o (1:N) t , a
(1:N) t )− ψfull(g)∥2]. (12)
where ϕfull and ψfull denote the representations learned when sampling concatenated observations o(1:N) and goals g.
Proof. At convergence of the full InfoNCE loss, the critic ffull(o (1:N), a(1:N), g) captures the temporal
correlations between multi-agent observations, actions, and goals:
f∗full(o (1:N), a(1:N), g(1:N)) = −∥ϕ∗full(o
(1:N) t , a
(1:N) t )− ψ∗
full(g)∥2 (13)
= log ρfull(g | o(1:N)
t , a (1:N) t )
ρfull(g) . (14)
To understand objective Eq. 12 as a mutual information, we can reformulate this objective entirely in terms of the discounted goal-occupancy measure ρfull
γ (o(1:N), a(1:N), g) induced by the individual policy π(a(i) | o(i), g); we drop the γ subscript for simplicity. Let G,O(1:N), and A(1:N) denote the random variables describing samples (g, o(1:N)) ∼ B and a(1:N) ∼ π(· | o(1:N)
t , g). The full actor objective simplifies to the following:
Jπfull ≈ E o (1:N) t ,g∼B
a (1:N) t ∼π(·|o(1:N)
t ,g)
[ log
ρfull(g | o(1:N) t , a
(1:N) t )
ρfull(g)
] (15)
= E o (1:N) t ,g∼B
a (1) t ∼π(·|o(1)t ,g)...
[ log
ρfull(g | o(1:N) t , a
(1:N) t )
ρfull(g)
] (actor independence)
= I(G;O(1:N), A(1:N)). (16)
We can additionally define O(I) and A(I) as random variables describing samples o(i) ∼ B and a(i) ∼ π(· | o(i)t , g). The samples (o(i), g) are drawn from the mixed discounted state occupancy measure ρmix(o(i), g) with random variable (I) denoting the (uniformly sampled) agent index. Then, the Independent CRL actor objective can be written as the following (assuming critic convergence):
JπICRL, mod ≈ EiEo(i)t ,g∼ρmix(o,g)
a (i) t ∼π(·|o(i)t ,g)
[ log
ρmix(g | o(i)t , a (i) t )
ρmix(g)
] (17)
= I(G;O(I), A(I)). (18)
19
The LB follows using simple information theory inequalities:
Jπfull ≈ I(G;O(1:N), A(1:N)) (19)
≥ 1
N
∑ i
I(G;O(i), A(i)) (DPI)
= I(G;O(I), A(I) | I) (definition)
= I(G;O(I), A(I), I)− I(G; I)︸ ︷︷ ︸ =0, ind. of r.v. I
(chain rule)
= I(G;O(I), A(I)) (Assump. E.2) ≈ JπICRL, mod (20)
where both π on the LHS and RHS are functions of single observations and goals by the independence assumption.
Thus, the learned policy maximizes a mutual information that lower bounds the true desired mu-tual information. One cannot bound any distance between the learned policies without additional assumptions.
A final caveat is that ICRL does not directly use the collective goal in critic or actor sampling. Rather, ICRL samples agent-specific goals g(i) as a proxy for the collective goal g. While this leads to weaker theoretical motivation for the method, we found that this sampling scheme works well empirically in several challenging collaborative MARL tasks (see Section 6).
20