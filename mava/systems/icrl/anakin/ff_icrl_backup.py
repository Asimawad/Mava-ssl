# Copyright 2022 InstaDeep Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import time
from typing import Any, Callable, Dict, Tuple
from jumanji.types import StepType
import chex
import numpy as np
import flashbax as fbx
import hydra
import jax
import jax.lax as lax
import jax.numpy as jnp
import optax
from colorama import Fore, Style
from flashbax.buffers.flat_buffer import TrajectoryBuffer
from flax.core.scope import FrozenVariableDict
from jax import Array, tree
from jumanji.env import Environment, State
from omegaconf import DictConfig, OmegaConf
from mava.systems.icrl.types import (
    ICRLParams,
    OptStates,
    Networks,
    Optimisers,
    BufferState,
    LearnerState,
    Metrics,
)

import distrax
from mava.networks import SAEncoder, GoalEncoder, ICRLActor
from mava.types import MarlEnv, Observation
from mava.utils import make_env as environments
from mava.utils.checkpointing import Checkpointer
from mava.utils.config import check_total_timesteps
from mava.utils.jax_utils import unreplicate_batch_dim, unreplicate_n_dims
from mava.utils.logger import LogEvent, MavaLogger
from mava.utils.network_utils import get_action_head
from mava.utils.icrl_buffer import ReplayBufferState, TrajectoryUniformSamplingQueue
from mava.wrappers import episode_metrics
from mava.systems.icrl.types import Transition as ICRLTransition
from jumanji import specs


def init(
    cfg: DictConfig,
) -> Tuple[
    Tuple[Environment, Environment],
    Networks,
    Optimisers,
    TrajectoryUniformSamplingQueue,
    LearnerState,
    Array,
    MavaLogger,
    chex.PRNGKey,
    ]:
    """Initialize system by creating the envs, networks etc.

    Args:
    ----
        cfg: System configuration.

    Returns:
    -------
        Tuple containing:
            Tuple[Environment, Environment]: The environment and evaluation environment.
            Networks: Tuple of actor and critic networks.
            Optimisers: Tuple of actor, critic and alpha optimisers.
            TrajectoryBuffer: The replay buffer.
            LearnerState: The initial learner state.
            Array: The target entropy.
            MavaLogger: The logger.
            PRNGKey: The random key.

    """
    logger = MavaLogger(cfg)

    key = jax.random.PRNGKey(cfg.system.seed)
    devices = jax.devices()

    def replicate(x: Any) -> Any:
        """First replicate the update batch dim then put on devices."""
        x = tree.map(lambda y: jnp.broadcast_to(y, (cfg.system.update_batch_size, *y.shape)), x)
        return jax.device_put_replicated(x, devices)
    
    env, eval_env = environments.make(cfg)

    
    # Access directly (wrappers forward property access)
    obs_size = env.obs_size  # Total observation size: 129
    # For ICRL loss functions, obs_dim = everything except ultimate_goal
    # = base(127) + current_health(1) = 128
    obs_dim = obs_size - 1  # 128 (state part for loss functions)
    goal_start_idx = cfg.system.icrl.goal_start_idx  # 127
    goal_end_idx = cfg.system.icrl.goal_end_idx  # 128

    n_agents = env.num_agents
    num_envs_agents = n_agents * cfg.arch.num_envs
    action_dim = env.action_dim
    

    key, buffer_key, env_key, eval_env_key, actor_key, sa_key, g_key = jax.random.split(key, 7) # this is for icrl

    
    # Network initialization:
    actor = ICRLActor(action_size=action_dim)
    actor_params = actor.init(actor_key, jnp.ones([1, obs_size]))  # [1, obs_size]

    sa_encoder = SAEncoder()
    sa_encoder_params = sa_encoder.init(sa_key, jnp.ones([1, obs_dim]), jnp.ones([1, action_dim]))

    goal_encoder = GoalEncoder()
    goal_dim_actual = goal_end_idx - goal_start_idx
    goal_encoder_params = goal_encoder.init(g_key, jnp.ones([1, goal_dim_actual]))


    # ===== ENTROPY TUNING =====
    target_entropy = -cfg.system.target_entropy_scale * action_dim
    # target_entropy = jnp.repeat(target_entropy, n_agents).astype(float) 
    # target_entropy = target_entropy[jnp.newaxis, :]                     
    
    if cfg.system.autotune:
        # log_alpha = jnp.zeros_like(target_entropy)                      
        log_alpha = jnp.zeros(()) 
    else:
        log_alpha = jnp.log(cfg.system.init_alpha)
        # log_alpha = jnp.broadcast_to(log_alpha, target_entropy.shape)   
    
    # if cfg.system.autotune:
    #     log_alpha = jnp.zeros_like(target_entropy)
    # else:
    #     log_alpha = jnp.log(cfg.system.init_alpha)
    #     log_alpha = jnp.broadcast_to(log_alpha, target_entropy.shape)
    
    # ===== PACK PARAMETERS =====
    params = ICRLParams(
        actor=actor_params,
        sa_encoder=sa_encoder_params,
        goal_encoder=goal_encoder_params,
        log_alpha=log_alpha
    )
    
    # ===== CREATE OPTIMIZERS =====
    # NOTE: Original ICRL uses pure Adam with NO gradient clipping!
    
    # Actor optimizer
    actor_opt = optax.adam(cfg.system.policy_lr)
    actor_opt_state = actor_opt.init(params.actor)
    
    # Critic optimizer (for BOTH encoders - they're updated together)
    critic_opt = optax.adam(cfg.system.q_lr)
    critic_params_dict = {"sa_encoder": params.sa_encoder, "goal_encoder": params.goal_encoder}
    critic_opt_state = critic_opt.init(critic_params_dict)
    
    # Alpha optimizer
    alpha_opt = optax.adam(cfg.system.alpha_lr)
    alpha_opt_state = alpha_opt.init(params.log_alpha)
    
    # Pack optimizer states
    opt_states = OptStates(actor_opt_state, critic_opt_state, alpha_opt_state)
    

    # Distribute params and opt states across all devices
    params = replicate(params)
    opt_states = replicate(opt_states)

    
    #Replay Buffer
    dummy_obs = jnp.zeros((obs_size,))
    dummy_action = jnp.zeros((action_dim,))
    # Create replay buffer
    
    dummy_transition = ICRLTransition(
        observation=dummy_obs,
        action=dummy_action,
        reward=0.0,
        discount=0.0,
        extras={
            "state_extras": {
                "truncation": 0.0,
                "seed": 0.0,
            }        
        },
    )
    

    def jit_wrap(buffer):
        buffer.insert_internal = jax.jit(buffer.insert_internal)
        buffer.sample_internal = jax.jit(buffer.sample_internal)
        return buffer
    

    replay_buffer = jit_wrap(
            TrajectoryUniformSamplingQueue(
                max_replay_size=cfg.system.buffer_size,
                dummy_data_sample=dummy_transition,
                sample_batch_size=cfg.system.batch_size,
                num_envs=num_envs_agents,
                episode_length=cfg.system.episode_length,
            )   
        )
    buffer_state = jax.jit(replay_buffer.init)(buffer_key)
    
    buffer_state = replicate(buffer_state)
    networks = (actor, sa_encoder, goal_encoder)
    optims = (actor_opt, critic_opt, alpha_opt)

    # Reset env.
    n_keys = cfg.arch.num_envs * cfg.arch.n_devices * cfg.system.update_batch_size
    key_shape = (cfg.arch.n_devices, cfg.system.update_batch_size, cfg.arch.num_envs, -1)
    key, reset_key = jax.random.split(key)
    reset_keys = jax.random.split(reset_key, n_keys)
    reset_keys = jnp.reshape(reset_keys, key_shape)

    # Keys passed to learner
    first_keys = jax.random.split(key, (cfg.arch.n_devices * cfg.system.update_batch_size))
    first_keys = first_keys.reshape((cfg.arch.n_devices, cfg.system.update_batch_size, -1))

    env_state, first_timestep = jax.pmap(  # devices
        jax.vmap(  # update_batch_size
            jax.vmap(env.reset),  # num_envs
            axis_name="batch",
        ),
        axis_name="device",
    )(reset_keys)
    first_obs = first_timestep.observation

    t = jnp.zeros((cfg.arch.n_devices, cfg.system.update_batch_size), dtype=int)

    # Initial learner state.
    learner_state = LearnerState(
        first_obs, env_state, buffer_state, params, opt_states, t, first_keys
    )
    
    return (env, eval_env), networks, optims, replay_buffer, learner_state, target_entropy, logger, key



def make_update_fns(
    cfg: DictConfig,
    env: MarlEnv,
    networks: Networks,
    optims: Optimisers,
    rb: TrajectoryUniformSamplingQueue,
    target_entropy: chex.Array,
    ) -> Tuple[
        Callable[[LearnerState], Tuple[LearnerState, Metrics]],
        Callable[[LearnerState], Tuple[LearnerState, Tuple[Metrics, Metrics]]],
    ]:
    """Create the update functions for ICRL learner.
    
    Returns:
    -------
        Tuple of (explore_fn, update_fn).
    """
    
    actor_net, sa_encoder, goal_encoder = networks
    actor_opt, critic_opt, alpha_opt = optims
    
    # Dimensions from config and env
    obs_size = env.obs_size  # 129 total
    # For ICRL loss functions, obs_dim = everything except ultimate_goal = 128
    obs_dim = obs_size - 1  # 128 (base + current_health)
    goal_start_idx = cfg.system.icrl.goal_start_idx  # 127
    goal_end_idx = cfg.system.icrl.goal_end_idx      # 128
    
    # Multi-agent dimensions (needed for flattening)
    n_agents = env.num_agents  # 5 for 2s3z
    action_dim = env.action_dim  # 10 for SMAX
    num_envs_agents = n_agents * cfg.arch.num_envs  # 80 for default config
    
    
    
    # =====================================================================
    # LOSS FUNCTIONS
    # =====================================================================

    def critic_loss_fn(
        critic_params: Dict,
        obs: Array,
        action: Array,
    ) -> Tuple[Array, Metrics]:
        """InfoNCE contrastive loss for critic."""
        sa_encoder_params = critic_params["sa_encoder"]
        g_encoder_params = critic_params["goal_encoder"]
        
        # Extract base state (without goal)
        state = obs[:, :obs_dim]  # [batch, obs_dim]
        
        # Extract goal (current_health or current_health + ultimate_goal)
        goal = obs[:, obs_dim:]  # [batch, goal_size]
        
        # Compute embeddings
        sa_repr = sa_encoder.apply(sa_encoder_params, state, action)  # [batch, 64]
        g_repr = goal_encoder.apply(g_encoder_params, goal)            # [batch, 64]
        
        # InfoNCE: compute pairwise distances
        # logits[i,j] = -distance(sa_repr[i], g_repr[j])
        logits = -jnp.sqrt(
            jnp.sum((sa_repr[:, None, :] - g_repr[None, :, :]) ** 2, axis=-1)
        )  # [batch, batch]
        
        # InfoNCE loss: maximize diagonal (positive pairs), minimize off-diagonal
        critic_loss = -jnp.mean(
            jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1)
        )
        
        # Logsumexp regularization
        logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
        critic_loss += cfg.system.logsumexp_penalty_coeff * jnp.mean(logsumexp ** 2)
        
        # Metrics
        I = jnp.eye(logits.shape[0])
        correct = jnp.argmax(logits, axis=1) == jnp.argmax(I, axis=1)
        logits_pos = jnp.sum(logits * I) / jnp.sum(I)
        logits_neg = jnp.sum(logits * (1 - I)) / jnp.sum(1 - I)
        
        loss_info = {
            "critic_loss": critic_loss,
            "categorical_accuracy": jnp.mean(correct),
            "logits_pos": logits_pos,
            "logits_neg": logits_neg,
            "logsumexp": logsumexp.mean(),
        }
        
        return critic_loss, loss_info
    

    def actor_loss_fn(
        actor_params: FrozenVariableDict,
        critic_params: Dict,
        log_alpha: Array,
        obs: Array,          # [batch, obs_size] from buffer
        key: chex.PRNGKey,
        use_discrete: bool,  # From config
    ) -> Tuple[Array, Array]:
        """Actor loss: maximize Q-value (minimize distance to goal).
        
        Supports both continuous and discrete actions.
        """
        
        # Extract base state (no goal)
        state = obs[:, :obs_dim]  # [batch, 128] = [base(127), current_health(1)]
        
        # Extract FUTURE goal (already relabeled by buffer at position [128:])
        future_goal = obs[:, obs_dim:]  # [batch, goal_size] = [future_health]
        
        # Reconstruct observation for actor
        actor_obs = jnp.concatenate([state, future_goal], axis=1)  # [batch, obs_size]
        
        # ===== FORWARD PASS THROUGH ACTOR =====
        means, log_stds = actor_net.apply(actor_params, actor_obs)
        # means: [batch, action_dim]
        # log_stds: [batch, action_dim]
        
        # ===== BRANCH: CONTINUOUS OR DISCRETE =====
        if not use_discrete:
            # ===== CONTINUOUS ACTIONS =====
            # Convert log_std to std
            stds = jnp.exp(log_stds)
            
            # Sample using reparameterization trick
            x_ts = means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype)
            
            # Squash to [-1, 1]
            action = jnp.tanh(x_ts)
            
            # Compute log probability
            log_prob = jax.scipy.stats.norm.logpdf(x_ts, loc=means, scale=stds)
            # Correct for tanh squashing
            log_prob -= jnp.log((1 - jnp.square(action)) + 1e-6)
            # Sum across action dimensions
            log_prob = log_prob.sum(-1)  # [batch]
            
        else:
            # ===== DISCRETE ACTIONS =====
            # Treat means as logits
            pi = distrax.Categorical(logits=means)
            
            # Sample discrete action
            action_idx = pi.sample(seed=key)  # [batch]
            
            # Compute log probability
            log_prob = pi.log_prob(action_idx)  # [batch]
            
            # Convert to one-hot for critic
            action = jax.nn.one_hot(action_idx, means.shape[1])  # [batch, action_dim]
        
        # ===== EVALUATE ACTION USING CRITIC =====
        sa_encoder_params = critic_params["sa_encoder"]
        g_encoder_params = critic_params["goal_encoder"]
        
        # Compute embeddings
        sa_repr = sa_encoder.apply(sa_encoder_params, state, action)  # [batch, 64]
        g_repr = goal_encoder.apply(g_encoder_params, future_goal)    # [batch, 64]
        
        # Q-value = negative Euclidean distance
        qf_pi = -jnp.sqrt(jnp.sum((sa_repr - g_repr) ** 2, axis=-1))  # [batch]
        
        # ===== ACTOR LOSS =====
        # Entropy-regularized policy gradient
        actor_loss = jnp.mean(jnp.exp(log_alpha) * log_prob - qf_pi)
        
        return actor_loss, log_prob

    def alpha_loss_fn(log_alpha: Array, log_prob: Array) -> Array:
        """Entropy coefficient loss (automatic temperature tuning)."""
        alpha = jnp.exp(log_alpha)
        # We want entropy to stay near target_entropy
        alpha_loss = alpha * jnp.mean(lax.stop_gradient(-log_prob - target_entropy))
        return jnp.mean(alpha_loss)
    
    # =====================================================================
    # UPDATE FUNCTIONS
    # =====================================================================
    
    # ===== UPDATE FUNCTIONS =====
    
    def update_critic(
        params: ICRLParams,
        opt_states: OptStates,
        obs: Array,
        action: Array,
        key: chex.PRNGKey,
    ) -> Tuple[ICRLParams, OptStates, Metrics]:
        """Update critic (SA encoder + Goal encoder)."""
        critic_params = {"sa_encoder": params.sa_encoder, "goal_encoder": params.goal_encoder}
        
        # Compute loss and gradients
        (loss, loss_info), grads = jax.value_and_grad(critic_loss_fn, has_aux=True)(
            critic_params, obs, action
        )
        
        # Average gradients across devices only (original has no pmean at all, but we need device sync)
        grads, loss_info = lax.pmean((grads, loss_info), axis_name="device")
        # Removed second pmean over batch - was dividing gradients too much!
        
        # Apply updates
        updates, new_critic_opt_state = critic_opt.update(grads, opt_states.critic)
        new_critic_params = optax.apply_updates(critic_params, updates)
        
        # Unpack updated params
        new_params = params._replace(
            sa_encoder=new_critic_params["sa_encoder"],
            goal_encoder=new_critic_params["goal_encoder"]
        )
        new_opt_states = opt_states._replace(critic=new_critic_opt_state)
        
        return new_params, new_opt_states, loss_info
    

    def update_actor_and_alpha(
        params: ICRLParams,
        opt_states: OptStates,
        obs: Array,
        key: chex.PRNGKey,
    ) -> Tuple[ICRLParams, OptStates, Metrics]:
        """Update actor and alpha (entropy coefficient)."""
        
        actor_key, alpha_key = jax.random.split(key)
        
        # ===== UPDATE ACTOR =====
        critic_params = {
            "sa_encoder": params.sa_encoder, 
            "goal_encoder": params.goal_encoder
        }
        
        # Compute actor loss and gradients
        (actor_loss, log_prob), actor_grads = jax.value_and_grad(
            actor_loss_fn, has_aux=True
        )(
            params.actor,
            critic_params,
            params.log_alpha,
            obs,
            actor_key,
            cfg.system.discrete_actions,  # Pass from config
        )
        
        # Average gradients across devices only
        actor_loss, actor_grads = lax.pmean((actor_loss, actor_grads), axis_name="device")
        # Removed second pmean over batch - was dividing gradients too much!
        
        # Apply updates
        actor_updates, new_actor_opt_state = actor_opt.update(actor_grads, opt_states.actor)
        new_actor_params = optax.apply_updates(params.actor, actor_updates)
        
        # ===== UPDATE ALPHA (if autotuning) =====
        alpha_loss = 0.0
        new_log_alpha = params.log_alpha
        new_alpha_opt_state = opt_states.alpha
        
        if cfg.system.autotune:
            alpha_loss, alpha_grads = jax.value_and_grad(alpha_loss_fn)(
                params.log_alpha, log_prob
            )
            
            # Average gradients across devices only
            alpha_loss, alpha_grads = lax.pmean((alpha_loss, alpha_grads), axis_name="device")
            # Removed second pmean over batch - was dividing gradients too much!
            
            # Apply updates
            alpha_updates, new_alpha_opt_state = alpha_opt.update(alpha_grads, opt_states.alpha)
            new_log_alpha = optax.apply_updates(params.log_alpha, alpha_updates)
        
        # ===== PACK RESULTS =====
        new_params = params._replace(
            actor=new_actor_params,
            log_alpha=new_log_alpha
        )
        new_opt_states = opt_states._replace(
            actor=new_actor_opt_state,
            alpha=new_alpha_opt_state
        )
        
        loss_info = {
            "actor_loss": actor_loss,
            "alpha_loss": alpha_loss,
            "log_alpha": new_log_alpha,
            "entropy": -log_prob.mean(),
        }
        
        return new_params, new_opt_states, loss_info
    
    # ===== TRAINING LOOP =====
    
    def train(
        carry: Tuple[BufferState, ICRLParams, OptStates, int, chex.PRNGKey],
        _: Any,
        ) -> Tuple[Tuple[BufferState, ICRLParams, OptStates, int, chex.PRNGKey], Metrics]:
        """Single training step: sample from buffer and update networks."""
        buffer_state, params, opt_states, t, key = carry
        key, sample_key, critic_key, actor_key = jax.random.split(key, 4)

        # Sample from buffer
        buffer_state, transitions = rb.sample(buffer_state)
    
        # Apply hindsight relabeling (flatten_crl_fn)
        batch_keys = jax.random.split(sample_key, transitions.observation.shape[0])
        transitions = jax.vmap(
            TrajectoryUniformSamplingQueue.flatten_crl_fn,
            in_axes=(None, 0, 0)
        )(
            (cfg.system.gamma, obs_dim, goal_start_idx, goal_end_idx),
            transitions,
            batch_keys
        )
        
        # Reshape with Fortran order (like original)
        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:], order="F"),
            transitions,
        )
        
        # Randomly permute transitions
        perm_key, sample_key = jax.random.split(sample_key)
        permutation = jax.random.permutation(perm_key, len(transitions.observation))
        transitions = jax.tree_util.tree_map(lambda x: x[permutation], transitions)
        
        # Truncate to make it divisible by batch_size
        total_samples = transitions.observation.shape[0]
        num_batches = total_samples // cfg.system.batch_size
        truncated_samples = num_batches * cfg.system.batch_size
        transitions = jax.tree_util.tree_map(lambda x: x[:truncated_samples], transitions)
        
        # Reshape into batches of batch_size (like original!)
        # This is CRITICAL - without it, we process all samples at once!
        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (num_batches, cfg.system.batch_size) + x.shape[1:]),
            transitions,
        )
        
        # Now transitions.observation has shape [num_batches, batch_size, obs_dim]
        # We need to scan over these batches
        
        def sgd_step(carry, batch_transitions):
            """Process one mini-batch."""
            params, opt_states, key = carry
            key, critic_key, actor_key = jax.random.split(key, 3)
            
            # Extract obs and action for this batch
            obs = batch_transitions.observation  # [batch_size, obs_dim]
            action = batch_transitions.action    # [batch_size, action_dim]
            
            # Update critic
            params, opt_states, critic_metrics = update_critic(
                params, opt_states, obs, action, critic_key
            )
            
            # Update actor and alpha
            params, opt_states, actor_metrics = update_actor_and_alpha(
                params, opt_states, obs, actor_key
            )
            
            metrics = critic_metrics | actor_metrics
            return (params, opt_states, key), metrics
        
        # Scan over mini-batches
        (params, opt_states, _), metrics = lax.scan(
            sgd_step, 
            (params, opt_states, key), 
            transitions
        )
        
        return (buffer_state, params, opt_states, t, key), metrics
    
    # =====================================================================
    #                               ACTING LOOP
    # =====================================================================


    def _flatten_ea(x, n_envs, n_agents):
        """Make x either (E,) or (E,A) → (E*A,), JAX-friendly."""
        x2 = jnp.reshape(x, (n_envs, -1))              # (E, 1) or (E, A)
        factor = n_agents // x2.shape[1]               # 1 if A, or A if 1
        x2 = jnp.tile(x2, (1, factor))                 # (E, A)
        return jnp.reshape(x2, (n_envs * n_agents,))   # (E*A,)

    def env_step_and_transition(
        env_action_flat: Array,         # what the env should consume:
                                        #   discrete: (num_envs*num_agents,) int
                                        #   continuous: (num_envs*num_agents, action_dim) float
        trans_action_flat: Array,       # what we store in the buffer:
                                        #   discrete: one-hot (num_envs*num_agents, action_dim)
                                        #   continuous: same as env_action_flat
        obs_flat: Array,                # (num_envs*num_agents, obs_size)
        obs: Observation,               # original structured obs (for next_obs shape)
        env_state: State,
    ) -> Tuple[Observation, State, ICRLTransition, Dict]:
        """One env step; returns the per-step Transition.

        - Shapes passed to env.step are fixed to what the env expects.
        - Actions stored in the buffer are `trans_action_flat`.
        """
        discrete = _is_discrete_action_spec(env.action_spec)

        if discrete:
            # env_action_flat must be integer indices (N = num_envs*num_agents)
            # reshape to (num_envs, num_agents)
            action_shaped = env_action_flat.reshape(cfg.arch.num_envs, env.num_agents)
        else:
            # continuous vectors → reshape to (num_envs, num_agents, action_dim)
            action_shaped = env_action_flat.reshape(cfg.arch.num_envs, env.num_agents, -1)

        # vectorized step over envs
        env_state, timestep = jax.vmap(env.step, in_axes=(0, 0))(env_state, action_shaped)
        next_obs = timestep.observation

        E = cfg.arch.num_envs
        A = env.num_agents

        # rewards/discount may be (E,) or (E,A) → normalize to (E*A,)
        rewards_flat  = _flatten_ea(timestep.reward,   E, A)
        discount_flat = _flatten_ea(timestep.discount, E, A)

        # extras; fall back to per-env zeros with same shape as reward, then flatten
        trunc = timestep.extras.get("truncation", jnp.zeros_like(timestep.reward))
        seed  = timestep.extras.get("seed",       jnp.zeros_like(timestep.reward))

        trunc_flat = _flatten_ea(trunc, E, A)
        seed_flat  = _flatten_ea(seed,  E, A)

        metrics = timestep.extras.get("episode_metrics", {}) | timestep.extras.get("env_metrics", {})

        transition = ICRLTransition(
            observation=obs_flat,            # (num_envs*num_agents, obs_size)
            action=trans_action_flat,        # stored-for-learning format
            reward=rewards_flat,             # (num_envs*num_agents,)
            discount=discount_flat,          # (num_envs*num_agents,)
            extras={"state_extras": {"truncation": trunc_flat, "seed": seed_flat}},
        )
        return next_obs, env_state, transition, metrics

        
    def act_once(
        carry: Tuple[FrozenVariableDict, Observation, State, chex.PRNGKey],
        _
    ) -> Tuple[Tuple[FrozenVariableDict, Observation, State, chex.PRNGKey], Tuple[ICRLTransition, Dict]]:
        actor_params, obs, env_state, key = carry
        key, act_key = jax.random.split(key)

        obs_flat = obs.agents_view.reshape(-1, obs_size)  # (num_envs*num_agents, obs_size)
        means, log_stds = actor_net.apply(actor_params, obs_flat)

        discrete = _is_discrete_action_spec(env.action_spec)
        if discrete:
            # logits → categorical sample of indices for env
            pi = distrax.Categorical(logits=means)
            action_idx_flat = pi.sample(seed=act_key)                     # (N,), int
            # one-hot for the buffer
            trans_action_flat = jax.nn.one_hot(action_idx_flat, means.shape[1])  # (N, action_dim)
            env_action_flat = action_idx_flat
        else:
            stds = jnp.exp(log_stds)
            action_flat = jnp.tanh(means + stds * jax.random.normal(act_key, means.shape))
            env_action_flat = action_flat
            trans_action_flat = action_flat

        next_obs, env_state, transition, metrics = env_step_and_transition(
            env_action_flat, trans_action_flat, obs_flat, obs, env_state
        )

        return (actor_params, next_obs, env_state, key), (transition, metrics)



    def act_block_and_insert(
        actor_params: FrozenVariableDict,
        obs: Observation,
        env_state: State,
        buffer_state: BufferState,
        key: chex.PRNGKey,
    ) -> Tuple[Observation, State, BufferState, Dict]:
        """Collect rollout_length steps, then insert the whole block once."""
        (actor_params, next_obs, env_state, _), (transitions_T, metrics_T) = jax.lax.scan(
            act_once,
            (actor_params, obs, env_state, key),
            None,
            length=cfg.system.rollout_length,
        )
        # transitions_T is a pytree where each leaf has shape: (T, num_envs*num_agents, ...)
        # Buffer expects (time, num_envs, ...) → we set num_envs := num_envs_agents in buffer ctor

        buffer_state = rb.insert(buffer_state, transitions_T)

        # you might want to summarize metrics across time; for simplicity return last-step metrics
        return next_obs, env_state, buffer_state, metrics_T
    
    def explore_once(
        carry: Tuple[Observation, State, chex.PRNGKey],
        _
    ) -> Tuple[Tuple[Observation, State, chex.PRNGKey], Tuple[ICRLTransition, Metrics]]:
        obs, env_state, key = carry
        key, k = jax.random.split(key)

        discrete = _is_discrete_action_spec(env.action_spec)
        if discrete:
            action_idx_flat = jax.random.randint(k, (num_envs_agents,), 0, action_dim)      # (N,), int
            env_action_flat = action_idx_flat
            trans_action_flat = jax.nn.one_hot(action_idx_flat, action_dim)                 # (N, action_dim)
        else:
            action_flat = jax.random.uniform(k, (num_envs_agents, action_dim), minval=-1.0, maxval=1.0)
            env_action_flat = action_flat
            trans_action_flat = action_flat

        obs_flat = obs.agents_view.reshape(-1, obs_size)
        next_obs, env_state, transition, metrics = env_step_and_transition(
            env_action_flat, trans_action_flat, obs_flat, obs, env_state
        )
        return (next_obs, env_state, key), (transition, metrics)



    def explore(
        carry: LearnerState,
        _
    ) -> Tuple[LearnerState, Metrics]:
        """Fill buffer with random actions using time-major block insert."""
        obs, env_state, buffer_state, params, opt_states, t, key = carry
        # num_prefill_actor_steps = int(np.ceil(cfg.system.explore_steps / cfg.system.rollout_length))
        (next_obs, env_state, key), (transitions_T, metrics_T) = jax.lax.scan(
                explore_once,
                (obs, env_state, key),
                None,
                length=cfg.system.rollout_length, # <-- MUST BE rollout_length
            )
        buffer_state = rb.insert(buffer_state, transitions_T)
        t += cfg.arch.num_envs * cfg.system.rollout_length

        learner_state = carry._replace(
            obs=next_obs,
            env_state=env_state,
            buffer_state=buffer_state,
            t=t,
            key=key,
        )

        metrics = metrics_T 
        metrics["buffer_size"] = rb.size(buffer_state) 
        return learner_state, metrics

 
    scanned_train = lambda state: lax.scan(train, state, None, length=cfg.system.epochs)
    # scanned_act = lambda state: lax.scan(act, state, None, length=cfg.system.rollout_length)
  
    def update_step(carry: LearnerState, _) -> Tuple[LearnerState, Tuple[Metrics, Metrics]]:
        obs, env_state, buffer_state, params, opt_states, t, key = carry
        key, act_key, learn_key = jax.random.split(key, 3)

        # 1) Act for a full block and INSERT once
        next_obs, env_state, buffer_state, act_metrics = act_block_and_insert(
            params.actor, obs, env_state, buffer_state, act_key
        )

        # 2) Learn exactly as you already do
        learn_state = (buffer_state, params, opt_states, t, learn_key)
        (buffer_state, params, opt_states, _, _), losses = scanned_train(learn_state)

        t += cfg.arch.num_envs * cfg.system.rollout_length

        return (
            LearnerState(next_obs, env_state, buffer_state, params, opt_states, t, key),
            (act_metrics, losses),
        )


    explore_blocks = int(np.ceil(cfg.system.explore_steps / cfg.system.rollout_length))

    pmaped_explore = jax.pmap(
        jax.vmap(
            lambda state: lax.scan(explore, state, None, length=explore_blocks), # <-- Use explore_blocks
            axis_name="batch",
        ),
        axis_name="device",
        donate_argnums=0,
    )
    
    pmaped_update_step = jax.pmap(
        jax.vmap(
            lambda state: lax.scan(update_step, state, None, length=cfg.system.scan_steps),
            axis_name="batch",
        ),
        axis_name="device",
        donate_argnums=0,
    )
    
    return pmaped_explore, pmaped_update_step


def _is_discrete_action_spec(action_spec: specs.Spec) -> bool:
    """Return True if action space is discrete (per-agent scalar or multi-discrete)."""
    return isinstance(action_spec, specs.DiscreteArray) or isinstance(action_spec, specs.MultiDiscreteArray)

def make_ff_eval_act_fn(
    apply_fn: Callable,   
    eval_env,            
    cfg,
) -> Callable:
    """
    Deterministic policy for evaluation, matching ICRL logic:
      - continuous: tanh(mean)
      - discrete: argmax over logits (integer action per agent)
    """

    discrete_actions = _is_discrete_action_spec(eval_env.action_spec)

    def eval_act_fn(
        actor_params: FrozenVariableDict,
        obs: Observation,
        key: chex.PRNGKey,   
    ):
        del key

        means, _ = apply_fn(actor_params, obs.agents_view)

        if not discrete_actions:
            # continuous: (num_agents, action_dim)
            return jnp.tanh(means)
        else:
            # discrete: logits → indices with shape (num_agents,)
            return jnp.argmax(means, axis=-1)

    return eval_act_fn



def get_eval_fn(
    eval_env,
    eval_act_fn: Callable,
    cfg,
    absolute_metric: bool = False,
) -> Callable:
    """
    Evaluates a policy the ICRL way:
      - deterministic actions
      - multi-agent env.step
      - sums rewards over time (averaged across agents each step)
      - optional SMAX win_rate
    """

    max_steps = cfg.system.episode_length if not absolute_metric else cfg.system.episode_length * 2

    def eval_one_episode(
        actor_params: FrozenVariableDict,
        key: chex.PRNGKey,
    ) -> Dict[str, jnp.ndarray]:
        # Reset env
        key, reset_key = jax.random.split(key)
        state, ts = eval_env.reset(reset_key)
        obs = ts.observation

        ep_ret = jnp.zeros((), dtype=jnp.float32)
        ep_len = jnp.zeros((), dtype=jnp.int32)

        def body(carry, _):
            state, obs, ep_ret, ep_len, key = carry
            key, act_key = jax.random.split(key)

            # Deterministic action for all agents
            action = eval_act_fn(actor_params, obs, act_key)  # shape:
            #   continuous: (num_agents, action_dim)
            #   discrete:   (num_agents,)

            # Step env (JaxMarlWrapper expects per-agent batch)
            state, ts = eval_env.step(state, action)
            next_obs = ts.observation


            step_ret = ts.reward.mean()
            ep_ret = ep_ret + step_ret
            ep_len = ep_len + 1

            return (state, next_obs, ep_ret, ep_len, key), None


        (state, obs, ep_ret, ep_len, _), _ = lax.scan(
            body,
            (state, obs, ep_ret, ep_len, key),
            None,
            length=max_steps,
        )


        win_rate = jnp.asarray(0.0)
        if isinstance(ts.extras, dict):
            em = ts.extras.get("env_metrics", {})
            if isinstance(em, dict) and "won_episode" in em:
                # won_episode is a boolean/float per last step
                win_rate = jnp.asarray(em["won_episode"]).astype(jnp.float32)

        return {
            "episode_return": ep_ret,
            "episode_length": ep_len.astype(jnp.float32),
            "win_rate": win_rate,
        }

    def evaluate(
        actor_params: FrozenVariableDict,
        keys: chex.PRNGKey,
        _: Any,   # kept for API compatibility
    ) -> Dict[str, jnp.ndarray]:
        # how many episodes:
        num_eps = cfg.arch.num_eval_episodes if absolute_metric else cfg.arch.num_envs

        # keys shape: (num_eps, 2) or (num_eps,)?  We’ll make sure to split if needed.
        if keys.ndim == 1:
            # make per-episode keys
            keys = jax.random.split(keys, num_eps)

        metrics = jax.vmap(eval_one_episode, in_axes=(None, 0))(actor_params, keys)

        # mean over episodes
        return jax.tree_util.tree_map(jnp.mean, metrics)

    return jax.jit(evaluate)


def run_experiment(cfg: DictConfig) -> float:
    # Add runtime variables to config
    cfg.logger.system_name = "ff_icrl"
    cfg.arch.n_devices = len(jax.devices())
    cfg = check_total_timesteps(cfg)

    # Number of env steps before evaluating/logging.
    steps_per_rollout = int(cfg.system.total_timesteps // cfg.arch.num_evaluation)
    # Multiplier for a single env/learn step in an anakin system
    anakin_steps = cfg.arch.n_devices * cfg.system.update_batch_size
    # Number of env steps in one anakin style update.
    anakin_act_steps = anakin_steps * cfg.arch.num_envs * cfg.system.rollout_length
    # Number of steps to do in the scanned update method (how many anakin steps).
    cfg.system.scan_steps = int(steps_per_rollout / anakin_act_steps)

    (env, eval_env), networks, optims, rb, learner_state, target_entropy, logger, key = init(cfg)
    
    logger.log_config(OmegaConf.to_container(cfg, resolve=True))
    
    # Create training functions
    
    explore, update = make_update_fns(cfg, env, networks, optims, rb, target_entropy)
    
    # # Create evaluation function
    # actor, _, _ = networks  # Unpack actor from networks tuple
    # key, eval_key = jax.random.split(key)
    # eval_act_fn = make_ff_eval_act_fn(actor.apply, eval_env, cfg)
    # evaluator = get_eval_fn(eval_env, eval_act_fn, cfg, absolute_metric=False)


    # #######
    # """
    actor, _, _ = networks  # This is the 'train' actor network

    # Create evaluation function
    key, eval_key, eval_actor_key = jax.random.split(key, 3) # Need a new key

    # and the jit-ed 'eval' actor.apply.
    eval_actor = ICRLActor(action_size=env.action_dim)

    # We pass this 'clean' apply function to the evaluator
    eval_act_fn = make_ff_eval_act_fn(eval_actor.apply, eval_env, cfg)
    evaluator = get_eval_fn(eval_env, eval_act_fn, cfg, absolute_metric=False)
    # """

    # ####
    if cfg.logger.checkpointing.save_model:
        checkpointer = Checkpointer(
            metadata=cfg,  # Save all config as metadata in the checkpoint
            model_name=cfg.logger.system_name,
            **cfg.logger.checkpointing.save_args,  # Checkpoint args
        )

    max_episode_return = -jnp.inf
    start_time = time.time()

    # Fill up buffer/explore.
    learner_state, metrics = explore(learner_state)
    # breakpoint()
    t = int(jnp.sum(learner_state.t))
    sps = t / (time.time() - start_time)
    logger.log({"step": t}, t, 0, LogEvent.MISC)

    # Don't mind if episode isn't completed here, nice to have the graphs start near 0.
    # So we ignore the second return value.
    # final_metrics, _ = episode_metrics.get_final_step_metrics(metrics)
    # final_metrics["steps_per_second"] = sps
    # logger.log(final_metrics, cfg.system.explore_steps, 0, LogEvent.ACT)
    explore_metrics = jax.tree_util.tree_map(lambda x: x[:, :, -1], metrics)

    # Now 'explore_metrics' has shape (devices, batch_size, ...)
    # We average across devices and batch_size to get a single number.
    explore_metrics = jax.tree_util.tree_map(jnp.mean, explore_metrics)

    explore_metrics["steps_per_second"] = sps
    if "buffer_size" in explore_metrics:
        logger.log(
            {"steps_per_second": int(sps), "buffer_size": int(explore_metrics["buffer_size"])}, 
            t, 
            0, 
            LogEvent.ACT
        )
    # Main loop:
    start = cfg.system.explore_steps
    stop = int(cfg.system.total_timesteps + 1)
    for eval_idx, t in enumerate(range(start, stop, steps_per_rollout)):
        # Learn loop:
        start_time = time.time()
        learner_state, (metrics, losses) = update(learner_state)
        jax.block_until_ready(learner_state)
        t += steps_per_rollout  # Completed rollout so add to step count.

        # Log:
        # Add learn steps here because anakin steps per second is learn + act steps
        # But we also want to make sure we're counting env steps correctly so
        # learn steps is not included in the loop counter.
        elapsed_time = time.time() - start_time
        # losses = jax.tree_util.tree_map(jnp.mean, losses) 
        final_metrics, ep_completed = episode_metrics.get_final_step_metrics(metrics)
        final_metrics["steps_per_second"] = steps_per_rollout / elapsed_time
        loss_metrics = losses | {"log_alpha": learner_state.params.log_alpha}

        logger.log({"timestep": t}, t, eval_idx, LogEvent.MISC)
        if ep_completed:
            logger.log(final_metrics, t, eval_idx, LogEvent.ACT)
        logger.log(loss_metrics, t, eval_idx, LogEvent.TRAIN)

        # Prepare for evaluation.
        # start_time = time.time()
        # Evaluate
        # eval_metrics = evaluator(unreplicate_batch_dim(learner_state.params.actor), eval_keys, {})

        # Evaluate:
        key, eval_key = jax.random.split(key)
        eval_keys = jax.random.split(eval_key, cfg.arch.n_devices)
        eval_metrics = evaluator(unreplicate_n_dims(learner_state.params.actor), eval_keys, {})
        logger.log(eval_metrics, t, eval_idx, LogEvent.EVAL)
        episode_return = jnp.mean(eval_metrics["episode_return"])

        # Save best actor params.
        if cfg.arch.absolute_metric and max_episode_return <= episode_return:
            best_params = copy.deepcopy(unreplicate_n_dims(learner_state.params.actor))
            max_episode_return = episode_return

        # Checkpoint:
        if cfg.logger.checkpointing.save_model:
            # Save checkpoint of learner state
            unreplicated_learner_state = unreplicate_n_dims(learner_state)  # type: ignore
            checkpointer.save(
                timestep=t,
                unreplicated_learner_state=unreplicated_learner_state,
                episode_return=episode_return,
            )

    # Record the performance for the final evaluation run.
    eval_performance = float(jnp.mean(eval_metrics[cfg.env.eval_metric]))

    # Measure absolute metric.
    if cfg.arch.absolute_metric:
        eval_keys = jax.random.split(key, cfg.arch.n_devices)

        abs_metric_evaluator = get_eval_fn(eval_env, eval_act_fn, cfg, absolute_metric=True)
        eval_metrics = abs_metric_evaluator(best_params, eval_keys, {})

        logger.log(eval_metrics, t, eval_idx, LogEvent.ABSOLUTE)

    logger.stop()

    return eval_performance


@hydra.main(
    config_path="../../../configs/default",
    config_name="ff_icrl.yaml",
    version_base="1.2",
)
def hydra_entry_point(cfg: DictConfig) -> float:
    """Experiment entry point."""
    # Allow dynamic attributes.
    OmegaConf.set_struct(cfg, False)

    # Run experiment.
    final_return = run_experiment(cfg)

    print(f"{Fore.CYAN}{Style.BRIGHT}ICRL experiment completed{Style.RESET_ALL}")

    return float(final_return)


if __name__ == "__main__":
    hydra_entry_point()
