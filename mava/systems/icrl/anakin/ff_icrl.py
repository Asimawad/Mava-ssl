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
from typing import Any, Tuple

import chex
import distrax
import hydra
import jax
import jax.lax as lax
import jax.numpy as jnp
import optax
from colorama import Fore, Style
from jax import tree
from omegaconf import DictConfig, OmegaConf

from mava.evaluator import get_eval_fn, make_ff_eval_act_fn
from mava.networks import SAEncoder, GoalEncoder, ICRLActor
from mava.systems.icrl.types import ICRLParams, OptStates, LearnerState, Transition as ICRLTransition
from mava.types import MarlEnv, ExperimentOutput, Metrics
from mava.utils import make_env as environments
from mava.utils.checkpointing import Checkpointer
from mava.utils.config import check_total_timesteps
from mava.utils.jax_utils import unreplicate_batch_dim, unreplicate_n_dims
from mava.utils.logger import LogEvent, MavaLogger
from mava.utils.icrl_buffer import TrajectoryUniformSamplingQueue


def get_learner_fn(
    env: MarlEnv,
    buffer: TrajectoryUniformSamplingQueue,
    apply_fns: Tuple,
    update_fns: Tuple,
    config: DictConfig,
) -> Any:
    """Get the learner function."""
    # Unpack apply and update functions
    sa_encoder_apply, goal_encoder_apply, actor_apply = apply_fns
    actor_update_fn, critic_update_fn, alpha_update_fn = update_fns

    # Multi-agent dimensions
    n_agents = env.num_agents
    action_dim = env.action_dim
    num_envs_agents = config.arch.num_envs * n_agents

    # Goal relabeling parameters (for loss functions)
    # obs_dim should be base + current_health = 128 (excludes ultimate_goal)
    # config.system.icrl.obs_dim is just the base (127)
    obs_dim = config.system.icrl.obs_dim + (config.system.icrl.goal_end_idx - config.system.icrl.goal_start_idx)  # 127 + 1 = 128
    goal_start_idx = config.system.icrl.goal_start_idx  
    goal_end_idx = config.system.icrl.goal_end_idx

    # Target entropy for SAC
    target_entropy = -action_dim / 2
    
    # Logsumexp penalty coefficient
    logsumexp_penalty_coeff = config.system.logsumexp_penalty_coeff

    def _env_step(
        learner_state: LearnerState, _: Any
    ) -> Tuple[LearnerState, ICRLTransition]:
        """Step the environment for rollout_length steps."""
        params, opt_states, buffer_state, key, env_state, last_timestep = learner_state

        def single_step(carry, _):
            """Single environment step."""
            key, env_state, last_timestep, buffer_state = carry
            
            # Select action
            key, policy_key = jax.random.split(key)
            obs = last_timestep.observation.agents_view  # Extract actual array from Observation NamedTuple
            means, log_stds = actor_apply(params.actor, obs)
            
            # CRITICAL: Get available actions mask and apply it!
            # This masks out illegal actions (e.g., attack when no enemy in range)
            if hasattr(env, 'action_mask'):
                # Unwrap state layers:
                # env_state = RecordEpisodeMetricsState
                # env_state.env_state = JaxMarlState (from SmaxWrapper)
                # env_state.env_state.state = HeuristicEnemySMAXState
                if hasattr(env_state, 'env_state'):
                    wrapped_env_states = env_state.env_state  # JaxMarlState
                    if hasattr(wrapped_env_states, 'state'):
                        wrapped_env_states = wrapped_env_states.state  # HeuristicEnemySMAXState
                else:
                    wrapped_env_states = env_state
                
                # Get action mask: shape (num_envs, num_agents, num_actions)
                avail_actions = jax.vmap(env.action_mask)(wrapped_env_states)
                # Reshape to match means: (num_envs, num_agents, num_actions)
                avail_actions = jnp.asarray(avail_actions, dtype=jnp.float32)
                
                # Mask illegal actions with large negative logit
                means = means - ((1.0 - avail_actions) * 1e10)
            
            # For SMAX (discrete actions): means are logits
            # Sample discrete action indices
            pi = distrax.Categorical(logits=means)
            action_indices = pi.sample(seed=policy_key)  # [num_envs, num_agents] integers
            
            # One-hot encode for buffer storage
            action_onehot = jax.nn.one_hot(action_indices, means.shape[-1])  # [num_envs, num_agents, action_dim]
            
            # Step environment with integer action indices
            env_state, timestep = jax.vmap(env.step, in_axes=(0, 0))(env_state, action_indices)
            
            # Flatten for buffer: (num_envs, num_agents, dim) -> (num_envs * num_agents, dim)
            flat_obs = last_timestep.observation.agents_view.reshape(num_envs_agents, -1)
            flat_action = action_onehot.reshape(num_envs_agents, -1)  # Store one-hot in buffer
            flat_next_obs = timestep.observation.agents_view.reshape(num_envs_agents, -1)
            flat_reward = timestep.reward.reshape(num_envs_agents)
            flat_discount = timestep.discount.reshape(num_envs_agents)
            
            # Extract episode tracking info from timestep extras
            trunc = timestep.extras.get("truncation", jnp.zeros_like(timestep.reward))
            seed = timestep.extras.get("seed", jnp.zeros_like(timestep.reward))
            flat_trunc = trunc.reshape(num_envs_agents)
            flat_seed = seed.reshape(num_envs_agents)
            
            transition = ICRLTransition(
                observation=flat_obs,
                action=flat_action,
                reward=flat_reward,
                discount=flat_discount,
                extras={"state_extras": {"truncation": flat_trunc, "seed": flat_seed}},
            )
            
            return (key, env_state, timestep, buffer_state), transition

        # Collect rollout_length transitions
        (key, env_state, last_timestep, buffer_state), traj_batch = jax.lax.scan(
            single_step, (key, env_state, last_timestep, buffer_state), None, config.system.rollout_length
        )
        
        # Add trajectory to buffer (time-major format)
        buffer_state = buffer.insert(buffer_state, traj_batch)
        
        # Get episode metrics
        metrics = last_timestep.extras.get("episode_metrics", {})
        
        learner_state = LearnerState(params, opt_states, buffer_state, key, env_state, last_timestep)
        return learner_state, metrics

    def _update_step(learner_state: LearnerState, _: Any) -> Tuple[LearnerState, Tuple]:
        """A single update of the network (collect rollout + train)."""
        
        # Collect experience
        learner_state, episode_metrics = _env_step(learner_state, None)
        
        params, opt_states, buffer_state, key, env_state, last_timestep = learner_state
        
        # Sample batch from buffer
        key, sample_key = jax.random.split(key)
        buffer_state, transitions = buffer.sample(buffer_state)
        
        # Apply hindsight relabeling (flatten_crl_fn)
        batch_keys = jax.random.split(sample_key, transitions.observation.shape[0])
        transitions = jax.vmap(
            TrajectoryUniformSamplingQueue.flatten_crl_fn,
            in_axes=(None, 0, 0)
        )(
            (config.system.gamma, obs_dim, goal_start_idx, goal_end_idx),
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
        
        # Truncate to make evenly divisible by batch_size
        num_samples = (len(transitions.observation) // config.system.batch_size) * config.system.batch_size
        transitions = jax.tree_util.tree_map(lambda x: x[:num_samples], transitions)
        
        # Reshape into batches of batch_size (CRITICAL for proper gradient scaling!)
        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1, config.system.batch_size) + x.shape[1:]),
            transitions,
        )

        def _update_minibatch(carry, batch_transitions):
            """Update networks on a single minibatch."""
            params, opt_states, key = carry
            key, critic_key, actor_key = jax.random.split(key, 3)
            
            # Extract obs and action for this batch
            obs = batch_transitions.observation  # [batch_size, obs_dim+goal_dim]
            action = batch_transitions.action    # [batch_size, action_dim]
            
            def _critic_loss_fn(critic_params, obs, action):
                """InfoNCE contrastive loss for critic."""
                # Split observation into state and goal
                state = obs[:, :obs_dim]   # [batch, 128] (base_obs + current_health)
                goal = obs[:, obs_dim:]     # [batch, 1] (future goal to reach)
                
                # Compute representations
                sa_repr = sa_encoder_apply(critic_params['sa_encoder'], state, action)
                g_repr = goal_encoder_apply(critic_params['goal_encoder'], goal)
                
                # InfoNCE: compute pairwise distances with epsilon for numerical stability
                # logits[i,j] = -distance(sa_repr[i], g_repr[j])
                logits = -jnp.sqrt(
                    jnp.sum((sa_repr[:, None, :] - g_repr[None, :, :]) ** 2, axis=-1) + 1e-8
                )  # [batch, batch]
                
                # InfoNCE loss: maximize diagonal (positive pairs), minimize off-diagonal
                critic_loss = -jnp.mean(
                    jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1)
                )
                
                # Logsumexp regularization (from original ICRL)
                logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
                critic_loss += logsumexp_penalty_coeff * jnp.mean(logsumexp**2)
                
                # Metrics
                logits_pos = jnp.diag(logits).mean()
                logits_neg = (logits.sum() - jnp.diag(logits).sum()) / (logits.size - logits.shape[0])
                categorical_accuracy = (logits.argmax(axis=1) == jnp.arange(logits.shape[0])).mean()
                
                loss_info = {
                    "critic_loss": critic_loss,
                    "logits_pos": logits_pos,
                    "logits_neg": logits_neg,
                    "categorical_accuracy": categorical_accuracy,
                }
                return critic_loss, loss_info

            def _actor_loss_fn(actor_params, obs, alpha):
                """Actor loss with entropy regularization (discrete actions)."""
                state = obs[:, :obs_dim]
                goal = obs[:, obs_dim:]
                
                # For discrete actions: means are logits
                means, log_stds = actor_apply(actor_params, obs)
                pi = distrax.Categorical(logits=means)
                
                # Sample action indices and get log prob
                action_indices = pi.sample(seed=actor_key)
                log_prob = pi.log_prob(action_indices)
                
                # Convert to one-hot for SA encoder
                action_onehot = jax.nn.one_hot(action_indices, means.shape[-1])
                
                # Compute Q-value (negative distance) with epsilon for numerical stability
                sa_repr = sa_encoder_apply(params.sa_encoder, state, action_onehot)
                g_repr = goal_encoder_apply(params.goal_encoder, goal)
                q_value = -jnp.sqrt(jnp.sum((sa_repr - g_repr) ** 2, axis=-1) + 1e-8)
                
                # Actor loss: maximize Q - alpha * entropy
                actor_loss = (alpha * log_prob - q_value).mean()
                
                loss_info = {
                    "actor_loss": actor_loss,
                    "entropy": pi.entropy().mean(),
                }
                return actor_loss, loss_info

            def _alpha_loss_fn(log_alpha, entropy):
                """Temperature loss."""
                alpha_loss = -log_alpha * (entropy + target_entropy)
                return alpha_loss, {"alpha_loss": alpha_loss, "alpha": jnp.exp(log_alpha)}

            # Update critic (both encoders)
            critic_params = {'sa_encoder': params.sa_encoder, 'goal_encoder': params.goal_encoder}
            critic_grad_fn = jax.value_and_grad(_critic_loss_fn, has_aux=True)
            (critic_loss, critic_info), critic_grads = critic_grad_fn(critic_params, obs, action)
            
            # Average gradients across devices only (not batch axis - handled by minibatching)
            critic_grads, critic_info = lax.pmean((critic_grads, critic_info), axis_name="device")
            
            # Apply critic updates
            critic_updates, new_critic_opt_state = critic_update_fn(
                critic_grads, opt_states.critic
            )
            new_sa_encoder = optax.apply_updates(params.sa_encoder, critic_updates['sa_encoder'])
            new_goal_encoder = optax.apply_updates(params.goal_encoder, critic_updates['goal_encoder'])
            
            # Update actor
            alpha = jnp.exp(params.log_alpha)
            actor_grad_fn = jax.value_and_grad(_actor_loss_fn, has_aux=True)
            (actor_loss, actor_info), actor_grads = actor_grad_fn(params.actor, obs, alpha)
            
            # Average gradients across devices only
            actor_grads, actor_info = lax.pmean((actor_grads, actor_info), axis_name="device")
            
            # Apply actor updates
            actor_updates, new_actor_opt_state = actor_update_fn(
                actor_grads, opt_states.actor
            )
            new_actor = optax.apply_updates(params.actor, actor_updates)
            
            # Update alpha (temperature)
            if config.system.icrl.learnable_temperature:
                alpha_grad_fn = jax.value_and_grad(_alpha_loss_fn, has_aux=True)
                (alpha_loss, alpha_info), alpha_grads = alpha_grad_fn(
                    params.log_alpha, actor_info["entropy"]
                )
                
                # Average gradients across devices only
                alpha_grads, alpha_info = lax.pmean((alpha_grads, alpha_info), axis_name="device")
                
                # Apply alpha updates
                alpha_updates, new_alpha_opt_state = alpha_update_fn(
                    alpha_grads, opt_states.alpha
                )
                new_log_alpha = optax.apply_updates(params.log_alpha, alpha_updates)
            else:
                new_log_alpha = params.log_alpha
                new_alpha_opt_state = opt_states.alpha
                alpha_info = {"alpha": alpha, "alpha_loss": 0.0}
            
            # Package new params and opt_states
            new_params = ICRLParams(
                sa_encoder=new_sa_encoder,
                goal_encoder=new_goal_encoder,
                actor=new_actor,
                log_alpha=new_log_alpha,
            )
            new_opt_states = OptStates(
                actor=new_actor_opt_state,
                critic=new_critic_opt_state,
                alpha=new_alpha_opt_state,
            )
            
            metrics = critic_info | actor_info | alpha_info
            return (new_params, new_opt_states, key), metrics

        # Scan over minibatches
        (params, opt_states, key), train_metrics = jax.lax.scan(
            _update_minibatch, (params, opt_states, key), transitions
        )
        
        learner_state = LearnerState(params, opt_states, buffer_state, key, env_state, last_timestep)
        return learner_state, (episode_metrics, train_metrics)

    def learner_fn(learner_state: LearnerState) -> ExperimentOutput:
        """Learner function - performs multiple update steps."""
        # Vectorize over update_batch_size
        batched_update_step = jax.vmap(_update_step, in_axes=(0, None), axis_name="batch")
        
        learner_state, (episode_metrics, train_metrics) = jax.lax.scan(
            batched_update_step, learner_state, None, config.system.num_updates_per_eval
        )
        
        return ExperimentOutput(
            learner_state=learner_state,
            episode_metrics=episode_metrics,
            train_metrics=train_metrics,
        )

    return learner_fn


def learner_setup(
    env: MarlEnv, keys: chex.Array, config: DictConfig
) -> Tuple:
    """Initialize learner_fn, networks, optimizers, buffer, and states."""
    # Get available devices
    n_devices = len(jax.devices())
    
    # Get number of agents
    config.system.num_agents = env.num_agents
    
    # PRNG keys
    key, sa_key, goal_key, actor_key = keys
    
    # Define networks (architectures are fixed: 4x1024 -> 64)
    sa_encoder = SAEncoder()
    goal_encoder = GoalEncoder()
    actor_network = ICRLActor(action_size=env.action_dim)
    
    # Initialize network parameters
    n_agents = env.num_agents
    
    # Observation dimensions from config
    # Total obs = base(127) + current_health(1) + ultimate_goal(1) = 129
    obs_size = config.system.icrl.obs_dim + config.system.icrl.goal_dim  # 127 + 2 = 129
    # For loss functions: use base + current_health = 128 (excludes ultimate_goal)
    obs_dim = obs_size - 1  # 128
    
    # Create dummy inputs for network initialization  
    init_obs = jnp.zeros((1, obs_size))    # Actor sees full 129-dim observation
    init_state = jnp.zeros((1, obs_dim))   # SA encoder sees 128-dim state
    init_action = jnp.zeros((1, env.action_dim))
    goal_dim_actual = config.system.icrl.goal_end_idx - config.system.icrl.goal_start_idx
    init_goal = jnp.zeros((1, goal_dim_actual))
    
    # SA encoder: takes state and action separately
    sa_encoder_params = sa_encoder.init(sa_key, init_state, init_action)
    
    # Goal encoder: takes goal
    goal_encoder_params = goal_encoder.init(goal_key, init_goal)
    
    # Actor: takes full observation
    actor_params = actor_network.init(actor_key, init_obs)
    
    # Initialize log_alpha
    log_alpha = jnp.array(0.0)
    
    # Pack parameters
    params = ICRLParams(
        sa_encoder=sa_encoder_params,
        goal_encoder=goal_encoder_params,
        actor=actor_params,
        log_alpha=log_alpha,
    )
    
    # Create optimizers (no gradient clipping - matches original ICRL)
    actor_opt = optax.adam(config.system.policy_lr)
    critic_params_struct = {'sa_encoder': sa_encoder_params, 'goal_encoder': goal_encoder_params}
    critic_opt = optax.adam(config.system.q_lr)
    alpha_opt = optax.adam(config.system.alpha_lr)
    
    actor_opt_state = actor_opt.init(actor_params)
    critic_opt_state = critic_opt.init(critic_params_struct)
    alpha_opt_state = alpha_opt.init(log_alpha)
    
    opt_states = OptStates(
        actor=actor_opt_state,
        critic=critic_opt_state,
        alpha=alpha_opt_state,
    )
    
    # Create replay buffer
    num_envs_agents = config.arch.num_envs * n_agents
    # Dummy transition should match the actual transition structure
    dummy_transition = ICRLTransition(
        observation=jnp.zeros((obs_size,)),
        action=jnp.zeros((env.action_dim,)),
        reward=0.0,
        discount=0.0,
        extras={"state_extras": {"truncation": 0.0, "seed": 0.0}},
    )
    
    def jit_wrap(buffer):
        buffer.insert_internal = jax.jit(buffer.insert_internal)
        buffer.sample_internal = jax.jit(buffer.sample_internal)
        return buffer
    
    buffer = jit_wrap(
        TrajectoryUniformSamplingQueue(
            max_replay_size=config.system.buffer_size,
            dummy_data_sample=dummy_transition,
            sample_batch_size=config.system.batch_size,
            num_envs=num_envs_agents,
            episode_length=config.system.episode_length,
        )
    )
    
    # Initialize buffer state
    buffer_state = jax.jit(buffer.init)(key)
    
    # Pack apply and update functions
    apply_fns = (sa_encoder.apply, goal_encoder.apply, actor_network.apply)
    update_fns = (actor_opt.update, critic_opt.update, alpha_opt.update)
    
    # Get learner function and pmap it
    learn = get_learner_fn(env, buffer, apply_fns, update_fns, config)
    learn = jax.pmap(learn, axis_name="device")
    
    # Initialize environment states and timesteps
    key, *env_keys = jax.random.split(
        key, n_devices * config.system.update_batch_size * config.arch.num_envs + 1
    )
    env_states, timesteps = jax.vmap(env.reset, in_axes=(0))(
        jnp.stack(env_keys),
    )
    
    reshape_states = lambda x: x.reshape(
        (n_devices, config.system.update_batch_size, config.arch.num_envs) + x.shape[1:]
    )
    # (devices, update_batch_size, num_envs, ...)
    env_states = tree.map(reshape_states, env_states)
    timesteps = tree.map(reshape_states, timesteps)
    
    # Load model from checkpoint if specified
    if config.logger.checkpointing.load_model:
        loaded_checkpoint = Checkpointer(
            model_name=config.logger.system_name,
            **config.logger.checkpointing.load_args,
        )
        restored_params, _ = loaded_checkpoint.restore_params(input_params=params)
        params = restored_params
    
    # Replicate learner state across devices and batches
    key, step_key = jax.random.split(key)
    step_keys = jax.random.split(step_key, n_devices * config.system.update_batch_size)
    step_keys = jnp.array(step_keys).reshape(n_devices, config.system.update_batch_size, -1)
    
    # Replicate params, opt_states, buffer_state (but NOT step_keys - already shaped)
    replicate_items = (params, opt_states, buffer_state)
    
    # Duplicate for update_batch_size
    broadcast = lambda x: jnp.broadcast_to(x, (config.system.update_batch_size, *x.shape))
    replicate_items = tree.map(broadcast, replicate_items)
    
    # Duplicate across devices
    import flax
    replicate_items = flax.jax_utils.replicate(replicate_items, devices=jax.devices())
    
    # Unpack replicated items
    params, opt_states, buffer_state = replicate_items
    init_learner_state = LearnerState(params, opt_states, buffer_state, step_keys, env_states, timesteps)
    
    return learn, actor_network, init_learner_state


def run_experiment(_config: DictConfig) -> float:
    """Run experiment."""
    _config.logger.system_name = "ff_icrl"
    config = copy.deepcopy(_config)
    
    n_devices = len(jax.devices())
    
    # Create environments for train and eval
    env, eval_env = environments.make(config)
    
    # PRNG keys
    key, key_e, sa_key, goal_key, actor_key = jax.random.split(
        jax.random.PRNGKey(config.system.seed), num=5
    )
    
    # Setup learner
    learn, actor_network, learner_state = learner_setup(
        env, (key, sa_key, goal_key, actor_key), config
    )
    
    # Setup evaluator
    eval_keys = jax.random.split(key_e, n_devices)
    eval_act_fn = make_ff_eval_act_fn(actor_network.apply, config)
    evaluator = get_eval_fn(eval_env, eval_act_fn, config, absolute_metric=False)
    
    # Calculate total timesteps
    config = check_total_timesteps(config)
    assert (
        config.system.num_updates > config.arch.num_evaluation
    ), "Number of updates must be greater than number of evaluations."
    
    # Calculate number of updates per evaluation
    config.system.num_updates_per_eval = config.system.num_updates // config.arch.num_evaluation
    steps_per_rollout = (
        n_devices
        * config.system.num_updates_per_eval
        * config.system.rollout_length
        * config.system.update_batch_size
        * config.arch.num_envs
    )
    
    # Logger setup
    logger = MavaLogger(config)
    logger.log_config(OmegaConf.to_container(config, resolve=True))
    
    # Set up checkpointer
    save_checkpoint = config.logger.checkpointing.save_model
    if save_checkpoint:
        checkpointer = Checkpointer(
            metadata=config,
            model_name=config.logger.system_name,
            **config.logger.checkpointing.save_args,
        )
    
    # Run experiment for a total number of evaluations
    max_episode_return = -jnp.inf
    best_params = None
    
    print(f"{Fore.GREEN}{Style.BRIGHT}Starting ICRL training...{Style.RESET_ALL}")
    
    for eval_step in range(config.arch.num_evaluation):
        # Train
        start_time = time.time()
        
        learner_output = learn(learner_state)
        jax.block_until_ready(learner_output)
        
        # Log the results of training
        elapsed_time = time.time() - start_time
        t = int(steps_per_rollout * (eval_step + 1))
        
        # Extract episode metrics if available
        episode_metrics = learner_output.episode_metrics
        if episode_metrics:
            episode_metrics["steps_per_second"] = steps_per_rollout / elapsed_time
        
        # Log timesteps and metrics
        logger.log({"timestep": t}, t, eval_step, LogEvent.MISC)
        if episode_metrics:
            logger.log(episode_metrics, t, eval_step, LogEvent.ACT)
        logger.log(learner_output.train_metrics, t, eval_step, LogEvent.TRAIN)
        
        # Prepare for evaluation
        trained_params = unreplicate_batch_dim(learner_state.params.actor)
        key_e, *eval_keys = jax.random.split(key_e, n_devices + 1)
        eval_keys = jnp.stack(eval_keys)
        eval_keys = eval_keys.reshape(n_devices, -1)
        
        # Evaluate
        eval_metrics = evaluator(trained_params, eval_keys, {})
        logger.log(eval_metrics, t, eval_step, LogEvent.EVAL)
        episode_return = jnp.mean(eval_metrics["episode_return"])
        
        if save_checkpoint:
            checkpointer.save(
                timestep=steps_per_rollout * (eval_step + 1),
                unreplicated_learner_state=unreplicate_n_dims(learner_output.learner_state),
                episode_return=episode_return,
            )
        
        if config.arch.absolute_metric and max_episode_return <= episode_return:
            best_params = copy.deepcopy(trained_params)
            max_episode_return = episode_return
        
        # Update learner state
        learner_state = learner_output.learner_state
    
    # Record final performance
    eval_performance = float(jnp.mean(eval_metrics[config.env.eval_metric]))
    
    # Measure absolute metric
    if config.arch.absolute_metric:
        abs_metric_evaluator = get_eval_fn(eval_env, eval_act_fn, config, absolute_metric=True)
        eval_keys = jax.random.split(key, n_devices)
        
        eval_metrics = abs_metric_evaluator(best_params, eval_keys, {})
        
        t = int(steps_per_rollout * (eval_step + 1))
        logger.log(eval_metrics, t, eval_step, LogEvent.ABSOLUTE)
    
    # Stop logger
    logger.stop()
    
    print(f"{Fore.CYAN}{Style.BRIGHT}ICRL experiment completed{Style.RESET_ALL}")
    return eval_performance


@hydra.main(
    config_path="../../../configs/default",
    config_name="ff_icrl.yaml",
    version_base="1.2",
)
def hydra_entry_point(cfg: DictConfig) -> float:
    """Experiment entry point."""
    # Allow dynamic attributes
    OmegaConf.set_struct(cfg, False)
    
    # Run experiment
    eval_performance = run_experiment(cfg)
    return eval_performance


if __name__ == "__main__":
    hydra_entry_point()
