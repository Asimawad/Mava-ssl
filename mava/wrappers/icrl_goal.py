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

from typing import Tuple, Union, Dict
from functools import cached_property

import chex
import jax
import jax.numpy as jnp
from jumanji import specs
from jumanji.types import TimeStep
from jumanji.wrappers import Wrapper
from jaxmarl.environments.mpe.simple import State as MPEState
from jaxmarl.environments.smax.heuristic_enemy_smax_env import State as SMAXState

from mava.types import MarlEnv, Observation, ObservationGlobalState, State
from mava.wrappers.jaxmarl import JaxMarlState


class ICRLGoalWrapper(Wrapper):
    """Wrapper that appends goal information to observations for ICRL.
    
    This wrapper replicates the exact goal extraction logic from the original ICRL implementation:
    - MPE Tag: Appends minimum distance to nearest visible prey for each predator
    - SMAX: Appends sum of visible enemy healths for each agent
    
    The goal is computed from both state (ground truth) and observation (partial observability).
    """
    def __init__(self, env: MarlEnv, env_name: str, obs_dim: int, goal_dim: int, goal_start_idx: int, goal_end_idx: int):
        """Initialize the ICRL goal wrapper.
        
        Args:
            env: The environment to wrap (should be MPEWrapper or SmaxWrapper)
            env_name: Name of the environment ("Smax")
        """
        super().__init__(env)
        self._env: MarlEnv
        # Copy attributes
        self.num_agents = self._env.num_agents
        self.time_limit = self._env.time_limit
        self.action_dim = self._env.action_dim
        
        # Unpack correctly
        self.base_obs_dim = obs_dim
        self._goal_dim = goal_dim
        self.goal_start_idx = goal_start_idx
        self.goal_end_idx = goal_end_idx
        
        # After we append goal, total obs size will be:
        self.obs_dim = obs_dim + goal_dim
        
        # Select goal extraction function
        if "smax" in env_name.lower():
            self._extract_goal = self._smax_goal_extraction
        else:
            raise ValueError(f"ICRL not implemented for {env_name}")
        
    def reset(self, key: chex.PRNGKey) -> Tuple[State, TimeStep]:
        """Reset and append goal to observation."""
        # Call wrapped environment
        state, timestep = self._env.reset(key)
        
        # Extract goal and append to observation
        timestep = self._append_goal_to_obs(state, timestep)
        
        return state, timestep
    
    def step(self, state: State, action: chex.Array) -> Tuple[State, TimeStep]:
        """Step and append goal to observation."""
        # Call wrapped environment
        state, timestep = self._env.step(state, action)
        
        # Extract goal and append to observation
        timestep = self._append_goal_to_obs(state, timestep)
        
        return state, timestep
    
    @cached_property
    def observation_spec(self) -> specs.Spec:
        """Observation spec with goal dimension added."""
        base_spec = self._env.observation_spec
        
        # The observation is an Observation NamedTuple with agents_view
        # We need to update the agents_view spec
        old_agents_view_spec = base_spec.agents_view
        old_shape = old_agents_view_spec.shape
        
        # Add goal_dim to the last dimension
        new_shape = (old_shape[0], old_shape[1] + self._goal_dim)
        
        new_agents_view_spec = specs.BoundedArray(
            shape=new_shape,
            dtype=old_agents_view_spec.dtype,
            minimum=old_agents_view_spec.minimum,
            maximum=old_agents_view_spec.maximum,
        )
        
        # Replace agents_view spec in the observation spec
        return base_spec._replace(agents_view=new_agents_view_spec)

    
    def _append_goal_to_obs(
        self, 
        state: State, 
        timestep: TimeStep
    ) -> TimeStep:
        """Extract goal from state and append to observation."""
        # Extract goal based on environment type
        goal = self._extract_goal(state, timestep.observation)
        
        # Append goal to observation
        # timestep.observation.agents_view shape: (num_agents, obs_dim)
        # goal shape: (num_agents, goal_dim)
        obs = timestep.observation
        new_agents_view = jnp.concatenate([obs.agents_view[:, :self.base_obs_dim], goal], axis=-1)
        
        # Create new observation with goal appended
        new_obs = obs._replace(agents_view=new_agents_view)
        timestep = timestep.replace(observation=new_obs)
        
        return timestep
    
    @cached_property
    def icrl_info(self) -> Dict[str, int]:
        """Provide ICRL-specific information for network initialization."""
        return {
            "base_obs_dim": self.base_obs_dim,
            "goal_size": self._goal_dim,
            "goal_start_idx": self.goal_start_idx,
            "goal_end_idx": self.goal_end_idx,
        }

    @cached_property
    def obs_size(self) -> int:
        """Total observation size after goal is appended."""
        return self.obs_dim
    # =====================================================================
    # MPE Tag Goal Extraction (exact replication from mpe_tag_facmac_6a.py)
    # =====================================================================
    
    def _mpe_goal_extraction(
        self, 
        state: State, 
        obs: Union[Observation, ObservationGlobalState]
    ) -> chex.Array:
        """Extract goal for MPE Tag: minimum distance to nearest visible prey.
        
        This replicates the exact logic from envs/mpe_tag_facmac_6a.py lines 14-33.
        
        Args:
            state: JaxMarlState containing MPEState
            obs: Observation with agents_view
            
        Returns:
            Array of shape (num_agents, 2) with [min_dist, 0] for each agent
        """
        # Access the MPE state from JaxMarlState
        jaxmarl_state: JaxMarlState = state
        mpe_state: MPEState = jaxmarl_state.state
        
        # Get wrapped environment (should be MPEWrapper which wraps SimpleFacmacMPE)
        mpe_env = self._env._env  # MPEWrapper._env is the raw JaxMarl env
        
        # Number of adversaries (predators) and landmarks
        num_adversaries = mpe_env.num_agents - mpe_env.num_good
        num_landmarks = len(mpe_env.world.landmarks)
        
        # Extract agent observations (only adversaries)
        adv_obs = obs.agents_view[:num_adversaries]  # shape: (num_adversaries, obs_dim)
        
        def get_agent_min(agent_obs: chex.Array) -> chex.Array:
            """Compute minimum distance to nearest visible prey for one agent.
            
            This is the exact logic from mpe_tag_facmac_6a.py lines 15-28.
            """
            # Extract positions of other adversaries and good agents from observation
            other_start = 4 + 2 * num_landmarks
            
            # Other adversaries' positions
            adv_pos = agent_obs[other_start:other_start + 2*(num_adversaries-1)]
            adv_pos = jnp.concatenate((jnp.zeros(2), adv_pos))  # Add self (zeros)
            adv_pos = jnp.reshape(adv_pos, (-1, 2))
            
            # Good agents' positions (prey)
            good_pos = agent_obs[other_start + 2*(num_adversaries-1):
                                other_start + 2*(mpe_env.num_agents-1)]
            good_pos = jnp.reshape(good_pos, (-1, 2))
            
            # Compute distance matrix: (adversaries, prey)
            dist_mat = (adv_pos[:, None, :] - good_pos[None, :, :]) ** 2
            dist_mat = jnp.sum(dist_mat, axis=2)
            
            # Get absolute good agent positions from state
            abs_good_pos = mpe_state.p_pos[num_adversaries:mpe_env.num_agents]
            
            # Check if prey is hidden (observed pos != actual pos - agent pos)
            good_hidden = jnp.sum((abs_good_pos - good_pos - agent_obs[2:4])**2, 
                                axis=1) > 0.01
            
            # Set hidden prey distances to very large value
            dist_mat = jnp.where(good_hidden, 99999999.0, dist_mat)
            
            # Return minimum distance
            return jnp.min(dist_mat)
        
        # Compute min distance for each adversary
        adv_min = jax.vmap(get_agent_min, in_axes=0)(adv_obs)
        
        # Return shape: (num_agents, 2) with [min_dist, 0]
        return jnp.concatenate((adv_min[:, None], jnp.zeros((num_adversaries, 1))), axis=1)
    
    # =====================================================================
    # SMAX Goal Extraction (exact replication from smax.py)
    # =====================================================================
    
    def _smax_goal_extraction(
        self,
        state: State,
        obs: Union[Observation, ObservationGlobalState]
    ) -> chex.Array:
        """Extract goal for SMAX: sum of visible enemy healths for each agent.
        
        This replicates the exact logic from envs/smax.py lines 19-38.
        
        Args:
            state: JaxMarlState containing SMAXState
            obs: Observation with agents_view
            
        Returns:
            Array of shape (num_agents, 2) with [sum_enemy_health, 0] for each agent
        """
        # Access the SMAX state from JaxMarlState
        jaxmarl_state: JaxMarlState = state
        smax_state: SMAXState = jaxmarl_state.state
        
        # Get wrapped environment (should be SmaxWrapper)
        smax_env = self._env._env  # SmaxWrapper._env is the raw JaxMarl env
        # Extract agent observations
        ally_obs = obs.agents_view  # shape: (num_agents, obs_dim)
        
        def get_agent_enemy_healths(agent_obs: chex.Array) -> chex.Array:
            """Compute sum of visible enemy healths for one agent.
            
            This is the exact logic from smax.py lines 20-30.
            """
            # Extract enemy features from observation
            num_feat = len(smax_env.unit_features)
            start_idx = (smax_env.num_agents - 1) * num_feat
            end_idx = start_idx + smax_env.num_enemies * num_feat
            enemy_features = agent_obs[start_idx:end_idx]
            enemy_features = jnp.reshape(enemy_features, (smax_env.num_enemies, -1))
            
            # First feature is health (normalized)
            enemy_healths = enemy_features[:, 0]
            
            # Get actual enemy healths from state
            max_healths = smax_env.unit_type_health[
                smax_state.state.unit_types[jnp.arange(smax_env.num_enemies) + smax_env.num_agents]
            ]
            enemy_healths_real = smax_state.state.unit_health[
                smax_env.num_agents:smax_env.num_agents + smax_env.num_enemies
            ]
            enemy_healths_real = enemy_healths_real / max_healths
            
            # Check if observed health matches actual (within tolerance)
            # If not, enemy is not visible → set to 1.0 (full health)
            enemy_healths_obs = jnp.where(
                (enemy_healths - enemy_healths_real)**2 < 0.01,
                enemy_healths,
                1.0
            )
            
            # Special case: if agent is dead (all obs = 0), use real healths
            enemy_healths_obs = jnp.where(
                jnp.all(agent_obs == 0),
                enemy_healths_real,
                enemy_healths_obs
            )
            
            # Return sum of visible enemy healths
            return jnp.sum(enemy_healths_obs)
        
        # Compute sum of enemy healths for each agent
        ally_enemy_healths = jax.vmap(get_agent_enemy_healths)(ally_obs)
        
        # Return shape: (num_agents, 2) with [sum_health, 0]
        return jnp.concatenate((ally_enemy_healths[:, None], 
                               jnp.zeros((self.num_agents, 1))), axis=1)
    
    # =====================================================================
    # Observation Spec Update
    # =====================================================================
    