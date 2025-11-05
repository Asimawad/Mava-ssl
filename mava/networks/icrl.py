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

from typing import Tuple
import chex
import jax.numpy as jnp
from flax import linen as nn
from flax.linen.initializers import variance_scaling


class SAEncoder(nn.Module):
    """State-Action Encoder for ICRL - encodes (s,a) pairs to 64-dim vectors."""
    
    norm_type: str = "layer_norm"
    
    @nn.compact
    def __call__(self, s: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
        """Forward pass.
        
        Args:
            s: State (observation without goal)
            a: Action
            
        Returns:
            64-dimensional encoding
        """
        lecun_uniform = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros
        
        normalize = nn.LayerNorm if self.norm_type == "layer_norm" else lambda: lambda x: x
        
        # Concatenate state and action
        x = jnp.concatenate([s, a], axis=-1)
        
        # 4 hidden layers of 1024 units each
        for _ in range(4):
            x = nn.Dense(1024, kernel_init=lecun_uniform, bias_init=bias_init)(x)
            x = normalize()(x)
            x = nn.swish(x)
        
        # Output layer: 64-dimensional representation
        x = nn.Dense(64, kernel_init=lecun_uniform, bias_init=bias_init)(x)
        return x


class GoalEncoder(nn.Module):
    """Goal Encoder for ICRL - encodes goals to 64-dim vectors."""
    
    norm_type: str = "layer_norm"
    
    @nn.compact
    def __call__(self, g: jnp.ndarray) -> jnp.ndarray:
        """Forward pass.
        
        Args:
            g: Goal
            
        Returns:
            64-dimensional encoding
        """
        lecun_uniform = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros
        
        normalize = nn.LayerNorm if self.norm_type == "layer_norm" else lambda: lambda x: x
        
        x = g
        
        # 4 hidden layers of 1024 units each (same as SAEncoder)
        for _ in range(4):
            x = nn.Dense(1024, kernel_init=lecun_uniform, bias_init=bias_init)(x)
            x = normalize()(x)
            x = nn.swish(x)
        
        # Output layer: 64-dimensional representation
        x = nn.Dense(64, kernel_init=lecun_uniform, bias_init=bias_init)(x)
        return x


class ICRLActor(nn.Module):
    """Actor network for ICRL - outputs continuous action distribution."""
    
    action_size: int
    norm_type: str = "layer_norm"
    LOG_STD_MAX: float = 2.0
    LOG_STD_MIN: float = -5.0
    
    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Forward pass.
        
        Args:
            x: Observation (base obs + goal concatenated)
            
        Returns:
            (mean, log_std) tuple for action distribution
        """
        lecun_uniform = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros
        
        normalize = nn.LayerNorm if self.norm_type == "layer_norm" else lambda: lambda x: x
        
        # 4 hidden layers of 1024 units each
        for _ in range(4):
            x = nn.Dense(1024, kernel_init=lecun_uniform, bias_init=bias_init)(x)
            x = normalize()(x)
            x = nn.swish(x)
        
        # Two output heads for mean and log_std
        mean = nn.Dense(self.action_size, kernel_init=lecun_uniform, bias_init=bias_init)(x)
        log_std = nn.Dense(self.action_size, kernel_init=lecun_uniform, bias_init=bias_init)(x)
        
        # Clip log_std to reasonable range
        log_std = nn.tanh(log_std)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (log_std + 1)
        
        return mean, log_std
