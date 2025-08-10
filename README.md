# Talishar Reinforcement Learning Environment

A Gymnasium-compatible environment for training reinforcement learning agents to play Flesh and Blood using the Talishar web server.

## Overview

This project provides a Python interface to the Talishar server, allowing RL agents to:
- Create and join Flesh and Blood games
- Observe game states in a normalized format
- Execute valid game actions
- Receive rewards based on game outcomes

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have access to a Talishar server (default: https://talishar.net/)

## Quick Start

```python
from gymenv import TalisharGymEnvironment, GameConfig

# Create environment
config = GameConfig(
    backend_url="https://talishar.net/",
    format="blitz",
    deck_test_mode=True  # Play against AI
)

env = TalisharGymEnvironment(config)

# Standard Gym interface
obs, info = env.reset()
action = env.action_space.sample()  # Random action
obs, reward, terminated, truncated, info = env.step(action)

env.close()
```

## Environment Details

### Action Space
- **Type**: `Discrete(10000)` - Large discrete space covering all possible game actions
- **Legal Actions**: Available actions are provided in the `info` dict as `legal_actions`
- **Action Types**: Play cards, use abilities, pass, block, etc.

### Observation Space
- **Type**: `Box(0.0, 1.0, shape=(50,), dtype=float32)`
- **Features**: Normalized game state including:
  - Player and opponent health
  - Action points
  - Zone sizes (hand, deck, arsenal, etc.)
  - Turn information
  - Combat chain status

### Rewards
- Health differential: +/- based on health advantage
- Win/loss: +100 for wins, -100 for losses  
- Efficiency: Small penalties for long games
- Action points: Bonus for having resources

## Game Configuration

```python
config = GameConfig(
    backend_url="https://talishar.net/",  # Talishar server URL
    format="blitz",                       # Game format (blitz, cc, etc.)
    visibility="private",                 # Game visibility
    deck_test_mode=True,                  # Play against AI dummy
    deck_link="",                         # Deck builder link (optional)
    ai_deck="Dummy",                      # AI opponent deck
    timeout=30,                           # Request timeout
    max_game_length=1000                  # Max steps per game
)
```

## Game Mechanics

### Turn Structure
Flesh and Blood games follow this structure:
1. **Action Phase**: Play cards, use abilities
2. **Combat Phase**: Attack and defense resolution  
3. **End Phase**: Turn cleanup

### Action Types
The environment supports all major game actions:
- Playing cards from hand (`PLAY_FROM_HAND`)
- Using equipment abilities (`PLAY_EQUIPMENT_ABILITY`)
- Playing from arsenal (`PLAY_FROM_ARSENAL`)
- Blocking attacks (`PASS_BLOCK_AND_REACTIONS`)
- Passing priority (`PASS`)

### State Representation
Game state includes:
- **Player Information**: Health, action points, resources
- **Zones**: Hand, deck, arsenal, pitch, graveyard, banish
- **Board State**: Equipment, auras, allies, permanents
- **Combat**: Active combat chain information
- **Turn Data**: Current player, phase, available actions

## Examples

### Random Agent
```python
# See example.py for complete random agent implementation
env = TalisharGymEnvironment(config)
obs, info = env.reset()

while True:
    action = np.random.choice(info['legal_actions'])
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

### Custom Rewards
```python
class CustomEnvironment(TalisharGymEnvironment):
    def _calculate_reward(self, state):
        # Implement custom reward logic
        reward = (state.player_health - state.opponent_health) * 0.1
        if state.opponent_health <= 0:
            reward += 100.0
        return reward
```

### Training Integration
```python
# Example with stable-baselines3
from stable_baselines3 import PPO

env = TalisharGymEnvironment(config)
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
```

## API Reference

### TalisharGymEnvironment

Main environment class implementing the Gymnasium interface.

**Methods:**
- `reset(seed=None, options=None)` → `(observation, info)`
- `step(action)` → `(observation, reward, terminated, truncated, info)`
- `close()` → Clean up resources

**Properties:**
- `action_space`: Discrete action space
- `observation_space`: Box observation space

### GameConfig

Configuration dataclass for environment setup.

**Parameters:**
- `backend_url`: Talishar server URL
- `format`: Game format string
- `visibility`: "public" or "private"
- `deck_test_mode`: Boolean for AI opponent
- `max_game_length`: Maximum steps per episode

### ActionType

Enum of available action types corresponding to Talishar's ProcessInput modes.

## Advanced Usage

### Custom State Processing
```python
def custom_state_to_obs(self, state):
    # Extract additional features
    obs = np.zeros(100)  # Larger observation space
    
    # Add equipment information
    equipment_features = self._extract_equipment_features(state.raw_state)
    obs[50:60] = equipment_features
    
    return obs
```

### Action Filtering
```python
def filter_actions(self, actions):
    # Implement custom action filtering logic
    # E.g., only allow certain card types
    filtered = []
    for action in actions:
        if self._is_valid_action(action):
            filtered.append(action)
    return filtered
```

## Limitations

1. **Network Dependency**: Requires connection to Talishar server
2. **Rate Limiting**: Server may limit request frequency
3. **Game Complexity**: Full Flesh and Blood rules are complex
4. **State Space**: Large state space may require careful feature engineering

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## Troubleshooting

### Common Issues

**Connection Errors**: Check server URL and network connectivity
```python
config = GameConfig(backend_url="https://talishar.net/")
```

**Invalid Actions**: Ensure actions are from legal_actions list
```python
if action not in info['legal_actions']:
    action = info['legal_actions'][0]  # Use first legal action
```

**Game Timeouts**: Increase timeout or reduce action frequency
```python
config = GameConfig(timeout=60)
time.sleep(0.1)  # Between actions
```

### Debugging

Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

Print game state:
```python
obs, info = env.reset()
print(f"Game state: {info.get('game_state')}")
```

## License

This project is open source. See LICENSE file for details.

## References

- [Talishar Server](https://talishar.net/)
- [Flesh and Blood TCG](https://fabtcg.com/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
