#!/usr/bin/env python3
"""
Example script demonstrating how to use the Talishar Gym Environment
for reinforcement learning with Flesh and Blood.
"""

import numpy as np
from gymenv import TalisharGymEnvironment, GameConfig
import time


def random_agent_example():
    """Example of a random agent playing Flesh and Blood"""
    
    # Configure the environment
    config = GameConfig(
        backend_url="https://talishar.net/",
        format="blitz",  # Blitz format for faster games
        deck_test_mode=True,  # Play against AI dummy
        ai_deck="Dummy",  # Combat dummy opponent
        max_game_length=500  # Max steps per game
    )
    
    env = TalisharGymEnvironment(config)
    
    try:
        print("Starting Talishar RL Environment...")
        
        # Run multiple episodes
        num_episodes = 5
        total_rewards = []
        
        for episode in range(num_episodes):
            print(f"\n=== Episode {episode + 1} ===")
            
            # Reset environment
            obs, info = env.reset()
            print(f"Game ID: {info['game_id']}, Player ID: {info['player_id']}")
            print(f"Initial legal actions: {len(info['legal_actions'])}")
            
            episode_reward = 0
            step_count = 0
            
            while True:
                # Choose random legal action
                legal_actions = info['legal_actions']
                if not legal_actions:
                    print("No legal actions available!")
                    break
                
                action = np.random.choice(legal_actions)
                
                # Execute action
                obs, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                step_count += 1
                
                # Print progress every 50 steps
                if step_count % 50 == 0:
                    game_state = info.get('game_state')
                    if game_state:
                        print(f"Step {step_count}: "
                              f"Health {game_state.player_health}-{game_state.opponent_health}, "
                              f"Reward {reward:.2f}, "
                              f"Actions: {len(info['legal_actions'])}")
                
                # Check if game ended
                if terminated or truncated:
                    game_state = info.get('game_state')
                    if game_state:
                        if game_state.player_health <= 0:
                            print(f"Lost! Final health: {game_state.player_health}-{game_state.opponent_health}")
                        elif game_state.opponent_health <= 0:
                            print(f"Won! Final health: {game_state.player_health}-{game_state.opponent_health}")
                        else:
                            print(f"Game truncated at step {step_count}")
                    break
                
                # Small delay to avoid overwhelming the server
                time.sleep(0.1)
            
            total_rewards.append(episode_reward)
            print(f"Episode {episode + 1} finished after {step_count} steps with reward {episode_reward:.2f}")
        
        # Print summary
        print("\n=== Summary ===")
        print(f"Episodes completed: {num_episodes}")
        print(f"Average reward: {np.mean(total_rewards):.2f}")
        print(f"Reward std: {np.std(total_rewards):.2f}")
        print(f"Min/Max reward: {np.min(total_rewards):.2f}/{np.max(total_rewards):.2f}")
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()
        print("Environment closed")


def state_analysis_example():
    """Example showing how to analyze the game state"""
    
    config = GameConfig(
        backend_url="https://talishar.net/",
        deck_test_mode=True
    )
    
    env = TalisharGymEnvironment(config)
    
    try:
        print("Analyzing Talishar game state representation...")
        
        obs, info = env.reset()
        
        print(f"Observation space shape: {env.observation_space.shape}")
        print(f"Action space size: {env.action_space.n}")
        print(f"Initial observation: {obs[:16]}")  # First 16 features
        
        # Get detailed state
        if hasattr(env, '_get_game_state'):
            try:
                detailed_state = env._get_game_state()
                print("\nDetailed game state:")
                print(f"  Player health: {detailed_state.player_health}")
                print(f"  Opponent health: {detailed_state.opponent_health}")
                print(f"  Action points: {detailed_state.player_action_points}")
                print(f"  Hand size: {detailed_state.hand_size}")
                print(f"  Deck size: {detailed_state.deck_size}")
                print(f"  Turn phase: {detailed_state.turn_phase}")
                print(f"  Current player: {detailed_state.current_player}")
                print(f"  Available actions: {len(detailed_state.available_actions)}")
                
                # Show first few actions
                for i, action in enumerate(detailed_state.available_actions[:5]):
                    print(f"    Action {i}: {action.get('description', 'Unknown')}")
                    
            except Exception as e:
                print(f"Could not get detailed state: {e}")
        
    finally:
        env.close()


def custom_reward_example():
    """Example showing how to implement custom reward functions"""
    
    class CustomRewardEnvironment(TalisharGymEnvironment):
        def _calculate_reward(self, state):
            """Custom reward function emphasizing different aspects"""
            reward = 0.0
            
            # Health differential (more important)
            health_diff = state.player_health - state.opponent_health
            reward += health_diff * 0.2
            
            # Card advantage
            card_advantage = state.hand_size - 4  # Assume 4 is good hand size
            reward += card_advantage * 0.1
            
            # Resource management
            reward += state.player_action_points * 0.3
            
            # Win/loss
            if state.opponent_health <= 0:
                reward += 200.0
            elif state.player_health <= 0:
                reward -= 200.0
            
            # Encourage shorter games
            reward -= 0.02
            
            return reward
    
    config = GameConfig(deck_test_mode=True)
    env = CustomRewardEnvironment(config)
    
    try:
        print("Testing custom reward function...")
        obs, info = env.reset()
        
        for step in range(20):
            action = np.random.choice(info['legal_actions'])
            obs, reward, terminated, truncated, info = env.step(action)
            
            print(f"Step {step}: reward = {reward:.3f}")
            
            if terminated or truncated:
                break
                
    finally:
        env.close()


if __name__ == "__main__":
    print("Talishar Gym Environment Examples")
    print("=================================")
    
    try:
        print("\n1. Random Agent Example")
        random_agent_example()
        
        print("\n2. State Analysis Example")
        state_analysis_example()
        
        print("\n3. Custom Reward Example")
        custom_reward_example()
        
    except Exception as e:
        print(f"Failed to run examples: {e}")
        import traceback
        traceback.print_exc()
