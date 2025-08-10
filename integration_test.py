#!/usr/bin/env python3
"""
Integration test for Talishar Gym Environment against a real server.
Run this only if you have access to a Talishar server.
"""

import time
import numpy as np
from gymenv import TalisharGymEnvironment, GameConfig
import logging

# Enable debug logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_single_game():
    """Test a single game against the server"""
    print("Testing single game against Talishar server...")
    
    config = GameConfig(
        backend_url="https://talishar.net/",
        format="blitz",
        deck_test_mode=True,
        ai_deck="Dummy",
        max_game_length=100
    )
    
    env = TalisharGymEnvironment(config)
    
    try:
        # Reset environment
        obs, info = env.reset()
        print(f"✓ Game created: ID={info['game_id']}, Player={info['player_id']}")
        print(f"✓ Initial observation shape: {obs.shape}")
        print(f"✓ Initial legal actions: {len(info['legal_actions'])}")
        
        # Take a few actions
        for step in range(10):
            legal_actions = info['legal_actions']
            if not legal_actions:
                print("No legal actions available")
                break
            
            action = np.random.choice(legal_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            
            print(f"Step {step}: action={action}, reward={reward:.2f}, "
                  f"terminated={terminated}, legal_actions={len(info['legal_actions'])}")
            
            if terminated or truncated:
                print(f"Game ended after {step + 1} steps")
                break
            
            time.sleep(0.5)  # Be nice to the server
        
        print("✓ Single game test completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Single game test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        env.close()


def test_multiple_resets():
    """Test multiple game resets"""
    print("\nTesting multiple game resets...")
    
    config = GameConfig(
        backend_url="https://talishar.net/",
        deck_test_mode=True,
        max_game_length=50
    )
    
    env = TalisharGymEnvironment(config)
    
    try:
        for game in range(3):
            print(f"Game {game + 1}:")
            
            obs, info = env.reset()
            print(f"  ✓ Reset successful: Game ID={info['game_id']}")
            
            # Take a few random actions
            for step in range(5):
                if not info['legal_actions']:
                    break
                    
                action = np.random.choice(info['legal_actions'])
                obs, reward, terminated, truncated, info = env.step(action)
                
                if terminated or truncated:
                    break
                
                time.sleep(0.3)
            
            print(f"  ✓ Completed {step + 1} steps")
        
        print("✓ Multiple resets test completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Multiple resets test failed: {e}")
        return False
    finally:
        env.close()


def test_observation_consistency():
    """Test that observations are consistent and well-formed"""
    print("\nTesting observation consistency...")
    
    config = GameConfig(
        backend_url="https://talishar.net/",
        deck_test_mode=True
    )
    
    env = TalisharGymEnvironment(config)
    
    try:
        obs, info = env.reset()
        
        # Check observation properties
        assert obs.shape == env.observation_space.shape, f"Wrong obs shape: {obs.shape}"
        assert np.all(obs >= 0.0), "Observations should be non-negative"
        assert np.all(obs <= 1.0), "Observations should be normalized to [0,1]"
        assert np.all(np.isfinite(obs)), "Observations should be finite"
        
        print(f"✓ Observation shape: {obs.shape}")
        print(f"✓ Observation range: [{np.min(obs):.3f}, {np.max(obs):.3f}]")
        print(f"✓ All values finite: {np.all(np.isfinite(obs))}")
        
        # Test observation changes after actions
        initial_obs = obs.copy()
        
        if info['legal_actions']:
            action = info['legal_actions'][0]
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Observations should potentially change
            print(f"✓ Observation changed after action: {not np.array_equal(initial_obs, obs)}")
        
        print("✓ Observation consistency test completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Observation consistency test failed: {e}")
        return False
    finally:
        env.close()


def test_action_validation():
    """Test action validation and error handling"""
    print("\nTesting action validation...")
    
    config = GameConfig(
        backend_url="https://talishar.net/",
        deck_test_mode=True
    )
    
    env = TalisharGymEnvironment(config)
    
    try:
        obs, info = env.reset()
        
        # Test legal action
        if info['legal_actions']:
            legal_action = info['legal_actions'][0]
            obs, reward, terminated, truncated, info = env.step(legal_action)
            print("✓ Legal action executed successfully")
        
        # Test illegal action (should gracefully handle)
        illegal_action = 9999  # Likely illegal
        if illegal_action not in info.get('legal_actions', []):
            obs, reward, terminated, truncated, info = env.step(illegal_action)
            print("✓ Illegal action handled gracefully")
        
        print("✓ Action validation test completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Action validation test failed: {e}")
        return False
    finally:
        env.close()


def main():
    """Run all integration tests"""
    print("Talishar Gym Environment Integration Tests")
    print("==========================================")
    print("Note: These tests require access to a Talishar server")
    print("and may take several minutes to complete.\n")
    
    tests = [
        test_single_game,
        test_multiple_resets,
        test_observation_consistency,
        test_action_validation
    ]
    
    results = []
    
    for test_func in tests:
        try:
            result = test_func()
            results.append(result)
        except KeyboardInterrupt:
            print("\n\nTests interrupted by user")
            break
        except Exception as e:
            print(f"\nUnexpected error in {test_func.__name__}: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "="*50)
    print("Test Summary:")
    passed = sum(results)
    total = len(results)
    
    for i, (test_func, result) in enumerate(zip(tests[:len(results)], results)):
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{i+1}. {test_func.__name__}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All integration tests passed!")
        return 0
    else:
        print("⚠️  Some integration tests failed")
        return 1


if __name__ == "__main__":
    exit_code = main()
