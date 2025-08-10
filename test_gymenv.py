#!/usr/bin/env python3
"""
Basic tests for the Talishar Gym Environment
"""

import unittest
import numpy as np
from gymenv import TalisharGymEnvironment, GameConfig, TalisharAction, ActionType


class TestTalisharAction(unittest.TestCase):
    def test_action_creation(self):
        action = TalisharAction(mode=ActionType.PASS, button_input="test", card_id="123")
        self.assertEqual(action.mode, ActionType.PASS)
        self.assertEqual(action.button_input, "test")
        self.assertEqual(action.card_id, "123")
    
    def test_to_request_params(self):
        action = TalisharAction(mode=ActionType.PLAY_FROM_HAND, card_index=5)
        params = action.to_request_params()
        
        expected = {
            "mode": str(ActionType.PLAY_FROM_HAND),
            "buttonInput": "",
            "cardID": "5"
        }
        self.assertEqual(params, expected)


class TestGameConfig(unittest.TestCase):
    def test_default_config(self):
        config = GameConfig()
        self.assertEqual(config.backend_url, "https://talishar.net/")
        self.assertEqual(config.format, "blitz")
        self.assertTrue(config.deck_test_mode)
    
    def test_custom_config(self):
        config = GameConfig(
            backend_url="http://localhost/",
            format="cc",
            deck_test_mode=False
        )
        self.assertEqual(config.backend_url, "http://localhost/")
        self.assertEqual(config.format, "cc")
        self.assertFalse(config.deck_test_mode)


class TestTalisharGymEnvironment(unittest.TestCase):
    def setUp(self):
        self.config = GameConfig(backend_url="http://test.server/")
        self.env = TalisharGymEnvironment(self.config)
    
    def test_environment_creation(self):
        self.assertIsNotNone(self.env.action_space)
        self.assertIsNotNone(self.env.observation_space)
        self.assertEqual(self.env.action_space.n, 10000)
        self.assertEqual(self.env.observation_space.shape, (50,))
    
    def test_action_mapping(self):
        actions = [
            {'mode': ActionType.PASS, 'buttonInput': '', 'cardID': '', 'description': 'Pass'},
            {'mode': ActionType.PLAY_FROM_HAND, 'buttonInput': '', 'cardID': '0', 'description': 'Play card'}
        ]
        
        self.env._update_action_mapping(actions)
        
        self.assertEqual(len(self.env.action_map), 2)
        self.assertEqual(len(self.env.current_legal_actions), 2)
        self.assertEqual(self.env.action_map[0].mode, ActionType.PASS)
        self.assertEqual(self.env.action_map[1].mode, ActionType.PLAY_FROM_HAND)
    
    def test_state_to_observation(self):
        from gymenv import GameState
        
        state = GameState(
            player_health=20,
            opponent_health=15,
            player_action_points=2,
            hand_size=4,
            deck_size=30,
            arsenal_size=1,
            pitch_size=5,
            graveyard_size=10,
            banish_size=2,
            current_player=1,
            turn_phase='M',
            combat_chain_active=False,
            available_actions=[],
            raw_state={}
        )
        
        self.env.player_id = 1
        obs = self.env._state_to_observation(state)
        
        self.assertEqual(obs.shape, (50,))
        self.assertAlmostEqual(obs[0], 20/40, places=5)  # Normalized health
        self.assertAlmostEqual(obs[1], 15/40, places=5)  # Opponent health
        self.assertAlmostEqual(obs[2], 2/5, places=5)    # Action points
        self.assertEqual(obs[9], 1.0)    # Current player is us
    
    def test_reward_calculation(self):
        from gymenv import GameState
        
        # Test win condition
        win_state = GameState(
            player_health=20, opponent_health=0, player_action_points=1,
            hand_size=4, deck_size=30, arsenal_size=0, pitch_size=0,
            graveyard_size=0, banish_size=0, current_player=1,
            turn_phase='M', combat_chain_active=False,
            available_actions=[], raw_state={}
        )
        
        reward = self.env._calculate_reward(win_state)
        self.assertGreater(reward, 90)  # Should get win bonus
        
        # Test loss condition
        loss_state = GameState(
            player_health=0, opponent_health=20, player_action_points=0,
            hand_size=4, deck_size=30, arsenal_size=0, pitch_size=0,
            graveyard_size=0, banish_size=0, current_player=1,
            turn_phase='M', combat_chain_active=False,
            available_actions=[], raw_state={}
        )
        
        reward = self.env._calculate_reward(loss_state)
        self.assertLess(reward, -90)  # Should get loss penalty
    
    def test_termination(self):
        from gymenv import GameState
        
        # Test player death
        dead_state = GameState(
            player_health=0, opponent_health=20, player_action_points=0,
            hand_size=0, deck_size=0, arsenal_size=0, pitch_size=0,
            graveyard_size=0, banish_size=0, current_player=1,
            turn_phase='M', combat_chain_active=False,
            available_actions=[], raw_state={}
        )
        
        self.assertTrue(self.env._is_terminated(dead_state))
        
        # Test opponent death
        win_state = GameState(
            player_health=20, opponent_health=0, player_action_points=1,
            hand_size=4, deck_size=30, arsenal_size=0, pitch_size=0,
            graveyard_size=0, banish_size=0, current_player=1,
            turn_phase='M', combat_chain_active=False,
            available_actions=[], raw_state={}
        )
        
        self.assertTrue(self.env._is_terminated(win_state))
        
        # Test ongoing game
        ongoing_state = GameState(
            player_health=20, opponent_health=15, player_action_points=1,
            hand_size=4, deck_size=30, arsenal_size=0, pitch_size=0,
            graveyard_size=0, banish_size=0, current_player=1,
            turn_phase='M', combat_chain_active=False,
            available_actions=[], raw_state={}
        )
        
        self.assertFalse(self.env._is_terminated(ongoing_state))


class TestIntegration(unittest.TestCase):
    """Integration tests that would require server access"""
    
    @unittest.skip("Requires server access")
    def test_real_server_connection(self):
        """Test actual connection to Talishar server"""
        config = GameConfig(backend_url="https://talishar.net/")
        env = TalisharGymEnvironment(config)
        
        try:
            obs, info = env.reset()
            self.assertIsInstance(obs, np.ndarray)
            self.assertIn('legal_actions', info)
        finally:
            env.close()


if __name__ == "__main__":
    # Run basic tests that don't require server
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTest(unittest.makeSuite(TestTalisharAction))
    suite.addTest(unittest.makeSuite(TestGameConfig))
    suite.addTest(unittest.makeSuite(TestTalisharGymEnvironment))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    if result.wasSuccessful():
        print("\n✅ All tests passed!")
    else:
        print(f"\n❌ {len(result.failures)} test(s) failed")
        for test, error in result.failures:
            print(f"FAIL: {test}")
            print(error)
