import gymnasium as gym
import numpy as np
import requests
import json
import time
import sys
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from enum import IntEnum
import logging
from rich.logging import RichHandler
from rich.console import Console
from rich.traceback import install
from rich import print as rprint

# Install rich traceback handler for better error formatting
install(show_locals=True)

# Create a rich console for enhanced output
console = Console()

# Set up Rich logging
# Clear any existing handlers first
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

# Create Rich handler with custom formatting
rich_handler = RichHandler(
    console=console,
    rich_tracebacks=True,
    show_path=True,
    show_time=True,
    markup=True
)

# Configure the logger
logging.basicConfig(
    level=logging.DEBUG,  # Changed back to INFO to reduce log noise and improve performance
    format="%(message)s",
    datefmt="[%X]",
    handlers=[rich_handler],
    force=True
)

logger = logging.getLogger(__name__)


class ActionType(IntEnum):
    """Talishar action modes from ProcessInput"""
    PLAY_EQUIPMENT_ABILITY = 3
    ADD_TO_ARSENAL = 4
    PLAY_FROM_ARSENAL = 5
    PITCH_DECK = 6
    NUMBER_INPUT = 7
    OPT_CHOOSE_TOP_OR_BOTTOM = 9
    ITEM_ABILITY = 10
    PLAY_FROM_BANISH = 14
    PLAY_FROM_THEIR_BANISH = 15
    CHOOSE = 18
    BUTTON_INPUT = 17
    MULTI_CHOOSE = 19
    YES_NO = 20
    COMBAT_CHAIN_ABILITY = 21
    AURA_ABILITY = 22
    CHOOSE_CARD = 23
    ALLY_ABILITY = 24
    LANDMARK_ABILITY = 25
    CHANGE_SETTING = 26
    PLAY_FROM_HAND = 27
    PAY_OR_DISCARD = 28
    CHOOSE_TOP_OPPONENT = 29
    NAME_CARD = 30
    REORDER_LAYERS = 33
    PLAY_FROM_DECK = 35
    PASS = 99
    BREAK_COMBAT_CHAIN = 100
    PASS_BLOCK_AND_REACTIONS = 101
    TOGGLE_EQUIPMENT_ACTIVE = 102
    TOGGLE_PERMANENT_ACTIVE = 103
    TOGGLE_OPPONENT_PERMANENT_ACTIVE = 104
    SKIP_ALL_RUNECHANTS = 105


@dataclass
class GameConfig:
    """Configuration for creating Talishar games"""
    backend_url: str = "http://host.docker.internal:5173/"
    format: str = "openformatcc"
    visibility: str = "private"
    deck_test_mode: bool = True
    deck_link: str = "https://fabrary.net/decks/01JZ35H07ZDNDFVY7CB6HJEFT7"
    ai_deck: str = "Dummy"  # Combat dummy opponent
    timeout: int = 30  # Reduced from 30 to 10 seconds
    max_game_length: int = 1000  # Max steps per game
    join_game: bool = False  # Whether to join an existing game
    existing_game_id: Optional[int] = None  # ID of the game to join
    existing_game_auth_key: Optional[str] = None  # Auth key for the existing game
    existing_game_player_id: Optional[int] = None  # ID of the player


@dataclass
class GameState:
    """Parsed game state from Talishar"""
    player_health: int
    opponent_health: int
    player_action_points: int
    hand_size: int
    deck_size: int
    arsenal_size: int
    pitch_size: int
    graveyard_size: int
    banish_size: int
    current_player: int
    turn_phase: str
    combat_chain_active: bool
    available_actions: List[Dict[str, Any]]
    raw_state: Dict[str, Any]


class TalisharAction:
    """Represents an action in Talishar"""
    def __init__(self, mode: int, button_input: str = "", card_id: str = "", card_index: int = -1):
        self.mode = mode
        self.button_input = button_input
        self.card_id = card_id
        self.card_index = card_index

    def to_request_params(self) -> Dict[str, str]:
        """Convert to request parameters for ProcessInput"""
        return {
            "mode": str(self.mode),
            "buttonInput": self.button_input,
            "cardID": str(self.card_index if self.card_index >= 0 else self.card_id)
        }

    def __str__(self):
        return f"TalisharAction(mode={self.mode}, button_input='{self.button_input}', " \
               f"card_id='{self.card_id}', card_index={self.card_index})"

class TalisharGymEnvironment(gym.Env):
    """
    Gymnasium environment for Flesh and Blood via Talishar server
    
    Action Space: Discrete actions representing different game moves
    Observation Space: Vector representation of the game state
    
    The environment handles:
    - Game creation and management
    - State parsing and normalization
    - Action validation and execution
    - Reward calculation
    """
    
    def __init__(self, config: GameConfig = None):
        super().__init__()
        
        self.config = config or GameConfig()
        self.session = requests.Session()
        
        # Optimize session for persistent connections
        self.session.headers.update({
            'User-Agent': 'TalisharRL/1.0',
            'Accept': 'application/json',
            'Content-Type': 'application/json',
            'Connection': 'keep-alive',  # Keep connections alive
            'Keep-Alive': 'timeout=60, max=1000'  # Keep connection alive for 60s, max 100 requests
        })
        
        # Configure connection pooling for better performance
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=1,  # Number of connection pools
            pool_maxsize=1,      # Max connections per pool
            max_retries=3,       # Retry on connection errors
            pool_block=False     # Don't block when pool is full
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
        
        # Game state
        self.game_id: Optional[int] = None
        self.player_id: Optional[int] = None
        self.auth_key: Optional[str] = None
        self.last_update: int = 0
        self.step_count: int = 0
        self.game_over: bool = False
        
        # Define action and observation spaces
        # We'll use a large discrete action space to cover all possible actions
        self.action_space = gym.spaces.Discrete(10000)  # Large space for all possible actions
        
        # Observation space: normalized game state vector
        # [player_health, opponent_health, action_points, hand_size, deck_size, 
        #  arsenal_size, pitch_size, graveyard_size, banish_size, current_player, 
        #  turn_phase_encoded, combat_chain_active, ...additional features]
        self.observation_space = gym.spaces.Box(
            low=0.0, 
            high=1.0, 
            shape=(50,),  # Expandable based on needs
            dtype=np.float32
        )
        
        # Action mapping
        self.action_map: List[TalisharAction] = []
        self.current_legal_actions: List[int] = []

        self.join_game = self.config.join_game
        self.existing_game_id = self.config.existing_game_id
        self.existing_game_auth_key = self.config.existing_game_auth_key
        self.existing_game_player_id = self.config.existing_game_player_id
        
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and start a new game"""
        super().reset(seed=seed)
        

        try:
            # Clean up previous game if exists
            if self.game_id:
                self._cleanup_game()
            
            # Create new game
            if self.join_game:
                if not self.existing_game_id or not self.existing_game_auth_key or not self.existing_game_player_id:
                    raise ValueError("Joining a game requires existing_game_id, existing_game_auth_key, and existing_game_player_id")
                logger.info(f"Joining existing game {self.existing_game_id} as player {self.existing_game_player_id}")
                self.game_id = self.existing_game_id
                self.auth_key = self.existing_game_auth_key
                self.player_id = self.existing_game_player_id
                self.join_game = False  # Reset after joining
            else:
                self._create_game()
            
            # Get initial state
            initial_state = self._get_game_state()
            observation = self._state_to_observation(initial_state)
            
            logger.info(f"Initial game state: {initial_state}")
            logger.info(f"Initial observation shape: {observation.shape}")

            self.step_count = 0
            self.game_over = False
            
            info = {
                'game_id': self.game_id,
                'player_id': self.player_id,
                'legal_actions': self.current_legal_actions
            }
            
            return observation, info
            
        except Exception as e:
            logger.error(f"Failed to reset environment: {e}")
            raise
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute an action and return the new state"""
        if self.game_over:
            raise RuntimeError("Game is over, call reset() to start a new game")
        
        # Validate action
        if action not in self.current_legal_actions:
            logger.warning(f"Illegal action {action}, using pass instead")
            action = self._get_pass_action()
        
        try:
            # Get current state before action for comparison
            old_state = self._get_game_state()
            old_last_update = self.last_update
            
            logger.info(f"[bold cyan]Before action - Last update: {old_last_update}, Turn: {old_state.current_player}, Phase: {old_state.turn_phase}[/bold cyan]")
            logger.info(f"Executing action: {self.action_map[action]}")
            
            # Execute action
            talishar_action = self.action_map[action]
            self._send_action(talishar_action)
            
            # Get new state
            new_state = self._get_game_state()
            new_last_update = self.last_update
            
            logger.info(f"[bold cyan]After action - Last update: {new_last_update}, Turn: {new_state.current_player}, Phase: {new_state.turn_phase}[/bold cyan]")
            
            # Check if state actually changed
            if old_last_update == new_last_update:
                logger.warning("[red]Game state did not update after action![/red]")
            else:
                logger.info("[green]Game state updated successfully[/green]")
            
            observation = self._state_to_observation(new_state)
            
            # Calculate reward
            reward = self._calculate_reward(new_state)
            
            # Check if game is over
            terminated = self._is_terminated(new_state)
            truncated = self.step_count >= self.config.max_game_length
            
            self.step_count += 1
            self.game_over = terminated or truncated
            
            info = {
                'game_state': new_state,
                'legal_actions': self.current_legal_actions,
                'step_count': self.step_count,
                'state_changed': old_last_update != new_last_update
            }
            
            return observation, reward, terminated, truncated, info
            
        except Exception as e:
            logger.error(f"Failed to execute step: {e}")
            # Return safe default state
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
            return observation, -1.0, True, False, {'error': str(e)}
    
    def _create_game(self):
        """Create a new game on the Talishar server"""
        url = f"{self.config.backend_url.rstrip('/')}/api/APIs/CreateGame.php"
        
        payload = {
            "format": self.config.format,
            "visibility": self.config.visibility,
            "deckTestMode": self.config.deck_test_mode,
            "fabdb": self.config.deck_link,
            "deckTestDeck": self.config.ai_deck
        }
        
        logger.info(f"[green]Creating game with payload:[/green] {payload}")
        response = self._make_request('POST', url, json=payload)
        logger.info(f"[green]Game creation response:[/green] {response}")

        if 'error' in response:
            raise RuntimeError(f"Failed to create game: {response['error']}")
        
        self.game_id = response.get('gameName')
        self.player_id = response.get('playerID', 1)
        self.auth_key = response.get('authKey')
        
        if not all([self.game_id, self.player_id, self.auth_key]):
            raise RuntimeError("Invalid game creation response")
        
        # Card selection
        payload = {"gameName":self.game_id,"playerID":self.player_id ,"authKey":self.auth_key,"submission":"{\"hero\":\"fai_rising_rebellion\",\"hands\":[\"searing_emberblade\"],\"head\":\"mask_of_the_pouncing_lynx\",\"chest\":\"flamescale_furnace\",\"arms\":\"tiger_stripe_shuko\",\"legs\":\"dragonscaler_flight_path\",\"deck\":[\"blaze_headlong_red\",\"blaze_headlong_red\",\"blaze_headlong_red\",\"blood_drop_red\",\"brand_with_cinderclaw_blue\",\"brand_with_cinderclaw_blue\",\"brand_with_cinderclaw_blue\",\"brand_with_cinderclaw_red\",\"brand_with_cinderclaw_red\",\"brand_with_cinderclaw_red\",\"brand_with_cinderclaw_yellow\",\"burning_blade_dance_red\",\"burning_blade_dance_red\",\"cinderskin_devotion_blue\",\"cinderskin_devotion_blue\",\"display_loyalty_red\",\"display_loyalty_red\",\"display_loyalty_red\",\"dragon_power_blue\",\"dragon_power_blue\",\"dragon_power_blue\",\"ignite_red\",\"ignite_red\",\"ignite_red\",\"lava_burst_red\",\"lava_burst_red\",\"lava_burst_red\",\"lava_vein_loyalty_blue\",\"lava_vein_loyalty_blue\",\"lava_vein_loyalty_red\",\"lava_vein_loyalty_red\",\"mounting_anger_red\",\"mounting_anger_red\",\"oath_of_loyalty_red\",\"oath_of_loyalty_red\",\"oath_of_loyalty_red\",\"phoenix_flame_red\",\"prowess_of_agility_blue\",\"prowess_of_agility_blue\",\"prowess_of_agility_blue\",\"rising_resentment_red\",\"rising_resentment_red\",\"rising_resentment_red\",\"ronin_renegade_red\",\"ronin_renegade_red\",\"ronin_renegade_red\",\"salt_the_wound_yellow\",\"salt_the_wound_yellow\",\"spreading_flames_red\",\"spreading_flames_red\",\"spreading_flames_red\",\"fire_tenet_strike_first_red\",\"fire_tenet_strike_first_red\",\"fire_tenet_strike_first_red\",\"loyalty_beyond_the_grave_red\",\"loyalty_beyond_the_grave_red\",\"loyalty_beyond_the_grave_red\",\"phoenix_flame_red\",\"rake_over_the_coals_red\",\"rake_over_the_coals_red\"],\"inventory\":[\"searing_emberblade\",\"mask_of_the_pouncing_lynx\",\"mask_of_momentum\",\"flamescale_furnace\",\"fyendals_spring_tunic\",\"tiger_stripe_shuko\",\"dragonscaler_flight_path\",\"tide_flippers\"]}"}
        response = self._make_request('POST', f"{self.config.backend_url.rstrip('/')}/api/APIs/SubmitSideboard.php", json=payload)

        if response.get('status') != 'OK':
            raise RuntimeError(f"Failed to submit deck: {response.get('error', 'Unknown error')}")
        
        logger.info(f"[bold green]Created game {self.game_id} as player {self.player_id}[/bold green]")
        
        # Wait for lobby to be ready and game to start
        self._wait_for_game_ready()
    
    def _wait_for_game_ready(self):
        """Wait for the game to be ready and started"""
        logger.info("[blue]Waiting for game to be ready...[/blue]")
        
        max_attempts = 30  # 30 seconds timeout
        for attempt in range(max_attempts):
            try:
                # Check lobby status
                lobby_response = self._get_lobby_refresh()
                
                logger.info(f"[blue]Lobby status:[/blue] {lobby_response}")
                if lobby_response.get('isMainGameReady'):
                    logger.info("[bold green]Game is ready, starting...[/bold green]")
                    time.sleep(2)  # Brief pause for the game to fully initialize
                    return
                
                # If not ready, wait and try again
                time.sleep(1)
                
            except Exception as e:
                logger.warning(f"Error checking lobby status (attempt {attempt + 1}): {e}")
                time.sleep(1)
        
        raise RuntimeError("Game did not become ready within timeout period")
    
    def _get_lobby_refresh(self):
        """Get lobby refresh data"""
        url = f"{self.config.backend_url.rstrip('/')}/api/APIs/GetLobbyRefresh.php"
        
        payload = {
            "gameName": self.game_id,
            "playerID": self.player_id,
            "authKey": self.auth_key,
            "lastUpdate": 0
        }
        
        return self._make_request('POST', url, json=payload)
    
    def _get_game_state(self) -> GameState:
        """Get current game state from server"""
        url = f"{self.config.backend_url.rstrip('/')}/api/GetNextTurn.php"
        
        params = {
            'gameName': str(self.game_id),
            'playerID': str(self.player_id),
            'authKey': self.auth_key,
            'lastUpdate': str(self.last_update)
        }
        
        # Build URL with parameters like the FE does
        query_params = '&'.join([f"{k}={v}" for k, v in params.items()])
        full_url = f"{url}?{query_params}"
        
        response = self._make_request('POST', full_url)
        
        if isinstance(response, str) and response.strip() == '0':
            # No update, return cached state or wait briefly
            # time.sleep(0.1)  # Commented out to reduce delays
            return self._get_game_state()
        
        if 'errorMessage' in response:
            raise RuntimeError(f"Game state error: {response['errorMessage']}")
        
        # Update last update timestamp
        self.last_update = response.get('lastUpdate', self.last_update)
        
        # Parse state
        return self._parse_game_state(response)
    
    def _parse_game_state(self, raw_state: Dict[str, Any]) -> GameState:
        """Parse raw Talishar state into structured GameState"""
        
        # Extract basic state directly from the raw state
        player_health = int(raw_state.get('playerHealth', 20))
        opponent_health = int(raw_state.get('opponentHealth', 20))
        
        # Handle playerAP which might be string or int
        player_ap = raw_state.get('playerAP', 1)
        player_action_points = int(player_ap) if isinstance(player_ap, str) else player_ap
        
        # Extract zone sizes  
        hand_size = len(raw_state.get('playerHand', []))  # Use correct key
        deck_size = int(raw_state.get('playerDeckCount', 40))  # Use correct key
        arsenal_size = len(raw_state.get('playerArse', []))  # Use correct key (note: 'playerArse' not 'playerArsenal')
        pitch_size = int(raw_state.get('playerPitchCount', 0))  # Use correct key (this is a count, not array) - convert to int
        graveyard_size = len(raw_state.get('playerDiscard', []))  # Use correct key
        banish_size = len(raw_state.get('playerBanish', []))  # Use correct key
        
        # Extract turn information
        current_player = raw_state.get('turnPlayer', 1)
        turn_phase = raw_state.get('turnPhase', {}).get('turnPhase', 'M')
        combat_chain_active = raw_state.get('activeChainLink') is not None
        
        # Extract available actions
        available_actions = self._extract_actions(raw_state)
        
        return GameState(
            player_health=player_health,
            opponent_health=opponent_health,
            player_action_points=player_action_points,
            hand_size=hand_size,
            deck_size=deck_size,
            arsenal_size=arsenal_size,
            pitch_size=pitch_size,
            graveyard_size=graveyard_size,
            banish_size=banish_size,
            current_player=current_player,
            turn_phase=turn_phase,
            combat_chain_active=combat_chain_active,
            available_actions=available_actions,
            raw_state=raw_state
        )
    
    def _extract_actions(self, raw_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract available actions from game state"""
        actions = []
        
        # Always add pass action
        actions.append({
            'mode': ActionType.PASS,
            'buttonInput': '',
            'cardID': '',
            'description': 'Pass'
        })
        
        # Log the key parts of the game state for debugging
        logger.debug(f"[cyan]Debugging game state:[/cyan]")
        logger.debug(f"[cyan]Turn player: {raw_state.get('turnPlayer')}[/cyan]")
        logger.debug(f"[cyan]Our player ID: {self.player_id}[/cyan]")
        logger.debug(f"[cyan]Turn phase: {raw_state.get('turnPhase', {})}[/cyan]")
        logger.debug(f"[cyan]Have priority: {raw_state.get('havePriority')}[/cyan]")
        
        # Extract actions from player input popup
        popup = raw_state.get('playerInputPopUp', {})
        logger.debug(f"[cyan]Player input popup: {popup}[/cyan]")
        
        if popup and popup.get('active'):
            logger.debug(f"[green]Popup is active![/green]")
            buttons = popup.get('buttons', [])
            logger.debug(f"[cyan]Popup buttons: {buttons}[/cyan]")
            
            for button in buttons:
                if isinstance(button, dict):
                    actions.append({
                        'mode': button.get('mode', ActionType.PASS),
                        'buttonInput': button.get('buttonInput', ''),
                        'cardID': button.get('cardID', ''),
                        'description': button.get('caption', 'Unknown action')
                    })
            
            # Also extract card choices from popup
            popup_data = popup.get('popup', {})
            if popup_data:
                logger.debug(f"[cyan]Popup data: {popup_data}[/cyan]")
                cards = popup_data.get('cards', [])
                logger.debug(f"[cyan]Popup cards: {cards}[/cyan]")
                
                for card in cards:
                    if isinstance(card, dict) and card.get('action'):
                        actions.append({
                            'mode': card.get('action'),
                            'buttonInput': '',
                            'cardID': card.get('actionDataOverride', ''),
                            'description': f"Choose {card.get('cardNumber', 'card')} from deck"
                        })
        else:
            logger.debug(f"[yellow]No active popup found[/yellow]")
        
        # Extract card actions from hand
        hand = raw_state.get('playerHand', [])  # Use the correct key!
        
        logger.debug(f"[cyan]Hand cards: {len(hand)} cards[/cyan]")
        logger.debug(f"[cyan]Hand contents: {hand}[/cyan]")
        
        for i, card in enumerate(hand):
            if isinstance(card, dict) and card.get('action') and card.get('action') != 0:
                logger.debug(f"[green]Found actionable card in hand: {card}[/green]")
                actions.append({
                    'mode': card.get('action'),
                    'buttonInput': '',
                    'cardID': str(i),
                    'description': f"Play {card.get('cardNumber', 'card')} from hand"
                })
        
        # Extract equipment actions 
        equipment = raw_state.get('playerEquipment', [])
        logger.debug(f"[cyan]Equipment: {len(equipment)} pieces[/cyan]")
        
        for i, equip in enumerate(equipment):
            if isinstance(equip, dict) and equip.get('action') and equip.get('action') != 0:
                logger.debug(f"[green]Found actionable equipment: {equip}[/green]")
                actions.append({
                    'mode': equip.get('action'),
                    'buttonInput': '',
                    'cardID': equip.get('actionDataOverride', str(i)),
                    'description': f"Activate {equip.get('cardNumber', 'equipment')}"
                })
        
        # Update action mapping
        self._update_action_mapping(actions)
        
        logger.info(f"[cyan]Extracted {len(actions)} actions from game state[/cyan]")
        
        return actions
    
    def _update_action_mapping(self, actions: List[Dict[str, Any]]):
        """Update the action mapping and legal actions list"""
        self.action_map = []
        self.current_legal_actions = []
        
        for i, action_dict in enumerate(actions):
            talishar_action = TalisharAction(
                mode=action_dict.get('mode', ActionType.PASS),
                button_input=action_dict.get('buttonInput', ''),
                card_id=action_dict.get('cardID', ''),
                card_index=int(action_dict.get('cardID', -1)) if action_dict.get('cardID', '').isdigit() else -1
            )
            self.action_map.append(talishar_action)
            self.current_legal_actions.append(i)

        logger.info(f"[magenta]Legal actions:[/magenta] {self.current_legal_actions}")
        logger.info(f"[magenta]Action map:[/magenta] {[str(x) for x in self.action_map]}")
    
    def _send_action(self, action: TalisharAction):
        """Send an action to the Talishar server"""
        url = f"{self.config.backend_url.rstrip('/')}/api/ProcessInput.php"
        
        params = {
            'gameName': str(self.game_id),
            'playerID': str(self.player_id),
            'authKey': self.auth_key,
            **action.to_request_params()
        }
        
        logger.info(f"[yellow]Sending action to {url}[/yellow]")
        logger.info(f"[yellow]Action params: {params}[/yellow]")
        
        response = self._make_request('GET', url, params=params)
        
        # Check if the server returned an error
        if isinstance(response, dict) and 'error' in response:
            logger.warning(f"[red]Server rejected action: {response['error']}[/red]")
            # Don't raise an exception, just log the warning and continue
            # This allows the RL agent to learn from invalid actions
        else:
            logger.info(f"[yellow]Sent action {action.mode} with response:[/yellow] {response}")
        
        # Add a small delay to allow the server to process the action
        # time.sleep(0.5)
    
    def _state_to_observation(self, state: GameState) -> np.ndarray:
        """Convert GameState to normalized observation vector"""
        obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        
        # Normalize health (0-1, assuming max 40 health)
        obs[0] = min(state.player_health / 40.0, 1.0)
        obs[1] = min(state.opponent_health / 40.0, 1.0)
        
        # Normalize action points (0-1, assuming max 5)
        obs[2] = min(state.player_action_points / 5.0, 1.0)
        
        # Normalize zone sizes (0-1, assuming reasonable maximums)
        obs[3] = min(state.hand_size / 10.0, 1.0)  # Max 10 cards in hand
        obs[4] = min(state.deck_size / 60.0, 1.0)  # Max 60 card deck
        obs[5] = min(state.arsenal_size / 5.0, 1.0)  # Max 5 arsenal
        obs[6] = min(state.pitch_size / 20.0, 1.0)  # Max 20 pitch
        obs[7] = min(state.graveyard_size / 60.0, 1.0)  # Max 60 graveyard
        obs[8] = min(state.banish_size / 20.0, 1.0)  # Max 20 banish
        
        # Current player (0 or 1)
        obs[9] = 1.0 if state.current_player == self.player_id else 0.0
        
        # Turn phase encoding (simple binary features)
        phase_map = {'M': 0, 'A': 1, 'D': 2, 'P': 3}
        phase_idx = phase_map.get(state.turn_phase, 0)
        obs[10 + phase_idx] = 1.0  # One-hot encoding for phase
        
        # Combat chain active
        obs[14] = 1.0 if state.combat_chain_active else 0.0
        
        # Number of available actions (normalized)
        obs[15] = min(len(state.available_actions) / 20.0, 1.0)
        
        # Additional features can be added here (equipment, auras, etc.)
        
        return obs
    
    def _calculate_reward(self, state: GameState) -> float:
        """Calculate reward based on current game state"""
        reward = 0.0
        
        # Health differential reward
        health_diff = state.player_health - state.opponent_health
        reward += health_diff * 0.1
        
        # Win/loss rewards
        if state.opponent_health <= 0:
            reward += 100.0  # Win bonus
        elif state.player_health <= 0:
            reward -= 100.0  # Loss penalty
        
        # Small penalty for long games to encourage efficiency
        reward -= 0.01
        
        # Action point efficiency (having action points is good)
        reward += state.player_action_points * 0.5
        
        return reward
    
    def _is_terminated(self, state: GameState) -> bool:
        """Check if the game has ended"""
        return state.player_health <= 0 or state.opponent_health <= 0
    
    def _get_pass_action(self) -> int:
        """Get the index of the pass action"""
        for i, action in enumerate(self.action_map):
            if action.mode == ActionType.PASS:
                return i
        return 0  # Fallback to first action
    
    def _make_request(self, method: str, url: str, **kwargs) -> Any:
        """Make HTTP request with error handling"""
        try:
            # Only log debug info for non-polling requests to reduce noise
            is_polling = 'GetNextTurn.php' in url
            
            if not is_polling:
                logger.debug(f"[blue]Making {method} request to {url} with params: {kwargs.get('params', {})}[/blue]")

            response = self.session.request(method, url, timeout=self.config.timeout, **kwargs)
            response.raise_for_status()
            
            # Check if response has content
            response_text = response.text.strip()
            
            if not is_polling:
                logger.debug(f"[blue]Response status: {response.status_code}, content length: {len(response_text)}[/blue]")
            
            if not response_text:
                # Empty response - this is normal for some Talishar endpoints
                if not is_polling:
                    logger.debug("[blue]Empty response received (normal for some actions)[/blue]")
                return {}
            
            # Try to parse JSON, fall back to text
            try:
                return response.json()
            except json.JSONDecodeError:
                # Check if this looks like an error response
                if '<BR>' in response_text.upper() or 'INVALID' in response_text.upper():
                    logger.error(f"[red]Server returned error: {response_text}[/red]")
                    # Return a structured error response
                    return {"error": response_text.replace('<BR>', ' ').replace('<br>', ' ').strip()}
                else:
                    # If it's not JSON and not an obvious error, return the text
                    if not is_polling:
                        logger.debug(f"[blue]Non-JSON response received: {response_text}[/blue]")
                    return response_text
                
        except requests.RequestException as e:
            logger.error(f"Request failed: {e}")
            raise
    
    def _cleanup_game(self):
        """Clean up the current game"""
        if self.game_id and self.auth_key:
            try:
                # Concede the game to clean up
                url = f"{self.config.backend_url.rstrip('/')}/api/ProcessInput.php"
                params = {
                    'gameName': str(self.game_id),
                    'playerID': str(self.player_id),
                    'authKey': self.auth_key,
                    'mode': '100002'  # CONCEDE_GAME
                }
                self._make_request('GET', url, params=params)
            except Exception as e:
                logger.warning(f"Failed to cleanup game: {e}")
        
        self.game_id = None
        self.player_id = None
        self.auth_key = None
        self.last_update = 0
    
    def close(self):
        """Close the environment and cleanup"""
        self._cleanup_game()
        self.session.close()


def create_talishar_env(backend_url: str = "http://host.docker.internal:5173/", **kwargs) -> TalisharGymEnvironment:
    """Factory function to create a Talishar environment"""
    config = GameConfig(backend_url=backend_url, **kwargs)
    return TalisharGymEnvironment(config)


if __name__ == "__main__":
    # Example usage
    config = GameConfig(
        backend_url="http://host.docker.internal:5173/",
        deck_test_mode=True,
        # join_game=True,
        # existing_game_id=165,  # Replace with actual game ID if joining
        # existing_game_auth_key="1de4307c24f9d6d87fcc2abe394a57be1b60bb3ad3637cb52b083b0bb608b467",  # Replace with actual auth key
        # existing_game_player_id=1  # Replace with actual player ID
    )
    
    env = TalisharGymEnvironment(config)
    
    try:
        print("Starting environment reset...")
        obs, info = env.reset()
        print(f"Initial observation shape: {obs.shape}")
        print(f"Legal actions: {len(info['legal_actions'])}")
        print(f"Legal actions: {info['legal_actions']}")
        for step in range(100):
            # Random action from legal actions
            action = np.random.choice(info['legal_actions'])
            obs, reward, terminated, truncated, info = env.step(action)
            
            print(f"Step {step}: reward={reward}, terminated={terminated}")
            
            if terminated or truncated:
                break
                
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()
