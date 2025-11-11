import random

from player_hex import PlayerHex
from seahorse.game.action import Action
from seahorse.game.game_state import GameState
from game_state_hex import GameStateHex


class MyPlayer(PlayerHex):
    def __init__(self, piece_type: str, name: str = "MyPlayer"):
        super().__init__(piece_type, name)

    # -------- evaluation ----------
    @staticmethod
    def evaluate_state(state: GameStateHex, my_piece: str) -> float:
        # 1) terminal?
        if state.is_done():
            # find which player has score 1
            for p in state.players:
                if state.scores[p.id] == 1:
                    # if the winner’s piece is my piece → +inf, else -inf
                    if p.get_piece_type() == my_piece:
                        return float("inf")
                    else:
                        return float("-inf")
            # should not come here
            return 0.0

        # 2) non-terminal: very simple heuristic
        env = state.get_rep().get_env()
        red_count = 0
        blue_count = 0
        for cell in env.values():
            t = cell.get_type()
            if t == "R":
                red_count += 1
            elif t == "B":
                blue_count += 1

        # tiny bias toward center so all moves don’t look equal
        dim = state.get_rep().get_dimensions()[0]
        center = (dim - 1) / 2
        center_bonus = 0.0
        for (i, j), cell in env.items():
            if cell.get_type() == my_piece:
                # closer to center → small bonus
                center_bonus += 0.01 * (1.0 - (abs(i - center) + abs(j - center)) / (2 * center))

        if my_piece == "R":
            return (red_count - blue_count) + center_bonus
        else:
            return (blue_count - red_count) + center_bonus

    # -------- minimax ----------
    @staticmethod
    def minimax(state: GameStateHex, depth: int, maximizing: bool, my_piece: str) -> float:
        if depth == 0 or state.is_done():
            return MyPlayer.evaluate_state(state, my_piece)

        actions = list(state.generate_possible_light_actions())

        if maximizing:
            best = float("-inf")
            for a in actions:
                child = state.apply_action(a)
                val = MyPlayer.minimax(child, depth - 1, False, my_piece)
                if val > best:
                    best = val
            return best
        else:
            best = float("inf")
            for a in actions:
                child = state.apply_action(a)
                val = MyPlayer.minimax(child, depth - 1, True, my_piece)
                if val < best:
                    best = val
            return best

    # -------- main entry ----------
    def compute_action(self, current_state: GameState, remaining_time: int = int(1e9), **kwargs) -> Action:
        depth = 2  # keep small for now
        best_value = float("-inf")
        best_actions = []

        for action in current_state.generate_possible_light_actions():
            next_state = current_state.apply_action(action)
            val = MyPlayer.minimax(next_state, depth - 1, False, self.piece_type)

            if val > best_value:
                best_value = val
                best_actions = [action]
            elif val == best_value:
                best_actions.append(action)

        # avoid always playing the first cell
        return random.choice(best_actions)
