import torch
from torch import nn



class WalkerPolicy(nn.Module):
    def __init__(self, state_dim: int = 29, action_dim: int = 8, load_weights: bool = False):
        super().__init__()

        # TODO: load learned stored network weights using the load_weights() function.
        if load_weights:
            pass

    # TODO: implement a determine_actions() function mapping from (N, state_dim) states into (N, action_dim) actions
    def determine_actions(self, states: torch.Tensor) -> torch.Tensor:
        """
        Given states tensor, returns the deterministic actions tensor.
        This would be used for control.

        Args:
            states (torch.Tensor): (N, state_dim) tensor

        Returns:
            actions (torch.Tensor): (N, action_dim) tensor
        """

        return torch.zeros((states.shape[0], 8))

    # TODO: implement a sample_actions() function mapping from (N, state_dim) states into (N, action_dim) actions
    def sample_actions(self, states: torch.Tensor) -> torch.Tensor:
        """
        Sample actions from the policy for the current states.

        Args:
            states (torch.Tensor): (N, state_dim) tensor.

        Returns:
            torch.Tensor: (N, action_dim) tensor of sampled actions.
        """

        return torch.zeros((states.shape[0], 8))



    def save_weights(self, path: str = 'walker_weights.pt') -> None:
        # helper function to save your network weights
        torch.save(self.state_dict(), path)

    def load_weights(self, path: str = 'walker_weights.pt') -> None:
        # helper function to load your network weights
        self.load_state_dict(torch.load(path))
