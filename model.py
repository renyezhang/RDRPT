import torch
import torch.nn as nn

class ToolNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, num_actions):
        super().__init__()

        if not 2 <= num_actions <= 4:
            raise ValueError("ToolNet supports 2 to 4 actions")
        self.num_actions = num_actions

        # x -> z
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

        # z -> mu
        self.mu_head_a0 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.mu_head_a1 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.mu_head_a2 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.mu_head_a3 = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # z -> e
        self.e_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )

    def predict_outcomes(self, z):
        """Return one outcome prediction per configured action."""
        heads = [self.mu_head_a0, self.mu_head_a1,
                 self.mu_head_a2, self.mu_head_a3][:self.num_actions]
        return torch.cat([head(z) for head in heads], dim=-1)

    def forward(self, x_s, x_t, a_s):
        z_s = self.encoder(x_s)
        z_t = self.encoder(x_t)
        mu_all = self.predict_outcomes(z_s)
        mu_s = mu_all.gather(1, a_s[:, None]).squeeze(1)
        e_logit = self.e_head(z_s)
        return z_s, z_t, mu_s, e_logit


class PolicyNet(nn.Module):
    def __init__(self, latent_dim, hidden_dim, num_actions):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
            nn.Softmax(dim=-1)
        )

    def forward(self, z):
        return self.net(z)
