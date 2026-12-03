import torch
import torch.nn.functional as F
from geomloss import SamplesLoss
wasserstein_fn = SamplesLoss(loss="sinkhorn", p=2, blur=0.0005)


def loss(z_s, z_t, mu, e_logit, a_s, y_s, args):
    y_true = y_s[torch.arange(y_s.size(0)), a_s]
    loss_mu = F.mse_loss(mu, y_true)
    loss_e = F.cross_entropy(e_logit, a_s)
    # A zero weight disables alignment; other weights must not silently skip it.
    loss_I = wasserstein_fn(z_t, z_s) if args.lam_I != 0 else z_s.new_zeros(())
    total_loss = loss_mu + args.lam_e * loss_e + args.lam_I * loss_I
    return total_loss
