from copy import deepcopy

import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Subset

from loss import loss_stage1


CROSSFIT_FOLDS = 5


class CrossFittedPolicy(nn.Module):
    """One policy head evaluated with each frozen fold encoder."""

    def __init__(self, policy_head, encoders, fold_weights):
        super().__init__()
        self.policy_head = policy_head
        self.encoders = nn.ModuleList(encoders)
        self.register_buffer("fold_weights", fold_weights)

    def forward(self, x):
        return sum(weight * self.policy_head(encoder(x))
                   for weight, encoder in zip(self.fold_weights, self.encoders))


def fit_nuisance(toolnet, loader, target_train, args):
    optimizer = torch.optim.Adam(toolnet.parameters(), lr=args.lr_toolnet)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch_toolnet, eta_min=1e-6)
    toolnet.train()
    for _ in range(args.epoch_toolnet):
        for x, y, actions in loader:
            indices = torch.randperm(len(target_train))[:args.batch_size]
            x, y, actions = (tensor.to(target_train.device) for tensor in (x, y, actions))
            z_source, z_target, mu, logits = toolnet(x, target_train[indices], actions)
            loss = loss_stage1.loss(z_source, z_target, mu, logits, actions, y, args)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss in cross-fitting nuisance training")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    toolnet.eval().requires_grad_(False)


def train(toolnet, policynet, train_dataset, target_train, args, device, *, seed=0):
    """Fit a five-fold policy using labeled source data and target training covariates."""
    if len(train_dataset) < CROSSFIT_FOLDS or len(target_train) == 0:
        raise ValueError("Five-fold training requires at least five source rows and one target training row")

    x_source, y_source, actions = train_dataset.tensors
    labels = actions.detach().cpu().numpy()
    split_options = dict(n_splits=CROSSFIT_FOLDS, shuffle=True, random_state=100000 + seed)
    if np.unique(labels, return_counts=True)[1].max() < CROSSFIT_FOLDS:
        # StratifiedKFold cannot split when all action classes are this small.
        folds = list(KFold(**split_options).split(labels))
    else:
        folds = list(StratifiedKFold(**split_options).split(labels, labels))

    target_train = target_train.to(device)
    x_source, y_source, actions = (tensor.to(device) for tensor in (x_source, y_source, actions))
    factual_rewards = y_source.gather(1, actions[:, None]).squeeze(1)
    nuisance_rng = torch.random.get_rng_state()
    encoders = []
    features_oof = None
    baseline_oof = target_train.new_empty(len(train_dataset))
    propensity_oof = torch.empty_like(baseline_oof)

    for fold, (included, held_out) in enumerate(folds):
        model = deepcopy(toolnet).to(device)
        loader = DataLoader(Subset(train_dataset, included.tolist()),
                            batch_size=args.batch_size, shuffle=True)
        # Give each fold the same initial weights and sampling stream.
        torch.random.set_rng_state(nuisance_rng)
        fit_nuisance(model, loader, target_train, args)
        held_out = torch.as_tensor(held_out, device=device)
        with torch.no_grad():
            source_features = model.encoder(x_source[held_out])
            if features_oof is None:
                latent_dim = source_features.shape[-1]
                features_oof = source_features.new_empty((len(train_dataset), latent_dim))
                target_features = source_features.new_empty((CROSSFIT_FOLDS, len(target_train), latent_dim))
                target_rewards = y_source.new_empty((CROSSFIT_FOLDS, len(target_train), y_source.shape[1]))
            features_oof[held_out] = source_features
            held_actions = actions[held_out, None]
            baseline_oof[held_out] = model.predict_outcomes(source_features).gather(1, held_actions).squeeze(1)
            propensity_oof[held_out] = model.e_head(source_features).softmax(1).gather(1, held_actions).squeeze(1)
            target_features[fold] = model.encoder(target_train)
            target_rewards[fold] = model.predict_outcomes(target_features[fold])
        encoders.append(model.encoder)

    residuals = factual_rewards - baseline_oof
    predictions = (features_oof, target_features, target_rewards, residuals, propensity_oof)
    if not all(torch.isfinite(tensor).all() for tensor in predictions) or (propensity_oof <= 0).any():
        raise FloatingPointError("Invalid cross-fitting predictions or observed-action propensities")

    fold_weights = target_train.new_tensor([len(held_out) / len(train_dataset) for _, held_out in folds])
    policy_head = policynet.to(device).train()
    optimizer = torch.optim.AdamW(policy_head.parameters(), lr=args.lr_policynet)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epoch_policynet, eta_min=1e-6)
    batches = DataLoader(torch.arange(len(train_dataset)), batch_size=args.batch_size, shuffle=True)
    for _ in range(args.epoch_policynet):
        for indices in batches:
            target_indices = torch.randperm(len(target_train))[:args.batch_size]
            target_policy = policy_head(target_features[:, target_indices])
            direct = (target_policy * target_rewards[:, target_indices]).sum(-1).mean(1)
            factual_policy = policy_head(features_oof[indices]).gather(1, actions[indices, None]).squeeze(1)
            correction = (factual_policy / propensity_oof[indices] * residuals[indices]).mean()
            loss = -(fold_weights * direct).sum() - correction
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite cross-fitted policy loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    return CrossFittedPolicy(policy_head, encoders, fold_weights).eval()
