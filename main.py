import argparse

import numpy as np
import torch

from dataset.Twins.dataset import real_data as twins_data
from dataset.JOBS.dataset import real_data as jobs_data
from dataset.generate_data import generate_data
from model import ToolNet, PolicyNet
from training import CROSSFIT_FOLDS, train
from utils import get_train_dataset, save_results, set_seed


def policy_value(probabilities, outcomes):
    actions = probabilities.argmax(dim=1, keepdim=True)
    reward = outcomes.gather(1, actions).mean().item()
    oracle = outcomes.max(dim=1).values.mean().item()
    return reward, oracle


@torch.no_grad()
def evaluate(policy, target_test, target_rewards):
    policy.eval()
    return policy_value(policy(target_test), target_rewards)


def main():
    parser = argparse.ArgumentParser(description="Train RDRPT with five-fold cross-fitting.")
    parser.add_argument('--n_source', type=int, default=10000)
    parser.add_argument('--n_target', type=int, default=10000)
    parser.add_argument('--dataset', type=str, default='jobs', choices=['synthetic', 'jobs', 'twins'])
    parser.add_argument('--n_runs', type=int, default=100)
    parser.add_argument('--latent_dim', type=int, default=32)

    # train
    parser.add_argument('--epoch_toolnet', type=int, default=100)
    parser.add_argument('--epoch_policynet', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr_toolnet', type=float, default=0.03)
    parser.add_argument('--lr_policynet', type=float, default=0.0008)

    # hyperparameters
    parser.add_argument('--q', type=float, default=1)
    parser.add_argument('--lam_e', type=float, default=0.5)
    parser.add_argument('--lam_I', type=float, default=0.1)
    args = parser.parse_args()
    args.crossfit_folds = CROSSFIT_FOLDS
    if args.dataset == 'synthetic':
        args.assignment_basis = 'mean'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rewards, uppers = [], []

    for run in range(args.n_runs):
        seed = run
        set_seed(seed)

        if args.dataset == 'synthetic':
            X_source, Y_source, A_source, _, X_target, Y_target = generate_data(
                n_source=args.n_source, n_target=args.n_target, q=args.q,
                assignment_basis=args.assignment_basis)
        elif args.dataset == 'jobs':
            X_source, Y_source, A_source, _, X_target, Y_target = jobs_data(seed=run%10)
        else:
            X_source, Y_source, A_source, _, X_target, Y_target = twins_data()

        train_dataset = get_train_dataset(X_source, Y_source, A_source)
        X_target = torch.tensor(X_target, dtype=torch.float32)
        Y_target = torch.tensor(Y_target, dtype=torch.float32)

        n_train = int(len(X_target) * 0.8)
        X_target_train = X_target[:n_train]
        X_target_test = X_target[n_train:].to(device)
        Y_target_test = Y_target[n_train:].to(device)

        toolnet = ToolNet(input_dim=X_target.shape[1], hidden_dim=32, latent_dim=args.latent_dim, num_actions=Y_target.shape[1]).to(device)
        policynet = PolicyNet(latent_dim=args.latent_dim, hidden_dim=64, num_actions=Y_target.shape[1]).to(device)

        policy = train(toolnet, policynet, train_dataset, X_target_train, args, device, seed=seed)
        reward, upper = evaluate(policy, X_target_test, Y_target_test)
        rewards.append(reward)
        uppers.append(upper)
        print(f'[Run {run+1}/{args.n_runs}] reward={reward:.4f}, regret={upper - reward:.4f}')

    rewards, uppers = np.array(rewards), np.array(uppers)
    regrets = uppers - rewards
    print(f'\n=== Results over {args.n_runs} runs ===')
    print(f'Reward  — mean: {rewards.mean():.4f}, std: {rewards.std():.4f}, min: {rewards.min():.4f}, max: {rewards.max():.4f}')
    print(f'Regret  — mean: {regrets.mean():.4f}, std: {regrets.std():.4f}, min: {regrets.min():.4f}, max: {regrets.max():.4f}')
    save_results(rewards, uppers, args)


if __name__ == '__main__':
    main()

