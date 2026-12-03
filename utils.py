from torch.utils.data import TensorDataset
import torch
import random
import numpy as np
import pandas as pd

def get_train_dataset(X_source, Y_source, A_source):
    return TensorDataset(
        torch.FloatTensor(X_source),
        torch.FloatTensor(Y_source),
        torch.LongTensor(A_source),
    )

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def save_results(rewards, uppers, args, path=None):
    if path is None:
        from datetime import datetime
        path = datetime.now().strftime('%Y%m%d_%H%M%S') + '.xlsx'
    regrets = uppers - rewards
    df = pd.DataFrame({'Reward': rewards, 'TotalUp': uppers, 'Regret': regrets})
    summary = pd.DataFrame([
        {'Reward': 'mean', 'TotalUp': rewards.mean(), 'Regret': regrets.mean()},
        {'Reward': 'std',  'TotalUp': rewards.std(),  'Regret': regrets.std()},
        {'Reward': 'min',  'TotalUp': rewards.min(),  'Regret': regrets.min()},
        {'Reward': 'max',  'TotalUp': rewards.max(),  'Regret': regrets.max()},
    ])
    params = pd.DataFrame([{'Reward': k, 'TotalUp': v, 'Regret': ''} for k, v in vars(args).items()])
    pd.concat([df, summary, params], ignore_index=True).to_excel(path, index=False)