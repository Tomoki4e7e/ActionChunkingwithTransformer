"""imitate_episodes.py with the tokens of progress_tokens.py; nothing else of the training changes. Same arguments; --residual_tactile takes the token folder.
  * token dropout, training split only: each group of channels (surprise, progress) is hidden per sample with PROGRESS_TOKEN_DROP [0.3], and its
    'given' channel is 0. Together with --proprio_dropout and --tactile_dropout this keeps the policy from relying on one input alone."""
import os

import numpy as np

import imitate_episodes
import utils
from progress_tokens import DIM, GROUPS, ProgressTokens

DROP = float(os.environ.get('PROGRESS_TOKEN_DROP', .3))
plain_state = utils.EpisodicDataset.policy_state


def policy_state(self, observed, index, step):
    out = plain_state(self, observed, index, step)
    if self.residual is None or self.mode != 'train' or out.ndim != 1:
        return out
    tokens = out[-2 * DIM:].reshape(2, DIM)      # a copy of the sample (np.concatenate)
    for channels in GROUPS.values():
        if np.random.random_sample() < DROP:
            tokens[:, channels] = 0
    return out


if __name__ == '__main__':
    utils.EpisodicDataset.policy_state = policy_state
    imitate_episodes.ResidualTactileFeatures = ProgressTokens
    imitate_episodes.main(vars(imitate_episodes.training_parser().parse_args()))
