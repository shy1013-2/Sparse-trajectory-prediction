import random

import torch
import torch.nn as nn


def linear_interpolate_sparse_sequence(obs_xyz, valid_mask, frame_index):
    dense = obs_xyz.clone()
    batch_size, seq_len, _ = obs_xyz.shape

    for batch_id in range(batch_size):
        mask = valid_mask[batch_id] > 0.5
        valid_ids = torch.nonzero(mask, as_tuple=False).flatten()

        if valid_ids.numel() == 0:
            dense[batch_id].zero_()
            continue

        if valid_ids.numel() == 1:
            dense[batch_id] = obs_xyz[batch_id, valid_ids[0]].unsqueeze(0).repeat(seq_len, 1)
            continue

        sample = obs_xyz[batch_id].clone()
        sample[: valid_ids[0]] = sample[valid_ids[0]]
        sample[valid_ids[-1] + 1 :] = sample[valid_ids[-1]]

        for start_idx, end_idx in zip(valid_ids[:-1], valid_ids[1:]):
            start_idx = int(start_idx.item())
            end_idx = int(end_idx.item())
            if end_idx <= start_idx + 1:
                continue

            start_time = frame_index[batch_id, start_idx]
            end_time = frame_index[batch_id, end_idx]
            denom = (end_time - start_time).clamp_min(1.0)
            segment_time = frame_index[batch_id, start_idx : end_idx + 1]
            ratio = ((segment_time - start_time) / denom).unsqueeze(-1)
            start_value = sample[start_idx]
            end_value = sample[end_idx]
            sample[start_idx : end_idx + 1] = start_value + ratio * (end_value - start_value)

        dense[batch_id] = sample

    return dense


def hold_last_valid_sequence(obs_xyz, valid_mask):
    dense = obs_xyz.clone()
    batch_size, seq_len, _ = obs_xyz.shape

    for batch_id in range(batch_size):
        mask = valid_mask[batch_id] > 0.5
        valid_ids = torch.nonzero(mask, as_tuple=False).flatten()

        if valid_ids.numel() == 0:
            dense[batch_id].zero_()
            continue

        last_value = obs_xyz[batch_id, valid_ids[-1]]
        dense[batch_id] = last_value.unsqueeze(0).repeat(seq_len, 1)
        dense[batch_id, valid_ids] = obs_xyz[batch_id, valid_ids]

    return dense


class SparseObservationGenerator:
    def __init__(
        self,
        random_rate=0.1,
        burst_rate=0.05,
        min_burst=2,
        max_burst=6,
        keep_ends=True,
    ):
        self.random_rate = random_rate
        self.burst_rate = burst_rate
        self.min_burst = min_burst
        self.max_burst = max_burst
        self.keep_ends = keep_ends

    def _valid_candidates(self, seq_len):
        start = 1 if self.keep_ends and seq_len > 1 else 0
        end = seq_len - 1 if self.keep_ends and seq_len > 1 else seq_len
        return list(range(start, end))

    def corrupt(self, obs_xyz, frame_index, rng=None):
        del frame_index  # frame_index is kept for interface symmetry.
        rng = rng if rng is not None else random

        batch_size, seq_len, _ = obs_xyz.shape
        valid_mask = torch.ones(batch_size, seq_len, dtype=obs_xyz.dtype, device=obs_xyz.device)
        candidate_ids = self._valid_candidates(seq_len)

        if not candidate_ids:
            return obs_xyz.clone(), valid_mask

        for batch_id in range(batch_size):
            sample_mask = torch.ones(seq_len, dtype=torch.bool, device=obs_xyz.device)

            random_drop_count = int(len(candidate_ids) * self.random_rate)
            if random_drop_count > 0:
                random_ids = rng.sample(candidate_ids, k=min(random_drop_count, len(candidate_ids)))
                sample_mask[random_ids] = False

            cursor = candidate_ids[0]
            candidate_max = candidate_ids[-1]
            while cursor <= candidate_max:
                if cursor in candidate_ids and rng.random() < self.burst_rate:
                    burst_len = rng.randint(self.min_burst, self.max_burst)
                    burst_end = min(cursor + burst_len, candidate_max + 1)
                    sample_mask[cursor:burst_end] = False
                    cursor = burst_end
                else:
                    cursor += 1

            if self.keep_ends and seq_len > 1:
                sample_mask[0] = True
                sample_mask[-1] = True

            valid_mask[batch_id] = sample_mask.to(obs_xyz.dtype)

        sparse_obs = obs_xyz * valid_mask.unsqueeze(-1)
        return sparse_obs, valid_mask


class SparseTrajectoryAdapter(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
        min_valid_points=3,
    ):
        super().__init__()
        self.min_valid_points = min_valid_points
        self.encoder = nn.GRU(
            input_size=6,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, sparse_obs, valid_mask, frame_index):
        valid_mask = valid_mask.to(sparse_obs.dtype)
        base_dense = linear_interpolate_sparse_sequence(sparse_obs, valid_mask, frame_index)

        relative_time = frame_index - frame_index[:, :1]
        relative_time = relative_time / relative_time[:, -1:].clamp_min(1.0)
        delta_t = torch.zeros_like(relative_time)
        delta_t[:, 1:] = frame_index[:, 1:] - frame_index[:, :-1]
        delta_t = delta_t / delta_t[:, 1:].amax(dim=1, keepdim=True).clamp_min(1.0)

        adapter_input = torch.cat(
            (
                sparse_obs,
                valid_mask.unsqueeze(-1),
                relative_time.unsqueeze(-1),
                delta_t.unsqueeze(-1),
            ),
            dim=-1,
        )

        encoded, _ = self.encoder(adapter_input)
        residual = self.head(encoded)
        dense_obs = base_dense + residual
        dense_obs = torch.where(valid_mask.unsqueeze(-1) > 0.5, sparse_obs, dense_obs)

        low_valid = (valid_mask.sum(dim=1) < self.min_valid_points)
        if low_valid.any():
            fallback_dense = hold_last_valid_sequence(sparse_obs[low_valid], valid_mask[low_valid])
            dense_obs[low_valid] = fallback_dense

        return dense_obs
