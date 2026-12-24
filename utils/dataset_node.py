import glob

import numpy as np

from torch.utils.data import Dataset


class NodeDataset(Dataset):
    def __init__(self, data_dir, level):
        self.level = level
        self.file_list = sorted(glob.glob(data_dir + "/**/*.npz", recursive=True))

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        # nodes shape: (N, K, 6) -> (occupy, level, octant, x, y, z)
        nodes = np.load(self.file_list[idx])["octree_nodes"].astype(np.float32)

        # convert to zero-based index [1, 255] -> [0, 254]
        nodes[:, :, 0] = nodes[:, :, 0] - 1

        # normalize position to [-1, 1]
        nodes[:, :, 3:6] = (nodes[:, :, 3:6] / (2 ** self.level)) * 2.0 - 1.0

        return nodes
