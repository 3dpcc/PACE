# Step 2: Split octree nodes into smaller chunks.

import os
import glob
import numpy as np

ctx_win = 1024

def partition(point_path, save_path):
    octree_nodes = np.load(point_path)["octree_nodes"]

    length = len(octree_nodes)

    chunks = length // ctx_win

    for i in range(chunks):
        file_name = os.path.join(save_path, os.path.basename(point_path).replace('.npz', f'_{i:04d}.npz'))
        nodes = octree_nodes[ctx_win * i : ctx_win * (i + 1)]

        np.savez_compressed(file_name, octree_nodes=nodes)

    return

if __name__ == '__main__':
    import argparse
    import joblib

    parser = argparse.ArgumentParser()
    parser.add_argument("--octree_path", type=str, default="./data/kitti/octree")
    parser.add_argument("--save_path", type=str, default="./data/kitti/partition")
    args = parser.parse_args()

    point_paths = glob.glob(f"{args.octree_path}/*.npz")
    point_paths = sorted(point_paths)
    print(f"Total number of point clouds: {len(point_paths)}")

    os.makedirs(args.save_path, exist_ok=True)

    joblib.Parallel(n_jobs=16, verbose=10)([
        joblib.delayed(partition)(point_path, args.save_path)
        for point_path in point_paths
    ])
