# Step 1: Build octree

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import octcode
import torch

from utils.rw import read_coords

def generate_octree(path, dataset_name, save_path, qlevel):
    coords = read_coords(path, dataset_name, dtype=np.float32)

    pt_num = coords.shape[0]

    coords = torch.from_numpy(coords)
    coords, bin_num = dataset.quantize(coords, qlevel)

    level = int(np.ceil(np.log2(np.max(coords.max()))))
    octree_nodes = octcode.build_octree(coords, level)

    match dataset_name:
        case "kitti":
            seq = path.split("/")[-3]
            filename = os.path.join(save_path, f"{seq}_{os.path.basename(path)}".replace(".bin", ".npz"))
        case "nuscenes":
            pkg = path.split("/")[-3]
            seq = path.split("/")[-2]
            filename = os.path.join(save_path, f"{pkg}_{seq}_{os.path.basename(path)}".replace(".bin", ".npz"))
        case "ford":
            seq = path.split("/")[-2]
            filename = os.path.join(save_path, f"{seq}_{os.path.basename(path)}".replace(".ply", ".npz"))
        case "qnx":
            seq = path.split("/")[-2]
            filename = os.path.join(save_path, f"{seq}_{os.path.basename(path)}".replace(".ply", ".npz"))

    np.savez_compressed(filename, octree_nodes=octree_nodes, level=level, pt_num=pt_num, bin_num=bin_num)

if __name__ == "__main__":
    import argparse
    import joblib

    from utils.dataset import create_dataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="kitti", choices=["kitti", "nuscenes", "ford", "qnx"])
    parser.add_argument("--save_path", type=str, default="./data/kitti/octree")
    args = parser.parse_args()

    dataset = create_dataset(args.dataset)

    paths = dataset.get_train_paths()
    paths = sorted(paths)

    print(f"Total number of point clouds: {len(paths)}")

    os.makedirs(args.save_path, exist_ok=True)

    qlevel = 16 if args.dataset in ["kitti", "nuscenes"] else 17

    joblib.Parallel(n_jobs=16, verbose=10, pre_dispatch="all")([
        joblib.delayed(generate_octree)(point_path, args.dataset, args.save_path, qlevel)
        for point_path in paths
    ])
