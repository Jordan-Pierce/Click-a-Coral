"""
Consolidate the boxes of multiple volunteers by how much they overlap, and create a YOLO dataset for each video.

An alternative to reduce_annotations.py, which clusters boxes by the distance between their centers. Against
expert annotations of Season 1 images, this finds more of the corals and a larger share of its boxes are correct.
"""

import os
import glob
import random
import shutil
import argparse
from collections import Counter
from multiprocessing import Pool

import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from assign_species import box_iou


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def consolidate(boxes, labels, users, min_iou=0.3, min_share=0.15, min_users=3, max_iou=0.5):
    """
    Consolidate all the boxes drawn on a single image.

    Args:
        boxes (array): The [x1, y1, x2, y2] of each box
        labels (list): The label of each box
        users (array): The user (or classification) that drew each box
        min_iou (float): Boxes are clustered while the average IoU between clusters is at least this
        min_share (float): Share of the users who drew boxes on this image that must be in a cluster
        min_users (int): Number of users that must be in a cluster, regardless of min_share
        max_iou (float): If consolidated boxes overlap by at least this, only the one with most users is kept

    Returns:
        results (list): A dict for each consolidated box
    """
    num_users = len(set(users))
    if num_users < min_users:
        return []

    # A user draws one box for each coral, so discourage two of their boxes from being in the same cluster
    users = np.asarray(users)
    distance = 1 - box_iou(boxes)
    distance[users[:, None] == users[None, :]] = 2
    np.fill_diagonal(distance, 0)
    clusters = fcluster(linkage(squareform(distance, checks=False), "average"), 1 - min_iou, "distance")

    candidates = []
    for cluster in np.unique(clusters):
        members = np.where(clusters == cluster)[0]
        volunteers = len(set(users[members]))
        if volunteers < max(min_users, min_share * num_users):
            continue

        label, votes = Counter(labels[i] for i in members).most_common(1)[0]
        candidates.append({"box": np.median(boxes[members], axis=0),
                           "label": label,
                           "volunteers": volunteers,
                           "volunteer_share": volunteers / num_users,
                           "vote_share": votes / len(members)})

    results = []
    for candidate in sorted(candidates, key=lambda c: -c["volunteers"]):
        if all(box_iou(np.array([candidate["box"], r["box"]]))[0, 1] < max_iou for r in results):
            results.append(candidate)

    return results


def consolidate_image(args):
    """
    Consolidate the annotations of an image, given as (metadata, boxes, labels, users, settings).
    """
    metadata, boxes, labels, users, settings = args
    rows = []
    for result in consolidate(boxes, labels, users, **settings):
        x1, y1, x2, y2 = result.pop("box")
        rows.append({**metadata, "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1, **result})

    return rows


def get_splits(frames, dataset_dir, train_ratio=0.8, seed=0):
    """
    Split the frames of a video, keeping those in an existing dataset of the same video in the same split.
    """
    splits = {}
    for split in ["train", "valid"]:
        for path in glob.glob(f"{dataset_dir}/{split}/images/*") if dataset_dir else []:
            if os.path.basename(path) in frames:
                splits[os.path.basename(path)] = split

    remaining = sorted(set(frames) - set(splits))
    random.Random(seed).shuffle(remaining)
    num_train = int(len(frames) * train_ratio) - list(splits.values()).count("train")
    for i, frame in enumerate(remaining):
        splits[frame] = "train" if i < num_train else "valid"

    return splits


def write_yolo(annotations, image_dir, output_dir, classes, split_dir=None):
    """
    Write a YOLO dataset for each video (Media ID) in the consolidated annotations.
    """
    for media_id, media in tqdm(annotations.groupby("Media ID"), desc="Writing YOLO Datasets"):
        yolo_dir = os.path.abspath(f"{output_dir}/{media_id}").replace("\\", "/")
        for split in ["train", "valid"]:
            os.makedirs(f"{yolo_dir}/{split}/images")
            os.makedirs(f"{yolo_dir}/{split}/labels")

        splits = get_splits(set(media["Frame Name"]), f"{split_dir}/{media_id}" if split_dir else None)

        for frame, boxes in media.groupby("Frame Name"):
            directory = f"{yolo_dir}/{splits[frame]}"
            shutil.copyfile(f"{image_dir}/{media_id}/frames/{frame}", f"{directory}/images/{frame}")

            with open(f"{directory}/labels/{os.path.splitext(frame)[0]}.txt", "w") as file:
                file.write("\n".join(f"{classes.index(b['label'])} "
                                     f"{(b['x'] + b['w'] / 2) / b['Width']:.5f} "
                                     f"{(b['y'] + b['h'] / 2) / b['Height']:.5f} "
                                     f"{b['w'] / b['Width']:.5f} "
                                     f"{b['h'] / b['Height']:.5f}" for b in boxes.to_dict("records")))

        with open(f"{yolo_dir}/data.yaml", "w") as file:
            yaml.dump({"train": f"{yolo_dir}/train/images", "val": f"{yolo_dir}/valid/images",
                       "nc": len(classes), "names": classes}, file)

        with open(f"{yolo_dir}/classes.txt", "w") as file:
            file.write("\n".join(classes) + "\n")


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------


def main():
    """
    Consolidate the annotations extracted by from_zooniverse.py, and create YOLO datasets.
    """
    parser = argparse.ArgumentParser(description="Consolidate volunteer annotations by overlap")

    parser.add_argument("--input_extracted_csv", type=str, required=True,
                        help="The CSV file from from_zooniverse.py")

    parser.add_argument("--image_dir", type=str, required=True,
                        help="Directory of images, as <Media ID>/frames/<Frame Name>")

    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory for the YOLO datasets, one for each video")

    parser.add_argument("--output_csv", type=str, required=True,
                        help="Path for the CSV file of consolidated annotations")

    parser.add_argument("--classes_txt", type=str, required=True,
                        help="A classes.txt with all classes, in order")

    parser.add_argument("--split_dir", type=str, default=None,
                        help="Existing YOLO datasets, to keep images in the same split")

    parser.add_argument("--min_iou", type=float, default=0.3,
                        help="Average IoU needed to cluster boxes together")

    parser.add_argument("--min_share", type=float, default=0.15,
                        help="Share of the volunteers who drew boxes on an image that need to agree on a box")

    parser.add_argument("--min_users", type=int, default=3,
                        help="Number of volunteers that need to agree on a box, regardless of share")

    parser.add_argument("--workers", type=int, default=8,
                        help="Number of processes")

    args = parser.parse_args()

    with open(args.classes_txt, "r") as file:
        classes = file.read().split()

    settings = {"min_iou": args.min_iou, "min_share": args.min_share, "min_users": args.min_users}

    df = pd.read_csv(args.input_extracted_csv, index_col=0, low_memory=False)
    columns = ["Media ID", "Media Name", "Frame Name", "Subject ID", "Width", "Height"]
    tasks = []
    # An image can be uploaded as multiple subjects, so group by image
    for _, image in df.groupby(["Media ID", "Frame Name"]):
        x, y, w, h = image[["x", "y", "w", "h"]].to_numpy(dtype=float).T
        tasks.append((image.iloc[0][columns].to_dict(), np.stack([x, y, x + w, y + h], axis=1),
                      image["label"].tolist(), image["classification_id"].to_numpy(), settings))

    with Pool(args.workers) as pool:
        results = list(tqdm(pool.imap(consolidate_image, tasks, chunksize=20), total=len(tasks), desc="Consolidating"))

    annotations = pd.DataFrame([row for rows in results for row in rows])
    annotations.to_csv(args.output_csv, index=False)
    print(f"{len(df)} boxes on {len(tasks)} images, consolidated to {len(annotations)} boxes "
          f"on {sum(map(bool, results))} images")

    write_yolo(annotations, args.image_dir, args.output_dir, classes, args.split_dir)
    print("Done.")


if __name__ == "__main__":
    main()
