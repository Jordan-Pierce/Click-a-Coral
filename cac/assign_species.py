"""
Recover the species of boxes in classifications where Zooniverse lost the link between the two.

Since 2025-04-15, if a user chose multiple species, all of their boxes are recorded under every one of
them. What is still known is (1) the species each user chose, and the order they chose them in, (2) the
order the boxes were drawn in, and (3) where the other users of the same image put each species.

A user picks a species, draws its boxes, then picks the next. So a user's list of boxes is a series of
consecutive runs, one per pick, and only the boundaries between runs are unknown. These are estimated with
expectation-maximization: each box is scored for each species by the boxes of other users that overlap it,
the most probable runs are found for each user, and this is repeated with the improved labels.
"""

import numpy as np


# Probability that a pick has no boxes (rare; measured from Seasons 2 and 3, where the link is intact)
EMPTY_PICK = 0.01
# The following were tuned on Seasons 2 and 3, by discarding the link and measuring how well it's recovered
# Weight of the image's overall species frequencies, relative to one perfectly overlapping box
PRIOR_WEIGHT = 0.1
# Probability of another user's overlapping box being labelled differently, regardless of location
LABEL_NOISE = 0.25
# Exponent of the IoU between boxes; larger values favor boxes that overlap closely
IOU_POWER = 2
ITERATIONS = 15


def box_iou(boxes):
    """
    Pairwise IoU of an array of [x1, y1, x2, y2] boxes.
    """
    top_left = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)

    return intersection / (area[:, None] + area[None, :] - intersection)


def run_posteriors(scores):
    """
    Probability of each box belonging to each pick, given that picks are made in order (forward-backward).

    Args:
        scores (array): Likelihood of each box (row) under each pick (column)

    Returns:
        posteriors (array): Probability of each box (row) belonging to each pick (column)
    """
    num_boxes, num_picks = scores.shape

    # From one box to the next, the pick stays the same or advances; any that are passed over were empty
    step = np.arange(num_picks)[None, :] - np.arange(num_picks)[:, None]
    transition = np.where(step >= 0, EMPTY_PICK ** np.maximum(step - 1.0, 0), 0)
    start = EMPTY_PICK ** np.arange(num_picks, dtype=float)
    end = start[::-1]

    forward = np.empty_like(scores)
    backward = np.empty_like(scores)

    forward[0] = start * scores[0]
    forward[0] /= forward[0].sum()
    for i in range(1, num_boxes):
        forward[i] = (forward[i - 1] @ transition) * scores[i]
        forward[i] /= forward[i].sum()

    backward[-1] = end / end.sum()
    for i in range(num_boxes - 2, -1, -1):
        backward[i] = transition @ (scores[i + 1] * backward[i + 1])
        backward[i] /= backward[i].sum()

    posteriors = forward * backward

    return posteriors / posteriors.sum(axis=1, keepdims=True)


def assign_species(classifications):
    """
    Assign a species to every box of a single image.

    Args:
        classifications (list): One (picks, boxes) tuple for each user, where picks is a list with the
            species chosen at each pick (usually one, but users can select multiple at once), in order;
            and boxes is a list of [x1, y1, x2, y2], in the order they were drawn

    Returns:
        results (list): One list for each user, containing a (species, confidence) tuple for each box
    """
    species = sorted({s for picks, _ in classifications for pick in picks for s in pick})
    index = {s: i for i, s in enumerate(species)}

    boxes = np.array([b for _, user_boxes in classifications for b in user_boxes], dtype=float).reshape(-1, 4)
    if not len(boxes):
        return [[] for _ in classifications]

    # Which rows belong to each user, and which species are possible at each of their picks
    counts = [len(user_boxes) for _, user_boxes in classifications]
    owner = np.repeat(np.arange(len(classifications)), counts)
    rows = np.split(np.arange(len(boxes)), np.cumsum(counts)[:-1])
    masks = []
    for picks, _ in classifications:
        mask = np.zeros((len(picks), len(species)))
        for p, pick in enumerate(picks):
            mask[p, [index[s] for s in pick]] = 1
        masks.append(mask)

    # Only other users' boxes provide evidence
    weights = box_iou(boxes) ** IOU_POWER
    weights[owner[:, None] == owner[None, :]] = 0

    # How frequently each species was chosen for this image
    prior = sum((mask.max(axis=0) for mask in masks if len(mask)), np.zeros(len(species)))
    prior /= prior.sum()

    # Start with the species that each user chose being equally likely for all their boxes
    posteriors = np.zeros((len(boxes), len(species)))
    for user_rows, mask in zip(rows, masks):
        if len(user_rows):
            allowed = mask.max(axis=0)
            posteriors[user_rows] = allowed / allowed.sum()

    for _ in range(ITERATIONS):
        votes = weights @ posteriors + PRIOR_WEIGHT * prior
        likelihood = (1 - LABEL_NOISE) * votes / votes.sum(axis=1, keepdims=True) + LABEL_NOISE / len(species)

        updated = np.zeros_like(posteriors)
        for user_rows, mask in zip(rows, masks):
            if not len(user_rows):
                continue
            # Split each pick across its species, then combine picks that share a species
            joint = likelihood[user_rows][:, None, :] * mask[None]
            scores = joint.sum(axis=2)
            pick_posteriors = run_posteriors(scores)
            updated[user_rows] = (pick_posteriors[:, :, None] * joint / scores[:, :, None]).sum(axis=1)

        change = np.abs(updated - posteriors).max()
        posteriors = updated
        if change < 1e-3:
            break

    best = posteriors.argmax(axis=1)

    return [[(species[best[r]], float(posteriors[r, best[r]])) for r in user_rows] for user_rows in rows]
