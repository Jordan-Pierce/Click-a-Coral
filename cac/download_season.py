import os
import io
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor

import requests
import pandas as pd
from PIL import Image
from tqdm import tqdm


API_URL = "https://www.zooniverse.org/api/subjects"
API_HEADERS = {"Accept": "application/vnd.api+json; version=1"}


# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------


def get(url, retries=5, **kwargs):
    """
    GET with a timeout, retrying on connection errors, rate limiting and server errors.
    """
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=60, **kwargs)
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response
            error = f"HTTP {response.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            error = e
        time.sleep(2 ** attempt)

    raise RuntimeError(f"Failed after {retries} attempts: {url} ({error})")


def filter_classifications(input_csv, workflow_id, version, start_date, end_date=None):
    """
    Get the classifications belonging to a single season.

    Seasons share a workflow id and version, so they can only be told apart by their subjects: a
    subject belongs to the season if its first classification was made within [start_date, end_date).
    All of that subject's classifications are kept, including any made after end_date.

    Returns:
        season (Pandas dataframe): Unmodified rows (as strings) from the classifications csv
    """
    earlier = set()
    chunks = []

    # Read as strings, so that rows are written back out exactly as they were exported
    reader = pd.read_csv(input_csv, dtype=str, keep_default_na=False, chunksize=20000)
    for chunk in tqdm(reader, desc="Reading Classifications"):
        chunk = chunk[(chunk['workflow_id'].astype(int) == workflow_id) &
                      (chunk['workflow_version'].astype(float) == version)]
        # Timestamps are "YYYY-MM-DD HH:MM:SS UTC", which sort correctly as strings
        is_earlier = chunk['created_at'] < start_date
        earlier.update(chunk.loc[is_earlier, 'subject_ids'])
        chunks.append(chunk[~is_earlier])

    season = pd.concat(chunks)
    season = season[~season['subject_ids'].isin(earlier)]

    if end_date:
        first_seen = season.groupby('subject_ids')['created_at'].min()
        season = season[season['subject_ids'].isin(first_seen[first_seen < end_date].index)]

    return season


def get_subjects(subject_ids, batch_size=100, workers=4):
    """
    Get the metadata and image URL of each subject from the (public) Zooniverse API.

    The subjects csv export isn't used, as it goes stale once new subjects are uploaded.
    """
    batches = [subject_ids[i: i + batch_size] for i in range(0, len(subject_ids), batch_size)]

    def fetch(batch):
        params = {"id": ",".join(batch), "page_size": batch_size}
        return get(API_URL, params=params, headers=API_HEADERS).json()['subjects']

    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for subjects in tqdm(pool.map(fetch, batches), total=len(batches), desc="Fetching Subjects"):
            for subject in subjects:
                rows.append({"Subject ID": int(subject['id']),
                             "Subject Set ID": ",".join(subject['links'].get('subject_sets', [])),
                             **subject['metadata'],
                             "url": next(iter(subject['locations'][0].values()))})

    return pd.DataFrame(rows).sort_values("Subject ID")


def download_image(row, image_dir):
    """
    Download a single image to <image_dir>/<Media ID>/frames/<Frame Name>, skipping if it exists.

    Returns:
        error (str): Description of what went wrong, otherwise None
    """
    path = os.path.join(image_dir, str(row['Media ID']), "frames", os.path.basename(row['Frame Name']))

    try:
        if not os.path.exists(path):
            content = get(row['url']).content

            # Fully decode, so that a truncated image is never saved
            with Image.open(io.BytesIO(content)) as image:
                image.load()
                size = image.size

            # Annotations are in pixels, relative to the dimensions in the metadata
            if size != (row['Width'], row['Height']):
                return f"{row['Subject ID']}: image is {size}, expected {(row['Width'], row['Height'])}"

            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(f"{path}.part", "wb") as f:
                f.write(content)
            os.replace(f"{path}.part", path)

    except Exception as e:
        return f"{row['Subject ID']}: {e}"


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------


def main():
    """
    Download the images and classifications of a single Click-a-Coral season from Zooniverse.
    """
    parser = argparse.ArgumentParser(description="Download a season's images and classifications.")

    parser.add_argument("--input_classifications_csv", type=str, required=True,
                        help="Path to the classifications CSV file exported from Zooniverse.")

    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to the season's output directory.")

    parser.add_argument("--start_date", type=str, required=True,
                        help="Start of the season (YYYY-MM-DD, UTC), inclusive.")

    parser.add_argument("--end_date", type=str, default=None,
                        help="End of the season (YYYY-MM-DD, UTC), exclusive.")

    parser.add_argument("--workflow_id", type=int, default=26428,
                        help="Workflow ID.")

    parser.add_argument("--version", type=float, default=48.28,
                        help="Workflow version.")

    parser.add_argument("--workers", type=int, default=12,
                        help="Number of concurrent image downloads.")

    parser.add_argument("--limit", type=int, default=None,
                        help="Only download this many images (for testing).")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    season_csv = os.path.join(args.output_dir, "classifications.csv")
    subjects_csv = os.path.join(args.output_dir, "subjects.csv")
    image_dir = os.path.join(args.output_dir, "images")

    # Classifications
    season = filter_classifications(args.input_classifications_csv, args.workflow_id, args.version,
                                    args.start_date, args.end_date)
    assert len(season), "ERROR: No classifications found for this season"
    season.to_csv(season_csv, index=False)
    subject_ids = sorted(season['subject_ids'].unique())
    print(f"Season: {len(season)} classifications, {len(subject_ids)} subjects, "
          f"{season['created_at'].min()} to {season['created_at'].max()}")

    # Subjects
    subjects = get_subjects(subject_ids)
    subjects.to_csv(subjects_csv, index=False)
    missing = set(map(int, subject_ids)) - set(subjects['Subject ID'])
    if missing:
        print(f"WARNING: {len(missing)} subjects not returned by Zooniverse: {sorted(missing)}")

    # Images
    rows = subjects.head(args.limit).to_dict("records") if args.limit else subjects.to_dict("records")
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(tqdm(pool.map(lambda r: download_image(r, image_dir), rows),
                            total=len(rows), desc="Downloading Images"))

    errors = [e for e in results if e]
    print(f"Images: {len(rows) - len(errors)} of {len(rows)} in {image_dir}")
    if errors:
        print("Failed (re-run to retry):\n" + "\n".join(errors))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
