"""Score preprocessed three-second hand-motion windows with the study ST-GCN."""

import argparse
import csv
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

from evaluate_phantom import DATA, read_dictionary
from evaluate_stgcn_splits import GloveSTGCN, predict
from verify_checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--segment", help="Study segment key, e.g. Expert_04_task_01_02_seg_1.")
    source.add_argument("--input", type=Path, help="Numeric .npy array, shape (3,49,16,2) or (N,3,49,16,2).")
    args = parser.parse_args()
    if args.segment:
        with ZipFile(DATA / "data_st_gcn.zip") as archive:
            windows = read_dictionary(archive, "processed_data/glove_segment_processed_aug_dic")
        if args.segment not in windows:
            parser.error("Unknown segment. See the record_key column of data/reconstructed_seed42_split.csv.")
        data = windows[args.segment]
    else:
        data = np.load(args.input, allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.dtype.kind not in "fiu":
        parser.error("Expected a numeric .npy array of preprocessed glove windows.")
    if data.ndim == 4:
        data = data[None, ...]
    if data.ndim != 5 or data.shape[0] == 0 or data.shape[1:] != (3, 49, 16, 2):
        parser.error("Expected a nonempty batch with axes (window, channel, frame, joint, hand).")
    features = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
    if not torch.isfinite(features).all():
        parser.error("Glove values must be finite at model precision.")
    state = load_checkpoint()
    model = GloveSTGCN(state["A"].clone())
    model.load_state_dict(state)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("window", "score"))
    for i, score in enumerate(predict(model, features, 32)):
        writer.writerow((args.segment or i, f"{score:.8f}"))


if __name__ == "__main__":
    main()
