"""Load batches of (reference, distortion) tensors for full-reference scoring."""

import torch
from imij_dataset import Dataset
from torch.utils.data import DataLoader


class PairBatches:
    def __init__(self, source, pairs, width, height, batch_size, expected_etag, rgb):
        if width <= 0 or height <= 0 or batch_size <= 0:
            raise ValueError("batch size and image dimensions must be positive")
        self.source = str(source)
        if self.source.startswith(("http://", "https://")) and expected_etag is None:
            raise ValueError("HTTP pairs require an expected archive ETag")
        self.pairs = pairs
        self.width = width
        self.height = height
        self.batch_size = batch_size
        self.expected_etag = expected_etag
        self.rgb = rgb
        self.sample_bytes = {"uint8": 1, "uint16": 2, "float16": 2, "float32": 4}[
            rgb["dtype"] if rgb else "uint8"
        ]
        self.reader = None

    def __getstate__(self):
        return {**self.__dict__, "reader": None}

    def __len__(self):
        return (len(self.pairs) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.batch_size
        pairs = self.pairs[start : start + self.batch_size]
        if self.reader is None:
            self.reader = Dataset(
                self.source,
                workers=1,
                requests=1,
                max_batch_bytes=2 * self.batch_size * self.width * self.height * 3 * self.sample_bytes,
                expected_etag=self.expected_etag,
            )
        items = [item for key, ordinal in pairs for item in ((key, 0), (key, ordinal))]
        if self.rgb:
            rgb = self.reader.read_rgb(items, self.width, self.height, **self.rgb)
        else:
            rgb = self.reader.read_rgb8(items, self.width, self.height)
        images = torch.from_numpy(rgb).view(len(pairs), 2, self.height, self.width, 3)
        return images.permute(0, 1, 4, 2, 3)


def pair_loader(source, pairs, width, height, *, batch_size=4, expected_etag=None, rgb=None):
    """Read pairs with reference ordinal zero and optional Dataset.read_rgb keywords."""
    return DataLoader(
        PairBatches(source, pairs, width, height, batch_size, expected_etag, rgb),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
        persistent_workers=True,
        prefetch_factor=1,
    )
