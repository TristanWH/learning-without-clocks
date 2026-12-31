"""Read only the registered SHD training stream and its prepared equivalent."""

from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np

from .model import prepare


TRAIN_H5_SHA256 = '2bddb4bd46732f09982b7d1631b7c29c19853c73d3d240e3eb32bba909bdd6c1'
PREPARED_SHA256 = {
    'labels.npy': '79c1773981b65a29dd269af5eab37cdcbc6de6390c2534b28806ee6449dec9b9',
    'speakers.npy': '1305c3a0e299d3eb4e1dbd9acb537f766eab24307789e33e817549e4e9231d4d',
    'offsets.npy': '94ffa5af1c4ed554e8501372f500abb1f193828679d9cc2df9da0e445e0ae16b',
    'end_times_us.npy': '74790a7ba1e2b9ccb8f25122204b986ee85473b620194c32350b8267da0db671',
    'times_us.i64': '03f9d5f780a4a659a4326f3113f33a9d3bdc14e5077146134ae9fde9a5a02566',
    'channels.i16': '8be737233b7458ce9141b56dd5b9d13566155a7b8164575a0ef3ee561889f997',
}


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Training input SHA-256 differs for {path.name}')


class FitData:
    def __init__(self, source):
        self.source = Path(source)
        self.h5 = None

    def __enter__(self):
        if self.source.is_dir():
            for name, expected in PREPARED_SHA256.items():
                require_hash(self.source / name, expected)
            self.hashes = PREPARED_SHA256.copy()
            self.labels, self.speakers, self.offsets, self.ends = (
                np.load(self.source / name, mmap_mode='r', allow_pickle=False)
                for name in ('labels.npy', 'speakers.npy', 'offsets.npy', 'end_times_us.npy')
            )
            self.time = np.memmap(self.source / 'times_us.i64', mode='r', dtype='<i8')
            self.channels = np.memmap(self.source / 'channels.i16', mode='r', dtype='<i2')
        else:
            require_hash(self.source, TRAIN_H5_SHA256)
            self.hashes = {'shd_train.h5': TRAIN_H5_SHA256}
            self.h5 = h5py.File(self.source, 'r')
            self.labels = self.h5['labels'][:]
            self.speakers = self.h5['extra/speaker'][:]
        self.fit = np.flatnonzero(self.speakers != 3)
        self.held = np.flatnonzero(self.speakers == 3)
        if (len(self.labels), len(self.fit), len(self.held)) != (8156, 7434, 722):
            self.__exit__(None, None, None)
            raise ValueError('The registered SHD training and calibration roster did not match')
        return self

    def __exit__(self, *_):
        if self.h5 is not None:
            self.h5.close()

    def recording(self, index):
        if self.h5 is not None:
            channels = self.h5['spikes/units'][index]
            seconds = np.asarray(self.h5['spikes/times'][index], dtype='f8')
            ticks = np.rint(seconds * 1e6).astype('i8')
            if len(ticks):
                ticks -= ticks.min()
            return prepare(channels, ticks)
        first, last = self.offsets[index:index + 2]
        return prepare(self.channels[first:last], self.time[first:last], self.ends[index])
