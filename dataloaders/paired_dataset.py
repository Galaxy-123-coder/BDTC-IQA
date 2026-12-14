"""Paired crops with the original augmentation and isolated evaluation RNG."""
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

NORMALIZATION = {
    'live': ((0.561, 0.568, 0.511), (0.276, 0.275, 0.290)),
    'csiq': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    'tid2013': ((0.463, 0.428, 0.347), (0.118, 0.163, 0.146)),
    'kadid10k': ((0.507, 0.426, 0.388), (0.184, 0.172, 0.162)),
}


class PairedImageDataset(Dataset):
    def __init__(self, records, dataset, patch_size, self_patch_num, patch_num=1, evaluation_seed=None):
        self.records = list(records)
        self.patch_size = patch_size
        self.self_patch_num = self_patch_num
        self.patch_num = patch_num
        self.evaluation_seed = evaluation_seed
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*NORMALIZATION[dataset])])

    def __len__(self):
        return len(self.records) * self.patch_num

    def __getitem__(self, index):
        record = self.records[index // self.patch_num]
        # Local RNG retains the original crop/flip distribution without changing
        # training RNG state, even when num_workers=0. Each repeat has its own seed.
        rng = random if self.evaluation_seed is None else random.Random((self.evaluation_seed << 32) + index)
        with Image.open(record.dist_path) as image:
            lq = image.convert('RGB')
        with Image.open(record.ref_path) as image:
            hq = image.convert('RGB')
        if lq.size != hq.size:
            raise ValueError('Reference/distorted dimensions differ: %s' % record.dist_path)
        width, height = lq.size
        size = self.patch_size
        if min(width, height) < size:
            raise ValueError('Image smaller than patch_size: %s' % record.dist_path)
        lq_patches, hq_patches = [], []
        transpose = getattr(Image, 'Transpose', Image)
        for _ in range(self.self_patch_num):
            x = rng.randrange(0, width - size + 1)
            y = rng.randrange(0, height - size + 1)
            pair = [im.crop((x, y, x + size, y + size)) for im in (lq, hq)]
            # Draw all three decisions before applying transforms, as in the old code.
            flips = [rng.random() < 0.5 for _ in range(3)]
            for enabled, method in zip(flips, (transpose.FLIP_TOP_BOTTOM, transpose.FLIP_LEFT_RIGHT, transpose.ROTATE_180)):
                if enabled:
                    pair = [im.transpose(method) for im in pair]
            lq_patches.append(self.transform(pair[0]))
            hq_patches.append(self.transform(pair[1]))
        return torch.stack(lq_patches), torch.stack(hq_patches), torch.tensor(record.score, dtype=torch.float32)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, batch_size, seed, num_workers=0, shuffle=False, device=None):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      worker_init_fn=seed_worker, generator=generator, drop_last=False,
                      persistent_workers=False, pin_memory=getattr(device, 'type', None) == 'cuda')
