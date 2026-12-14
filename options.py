"""Arguments for one dataset and the fixed B0 + 0.10 ranking-loss model."""
import argparse
from pathlib import Path


def set_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', '--train_dataset', dest='train_dataset',
                        choices=('live', 'csiq', 'tid2013', 'kadid10k'), required=True)
    parser.add_argument('--data_root', default='/home1/lsj/IQA/data')
    parser.add_argument('--dataset_root', help='Override the selected dataset directory.')
    parser.add_argument('--label_file', help='Override the native subjective-label file.')
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int, default=327, help='One split and initialization seed (default 327).')
    seeds.add_argument('--seeds', type=int, nargs='+', help='Repeat the same single-dataset protocol for these seeds.')
    parser.add_argument('--gpu_ids', default='0', help='One GPU index, or cpu.')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=8e-4, help='Effective Adam learning rate.')
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--update_opt_epoch', type=int, default=300)
    parser.add_argument('--patch_size', type=int, default=224)
    parser.add_argument('--self_patch_num', type=int, default=5)
    parser.add_argument('--train_patch_num', type=int, default=1)
    parser.add_argument('--test_patch_num', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--amp', action='store_true', help='Enable mixed precision; default FP32.')
    parser.add_argument('--regression_fit_split', choices=('none', 'val', 'test'), default='test',
                        help='Final metric reporting only; does not affect training or best.pt selection.')
    parser.add_argument('--regression_max_nfev', type=int, default=10000)
    parser.add_argument('--checkpoint_dir', default='./Res/b0_rank010_712')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inspect_only', action='store_true', help='Check data and save splits without training.')
    mode.add_argument('--evaluate_only', action='store_true', help='Test a saved validation-selected run; no training.')
    args = parser.parse_args(argv)
    args.seeds = [args.seed] if args.seeds is None else args.seeds
    del args.seed
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error('Seeds must be distinct integers in [0, 2**32).')
    for name in ('epochs', 'batch_size', 'update_opt_epoch', 'patch_size', 'self_patch_num',
                 'train_patch_num', 'test_patch_num', 'regression_max_nfev'):
        if getattr(args, name) <= 0:
            parser.error('--%s must be positive.' % name)
    if args.num_workers < 0 or args.lr <= 0 or args.weight_decay < 0:
        parser.error('Invalid worker count, learning rate, or weight decay.')
    if args.gpu_ids.lower() != 'cpu' and not args.gpu_ids.isdigit():
        parser.error('--gpu_ids must be one nonnegative GPU index or cpu.')
    return args


def check_args(args):
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    return args
