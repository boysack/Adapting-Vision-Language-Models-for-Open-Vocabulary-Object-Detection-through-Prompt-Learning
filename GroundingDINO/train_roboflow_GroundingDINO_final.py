import argparse


def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    # configuration
    parser.add_argument('--config_file', '-c', type=str, required=True)
    # datasets
    parser.add_argument('--datasets_json', '-dj',  type=str, default='../roboflow_datasets_info.json', help='path to datasets json')
    parser.add_argument('--datasets_path', '-dp', type=str, default='../datasets', help='path to datasets')
    parser.add_argument('--fix_size', action='store_true') # used inside coco.py/make_coco_transforms
    # training
    parser.add_argument('--outputs_path', '-o', type=str, default='results', help='path where to save')

    # TODO: cast this to one argument (this is actually prompt learner checkpoint, rename it)
    parser.add_argument('--resume', action='store_true', help='resume from checkpoint')  
    parser.add_argument('--resume_name', '-r', default='prompt_checkpoint_best.pth', help='resume checkpoint name')  
    parser.add_argument('--resume_number', '-n', default=0, type=int, help='run number')
    parser.add_argument('--resume_path', '-rp', default='', help='resume checkpoint path')
    #parser.add_argument('--pretrain_model_path', '-p', help='load pretrained model checkpoint')

    #parser.add_argument('--finetune_ignore', type=str, nargs='+') #??
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N', help='start epoch') #??

    parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    parser.add_argument('--num_workers', default=8, type=int, help='number of workers for dataloader')
    parser.add_argument('--amp', action='store_true', help="train with mixed precision")
    parser.add_argument('--seed', default=42, type=int, help='random seed')

    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--find_unused_params', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    parser.add_argument('--save_log', action='store_true')
    parser.add_argument('--wandb_log', action='store_true')

    # distributed training
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--rank', default=0, type=int, help='number of distributed processes')
    parser.add_argument("--local_rank", type=int, help='local rank for DistributedDataParallel')
    parser.add_argument("--local-rank", type=int, help='local rank for DistributedDataParallel')
    
    # experiments
    parser.add_argument('--experiments', '-e', type=int, default=1, help='number of experiments to execute')
    # TODO: is it now really needed?
    parser.add_argument('--make_runs_comparable', action='store_true', help='make seed deterministic for each experiment', dest='make_runs_comparable')
    parser.add_argument('--note', default='', help='add some notes to the experiment')
    
    return parser