import os
import torch
import torch.nn as nn
import numpy as np
import importlib

from torch.utils.data import DataLoader
from os.path import join as pjoin

from models.mask_transformer.transformer_hdtf_stage2_2ndcode import MaskTransformer
from models.mask_transformer.transformer_trainer_hdtf_stage2_2ndcode import MaskTransformerTrainer
#from models.mask_transformer.transformer_trainer_hdtf_stage2_2ndcode_inference import MaskTransformerTrainer

from models.vq_stage1.model import RVQVAE
import logging
from utils_glsm import config, logger_tools, other_tools, metric
from torch.utils.tensorboard import SummaryWriter
import json

from options.train_option import TrainT2MOptions

from utils.plot_script import plot_3d_motion
from utils.motion_process import recover_from_ric
from utils.get_opt import get_opt
from utils.fixseed import fixseed
from utils.paramUtil import t2m_kinematic_chain, kit_kinematic_chain

from motion_loaders.dataset_motion_loader import get_dataset_motion_loader
from models.t2m_eval_wrapper import EvaluatorModelWrapper
import glob

from torch.utils import data as data_utils

import sys

from omegaconf import OmegaConf

from datetime import datetime

from pathlib import Path

import shutil


import argparse

def get_args_parser():
    parser = argparse.ArgumentParser(description='Optimal Transport AutoEncoder training for AIST',
                                     add_help=True,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    ## dataloader  
    parser.add_argument('--dataname', type=str, default='kit', help='dataset directory')
    parser.add_argument('--batch_size', default=4, type=int, help='batch size')
    parser.add_argument('--window-size', type=int, default=64, help='training motion length')
    #parser.add_argument('--body_part',type=str,default='whole')
    parser.add_argument('--body_part',type=str,default='face')
    ## optimization
    parser.add_argument('--total-iter', default=300000, type=int, help='number of total iterations to run')
    parser.add_argument('--warm-up-iter', default=400, type=int, help='number of total iterations for warmup')
    parser.add_argument('--lr', default=2e-4, type=float, help='max learning rate')
    #parser.add_argument('--lr-scheduler', default=[50000, 200000, 400000], nargs="+", type=int, help="learning rate schedule (iterations)")
    parser.add_argument('--lr-scheduler', default=[200000], nargs="+", type=int, help="learning rate schedule (iterations)")
    parser.add_argument('--gamma', default=0.05, type=float, help="learning rate decay")

    parser.add_argument('--weight-decay', default=0.0, type=float, help='weight decay')
    parser.add_argument("--commit", type=float, default=0.02, help="hyper-parameter for the commitment loss")
    parser.add_argument('--loss-vel', type=float, default=0.1, help='hyper-parameter for the velocity loss')
    parser.add_argument('--recons-loss', type=str, default='l1_smooth', help='reconstruction loss')
    
    ## vqvae arch
    #parser.add_argument("--code-dim", type=int, default=256, help="embedding dimension")
    parser.add_argument("--code-dim", type=int, default=128, help="embedding dimension")
    #parser.add_argument("--nb-code", type=int, default=512, help="nb of embedding")
    parser.add_argument("--nb-code", type=int, default=2048, help="nb of embedding")
    parser.add_argument("--mu", type=float, default=0.99, help="exponential moving average to update the codebook")
    parser.add_argument("--down-t", type=int, default=2, help="downsampling rate")
    parser.add_argument("--stride-t", type=int, default=2, help="stride size")
    parser.add_argument("--width", type=int, default=512, help="width of the network")
    parser.add_argument("--depth", type=int, default=3, help="depth of the network")
    parser.add_argument("--dilation-growth-rate", type=int, default=3, help="dilation growth rate")
    parser.add_argument("--output-emb-width", type=int, default=512, help="output embedding width")
    parser.add_argument('--vq-act', type=str, default='relu', choices = ['relu', 'silu', 'gelu'], help='dataset directory')
    parser.add_argument('--vq-norm', type=str, default=None, help='dataset directory')
    
    ## quantizer
    parser.add_argument("--quantizer", type=str, default='ema_reset', choices = ['ema', 'orig', 'ema_reset', 'reset'], help="eps for optimal transport")
    parser.add_argument('--beta', type=float, default=1.0, help='commitment loss in standard VQ')

    ## resume
    parser.add_argument("--resume-pth", type=str, default=None, help='resume pth for VQ')
    parser.add_argument("--resume-gpt", type=str, default=None, help='resume pth for GPT')
    
    
    ## output directory 
    parser.add_argument('--out-dir', type=str, default='outputs/rvqvae_simple', help='output directory')
    parser.add_argument('--results-dir', type=str, default='visual_results/', help='output directory')
    parser.add_argument('--visual-name', type=str, default='baseline', help='output directory')
    parser.add_argument('--exp-name', type=str, default='RVQVAE', help='name of the experiment, will create a file inside out-dir')
    ## other
    parser.add_argument('--print-iter', default=200, type=int, help='print frequency')
    parser.add_argument('--eval-iter', default=100, type=int, help='evaluation frequency')
    parser.add_argument('--seed', default=123, type=int, help='seed for initializing training.')
    
    parser.add_argument('--vis-gt', action='store_true', help='whether visualize GT motions')
    parser.add_argument('--nb-vis', default=20, type=int, help='nb of visualizations')
    parser.add_argument('--mode', type=str, default='train', help='train or eval')
    
    
    return parser.parse_args()

def init_env():
    config_name = "./beat2_init.yaml"
    debug = False
    wandb = False
    visualization = False
    evaluation = True
    test = False
    overrides = []
    config = OmegaConf.load(config_name)
    config.exp_name = os.path.splitext(os.path.basename(config_name))[0]

    if overrides: config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    if debug:
        config.wandb_project = "debug"
        config.exp_name = "debug"
        config.solver.max_train_steps = 4
    else:
        run_time = datetime.now().strftime("%Y%m%d-%H%M")
        config.exp_name = config.exp_name + "_" + run_time
    if wandb:
        config.validation.wandb = True
    if visualization:
        config.validation.visualization = True
    if evaluation:
        config.validation.evaluation = True
    if test:
        config.test = True
    save_dir = os.path.join(config.output_dir, config.exp_name)
    os.makedirs(save_dir, exist_ok=True)
    sanity_check_dir = os.path.join(save_dir, 'sanity_check')
    os.makedirs(sanity_check_dir, exist_ok=True)
    with open(os.path.join(sanity_check_dir, f'{config.exp_name}.yaml'), 'w') as f:
        OmegaConf.save(config, f)
    current_dir = Path.cwd()
    # for py_file in current_dir.rglob('*.py'):
    #     dest_path = Path(sanity_check_dir) / py_file.relative_to(current_dir)
    #     dest_path.parent.mkdir(parents=True, exist_ok=True)
    #     #breakpoint()
    #     shutil.copy(py_file, dest_path)
    return config

beat_config = init_env()

args = get_args_parser()
torch.manual_seed(args.seed)


def init_class(module_name, class_name, config, **kwargs):
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    instance = model_class(config, **kwargs)
    return instance

cfg_beat2 = {'wandb_project': 'EMAGE++', 'exp_name': 'camn_audio_20250622-1433', 
            'debug': False, 'wandb_entity': '', 'wandb_key': '', 
            'output_dir': '../outputs/', 'log_period': 1, 'seed': 42, 
            'resume_from_checkpoint': None, 'test': False, 
#            'data': {'name_pyfile': 'datasets.beat2', 'class_name': 'BEAT2Dataset', 
            'data': {'name_pyfile': 'dataloaders.hdtf_flame', 'class_name': 'HDTFFlameDataset', 
            'train_bs': 64, 'meta_paths': ['./datasets/data_json/beat2_s20_l128_speaker2.json'], 
#            'train_bs': 32, 'meta_paths': ['./datasets/data_json/beat2_s20_l128_speaker2.json'], 
            'test_meta_paths': ['./datasets/data_json/beat2_s20_l128_speaker2.json'], 
            'pose_norm': False, 'pose_length': 128, 'stride': 20, 'test_length': 128}, 
            'model': {'name_pyfile': 'models.camn_audio.modeling_camn_audio', 
            'class_name': 'CamnAudioModel', 'pose_fps': 15, 'motion_f': 256, 'pose_dims': 258, 
            'pose_rep': 'smplx', 'body_dims': 78, 'hands_dims': 180, 'audio_rep': 'wave16k', 
            'audio_sr': 16000, 'audio_fps': 16000, 'audio_norm': False, 'audio_f': 128, 
            'speaker_f': 16, 'speaker_dims': 1, 'hidden_size': 512, 'n_layer': 4, 
            'dropout_prob': 0.1, 'seed_frames': 4, 'joint_mask': 'local_upper'}, 
            'validation': {'validation_steps': 500, 'test_steps': 500, 'visualization': False, 
            'evaluation': True, 'wandb': False}, 'solver': {'gradient_accumulation_steps': 1, 
            'gradient_checkpointing': False, 'max_train_steps': 100000, 'max_grad_norm': 0.0, 
            #'learning_rate': 0.0003, 'scale_lr': False, 'lr_warmup_steps': 0, 
            'learning_rate': 0.003, 'scale_lr': False, 'lr_warmup_steps': 0, 
            'lr_scheduler': 'constant', 'use_8bit_adam': False, 'adam_beta1': 0.9, 
            'adam_beta2': 0.999, 'adam_weight_decay': 0.0, 'adam_epsilon': 1e-08}}


from utils_glsm.config import parse_args
from dataloaders.preprocessingdataset_mead import TestData

dataset_args, _ = parse_args("./beat2_rvqvae.yaml")

trainSet = TestData("/home/whuff1/mead_flames/", face_detector="fan", max_detection=20)
testSet = TestData("/home/whuff1/mead_flames/", face_detector="fan", max_detection=20)

#b_size = 32
#b_size = 64
b_size = 2
train_loader = torch.utils.data.DataLoader(trainSet,
                                              b_size,
                                              shuffle=True,
                                              #sampler=sampler,
                                              #num_workers=8,
                                              num_workers=1,
                                              #collate_fn=collate_fn,
                                              drop_last = True)
test_loader = torch.utils.data.DataLoader(testSet,
                                          1,
                                            shuffle=False,
                                            #num_workers=8,
                                            num_workers=1,
                                            drop_last = True)



args.num_quantizers = 1
args.shared_codebook =  False
args.quantize_dropout_prob = 0.2
#dim_pose = 130
#dim_pose = 112
dim_pose = 80
# vq_model = VQVAE(
#     h_dim=dim_pose,            # output channels from encoder before quantization conv
#     res_h_dim=32,         # residual block internal channels
#     n_res_layers=2,       # number of residual blocks in encoder/decoder
#     n_embeddings=512,    # size of codebook
#     embedding_dim=256,     # dimension of each embedding vector in codebook
#     beta=0.25,            # commitment loss weight
#     save_img_embedding_map=False
# ).cuda()  
vq_model = RVQVAE(args,
            dim_pose,
            #130, #dim_pose
            #args.nb_code,
            2048, #nb_code
            args.code_dim,
            args.code_dim,
            args.down_t,
            args.stride_t,
            args.width,
            args.depth,
            args.dilation_growth_rate,
            args.vq_act,
            args.vq_norm)


#vqvae_resume_pth = "./models/net_mead_80vq_tune_200000.pth"
#vqvae_resume_pth = "./models/net_mead_80vq_fixed_120000.pth"
#vqvae_resume_pth = "./models/net_tked_halfcausal_1quant_fixed_300000.pth"
#vqvae_resume_pth = "./models/net_mead_80vq_1quant_1000.pth"
vqvae_resume_pth = "./models/net_mead_80vq_1quant_300000.pth"

ckpt = torch.load(vqvae_resume_pth, map_location='cpu')
vq_model.load_state_dict(ckpt['net'], strict=True)

vq_model.eval()

def get_logger(out_dir):
    logger = logging.getLogger('Exp')
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_path = os.path.join(out_dir, "run.log")
    file_hdlr = logging.FileHandler(file_path)
    file_hdlr.setFormatter(formatter)

    strm_hdlr = logging.StreamHandler(sys.stdout)
    strm_hdlr.setFormatter(formatter)

    logger.addHandler(file_hdlr)
    logger.addHandler(strm_hdlr)
    return logger
# logger = get_logger(args.out_dir)
# writer = SummaryWriter(args.out_dir)
# logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

mask = list(range(333, 433))

mask2 = mask + [36,37,38,39,40,41, #neck
                90,91,92,93,94,95, #head
                132,133,134,135,136,137, #jaw
                138,139,140,141,142,143, #left eye
                144,145,146,147,148,149] #right eye

#mask = mask + [36,37,38,39,40,41, #neck
mask = mask + [90,91,92,93,94,95, #head
                #90,91,92,93,94,95, #head
                132,133,134,135,136,137] #jaw
                #138,139,140,141,142,143, #left eye
                #144,145,146,147,148,149] #right eye

rec_mask = list(range(len(mask)))                               

# Add the desired path to sys.path
sys.path.append('../../CodeFormer/V2_CodeFormer')
sys.path.append('../../LlamaGen')

#from tokenizer.tokenizer_image.vq_model import VQ_models

# Verify that the path has been added

from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.utils.download_util import load_file_from_url
import pandas as pd

print("")
print("")
print("")
print("")
print("CUDA available:")
print(torch.cuda.is_available())
print("")
print("")
print("")
print("")

def get_model_parameters(model, model_name):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1_000_000
    non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1_000_000
    
    print(f"{model_name} - Trainable parameters: {trainable_params:.2f}M")
    print(f"{model_name} - Non-trainable parameters: {non_trainable_params:.2f}M")

def get_image_list(data_root, split):
    filelist = []

    with open('filelists/{}.txt'.format(split)) as f:
        for line in f:
            line = line.strip()
            if ' ' in line: 
                line = line.split()[0]
            filelist.append(os.path.join(data_root, line))

    return filelist

def model_summary(model):
    # Collect parameters information
    layers = []
    for name, layer in model.named_modules():
        if name:  # Skip the empty name for the model itself
            layer_params = sum(p.numel() for p in layer.parameters())
            trainable_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)
            non_trainable_params = layer_params - trainable_params
            layers.append((name, layer_params, trainable_params, non_trainable_params))

    # Convert to DataFrame
    df = pd.DataFrame(layers, columns=["Name", "Total Params", "Trainable Params", "Non-Trainable Params"])

    # Add total, trainable, and non-trainable parameters for the entire model
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1e6

    # Print table
    print(df)
    print(f"\nTotal params: {total_params:.2f} M")
    print(f"Trainable params: {trainable_params:.2f} M")
    print(f"Non-trainable params: {non_trainable_params:.2f} M")

def plot_t2m(data, save_dir, captions, m_lengths):
    data = train_dataset.inv_transform(data)

    # print(ep_curves.shape)
    for i, (caption, joint_data) in enumerate(zip(captions, data)):
        joint_data = joint_data[:m_lengths[i]]
        joint = recover_from_ric(torch.from_numpy(joint_data).float(), opt.joints_num).numpy()
        save_path = pjoin(save_dir, '%02d.mp4'%i)
        # print(joint.shape)
        plot_3d_motion(save_path, kinematic_chain, joint, title=caption, fps=20)

def load_pretrained_model(url, model_dir='weights/CodeFormer'):
    ckpt_path = load_file_from_url(url=url, model_dir=model_dir, progress=True, file_name=None)
    checkpoint = torch.load(ckpt_path)['params_ema']
    return checkpoint
def set_requires_grad_false(model):
    for param in model.parameters():
        param.requires_grad = False
import multiprocessing


def load_model_from_config(config, sd, gpu=True, eval_mode=True):
    model = instantiate_from_config(config)
    if sd is not None:
        model.load_state_dict(sd)
    if gpu:
        model.cuda()
    if eval_mode:
        model.eval()
    return {"model": model}


def load_model(config, ckpt, gpu, eval_mode):
    # load the specified checkpoint
    if ckpt:
        pl_sd = torch.load(ckpt, map_location="cpu")
        global_step = pl_sd["global_step"]
        print(f"loaded model from global step {global_step}.")
    else:
        pl_sd = {"state_dict": None}
        global_step = None
    model = load_model_from_config(config.model, pl_sd["state_dict"], gpu=gpu, eval_mode=eval_mode)["model"]
    return model, global_step


def instantiate_from_config(config):
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


if __name__ == '__main__':
    # multiprocessing.set_start_method('spawn', force=True)

    
    
    parser = TrainT2MOptions()
    opt = parser.parse()
    fixseed(opt.seed)

    #opt.device = torch.device("cpu" if opt.gpu_id == -1 else "cuda:" + str(opt.gpu_id))
    opt.device = torch.device("cuda")
    torch.autograd.set_detect_anomaly(True)

    opt.save_root = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.name)
    opt.model_dir = pjoin(opt.save_root, 'model')
    # opt.meta_dir = pjoin(opt.save_root, 'meta')
    opt.eval_dir = pjoin(opt.save_root, 'animation')
    opt.log_dir = pjoin('./log/t2m/', opt.dataset_name, opt.name)

    os.makedirs(opt.model_dir, exist_ok=True)
    # os.makedirs(opt.meta_dir, exist_ok=True)
    os.makedirs(opt.eval_dir, exist_ok=True)
    os.makedirs(opt.log_dir, exist_ok=True)

    base = []
    unknown = []
    logdir = 'logs/vqgan_imagenet_f16_1024'
    #taming_resume = "/home/whuff1/talkinghead/taming-transformers/"+logdir+"/"
    taming_resume = "./taming-transformers/"+logdir+"/"


    if not os.path.exists(taming_resume):
        raise ValueError("Cannot find {}".format(taming_resume))
    if os.path.isfile(taming_resume):
        paths = taming_resume.split("/")
        try:
            idx = len(paths)-paths[::-1].index("logs")+1
        except ValueError:
            idx = -2 # take a guess: path/to/logdir/checkpoints/model.ckpt
        #logdir = "/".join(paths[:idx])
        ckpt = taming_resume+"/checkpoints/last.ckpt"
    else:
        assert os.path.isdir(taming_resume), taming_resume
        ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")

    #base_configs = sorted(glob.glob("/home/whuff1/talkinghead/taming-transformers/"+logdir+"/configs/model.yaml"))
    base_configs = sorted(glob.glob("./taming-transformers/"+logdir+"/configs/model.yaml"))
    base = base_configs+base

    configs = [OmegaConf.load(cfg) for cfg in base]
    cli = OmegaConf.from_dotlist(unknown)
    config = OmegaConf.merge(*configs, cli)

    clip_version = 'ViT-B/32'

    opt.num_tokens = 1024

    t2m_transformer = MaskTransformer(code_dim=516,
                                      cond_mode='text',
                                      latent_dim=opt.latent_dim,
                                      ff_size=opt.ff_size,
                                      num_layers=opt.n_layers,
                                      num_heads=opt.n_heads,
                                      dropout=opt.dropout,
                                      clip_dim=512,
                                      cond_drop_prob=opt.cond_drop_prob,
                                      clip_version=clip_version,
                                      opt=opt)

    print('Iters Per Epoch, Training' , (len(train_loader), len(train_loader)))

    trainer = MaskTransformerTrainer(opt, t2m_transformer, vq_model)
    
    
    set_requires_grad_false(trainer.vq_model)
    #set_requires_grad_false(trainer.encode_face)
    
    print()
    get_model_parameters(trainer.vq_model, "VQ Model")
    #print()
    #get_model_parameters(trainer.encode_face, "encode_face Model")
    print()
    get_model_parameters(t2m_transformer, "t2m_transformer Model")
    print()
    
    trainer.train(train_loader, test_loader, test_loader, eval_wrapper=None, plot_eval=plot_t2m)