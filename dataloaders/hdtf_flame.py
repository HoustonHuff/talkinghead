import json
import torch
from torch.utils import data
import numpy as np
import librosa
import os
import sys
import random
import glob

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from emage_utils.motion_io import beat_format_load, MASK_DICT

class HDTFFlameDataset(data.Dataset):
#class BEAT2Dataset(data.Dataset):
    def __init__(self, cfg, split):
        #breakpoint()
        vid_meta = []
        #cfg.data.meta_paths = ['/data/Talking_Head/GestureLSM/datasets/data_json/beat2_s20_l128_speaker2.json']
        #for data_meta_path in cfg.data.meta_paths:
        for data_meta_path in cfg['data']['meta_paths']:
            vid_meta.extend(json.load(open(data_meta_path, "r")))
        self.vid_meta = [item for item in vid_meta if item.get("mode") == split]
        self.mean = 0
        self.std = 1
        #self.joint_mask = MASK_DICT[cfg.model.joint_mask] if cfg.model.joint_mask is not None else None
        self.joint_mask = MASK_DICT[cfg['model']['joint_mask']] if cfg['model']['joint_mask'] is not None else None
        #self.data_list = self.vid_meta
        #self.fps = cfg.model.pose_fps
        self.fps = cfg['model']['pose_fps']
        #self.audio_sr = cfg.model.audio_sr
        self.audio_sr = cfg['model']['audio_sr']
        self.data_list = glob.glob('/data/wav2lip_datasets/hdtf_flames/*/*')
        #breakpoint()

    def __len__(self):
        return len(self.data_list)
    
    @staticmethod
    def normalize(motion, mean, std):
        return (motion - mean) / (std + 1e-7)
    
    @staticmethod
    def inverse_normalize(motion, mean, std):
        return motion * std + mean

    # def __getitem__(self, item):
    #     data_item = self.data_list[item]
    #     smplx_data = beat_format_load(data_item["motion_path"], mask=self.joint_mask)
    #     sdx, edx = data_item["start_idx"], data_item["end_idx"]
    #     motion = smplx_data["poses"][sdx:edx]
    #     SMPLX_FPS = 30
    #     downsample_factor = SMPLX_FPS // self.fps
    #     motion = motion[::downsample_factor]
    #     motion = self.normalize(motion, self.mean, self.std)
        
    #     audio, _ = librosa.load(data_item["audio_path"], sr=self.audio_sr)
    #     sdx_audio = sdx * int((1 / SMPLX_FPS) * self.audio_sr)
    #     edx_audio = edx * int((1 / SMPLX_FPS) * self.audio_sr)
    #     audio = audio[sdx_audio:edx_audio]
             
    #     motion_tensor = torch.from_numpy(motion).float()
    #     audio_tensor = torch.from_numpy(audio).float()
       
    #     return dict(
    #         motion=motion_tensor,
    #         audio=audio_tensor, 
    #     )

    def __getitem__(self, item):
        #data_item = self.data_list[item]
        while True:
            data_item = random.choice(self.data_list)
            shape = torch.from_numpy(np.load(data_item + '/shape.npy')).float()
            exp = torch.from_numpy(np.load(data_item + '/expression.npy')).float()
            rot = torch.from_numpy(np.load(data_item + '/rotation.npy')).float()
            audio, _ = librosa.load(data_item + '/audio.wav', sr=self.audio_sr)
            if len(audio) < 63000:
                continue
            if len(audio) < 64100:
                pad_len = 64100 - len(audio)
                audio = np.pad(audio, (0, pad_len), mode='constant', constant_values=0.0)
            if len(audio) > 64100:
                audio = audio[0:64100]
            #print(len(audio))
       
            return dict(
                #motion=motion_tensor,
                #audio=audio_tensor, 
                shape=shape,
                exp=exp,
                rot=rot,
                audio=audio
            )