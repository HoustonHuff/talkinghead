"""
Author: Radek Danecek
Copyright (c) 2022, Radek Danecek
All rights reserved.

# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# Using this computer program means that you agree to the terms 
# in the LICENSE file included with this software distribution. 
# Any use not explicitly granted by the LICENSE is prohibited.
#
# Copyright©2022 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# For comments or questions, please email us at emoca@tue.mpg.de
# For commercial licensing contact, please contact ps-license@tuebingen.mpg.de
"""


import glob
from glob import glob
import cv2
import numpy as np
import scipy
import torch
from skimage.io import imread
from skimage.transform import rescale, estimate_transform, warp
from torch.utils.data import Dataset
import random
import librosa
import torchaudio

# from inferno.datasets.FaceVideoDataModule import add_pretrained_deca_to_path
from inferno.datasets.ImageDatasetHelpers import bbox2point
from inferno.utils.FaceDetector import FAN

from pytorch_lightning import LightningDataModule

import os

class TestDM(LightningDataModule):

    def __init__(self, testpath, iscrop=True, crop_size=224, scale=1.25, face_detector='fan',
                 scaling_factor=1.0, max_detection=None):
        super().__init__()
        self.testpath = testpath 
        self.crop = iscrop
        self.crop_size = crop_size
        self.scale = scale
        self.scaling_factor = scaling_factor
        self.face_detector = face_detector

    def prepare_data(self) -> None:
        return super().prepare_data()

    def setup(self, stage=None):
        self.dataset = TestData(self.testpath, iscrop=self.crop, crop_size=self.crop_size, 
            scale=self.scale, face_detector=self.face_detector,
            scaling_factor=self.scaling_factor, max_detection=None)

    def test_dataloader(self):
        # create a data loader for self.dataset 
        dataloader = torch.utils.data.DataLoader(self.dataset, batch_size=1, shuffle=False, num_workers=0)
        return dataloader


class TestData(Dataset):
    def __init__(self, testpath, iscrop=True, crop_size=512, scale=1.25, face_detector='fan',
                 scaling_factor=1.0, max_detection=None):
        self.max_detection = max_detection
        # if isinstance(testpath, list):
        #     self.imagedir_list = testpath
        self.imagedir_list = []
        superdir_list = glob(testpath+'*')
        #breakpoint()
        for i in superdir_list:
            #print('i')
            #print(i)
            for j in ['down','front','left_30','left_60','right_30','right_60','top']:
                #print('j')
                #print(j)
                for k in ['angry','contempt','disgusted','fear','happy','sad','surprised']:
                    #print('k')
                    #print(k)
                    for l in ['level_1', 'level_2', 'level_3']:
                        #for m in glob(os.path.join(i, j, k, l)+'/*'):
                        #    self.imagedir_list.append(m)
                    
                        #print('l')
                        #print(l)
                        new_list = glob(os.path.join(i, j, k, l)+'/*')
                        #breakpoint()
                        #print(new_list)
                        #print(os.path.join(i, 'images', j, k, l)+'/*')
                        for m in new_list:
                            #print('m')
                            #print(m)
                            self.imagedir_list.append(m)
                        #print(self.imagedir_list)
        #breakpoint()


        print('total {} dirs'.format(len(self.imagedir_list)))
        self.scaling_factor = scaling_factor
        self.crop_size = crop_size
        self.scale = scale
        self.iscrop = iscrop
        self.resolution_inp = crop_size
        # add_pretrained_deca_to_path()
        # from decalib.datasets import detectors
        if face_detector == 'fan':
            self.face_detector = FAN()
        # elif face_detector == 'mtcnn':
        #     self.face_detector = detectors.MTCNN()
        else:
            print(f'please check the detector: {face_detector}')
            exit()

    def __len__(self):
        return len(self.imagedir_list)

    def __getitem__(self, index):
        #imagedir = str(self.imagedir_listlist[index])
        done = False
        while not done:
        #if True:
            imagedir = random.choice(self.imagedir_list)
            audiodir = imagedir.replace('/down/','/audio/').replace('/front/','/audio/').replace('/left_30/','/audio/').replace('/left_60/','/audio/').replace('/right_30/','/audio/').replace('/right_60/','/audio/').replace('/top/','/audio/')+'/audio.m4a'

            #feats = np.load(imagedir)
            # print(imagedir)
            # print(audiodir)
            # print(feats.shape)
            #exit()
            #shape = feats[:,:300]
            #expression = feats[:,300:400]
            #rotation = feats[:,400:406]
            #rotation = feats[:,400:]

            try:
                audio, _ = librosa.load(audiodir, sr=16000)
            except:
                continue

            
            # audio, sr = torchaudio.load(audiodir)
            # audio = torchaudio.functional.resample(audio, sr, 16000)
            # audio = audio.squeeze(0).numpy()





            # print(audio.shape)
            # if len(audio) < 63000:
            #     continue
            # if len(audio) < 64100:
            #     pad_len = 64100 - len(audio)
            #     audio = np.pad(audio, (0, pad_len), mode='constant', constant_values=0.0)
            # if len(audio) > 64100:
            #     audio = audio[0:64100]

            try:
                shape = np.load(imagedir + '/shape.npy')
                expression = np.load(imagedir + '/expression.npy')
                rotation = np.load(imagedir + '/rotation.npy')
            except:
                continue
            # postflame = np.load(imagedir + '/postflame.npy')
            # postflamepose = np.load(imagedir + '/postflamepose.npy')
            # print(shape.shape[0])
            # print(shape.shape[0] > 100)
            # print(expression.shape[0] > 100)
            # print(rotation.shape[0] > 100)
            # print(shape.shape[0] > 100 & expression.shape[0] > 100 & rotation.shape[0] > 100)
            # print("")

            # if shape.shape[0] >= 64 & expression.shape[0] >= 64 & rotation.shape[0] >= 64 :
            #     done = True
            if shape.shape[0] > 100 and expression.shape[0] > 100 and rotation.shape[0] > 100 :
                done = True
            else:
                continue
            # if shape.shape[0] < 100 or expression.shape[0] < 100 or rotation.shape[0] < 100 :
            #    continue

            #start_idx = random.randint(0,34)
            
            start_idx = random.randint(0,shape.shape[0]-100)
            start_wav = int(start_idx * 16000 / 25)
            shape = shape[start_idx:start_idx+100]
            expression = expression[start_idx:start_idx+100]
            rotation = rotation[start_idx:start_idx+100]

            #print(len(audio))

            if len(audio) < start_wav+64000:
                done = False
                continue
            if len(audio) < start_wav+64000:
                #continue
                pad_len = start_wav + 64000 - len(audio)
                audio = np.pad(audio[start_wav:start_wav+64000], (0, pad_len), mode='constant', constant_values=0.0)
            if len(audio) >= start_wav+64000:
                audio = audio[start_wav:start_wav+64000]
            
            # postflame = postflame[start_idx:start_idx+64]
            # postflamepose = postflamepose[start_idx:start_idx+64]
            #print("")

        #print("done")

        return {'shape': shape,
                'exp': expression,
                'rot': rotation,
                'audio': audio
                # 'postflame': postflame,
                # 'postflamepose': postflamepose
                }



def video2sequence(video_path):
    videofolder = video_path.split('.')[0]
    util.check_mkdir(videofolder)
    video_name = video_path.split('/')[-1].split('.')[0]
    vidcap = cv2.VideoCapture(video_path)
    success,image = vidcap.read()
    count = 0
    imagepath_list = []
    while success:
        imagepath = '{}/{}_frame{:04d}.jpg'.format(videofolder, video_name, count)
        cv2.imwrite(imagepath, image)     # save frame as JPEG file
        success,image = vidcap.read()
        count += 1
        imagepath_list.append(imagepath)
    print('video frames are stored in {}'.format(videofolder))
    return imagepath_list