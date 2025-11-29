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
                        new_list = glob(os.path.join(i, 'images', j, k, l)+'/*')
                        print(new_list)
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
        imagedir = str(self.imagedir_list[index])
        #imagedir = str(self.imagedir_list[index]).replace(".mp4","")
        dest_path2 = (os.path.split(imagedir)[0].replace("MEAD","mead_flames") + '/' + os.path.split(imagedir)[1]).replace('images/','')
        # print("dest_path2")
        # print(dest_path2)
        if os.path.exists(dest_path2):
            print(dest_path2 + " already exists, skipping!")
            return -2
        #print(imagedir)
        if not os.path.isdir(imagedir):
            return -1
        if not os.path.exists(imagedir.replace('images','audio').replace(imagedir.split('/')[-4]+'/','')+'.m4a'):
            print('Audio source ' + imagedir.replace('images','audio').replace(imagedir.split('/')[-4]+'/','')+'.m4a' + ' does not exist, skipping!')
            return -2 

        #os.makedirs(dest_path2)
        #command = "ffmpeg -loglevel quiet -i " + imagedir + ".mp4 " + dest_path2 + "/%04d.png"
        #print(command)
        #exit()
        #os.system(command)
        #images = glob(dest_path2 + '/*.png')

        images = glob(imagedir + '/*.jpg')
        images.sort()
        #print(images)
        
        for i in range(len(images)):
            base1 = os.path.basename(images[i])
            base2 = os.path.basename(images[i]).lstrip('0')
            images[i] = images[i].replace(base1,base2)
        #print(images)

        imagename = imagedir.split('/')[-1].split('.')[0]

        imagelist = []
        imagenamelist = []
        imagepathlist = []

        #print(imagedir)

        #for images2 in images:
        if True:
            #print('images2: ' + images2)
            for imagepath in images:
                #if os.path.isdir(imagepath):
                if 'audio.wav' in imagepath:
                    #print("found audio, continuing")
                    continue
                #print('imagepath: ' + imagepath)

                image = np.array(imread(imagepath))
                if len(image.shape) == 2:
                    image = image[:, :, None].repeat(1, 1, 3)
                if len(image.shape) == 3 and image.shape[2] > 3:
                    image = image[:, :, :3]

                if self.scaling_factor != 1.:
                    image = rescale(image, (self.scaling_factor, self.scaling_factor, 1))*255.

                h, w, _ = image.shape
                if self.iscrop:
                    # provide kpt as txt file, or mat file (for AFLW2000)
                    kpt_matpath = imagepath.replace('.jpg', '.mat').replace('.png', '.mat')
                    kpt_txtpath = imagepath.replace('.jpg', '.txt').replace('.png', '.txt')
                    if os.path.exists(kpt_matpath):
                        kpt = scipy.io.loadmat(kpt_matpath)['pt3d_68'].T
                        left = np.min(kpt[:, 0])
                        right = np.max(kpt[:, 0])
                        top = np.min(kpt[:, 1])
                        bottom = np.max(kpt[:, 1])
                        old_size, center = bbox2point(left, right, top, bottom, type='kpt68')
                    elif os.path.exists(kpt_txtpath):
                        kpt = np.loadtxt(kpt_txtpath)
                        left = np.min(kpt[:, 0])
                        right = np.max(kpt[:, 0])
                        top = np.min(kpt[:, 1])
                        bottom = np.max(kpt[:, 1])
                        old_size, center = bbox2point(left, right, top, bottom, type='kpt68')
                    else:
                        # bbox, bbox_type, landmarks = self.face_detector.run(image)
                        bbox, bbox_type = self.face_detector.run(image)
                        if len(bbox) < 1:
                            print('no face detected! run original image')
                            left = 0
                            right = h - 1
                            top = 0
                            bottom = w - 1
                            old_size, center = bbox2point(left, right, top, bottom, type=bbox_type)
                        else:
                            if self.max_detection is None:
                                bbox = bbox[0]
                                left = bbox[0]
                                right = bbox[2]
                                top = bbox[1]
                                bottom = bbox[3]
                                old_size, center = bbox2point(left, right, top, bottom, type=bbox_type)
                            else: 
                                old_size, center = [], []
                                num_det = min(self.max_detection, len(bbox))
                                for bbi in range(num_det):
                                    bb = bbox[0]
                                    left = bb[0]
                                    right = bb[2]
                                    top = bb[1]
                                    bottom = bb[3]
                                    osz, c = bbox2point(left, right, top, bottom, type=bbox_type)
                                old_size += [osz]
                                center += [c]
                    
                    if isinstance(old_size, list):
                        size = []
                        src_pts = []
                        for i in range(len(old_size)):
                            size += [int(old_size[i] * self.scale)]
                            src_pts += [np.array(
                                [[center[i][0] - size[i] / 2, center[i][1] - size[i] / 2], [center[i][0] - size[i] / 2, center[i][1] + size[i] / 2],
                                [center[i][0] + size[i] / 2, center[i][1] - size[i] / 2]])]
                    else:
                        size = int(old_size * self.scale)
                        src_pts = np.array(
                            [[center[0] - size / 2, center[1] - size / 2], [center[0] - size / 2, center[1] + size / 2],
                            [center[0] + size / 2, center[1] - size / 2]])
                else:
                    src_pts = np.array([[0, 0], [0, h - 1], [w - 1, 0]])

                #print(image)
                
                image = image / 255.
                #print(image)
                image = cv2.resize(image,(224,224))
                imagelist.append(image)
                imagenamelist.append(imagedir)
                #imagepathlist.append(imagepaths)

                # if not isinstance(src_pts, list):
                #     print("if not isinstance(src_pts, list):")
                #     DST_PTS = np.array([[0, 0], [0, self.resolution_inp - 1], [self.resolution_inp - 1, 0]])
                #     tform = estimate_transform('similarity', src_pts, DST_PTS)
                #     dst_image = warp(image, tform.inverse, output_shape=(self.resolution_inp, self.resolution_inp), order=3)
                #     dst_image = dst_image.transpose(2, 0, 1)
                #     imagelist.append(dst_image)
                #     imagenamelist.append(imagename)
                #     imagepathlist.append(imagepath)
                #     # return {'image': torch.tensor(dst_image).float(),
                #     #         'image_name': imagename,
                #     #         'image_path': imagepath,
                #     #         # 'tform': tform,
                #     #         # 'original_image': torch.tensor(image.transpose(2,0,1)).float(),
                #     #         }
                # else:
                #     print("else:")
                #     DST_PTS = np.array([[0, 0], [0, self.resolution_inp - 1], [self.resolution_inp - 1, 0]])
                #     dst_images = []
                #     for i in range(len(src_pts)):
                #         tform = estimate_transform('similarity', src_pts[i], DST_PTS)
                #         dst_image = warp(image, tform.inverse, output_shape=(self.resolution_inp, self.resolution_inp), order=3)
                #         dst_image = dst_image.transpose(2, 0, 1)
                #         dst_images += [dst_image]
                #     dst_images = np.stack(dst_images, axis=0)
                    
                #     imagenames = [imagename + f"{j:02d}" for j in range(dst_images.shape[0])]
                #     imagepaths = [imagepath]* dst_images.shape[0]
                #     imagelist.append(dst_images)
                #     imagenamelist.append(imagenames)
                #     imagepathlist.append(imagepaths)
                    # return {'image': torch.tensor(dst_images).float(),
                    #         'image_name': imagenames,
                    #         'image_path': imagepaths,
                    #         # 'tform': tform,
                    #         # 'original_image': torch.tensor(image.transpose(2,0,1)).float(),
                    #         }
            #os.system("rm " + dest_path2 + "/*.png")
            return {'image': imagelist,
                'image_name': imagenamelist,
                'image_path': imagepathlist,
                # 'tform': tform,
                # 'original_image': torch.tensor(image.transpose(2,0,1)).float(),
                }
        os.system("rm " + dest_path2 + "/*.png")
        return {'image': imagelist,
                'image_name': imagenamelist,
                'image_path': imagepathlist,
                # 'tform': tform,
                # 'original_image': torch.tensor(image.transpose(2,0,1)).float(),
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
