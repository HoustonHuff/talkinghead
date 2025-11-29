import random
import os.path
from os.path import join as pjoin
from os.path import dirname, join, basename, isfile
import audio
import glob
from glob import glob
import torch
import cv2
#from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import normalize
import sys
import numpy as np

from basicsr.utils import img2tensor, tensor2img, imwrite
from facelib.utils.face_restoration_helper import FaceRestoreHelper
from facelib.utils.misc import is_gray
#from basicsr.utils.registry import ARCH_REGISTRY
#from basicsr.utils.download_util import load_file_from_url

if not os.path.isfile('face_detection/detection/sfd/s3fd.pth'):
	raise FileNotFoundError('Save the s3fd model to face_detection/detection/sfd/s3fd.pth \
							before running this script!')

import face_detection

import numpy as np

sys.path.append('../../MuseTalk_broken')

import musetalk
from musetalk.whisper.audio2feature import Audio2Feature

fa = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, 
									device='cuda')

#syncnet_T = 5
syncnet_mel_step_size = 16
#dataset = 'lrs2'
dataset = 'lrs2_nocrop'

class DatasetWithAudio(object):
    # def __init__(self, split):
    #     self.all_videos = get_image_list(args.data_root, split)
        #self.data_root = data_root
    def __init__(self, video_list, syncnet_T):
        self.frame_num_adjust = 0
        self.all_videos = video_list
        self.video_count = len(self.all_videos)
        #self.syncnet_T = syncnet_T
        self.syncnet_T = 5
        self.has_aligned = False
        self.upscale = 2
        self.detection_model = 'retinaface_resnet50'
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        # self.fa = [face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, 
		# 							#device='cuda'.format(id)) for id in range(args.ngpu)]
		# 							device='cuda'.format(id)) for id in range(1)]
        self.only_center_face = True
        if syncnet_T != 1:
            print("You need to modify the get_item return and train enumeration to support a window size greater than 1.")

        self.whisper_model = Audio2Feature(model_path="models/whisper/tiny.pt")


    def get_frame_id(self, frame):
        return int(basename(frame).split('.')[0]) + self.frame_num_adjust

    def get_window_old(self, start_frame):
        start_id = self.get_frame_id(start_frame)
        vidname = dirname(start_frame)

        window_fnames = []
        for frame_id in range(start_id, start_id + self.syncnet_T):
            frame = join(vidname, '{}.jpg'.format(frame_id))
            if not isfile(frame):
                return None
            window_fnames.append(frame)
        return window_fnames
    
    # def get_window(self, start_frame):
    #     start_id = self.get_frame_id(start_frame)
    #     #startsWith0 = start_frame.startswith('0')
    #     vidname = dirname(start_frame)

    #     window_fnames = []
    #     for frame_id in range(start_id, start_id + self.syncnet_T):
    #         #if startsWith0:
    #         if dataset == 'lrs2_nocrop':
    #             if frame_id < 10:
    #                 frame_id = '00' + str(frame_id)
    #             elif frame_id < 100:
    #                 frame_id = '0' + str(frame_id)
    #         frame = join(vidname, '{}.jpg'.format(frame_id))
    #         if not isfile(frame):
    #             return None, None
    #         window_fnames.append(frame)
    #     #print("get_window() window_fnames:")
    #     #print(window_fnames)
    #     return window_fnames, int(start_id)

    def get_window(self, start_frame):
        start_id = self.get_frame_id(start_frame)
        #startsWith0 = start_frame.startswith('0')
        vidname = dirname(start_frame)

        window_fnames = []
        for frame_id in range(start_id, start_id + self.syncnet_T):
            #if startsWith0:
            if dataset == 'lrs2_nocrop':
                if frame_id < 10:
                    frame_id = '00' + str(frame_id)
                elif frame_id < 100:
                    frame_id = '0' + str(frame_id)
            #frame = join(vidname, '{}.jpg'.format(frame_id))
            frame = join(vidname, '{}.png'.format(frame_id))
            #print(frame)
            if not isfile(frame):
                #print("if not isfile(frame):")
                return None, None
            window_fnames.append(frame)
        #print("get_window() window_fnames:")
        #print(window_fnames)
        return window_fnames, int(start_id)

    def read_window_old(self, window_fnames):
        if window_fnames is None: return None
        window = []
        for fname in window_fnames:
            img = cv2.imread(fname)
            if img is None:
                return None
            try:
                img = cv2.resize(img, (96, 96))
            except Exception as e:
                return None

            window.append(img)

        return window
    
    def read_window(self, window_fnames):
        if window_fnames is None: return None
        window96 = []
        window512 = []
        crop_coords = torch.zeros((len(window_fnames),4))
        crop_coords_big = torch.zeros((len(window_fnames),4))
        crop_coords_big_centered = torch.zeros((len(window_fnames),4))
        idx = 0
        for fname in window_fnames:
            #print(fname)
            img = cv2.imread(fname)
            if img is None:
                return None, None, None, None, None
            # y_size = img.shape[0]
            # x_size = img.shape[1]
            img = cv2.resize(img, (512, 512))
            #y_size = img.shape[0]
            #x_size = img.shape[1]
            img = torch.tensor(img).unsqueeze(0).numpy()

            # try:
            #     preds = fa.get_detections_for_batch(np.asarray(img))
            #     x1, y1, x2, y2 = preds[0]
            #     crop_coords[idx] = torch.tensor([x1, y1, x2, y2])
            # except Exception as e:
            #     return None, None, None, None, None
            #     # print("Data Loader: Failed to detect face, will use entire frame instead")
            #     # x1, y1, x2, y2 = 0, 0, 511, 511
            #     # crop_coords[idx] = torch.tensor([x1, y1, x2, y2])

            x1, y1, x2, y2 = [0, 0, 511, 511]
            
            margin_increase = 0.25
            x_buffer = int((x2-x1)*margin_increase/2)
            y_buffer = int((y2-y1)*margin_increase/2)
            xx1 = max(x1-x_buffer,0)
            if xx1 % 2 == 1:
                xx1 += 1
            yy1 = max(y1-y_buffer,0)
            if yy1 % 2 == 1:
                yy1 += 1
            xx2 = min(x2+x_buffer,510)
            if xx2 % 2 == 1:
                xx2 += 1
            yy2 = min(y2+y_buffer,510)
            if yy2 % 2 == 1:
                yy2 += 1
            #xx2 = min(x2+x_buffer,x_size-1,511)
            #yy2 = min(y2+y_buffer,y_size-1,511)
            crop_coords_big[idx] = torch.tensor([xx1, yy1, xx2, yy2])

            x_crop_size = xx2 - xx1
            y_crop_size = yy2 - yy1
            xxx1 = 255 - int(x_crop_size/2)
            if xxx1 % 2 == 1:
                xxx1 += 1
            yyy1 = 255 - int(y_crop_size/2)
            if yyy1 % 2 == 1:
                yyy1 += 1
            xxx2 = 255 + int(x_crop_size/2)
            if xxx2 % 2 == 1:
                xxx2 += 1
            yyy2 = 255 + int(y_crop_size/2)
            if yyy2 % 2 == 1:
                yyy2 += 1
            crop_coords_big_centered[idx] = torch.tensor([xxx1, yyy1, xxx2, yyy2])

            #img_96 = img[0,y1:y2,x1:x2,:]
            img_96 = img[0]
            img_96 = cv2.resize(img_96, (96, 96))

            ###
            # img_96 = img2tensor(img_96 / 255., bgr2rgb=True, float32=True)
            # normalize(img_96, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            ###

            window96.append(img_96)

            # img_512 = np.zeros((512,512,3))
            # img_512[:,:,0] = 136
            # img_512[:,:,1] = 134
            # img_512[:,:,2] = 131
            # img_512[yyy1:yyy2,xxx1:xxx2,:] = img[0,yy1:yy2,xx1:xx2,:]
            # img_512 = img2tensor(img_512 / 255., bgr2rgb=True, float32=True)
            # normalize(img_512, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)

            #img_512_just_crop = img[0,yy1:yy2,xx1:xx2,:]
            img_512_just_crop = img[0]
            img_512_just_crop = cv2.resize(img_512_just_crop, (512, 512))
            img_512_just_crop = img2tensor(img_512_just_crop / 255., bgr2rgb=True, float32=True)
            normalize(img_512_just_crop, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)

            # window512.append(img_512)
            window512.append(img_512_just_crop)

            idx += 1

        return window96, window512, crop_coords, crop_coords_big, crop_coords_big_centered

    def crop_audio_window(self, spec, start_frame):
        #breakpoint()
        if type(start_frame) == int:
            start_frame_num = start_frame
        else:
            start_frame_num = self.get_frame_id(start_frame) # 0-indexing ---> 1-indexing
        start_idx = int(80. * (start_frame_num / float(25)))
        
        end_idx = start_idx + syncnet_mel_step_size

        return spec[start_idx : end_idx, :]

    def get_segmented_mels(self, spec, start_frame):
        mels = []
        assert self.syncnet_T == 5
        start_frame_num = self.get_frame_id(start_frame) + 1 # 0-indexing ---> 1-indexing
        if start_frame_num - 2 < 0: return None
        for i in range(start_frame_num, start_frame_num + self.syncnet_T):
            m = self.crop_audio_window(spec, i - 2)
            if m.shape[0] != syncnet_mel_step_size:
                return None
            mels.append(m.T)

        mels = np.asarray(mels)

        return mels

    def prepare_window(self, window):
        # 3 x T x H x W
        x = np.asarray(window) / 255.
        x = np.transpose(x, (3, 0, 1, 2))

        return x

    def __len__(self):
        return len(self.all_videos)

    def __getitem__(self, idx):
        attempts = 0
        while 1:
            attempts += 1
            if attempts == 1000:
                print("There have been over 1000 data loading attempts; it's probably in an infinite loop. Time to debug!")
            if dataset == 'lrs2_nocrop':
                self.frame_num_adjust = -1

            idx = random.randint(0, len(self.all_videos) - 1)
            #idx2 = random.randint(0, len(self.all_videos) - 1)
            vidname = self.all_videos[idx]
            #print(vidname)
            #vidname2 = self.all_videos[idx2]
            #img_names = list(glob(join(vidname, '*.jpg')))
            img_names = list(glob(join(vidname, '*.png')))
            #print(img_names)
            if len(img_names) <= 3 * self.syncnet_T:
                print("len(img_names) <= 3 * self.syncnet_T")
                continue
            
            img_name = random.choice(img_names)
            wrong_img_name = random.choice(img_names)
            while wrong_img_name == img_name:
                wrong_img_name = random.choice(img_names)

            window_fnames, start_id = self.get_window(img_name)
            wrong_window_fnames, wrong_start_id = self.get_window(wrong_img_name)
            if window_fnames is None:
                #print("Data Loader: window_fnames is None")
                continue
            if wrong_window_fnames is None:
                #print("Data Loader: wrong_window_fnames is None")
                continue

            window96, window512, coords1, coords_big1, coords_big_centered1 = self.read_window(window_fnames)
            if window96 is None:
                #print("Data Loader: window96 is None, likely due to failed face detection")
                continue

            wrong_window96, wrong_window512, coords2, coords_big2, coords_big_centered2 = self.read_window(wrong_window_fnames)
            if wrong_window96 is None:
                #print("Data Loader: wrong_window96 is None, likely due to failed face detection")
                continue

            # window96 = self.read_window_old(window_fnames)
            # if window96 is None:
            #     continue

            # wrong_window96 = self.read_window_old(wrong_window_fnames)
            # if wrong_window96 is None:
            #     continue

            faces1 = self.prepare_window(window96)
            faces2 = self.prepare_window(wrong_window96)

            # faces1 = window96
            # faces2 = wrong_window96

            try:
                wavpath = join(vidname, "audio.wav")
                #wavpath2 = join(vidname2, "audio.wav")
                # wav = audio.load_wav(wavpath, 16000)
                #wav2 = audio.load_wav(wavpath2, 16000)

                # orig_mel = audio.melspectrogram(wav).T
                #orig_mel2 = audio.melspectrogram(wav2).T
                #audio_features = self.whisper_model.audio2feat_featuresonly(wavpath).detach()[0]
            except Exception as e:
                print("Data Loader: Failed to load audio features")
                continue
            audio_features = self.whisper_model.audio2feat_featuresonly(wavpath)
            #print(audio_features)
            audio_features = audio_features.detach()[0]
            audio_feat = audio_features[start_id-1:start_id-1+(self.syncnet_T*2)]
            wrong_audio_feat = audio_features[wrong_start_id-1:wrong_start_id-1+(self.syncnet_T*2)]
            
            # audio_feat = torch.zeros(audio_feat_pre.shape)
            # for i in range(audio_feat_pre.shape[0]):
            #     audio_feat[i] = audio_feat_pre[i]
            # print(audio_feat)

            # mel1 = self.crop_audio_window(orig_mel.copy(), img_name)
            # mel2 = self.crop_audio_window(orig_mel.copy(), wrong_img_name)

            
            # if (mel1.shape[0] != syncnet_mel_step_size):
            #     #print("Data Loader: mel1.shape[0] != syncnet_mel_step_size")
            #     continue
            # if (mel2.shape[0] != syncnet_mel_step_size):
            #     #print("Data Loader: mel2.shape[0] != syncnet_mel_step_size")
            #     continue

            # indiv_mels1 = self.get_segmented_mels(orig_mel.copy(), img_name)
            # if indiv_mels1 is None: 
            #     #print("Data Loader: indiv_mels1 is None")
            #     continue
            # indiv_mels2 = self.get_segmented_mels(orig_mel.copy(), wrong_img_name)
            # if indiv_mels2 is None: 
            #     #print("Data Loader: indiv_mels1 is None")
            #     continue

            # window = self.prepare_window(window)
            # y = window.copy()
            # faces1 = self.prepare_window(window)
            # faces2 = self.prepare_window(wrong_window)
            #window[:, :, window.shape[2]//2:] = 0.

            #wrong_window = self.prepare_window(wrong_window)
            #x = np.concatenate([window, wrong_window], axis=0)

            #x = torch.FloatTensor(x)
            # mel1 = torch.FloatTensor(mel1.T).unsqueeze(0)
            # mel2 = torch.FloatTensor(mel2.T).unsqueeze(0)
            # indiv_mels1 = torch.FloatTensor(indiv_mels1).unsqueeze(1)
            # indiv_mels2 = torch.FloatTensor(indiv_mels2).unsqueeze(1)
            #y = torch.FloatTensor(y)
            #return x, indiv_mels, mel, y, window_fnames
            window512 = torch.stack(window512, dim=0)
            window512 = torch.repeat_interleave(window512, 2, dim=0)
            wrong_window512 = torch.stack(wrong_window512, dim=0)
            wrong_window512 = torch.repeat_interleave(wrong_window512, 2, dim=0)
            coords1 = torch.repeat_interleave(coords1, 2, dim=0)
            coords2 = torch.repeat_interleave(coords2, 2, dim=0)
            coords_big1 = torch.repeat_interleave(coords_big1, 2, dim=0)
            coords_big2 = torch.repeat_interleave(coords_big2, 2, dim=0)
            coords_big_centered1 = torch.repeat_interleave(coords_big_centered1, 2, dim=0)
            coords_big_centered2 = torch.repeat_interleave(coords_big_centered2, 2, dim=0)
            #faces1 = torch.stack(faces1, dim=0)
            faces1 = torch.tensor(faces1)
            faces1 = torch.repeat_interleave(faces1, 2, dim=0)



            # for i in range(int(window512.shape[0]/2)):
            #     window512[i*2+1,:,:256,:] = torch.ones((3,256,512)) * 0


            # print(window_fnames)
            # print(wrong_window_fnames)
            # print("")
            # print("")
            return {
                # 'faces1': windows[0],
                # 'faces_audiolowerface': windows[1],
                # 'faces2': windows[2],
                'faces1': window512,
                'faces_audiolowerface': faces1,
                'faces2': wrong_window512,
                #'img_name': img_paths[0] if isinstance(img_paths[0], str) else f'{self.video_name}_{str(idx).zfill(6)}'
                # 'img_name1': img_name,
                # 'img_name2': wrong_img_name,
                #'mel1': mel1,
                #'mel2': mel2,
                # 'mel1': mel1,
                # 'mel2': mel2,
                # 'indiv_mels1': indiv_mels1,
                # 'indiv_mels2': indiv_mels2,
                'audio_feat1': audio_feat,
                'audio_feat2': wrong_audio_feat,
                'start_id1': torch.tensor(start_id),
                'start_id2': torch.tensor(wrong_start_id),
                # 'fnames1': window_fnames,
                # 'fnames2': wrong_window_fnames,
                'xy1': coords1,
                'xy2': coords2,
                'xxyy1': coords_big1,
                'xxyy2': coords_big2,
                'xxxyyy1': coords_big_centered1,
                'xxxyyy2': coords_big_centered2
                #'faces_wav2lip': y
                # 'faces_wav2lip1': faces1,
                # 'faces_wav2lip2': faces2
                # 'vidname': vidname,
                # 'vidname_cut': vidname.replace(self.data_root,'')
            }