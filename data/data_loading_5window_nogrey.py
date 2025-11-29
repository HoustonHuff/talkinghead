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



#train_test_ratio = 0.9
sample_rate = 16000
#sample_rate = 44100
syncnet_mel_step_size = 16
fps = 25
img_size = 512

# def get_image_lists(data_root):
#     filelist = [x[0] for x in os.walk(data_root)]
#     return filelist

class DatasetWithAudio(object):
    def __init__(self, video_list, syncnet_T):
        #self.data_root = data_root
        self.all_videos = video_list
        self.video_count = len(self.all_videos)
        self.syncnet_T = syncnet_T
        self.has_aligned = False
        self.upscale = 2
        self.detection_model = 'retinaface_resnet50'
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.fa = [face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, 
									#device='cuda'.format(id)) for id in range(args.ngpu)]
									device='cuda'.format(id)) for id in range(1)]
        self.only_center_face = True
        if syncnet_T != 1:
            print("You need to modify the get_item return and train enumeration to support a window size greater than 1.")

        self.face_helper = FaceRestoreHelper(
            self.upscale,
            face_size=512,
            crop_ratio=(1, 1),
            det_model=self.detection_model,
            save_ext='png',
            use_parse=True,
            device=self.device
        )

    def random_video_idx(self):
        return random.randint(0, self.video_count - 1)

    def get_frame_id(self, frame):
        return int(basename(frame).split('.')[0])
        #Have start frame be the middle frame
        #return int(basename(frame).split('.')[0]) - 2

    def get_window(self, start_frame):
        start_id = self.get_frame_id(start_frame)
        vidname = dirname(start_frame)

        window_fnames = []
        for frame_id in range(start_id, start_id + self.syncnet_T):
            # if frame_id < 10:
            #     frame_id = '00' + str(frame_id)
            # elif frame_id < 100:
            #     frame_id = '0' + str(frame_id)
            # frame = join(vidname, '{}.jpg'.format(frame_id))
            frame = join(vidname, '{}.png'.format(frame_id))
            if not isfile(frame):
                #print("Can't load "+str(frame))
                return None
            window_fnames.append(frame)
        #print("get_window() window_fnames:")
        #print(window_fnames)
        return window_fnames

    def crop_audio_window(self, spec, start_frame):
        # num_frames = (T x hop_size * fps) / sample_rate
        start_frame_num = self.get_frame_id(start_frame)
        start_idx = int(80. * (start_frame_num / float(fps)))

        end_idx = start_idx + syncnet_mel_step_size

        print(spec[start_idx : end_idx, :])

        return spec[start_idx : end_idx, :]

    def crop_audio_window_split(self, spec, start_frame):
        failure = False
        # num_frames = (T x hop_size * fps) / sample_rate
        #specs = torch.zeros((self.syncnet_T,1,80,16))
        specs = np.zeros((self.syncnet_T,16,80))
        for i in range(self.syncnet_T):
            s_f = start_frame[0]
            start_frame_num = self.get_frame_id(s_f) - 2
            if start_frame_num < 0:
                failure = True
                return specs, failure
            start_idx = int(80. * (start_frame_num / float(fps)))
            end_idx = start_idx + syncnet_mel_step_size
            spec_i = spec[start_idx : end_idx, :]
            if spec_i.shape[0] != 16 or spec_i.shape[1] != 80:
                failure = True
                return specs, failure
            specs[i] = spec_i

        #return spec[start_idx : end_idx, :]
        return specs, failure


    def __len__(self):
        return self.video_count

    def __getitem__(self, idx):
        while 1:
            idx = self.random_video_idx()
            vidname = "/home" + self.all_videos[idx]
            # print("vidname")
            # print(vidname)
            #vidjoin = join(vidname, '*.jpg')
            vidjoin = join(vidname, '*.png')
            vidglob = glob(vidjoin)
            # print("vidglob")
            # print(vidglob)
            img_names = list(vidglob)
            # print("img_names")
            # print(img_names)
            # print(len(img_names))
            if len(img_names) <= 3 * self.syncnet_T:
            #if len(img_names) <= self.syncnet_T:
                # print("len(img_names) <= 3 * self.syncnet_T")
                # print("continue1")
                continue
            img_name1 = random.choice(img_names)
            while self.get_frame_id(img_name1) - 2 < 1:
                img_name1 = random.choice(img_names)
            img_name2 = random.choice(img_names)
            while img_name2 == img_name1 or self.get_frame_id(img_name2) - 2 < 1:
                img_name2 = random.choice(img_names)

            window_fnames1 = self.get_window(img_name1)
            window_fnames2 = self.get_window(img_name2)
            # print("window_fnames1:")
            # print(window_fnames1)
            # print("window_fnames1:")
            # print(window_fnames1)
            if window_fnames1 is None:
                # print("window_fnames is None")
                # print("continue2")
                continue
            if window_fnames2 is None:
                # print("window_fnames is None")
                # print("continue2")
                continue

            windows = []
            #window = []
            window = torch.zeros(self.syncnet_T,3,512,512)
            #window_audiolowerface = []
            window_audiolowerface = torch.zeros(self.syncnet_T,3,96,96)
            img_pathss = []
            img_paths = []
            all_read = True
            get_datasample = True

            idxx = 0
            for fname in window_fnames1:
                #window.append(fname)
                img = cv2.imread(fname, cv2.IMREAD_COLOR)
                img512 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)
                img96 = cv2.resize(img, (96, 96), interpolation=cv2.INTER_LINEAR)
                if img is None:
                    print("img is None")
                    print("Attempted to read from " + str(fname))
                    all_read = False
                    break
                # try:
                #     img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                #     # if get_datasample:
                #     #     imwrite(img, "restore_testdata.png")
                #     #     get_datasample = False
                # except Exception as e:
                #     print("Failed to resize img")
                #     all_read = False
                #     break

                # self.face_helper.clean_all()  # Reset the helper state

                # if self.has_aligned:
                #     img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                #     self.face_helper.is_gray = is_gray(img, threshold=10)
                #     if self.face_helper.is_gray:
                #         self.face_helper.cropped_faces = [img]
                #     else:
                #         self.face_helper.read_image(img)
                #         num_det_faces = self.face_helper.get_face_landmarks_5(
                #             only_center_face=self.only_center_face, resize=640, eye_dist_threshold=5)
                #         self.face_helper.align_warp_face()
                # else:
                #     self.face_helper.read_image(img)
                #     num_det_faces = self.face_helper.get_face_landmarks_5(
                #         only_center_face=self.only_center_face, resize=640, eye_dist_threshold=5)
                #     self.face_helper.align_warp_face()

                # processed_faces = []
                # audio_faces = []
                # for cropped_face in self.face_helper.cropped_faces:
                #     cropped_face_t = img2tensor(cropped_face / 255., bgr2rgb=True, float32=True)
                #     cropped_face_96 = torch.tensor(cropped_face)
                #     cropped_face_96 = torch.reshape(cropped_face_96,(1,512,512,3))
                #     preds = self.fa[0].get_detections_for_batch(np.asarray(cropped_face_96))
                #     if preds[0] is not None:
                #         x1, y1, x2, y2 = preds[0]
                #         cropped_face_96 = cropped_face_96[0,y1:y2,x1:x2,:]
                #     else:
                #         cropped_face_96 = cropped_face_96[0]
                #     # print(cropped_face_96.shape)
                #     cropped_face_96 = cv2.resize(cropped_face_96.numpy(), (96, 96), interpolation=cv2.INTER_LINEAR)
                #     cropped_face_96 = torch.tensor(cropped_face_96)
                #     cropped_face_96 = torch.reshape(cropped_face_96,(3,96,96))

                #     normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                #     #processed_faces.append(cropped_face_t)
                #     processed_faces = cropped_face_t
                #     audio_faces = cropped_face_96
                #     break
                # if len(processed_faces)==0:
                #         return self.__getitem__(idx +1 )  # This will return the original item, even if it has no faces



                #window.append(processed_faces)
#                window[idxx] = processed_faces
                img512 = img2tensor(img512 / 255., bgr2rgb=True, float32=True)
                normalize(img512, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                window[idxx] = img512
                #window_audiolowerface.append(audio_faces)
                img96 = img2tensor(img96 / 255., bgr2rgb=True, float32=True)
                normalize(img96, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
#                window_audiolowerface[idxx] = audio_faces
                window_audiolowerface[idxx] = img96
                img_paths.append(fname)

                idxx += 1

            windows.append(window)
            windows.append(window_audiolowerface)
            img_pathss.append(img_paths)



            #window = []
            window = torch.zeros(self.syncnet_T,3,512,512)
            img_paths = []

            idxx = 0
            for fname in window_fnames2:
                #window.append(fname)
                img = cv2.imread(fname, cv2.IMREAD_COLOR)
                img512 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)
                if img is None:
                    print("img is None")
                    print("Attempted to read from " + str(fname))
                    all_read = False
                    break
                # try:
                #     img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                #     # if get_datasample:
                #     #     imwrite(img, "restore_testdata.png")
                #     #     get_datasample = False
                # except Exception as e:
                #     print("Failed to resize img")
                #     all_read = False
                #     break

                # self.face_helper.clean_all()  # Reset the helper state

                # if self.has_aligned:
                #     img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                #     self.face_helper.is_gray = is_gray(img, threshold=10)
                #     if self.face_helper.is_gray:
                #         self.face_helper.cropped_faces = [img]
                #     else:
                #         self.face_helper.read_image(img)
                #         num_det_faces = self.face_helper.get_face_landmarks_5(
                #             only_center_face=self.only_center_face, resize=640, eye_dist_threshold=5)
                #         self.face_helper.align_warp_face()
                # else:
                #     self.face_helper.read_image(img)
                #     num_det_faces = self.face_helper.get_face_landmarks_5(
                #         only_center_face=self.only_center_face, resize=640, eye_dist_threshold=5)
                #     self.face_helper.align_warp_face()

                # #processed_faces = []
                # processed_faces = torch.zeros(3,512,512)
                # for cropped_face in self.face_helper.cropped_faces:
                #     cropped_face_t = img2tensor(cropped_face / 255., bgr2rgb=True, float32=True)
                #     normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                #     #processed_faces.append(cropped_face_t)
                #     processed_faces = cropped_face_t
                #     break
                # if len(processed_faces)==0:
                #         return self.__getitem__(idx +1 )  # This will return the original item, even if it has no faces

                #window.append(processed_faces)

                img512 = img2tensor(img512 / 255., bgr2rgb=True, float32=True)
                normalize(img512, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                window[idxx] = img512
                img_paths.append(fname)
                idxx += 1
            windows.append(window)
            img_pathss.append(img_paths)

            if not all_read: 
                print("Not all_read")
                print("continue3")
                continue

            try:
            #if True:
                wavpath = join(vidname, "audio.wav")
                wav = audio.load_wav(wavpath, sample_rate)
                orig_mel = audio.melspectrogram(wav).T
            except Exception as e:
                print("Failed audio load")
                print("continue4")
                continue

            mel1, melfail = self.crop_audio_window_split(orig_mel.copy(), window_fnames1)
            if melfail:
                print("continue5")
                continue
            mel2, melfail = self.crop_audio_window_split(orig_mel.copy(), window_fnames2)
            if melfail:
                print("continue5")
                continue

            # print("orig_mel.shape:")
            # print(orig_mel.shape)
            # if (mel1.shape[0] != syncnet_mel_step_size):
            #     # print("mel.shape[0]:")
            #     # print(mel.shape[0])
            #     print("continue5")
            #     continue
            # if (mel2.shape[0] != syncnet_mel_step_size):
            #     # print("mel.shape[0]:")
            #     # print(mel.shape[0])
            #     print("continue5")
            #     continue

            # H x W x 3 * T
            # x = np.concatenate(window, axis=2)

            # x = torch.FloatTensor(x)
            # mel1 = torch.FloatTensor(mel1.T).unsqueeze(0)
            # mel2 = torch.FloatTensor(mel2.T).unsqueeze(0)

            #return {window, mel}
            #print("Loading Successful")
            return {
                'faces1': windows[0],
                'faces_audiolowerface': windows[1],
                'faces2': windows[2],
                #'img_name': img_paths[0] if isinstance(img_paths[0], str) else f'{self.video_name}_{str(idx).zfill(6)}'
                'img_name1': img_pathss[0],
                'img_name2': img_pathss[1],
                'mel1': mel1,
                'mel2': mel2
            }