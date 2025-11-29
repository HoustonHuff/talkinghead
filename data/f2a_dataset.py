import os
import cv2
import glob
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import normalize

import sys

# Add the desired path to sys.path
sys.path.append('../../CodeFormer/V2_CodeFormer')

# Verify that the path has been added

from basicsr.utils import img2tensor, tensor2img, imwrite
from facelib.utils.face_restoration_helper import FaceRestoreHelper
from facelib.utils.misc import is_gray
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.utils.download_util import load_file_from_url





class FaceRestorationDataset(Dataset):
    def __init__(self, input_path, has_aligned=False, only_center_face=False, detection_model='retinaface_resnet50', upscale=2, device='cuda'):
        self.input_path = input_path
        self.has_aligned = has_aligned
        self.only_center_face = only_center_face
        self.detection_model = detection_model
        self.upscale = upscale
        self.device = device
        self.input_img_list, self.input_video, self.video_name, self.result_root, self.test_img_num = self._load_input()

        self.face_helper = FaceRestoreHelper(
            self.upscale,
            face_size=512,
            crop_ratio=(1, 1),
            det_model=self.detection_model,
            save_ext='png',
            use_parse=True,
            device=self.device
        )

    def _load_input(self):
        input_video = False
        video_name = None
        # if self.input_path.endswith(('jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG')):  # input single img path
        #     input_img_list = [self.input_path]
        #     result_root = f'results/test_img'
        # elif self.input_path.endswith(('mp4', 'mov', 'avi', 'MP4', 'MOV', 'AVI')):  # input video path
        #     from basicsr.utils.video_util import VideoReader
        #     input_img_list = []
        #     vidreader = VideoReader(self.input_path)
        #     image = vidreader.get_frame()
        #     while image is not None:
        #         input_img_list.append(image)
        #         image = vidreader.get_frame()
        #     video_name = os.path.basename(self.input_path)[:-4]
        #     result_root = f'results/{video_name}'
        #     input_video = True
        #     vidreader.close()
        # else:  # input img folder
            # if self.input_path.endswith('/'):  # solve when path ends with /
            #     self.input_path = self.input_path[:-1]
        input_img_list = self.input_path #sorted(glob.glob(os.path.join(self.input_path, '*.[jpJP][pnPN]*[gG]')))
            
        result_root =  'results/restored_faces'

        test_img_num = len(input_img_list)
        if test_img_num == 0:
            raise FileNotFoundError('No input image/video is found...\n'
                                    '\tNote that --input_path for video should end with .mp4|.mov|.avi')
        return input_img_list, input_video, video_name, result_root, test_img_num

    def __len__(self):
        return self.test_img_num

    def __getitem__(self, idx):
        img_path = self.input_img_list[idx]
        print("img_path")
        print(img_path)

        if isinstance(img_path, str):
            img_name = os.path.basename(img_path)
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        else:  # for video processing
            img = img_path

        self.face_helper.clean_all()  # Reset the helper state

        #print(self.has_aligned)
        if self.has_aligned:
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)
            self.face_helper.is_gray = is_gray(img, threshold=10)
            if self.face_helper.is_gray:
                self.face_helper.cropped_faces = [img]
            else:
                self.face_helper.read_image(img)
                num_det_faces = self.face_helper.get_face_landmarks_5(
                    only_center_face=self.only_center_face, resize=640, eye_dist_threshold=5)
                self.face_helper.align_warp_face()
        else:
            self.face_helper.read_image(img)
            num_det_faces = self.face_helper.get_face_landmarks_5(
                only_center_face=self.only_center_face, resize=640, eye_dist_threshold=5)
            self.face_helper.align_warp_face()

        processed_faces = []
        for cropped_face in self.face_helper.cropped_faces:
            cropped_face_t = img2tensor(cropped_face / 255., bgr2rgb=True, float32=True)
            normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            processed_faces.append(cropped_face_t)
            break
        if len(processed_faces)==0:
                return self.__getitem__(idx +1 )  # This will return the original item, even if it has no faces
            
        return {
            # 'image':  cv2.imread(img_path, cv2.IMREAD_COLOR),
            'faces': processed_faces,
            'img_name': img_path if isinstance(img_path, str) else f'{self.video_name}_{str(idx).zfill(6)}'
        }

def load_pretrained_model(url, model_dir='weights/CodeFormer'):
    ckpt_path = load_file_from_url(url=url, model_dir=model_dir, progress=True, file_name=None)
    checkpoint = torch.load(ckpt_path)['params_ema']
    return checkpoint

def set_realesrgan(bg_tile):
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.utils.realesrgan_utils import RealESRGANer

    use_half = False
    if torch.cuda.is_available(): # set False in CPU/MPS mode
        no_half_gpu_list = ['1650', '1660'] # set False for GPUs that don't support f16
        if not True in [gpu in torch.cuda.get_device_name(0) for gpu in no_half_gpu_list]:
            use_half = True

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=2,
    )
    upsampler = RealESRGANer(
        scale=2,
        model_path="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/RealESRGAN_x2plus.pth",
        model=model,
        tile=bg_tile,
        tile_pad=40,
        pre_pad=0,
        half=use_half
    )

    if not torch.cuda.is_available():  # CPU
        import warnings
        warnings.warn('Running on CPU now! Make sure your PyTorch version matches your CUDA.'
                        'The unoptimized RealESRGAN is slow on CPU. '
                        'If you want to disable it, please remove `--bg_upsampler` and `--face_upsample` in command.',
                        category=RuntimeWarning)
    return upsampler

def custom_collate_fn(batch):
    images, faces, img_names = [], [], []
    for item in batch:
        images.append(item['image'])
        faces.extend(item['faces'])
        img_names.extend([item['img_name']] * len(item['faces']))
    return images, faces, img_names

def restore_faces(dataloader, net, bg_upsampler, face_upsampler, fidelity_weight=0.5, result_root='results'):
    device = next(net.parameters()).device
    for images, faces, img_names in dataloader:
        if len(faces) == 0:
            continue

        faces_tensor = torch.stack(faces).to(device)

        try:
            with torch.no_grad():
                output, logits, lq_feat,top_idx = net(faces_tensor, w=fidelity_weight, adain=True)
                
                restored_faces = [tensor2img(face, rgb2bgr=True, min_max=(-1, 1)) for face in output]
            del output
            torch.cuda.empty_cache()
        except Exception as error:
            print(f'\tFailed inference for CodeFormer: {error}')
            restored_faces = [tensor2img(face.unsqueeze(0), rgb2bgr=True, min_max=(-1, 1)) for face in faces]

        for idx, restored_face in enumerate(restored_faces):
            restored_face = restored_face.astype('uint8')
            save_restore_path = os.path.join(result_root, 'restored_faces', f'{img_names[idx]}_{idx}.png')
            imwrite(restored_face, save_restore_path)

    print(f'\nAll results are saved in {result_root}')

# if __name__ == '__main__':
    # dataset = FaceRestorationDataset(
    #     input_path='/data/wav2lip_datasets/lrs2_preprocessed/5535415699068794046/00001',
    #     has_aligned=False,
    #     only_center_face=False,
    #     detection_model='retinaface_resnet50',
    #     upscale=2,
    #     device='cuda' if torch.cuda.is_available() else 'cpu'
    # )

    # dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=custom_collate_fn)

    # # Load the pretrained model
    # pretrain_model_url = 'https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth'
    # net = ARCH_REGISTRY.get('CodeFormer')(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, 
    #                                       connect_list=['32', '64', '128', '256']).to(dataset.device)
    # checkpoint = load_pretrained_model(pretrain_model_url)
    # net.load_state_dict(checkpoint)
    # net.eval()

    # # Setup background upsampler
    # # bg_upsampler = set_realesrgan(bg_tile=400)

    # # Run face restoration
    # restore_faces(dataloader, net, None, face_upsampler=None, fidelity_weight=0.5, result_root='results')
