import torch
from collections import defaultdict
import torch.optim as optim
# import tensorflow as tf
from torch.utils.tensorboard import SummaryWriter
from collections import OrderedDict
from utils.utils import *
from os.path import join as pjoin
from utils.eval_t2m import evaluation_mask_transformer, evaluation_res_transformer
from models.mask_transformer.tools import *
import torch.nn as nn

from models.wav2vec2_utils import init_biased_mask, enc_dec_mask, PeriodicPositionalEncoding

from einops import rearrange, repeat

from utils_glsm import rotation_conversions as rc

#from models.wav2vec2_lib.wav2vec import Wav2Vec2Model

from scipy.io.wavfile import write
from scipy.linalg import sqrtm

from flame_pytorch import FLAME, get_config
config = get_config()

from datetime import datetime

from MagiCodec.codec.generator import Generator
from whisper import whisper
options = whisper.DecodingOptions()




# from psbody.mesh import Mesh
# from utils.renderer import MeshRenderer
# mmesh = Mesh
# uv_coords = np.load('models/data/uv_coords.npz')
# size = (640, 640)
# mrenderer = MeshRenderer(size, black_bg=False)

# def render_to_images(verts_list, flame):
#     """
#     Args:
#         verts_list (np.ndarray): (L, 5023, 3)
#     """
#     #assert self.load_renderer, 'Renderer is not loaded.'
#     load_renderer = True
#     faces = flame.faces_tensor

#     faces = faces.detach().cpu().numpy()

#     image_list = []
    
#     #breakpoint()
#     center = np.mean(verts_list, axis=(0, 1))
#     for verts in tqdm(verts_list, desc='Rendering'):
#         mesh = mmesh(verts, faces)
#         #rendered, _ = self.renderer.render_mesh(mesh, center, tex_img=texture, tex_uv=self.uv_coords)
#         rendered, _ = mrenderer.render_mesh(mesh, center, tex_img=None, tex_uv=None)
#         breakpoint()



mouth_mask = [649, 1572, 1573, 1576, 1577, 1578, 1579, 1580, 1581, 1583, 1584, 1586, 1587, 1588, 1589, 1590, 1591, 1592, 
            1593, 1594, 1595, 1596, 1597, 1598, 1599, 1657, 1658, 1659, 1660, 1661, 1662, 1663, 1664, 1665, 1666, 1667, 1669, 1670, 
            1686, 1687, 1688, 1689, 1690, 1691, 1693, 1694, 1695, 1696, 1697, 1698, 1699, 1700, 1701, 1702, 1703, 1704, 1705, 1706, 
            1707, 1708, 1709, 1710, 1711, 1712, 1713, 1714, 1715, 1716, 1717, 1718, 1719, 1720, 1722, 1724, 1725, 1728, 1730, 1731, 
            1732, 1733, 1734, 1735, 1736, 1737, 1738, 1739, 1741, 1742, 1743, 1744, 1745, 1746, 1747, 1749, 1750, 1751, 1758, 1763, 
            1764, 1765, 1766, 1767, 1768, 1769, 1770, 1771, 1773, 1774, 1775, 1776, 1777, 1779, 1780, 1781, 1782, 1787, 1788, 1789, 
            1791, 1792, 1793, 1794, 1795, 1796, 1797, 1798, 1799, 1800, 1801, 1802, 1803, 1804, 1826, 1830, 1831, 1832, 1835, 1846, 
            1847, 1848, 1849, 1850, 1851, 1852, 1854, 1860, 1861, 1862, 1863, 1864, 1865, 1866, 2149, 2708, 2709, 2712, 2713, 2714, 
            2715, 2716, 2717, 2720, 2722, 2723, 2724, 2725, 2726, 2727, 2728, 2729, 2730, 2731, 2732, 2733, 2734, 2735, 2774, 2775, 
            2776, 2777, 2778, 2779, 2780, 2781, 2782, 2783, 2784, 2785, 2786, 2787, 2803, 2804, 2805, 2806, 2807, 2808, 2810, 2811, 
            2812, 2813, 2814, 2815, 2816, 2817, 2818, 2819, 2820, 2821, 2822, 2823, 2824, 2825, 2826, 2827, 2828, 2829, 2830, 2831, 
            2832, 2833, 2834, 2835, 2836, 2837, 2838, 2839, 2841, 2842, 2843, 2845, 2846, 2847, 2848, 2849, 2850, 2851, 2852, 2853, 
            2854, 2856, 2857, 2858, 2859, 2860, 2861, 2862, 2863, 2864, 2865, 2866, 2869, 2871, 2872, 2873, 2874, 2875, 2876, 2877, 
            2878, 2879, 2880, 2881, 2882, 2883, 2884, 2886, 2887, 2888, 2889, 2890, 2892, 2894, 2895, 2896, 2897, 2898, 2899, 2900, 
            2901, 2902, 2903, 2904, 2905, 2906, 2907, 2928, 2930, 2931, 2932, 2933, 2935, 2936, 2937, 2938, 2939, 2940, 2941, 2942, 
            2943, 2944, 2945, 2946, 2947, 2948, 2949, 3391, 3392, 3393, 3394, 3395, 3396, 3397, 3398, 3399, 3400, 3401, 3402, 3403, 
            3404, 3405, 3406, 3407, 3408, 3409, 3410, 3411, 3413, 3414, 3415, 3416, 3417, 3426, 3427, 3428, 3429, 3430, 3441, 3442, 
            3443, 3444, 3455, 3456, 3457, 3487, 3489, 3497, 3499, 3500, 3502, 3503, 3504, 3506, 3509, 3511, 3512, 3514, 3531, 3537, 
            3538, 3541, 3543, 3546, 3547, 3549, 3593, 3594, 3595, 3596, 3598, 3599, 3600, 3601, 3604, 3605, 3611, 3614, 3623, 3624, 
            3625, 3626, 3628, 3630, 3634, 3635, 3636, 3654, 3655, 3656, 3658, 3659, 3673, 3676, 3677, 3701, 3703, 3761, 3790, 3791, 
            3792, 3793, 3794, 3795, 3796, 3797, 3798, 3799, 3800, 3801, 3802, 3803, 3804, 3805, 3806, 3914, 3915, 3916, 3917, 3918, 
            3919, 3920, 3921, 3922, 3923, 3924, 3925, 3926, 3927, 3928]

rec_mask = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 
            32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 
            62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 
            92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 
            118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129]


def lve_compute(vertices_gt, vertices_pred, mouth_map):
    # L2_dis_mouth_max: (428, T, 3), 428 vertex indices
    vertices_gt = np.array(vertices_gt)
    vertices_pred = np.array(vertices_pred)
    L2_dis_mouth_max = np.array([np.square(vertices_gt[:, v, :] - vertices_pred[:, v, :]) for v in mouth_map])
    L2_dis_mouth_max = np.transpose(L2_dis_mouth_max, (1, 0, 2))    # (T, 428, 3)
    L2_dis_mouth_max = np.sum(L2_dis_mouth_max, axis=2)
    L2_dis_mouth_max = np.max(L2_dis_mouth_max, axis=1)
    return L2_dis_mouth_max


def mean_and_cov(X, eps=1e-6):
    mu = np.mean(X, axis=0)           # shape (D,)
    cov = np.cov(X, rowvar=False)     # shape (D, D)
    cov += np.eye(cov.shape[0]) * eps
    return mu, cov

def frechet_distance(mu1, sigma1, mu2, sigma2):
    diff = mu1 - mu2
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2*covmean))


class ReConsLoss(nn.Module):
    def __init__(self, recons_loss):
        super(ReConsLoss, self).__init__()
        #breakpoint()
        #recons_loss = 'l1'
        
        if recons_loss == 'l1': 
            self.Loss = torch.nn.L1Loss()
        elif recons_loss == 'l2' : 
            self.Loss = torch.nn.MSELoss()
        elif recons_loss == 'l1_smooth' : 
            self.Loss = torch.nn.SmoothL1Loss()
        #breakpoint()
    
    def my_forward(self,motion_pred,motion_gt,mask) :
        #breakpoint()
        #loss = self.Loss(motion_pred[..., mask], motion_gt[..., mask])
        loss = self.Loss(motion_pred, motion_gt)
        return loss

l2_calc = ReConsLoss('l2')


def fid_compute(x, y):
    mu_x = np.mean(x, axis=0)
    mu_y = np.mean(y, axis=0)

    sigma_x = np.cov(x, rowvar=False)
    sigma_y = np.cov(y, rowvar=False)

    covmean, _ = sqrtm(sigma_x @ sigma_y, disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = np.sum((mu_x - mu_y) ** 2) + np.trace(sigma_x + sigma_y - 2 * covmean)

    return fid


def def_value():
    return 0.0

class MaskTransformerTrainer:
    def __init__(self, args, t2m_transformer, vq_model):
        self.opt = args
        self.t2m_transformer = t2m_transformer
        self.vq_model = vq_model
        self.device = args.device
        self.vq_model.eval()

        if args.is_train:
            self.logger = SummaryWriter(args.log_dir)

        self.flame = FLAME(config).to('cuda')

        #self.audio_encoder = Wav2Vec2Model.from_pretrained('./models/wav2vec2-large-xlsr-53').to(self.device)
        #self.audio_encoder.feature_extractor._freeze_parameters()

        #feature_dim = 1024
        feature_dim = 128
        period = 25
        num_layers = 6
        face_quan_num = 16
        zquant_dim = 64
        n_head = 4

        self.audio_feature_map = nn.Linear(1024, feature_dim).to(self.device)
        self.motion_feature_map = nn.Linear(128, feature_dim).to(self.device)
        self.motion_feature_map_reverse = nn.Linear(feature_dim, 128).to(self.device)

        #self.quant_proj = nn.Linear(16, 1024).to(self.device)

        #self.PPE = PeriodicPositionalEncoding(feature_dim, period = period).to(self.device)

        self.biased_mask = init_biased_mask(n_head = 4, max_seq_len = 600, period=period).to(self.device)
        #self.biased_mask = init_biased_mask(n_head = 4, max_seq_len = 200, period=period).to(self.device)
        #self.biased_mask = self.biased_mask.repeat(64, 1, 1)  # [4*64, 600, 600]

        #breakpoint()

        decoder_layer = nn.TransformerDecoderLayer(d_model=feature_dim, nhead=n_head, dim_feedforward=2*feature_dim, batch_first=True).to(self.device)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers).to(self.device)
        self.feat_map = nn.Linear(feature_dim, face_quan_num*zquant_dim, bias=False).to(self.device)
        nn.init.constant_(self.feat_map.weight, 0)

        # style embedding

        #self.learnable_style_emb = nn.Embedding(len(args.train_subjects.split()), feature_dim)
        self.learnable_style_emb = nn.Embedding(1, feature_dim).to(self.device)

        self.loss_fn = nn.MSELoss()

        self.magicodec = Generator(sample_rate = 16000, token_hz = 50)
        state_dict = torch.load("./MagiCodec/MagiCodec-50Hz-Base.ckpt", map_location='cpu')
        self.magicodec.load_state_dict(state_dict, strict=False)
        self.magicodec = self.magicodec.to('cuda')
        self.magicodec.eval()

        self.whisper = whisper.load_model("tiny")

        self.multiple_inference_count = 0
        self.lve_list = []

        #breakpoint()


    def update_lr_warm_up(self, nb_iter, warm_up_iter, lr):

        current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
        for param_group in self.opt_t2m_transformer.param_groups:
            param_group["lr"] = current_lr

        return current_lr


    #def prepare_gt_motion(self, gt_motion):
    def prepare_gt_motion(self, pose, exp):
        gt_motion_rot = pose.reshape((-1,6)).to('cuda')
        gt_motion_rot1 = gt_motion_rot[:,:3]
        gt_motion_rot1 = rc.axis_angle_to_matrix(gt_motion_rot1)
        gt_motion_rot1 = rc.matrix_to_rotation_6d(gt_motion_rot1)
        gt_motion_rot2 = torch.zeros((gt_motion_rot.shape[0],6)).to('cuda')
        gt_motion_rot3 = gt_motion_rot[:,3:]
        gt_motion_rot3 = rc.axis_angle_to_matrix(gt_motion_rot3)
        gt_motion_rot3 = rc.matrix_to_rotation_6d(gt_motion_rot3)
        gt_motion_rot4 = torch.zeros((gt_motion_rot.shape[0],6)).to('cuda')
        gt_motion_rot5 = torch.zeros((gt_motion_rot.shape[0],6)).to('cuda')
        gt_motion_rot = torch.cat([gt_motion_rot1, gt_motion_rot2, gt_motion_rot3, gt_motion_rot4, gt_motion_rot5], axis=1).to('cuda')
        gt_motion_rot = gt_motion_rot.reshape((-1,100,30))
        gt_motion = torch.cat([exp, gt_motion_rot], axis=2).to('cuda')

        return gt_motion

    def prepare_flame_pose(self, pose):
        gt_motion_rot = pose.reshape((-1,12)).to('cuda')
        gt_motion_rot1 = gt_motion_rot[:,:6]
        gt_motion_rot1 = rc.rotation_6d_to_matrix(gt_motion_rot1)
        gt_motion_rot1 = rc.matrix_to_axis_angle(gt_motion_rot1)
        gt_motion_rot2 = gt_motion_rot[:,6:]
        gt_motion_rot2 = rc.rotation_6d_to_matrix(gt_motion_rot2)
        gt_motion_rot2 = rc.matrix_to_axis_angle(gt_motion_rot2)
        gt_motion_rot = torch.cat([gt_motion_rot1, gt_motion_rot2], axis=1).to('cuda')
        gt_motion_rot = gt_motion_rot.reshape((-1,100,6))

        return gt_motion_rot

    def prepare_flame_pose_2(self, pose):
        pose = pose.reshape((-1,100,5,4,4))
        pose = pose[:,:,:,:3,:3]
        pose1 = pose[:,:,0]
        pose1 = rc.matrix_to_rotation_6d(pose1)
        pose2 = pose[:,:,1]
        pose2 = rc.matrix_to_rotation_6d(pose2)
        pose3 = pose[:,:,2]
        pose3 = rc.matrix_to_rotation_6d(pose3)
        pose4 = pose[:,:,3]
        pose4 = rc.matrix_to_rotation_6d(pose4)
        pose5 = pose[:,:,4]
        pose5 = rc.matrix_to_rotation_6d(pose5)
        pose_out = torch.concat([pose1,pose2,pose3,pose4,pose5],axis=1).reshape((-1,100,30))

        return pose_out

    def prepare_flame_pose_3(self, pose):
        pose = pose.reshape((-1,30))
        #pose = pose.reshape((-1,100,5,4,4))
        #pose = pose[:,:,:,:3,:3]
        pose1 = pose[:,:6]
        pose1 = rc.rotation_6d_to_matrix(pose1)
        #pose1 = pose1.reshape((-1,100,3,3))
        pose2 = pose[:,6:12]
        pose2 = rc.rotation_6d_to_matrix(pose2)
        #pose2 = pose2.reshape((-1,100,3,3))
        pose3 = pose[:,12:18]
        pose3 = rc.rotation_6d_to_matrix(pose3)
        #pose3 = pose3.reshape((-1,100,3,3))
        pose4 = pose[:,18:24]
        pose4 = rc.rotation_6d_to_matrix(pose4)
        #pose4 = pose4.reshape((-1,100,3,3))
        pose5 = pose[:,24:]
        pose5 = rc.rotation_6d_to_matrix(pose5)
        #pose5 = pose5.reshape((-1,100,3,3))
        #breakpoint()
        pose_out = torch.concat([pose1,pose2,pose3,pose4,pose5],axis=1).reshape((-1,5,3,3))

        return pose_out

    def forward(self, batch_data):
        #breakpoint()
        epoch_start_time = datetime.now()
        gt_motion_rot = batch_data['rot'].to(self.device)
        gt_motion_exp = batch_data['exp'].to(self.device)
        gt_motion_shape = batch_data['shape'].to(self.device)
        audio = batch_data['audio'].to(self.device)
        #gt_motion_input = self.prepare_gt_motion(gt_motion_rot,gt_motion_exp)

        #breakpoint()

#Pad input data to be compatible with 130-feature VQVAE
#        gt_motion_rot = torch.cat((gt_motion_rot,torch.zeros(2,100,6).to(self.device)),dim=2)
#        gt_motion_exp = torch.cat((gt_motion_exp,torch.zeros(2,100,50).to(self.device)),dim=2)
#        gt_motion_shape = torch.cat((gt_motion_shape,torch.zeros(2,100,200).to(self.device)),dim=2)

        #breakpoint()

        #gt_motion_rot = self.prepare_flame_pose(gt_motion_rot) #For TKED, needs to convert to axial
        #gt_motion_rot = gt_motion_rot[:,:,:6]
        gt_motion_rot[:,:,:3] = gt_motion_rot[:,:,:3] * 0
        gt_motion_rot[:,:,6:12] = gt_motion_rot[:,:,6:12] * 0

        # gt_motion_shape_zero = gt_motion_shape * 0
        # gt_motion_exp_zero = gt_motion_exp * 0
        # gt_motion_rot_zero = gt_motion_rot * 0
        gt_motion_shape_zero = gt_motion_shape
        gt_motion_exp_zero = gt_motion_exp
        gt_motion_rot_zero = gt_motion_rot

        # flame_global_base = self.flame(gt_motion_shape,gt_motion_exp,gt_motion_rot,A_flag=1)
        # flame_global_base = self.prepare_flame_pose_2(flame_global_base)
        # gt_motion_base = torch.cat([gt_motion_exp, flame_global_base], axis=2).to('cuda')
        # code_idx_base, quant_tokens_base = self.vq_model.encode(gt_motion_base)
        # pred_input_base = self.vq_model.decoder(quant_tokens_base)


        #breakpoint()

        obj_embedding = self.learnable_style_emb(torch.argmax(torch.tensor([[0]]).to(self.device), dim=1))
        obj_embedding = obj_embedding.unsqueeze(1)
        vertice_emb = obj_embedding
        style_emb = vertice_emb

        dataset = 'multi'
        frame_num = 100
        #audio = audio * 0
        #hidden_states = self.audio_encoder(audio, dataset, frame_num=frame_num).last_hidden_state
        #breakpoint()
#        hidden_states2 = self.magicodec(audio).float()

        # #breakpoint()
        # audio_start_time = datetime.now()
        # hidden_states3 = []
        # for i in range(audio.shape[0]):
        #     audio_mel = whisper.pad_or_trim(audio[i])
        #     mel = whisper.log_mel_spectrogram(audio_mel, n_mels=self.whisper.dims.n_mels).to("cuda")
        #     #breakpoint()
        #     states3 = whisper.decode(self.whisper, mel, options)
        #     hidden_states3.append(states3.audio_features)
        # #breakpoint()
        # hidden_states3 = torch.stack(hidden_states3,axis=0).float()
        # audio_end_time = datetime.now()
        
        #breakpoint()

        flame_global = self.flame(gt_motion_shape,gt_motion_exp,gt_motion_rot,A_flag=1)
        #flame_global = self.flame(gt_motion_shape_zero,gt_motion_exp_zero,gt_motion_rot_zero,A_flag=1)

        flame_global = self.prepare_flame_pose_2(flame_global)

        gt_motion_input = torch.cat([gt_motion_exp, flame_global], axis=2).to('cuda')

        code_idx, quant_tokens = self.vq_model.encode(gt_motion_input)
        quant_tokens = quant_tokens.squeeze(0)
        pred_input = self.vq_model.decoder(quant_tokens)
        quant_tokens_orig = quant_tokens.clone()
        quant_tokens = quant_tokens.permute((0,2,1))

        #breakpoint()
        idx_out = torch.zeros((2,25),dtype=torch.int64).to('cuda')
        
        for i in range(25):
            stream_start_time = datetime.now()
            #breakpoint()
            #code_idx_frame = code_idx[:,i,:].unsqueeze(1)
            code_idx_frame, quant_tokens_frame = self.vq_model.encode(gt_motion_input[:,i*4:i*4+4,:])
            #hidden_states2_frame = hidden_states2[:,i*8:i*8+8,:]
            hidden_states2_frame = self.magicodec(audio[:,i*2560:i*2560+2560]).float()
            idx_out_frame, loss_cel_frame = self.t2m_transformer(code_idx_frame.squeeze(2), hidden_states2_frame)
            idx_out[:,i] = idx_out_frame[:,0]
            stream_end_time = datetime.now()
            stream_time = stream_end_time - stream_start_time
            #breakpoint()

        #breakpoint()


        #feat_out = self.t2m_transformer(quant_tokens, hidden_states)
        #feat_out = self.t2m_transformer(code_idx.squeeze(2), hidden_states)
        #idx_out, loss_cel = self.t2m_transformer(code_idx.squeeze(2), hidden_states)
#        idx_out, loss_cel = self.t2m_transformer(code_idx.squeeze(2), hidden_states2)
        #idx_out, loss_cel = self.t2m_transformer(code_idx.squeeze(2), hidden_states3)
        #breakpoint()
        feat_out = self.vq_model.quantizer.get_codebook_entry(idx_out.unsqueeze(-1)).permute(0,2,1)

        #breakpoint()

        feat_out = feat_out.permute((0,2,1))
        quant_tokens = quant_tokens.permute((0,2,1))

        pred_motion = self.vq_model.decoder(feat_out)

        loss_motion = self.loss_fn(pred_motion, pred_input)
        loss_quant = self.loss_fn(feat_out, quant_tokens_orig)
        loss_total = (loss_motion + loss_quant) * 100
        #loss_total = (loss_motion + loss_quant + loss_cel / 100) * 100

        epoch_end_time = datetime.now()
        #audio_time = audio_end_time - audio_start_time
        epoch_time = epoch_end_time - epoch_start_time
        #breakpoint()

        audio = audio[0]
        audio_np = np.array(audio.detach().cpu().numpy(), dtype=np.float32)
        audio_int16 = np.int16(audio_np * 32767)
        write("inference_audio.wav", 16000, audio_int16)
        # inference_exp = pred_motion[0,:,:100]
        # inference_rot = pred_motion[0,:,100:]
        inference_exp = pred_motion[0,:,:50]
        inference_rot = pred_motion[0,:,50:]
        gt_motion_shape = gt_motion_shape[0]
        gt_motion_exp = gt_motion_exp[0]
        gt_motion_rot = gt_motion_rot[0]
        gt_motion_shape_zero = gt_motion_shape_zero[0]
        gt_motion_exp_zero = gt_motion_exp_zero[0]
        gt_motion_rot_zero = gt_motion_rot_zero[0]
        inference_rot = self.prepare_flame_pose_3(inference_rot)
        inference_baseline_verts, _, inference_baseline_out_pose = self.flame(gt_motion_shape,gt_motion_exp,gt_motion_rot,A_flag=-1)
        inference_baseline_verts_zero, _, inference_baseline_out_pose_zero = self.flame(gt_motion_shape_zero,gt_motion_exp_zero,gt_motion_rot_zero,A_flag=-1)
        inference_verts, _, inference_out_pose = self.flame(gt_motion_shape_zero,inference_exp,gt_motion_rot_zero,prediction=inference_rot,A_flag=2)
        np.save("inference_baseline_verts.npy",inference_baseline_verts.detach().cpu().numpy())
        np.save("inference_verts.npy",inference_verts.detach().cpu().numpy())
        np.save("inference_baseline_verts_zero.npy",inference_baseline_verts.detach().cpu().numpy())
        np.save("inference_static_verts_zero.npy",inference_baseline_verts_zero.detach().cpu().numpy())
        np.save("inference_verts_zero.npy",inference_verts.detach().cpu().numpy())
        # pred_images = render_to_images(inference_verts, self.flame)
        # target_images = render_to_images(inference_baseline_verts, self.flame)
        #breakpoint()

        

        avg_lve = np.mean(lve_compute(inference_baseline_verts[:4096].detach().cpu().numpy(), inference_verts[:4096].detach().cpu().numpy(), mouth_mask))
        avg_mve = l2_calc.my_forward(torch.tensor(inference_baseline_verts[:4096].detach().cpu().numpy()), torch.tensor(inference_verts[:4096].detach().cpu().numpy()), rec_mask)
        #del vert_detach
        #del vert_pred_detach
        # avg_fid_motion = fid_compute(gt_motion_input.reshape((-1,130)).detach().cpu().numpy(), pred_motion.reshape((-1,130)).detach().cpu().numpy())
        # avg_fid_quant = fid_compute(quant_tokens.permute((0,1,2)).reshape((-1,128)).detach().cpu().numpy(), pred_motion.permute((0,1,2)).reshape((-1,128)).detach().cpu().numpy())
        #del gt_motion_input_detach
        #del pred_motion_detach

        print("avg_lve")
        print(avg_lve)
        print("avg_mve")
        print(avg_mve)

        self.multiple_inference_count += 1
        self.lve_list.append(avg_lve)
        if self.multiple_inference_count == 10:
            mu_feat_pred, sigma_feat_pred = mean_and_cov(pred_motion[0].detach().cpu().numpy())
            mu_feat_base, sigma_feat_base = mean_and_cov(pred_input[0].detach().cpu().numpy())
            fdd_feat = frechet_distance(mu_feat_base, sigma_feat_base, mu_feat_pred, sigma_feat_pred)
            mu_vert_pred, sigma_vert_pred = mean_and_cov(inference_verts.reshape((-1,15069)).detach().cpu().numpy())
            mu_vert_base, sigma_vert_base = mean_and_cov(inference_baseline_verts.reshape((-1,15069)).detach().cpu().numpy())
            fdd_vert = frechet_distance(mu_vert_base, sigma_vert_base, mu_vert_pred, sigma_vert_pred)

            #breakpoint()

            mee = np.mean(np.stack(self.lve_list))


            # print("avg_fid_motion")
            # print(avg_fid_motion)
            # print("avg_fid_quant")
            # print(avg_fid_quant)
            print("fdd_feat")
            print(fdd_feat)
            print("fdd_vert")
            print(fdd_vert)
            print("mee")
            print(mee)

            breakpoint()






        # print("loss_motion")
        # print(loss_motion)
        # print("loss_quant")
        # print(loss_quant)
        # print("loss_cel")
        # print(loss_cel / 100)
        # print("loss_total")
        # print(loss_total)
        # # # # print("loss_vq_selfcheck")
        # # # # print(self.loss_fn(gt_motion_input, pred_input))
        # print("")
        # breakpoint()

        #return _loss, _acc
        return loss_total, 0.0

    def update(self, batch_data):
        loss, acc = self.forward(batch_data)

        self.opt_t2m_transformer.zero_grad()
        #loss.backward()
        self.opt_t2m_transformer.step()
        self.scheduler.step()

        #breakpoint()

        return loss.item(), acc

    def save(self, file_name, ep, total_it):
        t2m_trans_state_dict = self.t2m_transformer.state_dict()
        clip_weights = [e for e in t2m_trans_state_dict.keys() if e.startswith('clip_model.')]
        for e in clip_weights:
            del t2m_trans_state_dict[e]
        state = {
            't2m_transformer': t2m_trans_state_dict,
            'opt_t2m_transformer': self.opt_t2m_transformer.state_dict(),
            'scheduler':self.scheduler.state_dict(),
            'ep': ep,
            'total_it': total_it,
        }
        torch.save(state, file_name)

    def resume(self, model_dir):
        checkpoint = torch.load(model_dir, map_location=self.device)
        missing_keys, unexpected_keys = self.t2m_transformer.load_state_dict(checkpoint['t2m_transformer'], strict=False)
        assert len(unexpected_keys) == 0
        assert all([k.startswith('clip_model.') for k in missing_keys])

        try:
            self.opt_t2m_transformer.load_state_dict(checkpoint['opt_t2m_transformer']) # Optimizer

            self.scheduler.load_state_dict(checkpoint['scheduler']) # Scheduler
        except:
            print('Resume wo optimizer')
        return checkpoint['ep'], checkpoint['total_it']

    def train(self, train_loader, val_loader, eval_val_loader, eval_wrapper, plot_eval):
        self.t2m_transformer.to(self.device)
        self.vq_model.to(self.device)

        #breakpoint()

        #self.opt_t2m_transformer = optim.AdamW(self.t2m_transformer.parameters(), betas=(0.9, 0.99), lr=self.opt.lr, weight_decay=1e-5)
        self.opt_t2m_transformer = optim.AdamW(self.t2m_transformer.parameters(), betas=(0.9, 0.99), lr=self.opt.lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.MultiStepLR(self.opt_t2m_transformer,
                                                        milestones=self.opt.milestones,
                                                        gamma=self.opt.gamma)

        epoch = 0
        it = 0

        #breakpoint()

        self.opt.is_continue = True
        if self.opt.is_continue:
            #model_dir = pjoin(self.opt.model_dir, 'latest.tar')  # TODO
            #model_dir = pjoin(self.opt.model_dir, 'latest_first_success.tar')  # TODO
            #model_dir = pjoin(self.opt.model_dir, 'latest_2ndcode_CEL_proj.tar')  # TODO
            #model_dir = pjoin(self.opt.model_dir, 'latest_halfcausal1quantvqvae_fixed.tar')  # TODO
            model_dir = pjoin(self.opt.model_dir, 'latest_magicodec_mead.tar')  # TODO
            epoch, it = self.resume(model_dir)
            print("Load model epoch:%d iterations:%d"%(epoch, it))
            #breakpoint()

        start_time = time.time()
        total_iters = self.opt.max_epoch * len(train_loader)
        print(f'Total Epochs: {self.opt.max_epoch}, Total Iters: {total_iters}')
        print('Iters Per Epoch, Training: %04d, Validation: %03d' % (len(train_loader), len(val_loader)))
        logs = defaultdict(def_value, OrderedDict())

#Try to see if this can be fixed
        # best_fid, best_div, best_top1, best_top2, best_top3, best_matching, writer = evaluation_mask_transformer(
        #     self.opt.save_root, eval_val_loader, self.t2m_transformer, self.vq_model, self.logger, epoch,
        #     best_fid=100, best_div=100,
        #     best_top1=0, best_top2=0, best_top3=0,
        #     best_matching=100, eval_wrapper=eval_wrapper,
        #     plot_func=plot_eval, save_ckpt=False, save_anim=False
        # )
        best_acc = 0.

        while epoch < self.opt.max_epoch:
            self.t2m_transformer.train()
            self.vq_model.eval()
            self.transformer_decoder.train()
            self.audio_feature_map.train()
            self.feat_map.train()

            for i, batch in enumerate(train_loader):
                #breakpoint()
                it += 1
                # if it < self.opt.warm_up_iter:
                #     self.update_lr_warm_up(it, self.opt.warm_up_iter, self.opt.lr)

                loss, acc = self.update(batch_data=batch)
                logs['loss'] += loss
                logs['acc'] += acc
                logs['lr'] += self.opt_t2m_transformer.param_groups[0]['lr']

                if it % self.opt.log_every == 0:
                    mean_loss = OrderedDict()
                    # self.logger.add_scalar('val_loss', val_loss, it)
                    # self.l
                    for tag, value in logs.items():
                        self.logger.add_scalar('Train/%s'%tag, value / self.opt.log_every, it)
                        mean_loss[tag] = value / self.opt.log_every
                    logs = defaultdict(def_value, OrderedDict())
                    print_current_loss(start_time, it, total_iters, mean_loss, epoch=epoch, inner_iter=i)

                if it % self.opt.save_latest == 0:
                    self.save(pjoin(self.opt.model_dir, 'latest_halfcausal_whisper_256.tar'), epoch, it)

            self.save(pjoin(self.opt.model_dir, 'latest_halfcausal_whisper_256'), epoch, it)
            epoch += 1

            #Skip validation
            continue

            print('Validation time:')
            self.vq_model.eval()
            self.t2m_transformer.eval()

            val_loss = []
            val_acc = []
            with torch.no_grad():
                for i, batch_data in enumerate(val_loader):
                    loss, acc = self.forward(batch_data)
                    val_loss.append(loss.item())
                    val_acc.append(acc)

            print(f"Validation loss:{np.mean(val_loss):.3f}, accuracy:{np.mean(val_acc):.3f}")

            self.logger.add_scalar('Val/loss', np.mean(val_loss), epoch)
            self.logger.add_scalar('Val/acc', np.mean(val_acc), epoch)

            if np.mean(val_acc) > best_acc:
                print(f"Improved accuracy from {best_acc:.02f} to {np.mean(val_acc)}!!!")
                self.save(pjoin(self.opt.model_dir, 'net_best_acc.tar'), epoch, it)
                best_acc = np.mean(val_acc)

            # best_fid, best_div, best_top1, best_top2, best_top3, best_matching, writer = evaluation_mask_transformer(
            #     self.opt.save_root, eval_val_loader, self.t2m_transformer, self.vq_model, self.logger, epoch, best_fid=best_fid,
            #     best_div=best_div, best_top1=best_top1, best_top2=best_top2, best_top3=best_top3,
            #     best_matching=best_matching, eval_wrapper=eval_wrapper,
            #     plot_func=plot_eval, save_ckpt=True, save_anim=(epoch%self.opt.eval_every_e==0)
            # )