
#python train_2.py --name mtrans_name --gpu_id 0 --dataset_name t2m --batch_size 32 --vq_name rvq_name #--checkpoints_dir "./checkpoints"
#CUDA_VISIBLE_DEVICES=0,2 python train_4.py --name mtrans_name --gpu_id 0,1 --dataset_name t2m --batch_size 1 --vq_name rvq_name
#CUDA_VISIBLE_DEVICES=7 python train_audio.py --name mtrans_name --gpu_id 0 --dataset_name t2m --batch_size 3 --vq_name rvq_name
CUDA_VISIBLE_DEVICES=7 python train_beat2.py --batch_size 4
#CUDA_VISIBLE_DEVICES=5 python train_2.py --name mtrans_name --gpu_id 0 --dataset_name t2m --batch_size 32 --vq_name rvq_name #--checkpoints_dir "./checkpoints"