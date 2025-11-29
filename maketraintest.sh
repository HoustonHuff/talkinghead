input_directory=$1
#output_directory=$2
#epoch=400

prefix="0000"
preefix="0000"

folder_id=1

folder_name="$preefix$folder_id"

counter=0

#echo $folder_name/$folder_name >> pretrain.txt

for fff in /data/Talking_Head/GestureLSM/datasets/BEAT_SMPL/beat_v2.0.0/beat_english_v2.0.0/smplxflame_30/*; do
  basef=$(basename $fff)
  basef=${basef/'.npz'/''}
  num=$((1 + $RANDOM % 10))
  if [ $num == 1 ]; then 
    echo $basef >> test_beat.txt
  else
    echo $basef >> train_beat.txt
  fi
done
