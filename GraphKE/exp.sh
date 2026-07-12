#!/bin/bash

#for ft_mode in full partial lora; do
#    for ft_lr in 1e-4 1e-3 1e-2 1e-1; do
#        python main.py --gpu 1 --batch_size 32 --bs 1 --num_edits 100 --use_cache --method ft --ke_alg betaedit --edit_setting batch --edit_layers 3 4 --dataset PROTEINS --ft_mode $ft_mode --ft_lr $ft_lr --results_file "ft_mode_${ft_mode}_bs1"
#        echo "完成 ft_mode=${ft_mode}, ft_lr=${ft_lr}"
#    done
#done

#还有一个东西，那就是编辑3种module以及每一层，这个是一个大挑战啊。

#下面这个是那个down_proj层的。
#for l in "0 1" "1 2" "2 3" "3 4" "4 5" "5 6" "6 7" "7 8" "8 9"; do
#    echo "运行: 层: $l"
#    python main.py  --gpu 0 --batch_size 32 --bs 1  --num_edits 100 --use_cache --method ke --ke_alg betaedit --edit_setting batch  --ft_mode full --mu1 0.1 --mu2 0.1 --edit_layers $l --dataset TRIANGLES --results_file layers_selection
#    echo "完成"
#done
#下面这个是up_proj层的。
#for l in "0 1" "1 2" "2 3" "3 4" "4 5" "5 6" "6 7" "7 8" "8 9"; do
#    echo "运行: 层: $l"
#    python main.py  --gpu 0 --batch_size 32 --bs 1  --num_edits 100 --use_cache --method ke --ke_alg betaedit --edit_setting batch  --ft_mode full --edit_modules "layers.{}.gps_conv.conv.nn.up_proj"   --mu1 0.1 --mu2 0.1 --edit_layers $l --dataset TRIANGLES --results_file layers_selection_up_proj
#    echo "完成"
#done


#for ft_mode in full partial lora; do
#    for ft_lr in 1e-4 1e-3 1e-2 1e-1; do
#        python main.py --gpu 1 --batch_size 32 --bs 1 --num_edits 100 --use_cache --method ft --ke_alg betaedit --edit_setting batch --edit_layers 3 4 --dataset PROTEINS --ft_mode $ft_mode --ft_lr $ft_lr --results_file "ft_mode_${ft_mode}_bs1"
#        echo "完成 ft_mode=${ft_mode}, ft_lr=${ft_lr}"
#    done
#done

#for ft_mode in full partial lora; do
#    for ft_lr in 1e-4 1e-3 1e-2 1e-1; do
#        python main.py --gpu 1 --batch_size 32 --bs 1 --num_edits 100 --use_cache --method ft --ke_alg betaedit --edit_setting batch --edit_layers 7 8 --dataset TRIANGLES --ft_mode $ft_mode --ft_lr $ft_lr --results_file "ft_mode_${ft_mode}_bs1"
#        echo "完成 ft_mode=${ft_mode}, ft_lr=${ft_lr}"
#    done
#done
#

#for m in "layers.{}.gps_conv.conv.nn.down_proj" "layers.{}.gps_conv.mlp.3"; do
#  for l in "0 1" "1 2" "2 3" "3 4" "4 5" "5 6" "6 7" "7 8" "8 9"; do
#      echo "运行: 层: $l"
#      python main.py  --gpu 0 --batch_size 32 --bs 1  --num_edits 100 --method ke --ke_alg betaedit --edit_setting batch  --ft_mode full --edit_modules "$m"   --mu1 10 --mu2 0.1 --edit_layers $l --dataset TRIANGLES --results_file "$m"
#      echo "完成"
#  done
#done

for m in "layers.{}.gps_conv.attn.out_proj" "layers.{}.gps_conv.conv.nn.down_proj" "layers.{}.gps_conv.mlp.3"; do
  for l in "0 1" "1 2" "2 3" "3 4" "4 5" "5 6" "6 7" "7 8" "8 9"; do
      echo "运行: 层: $l"
      python main.py  --gpu 1 --batch_size 32 --bs 1  --num_edits 100 --method ke --ke_alg betaedit --edit_setting batch  --ft_mode full --edit_modules "$m"   --mu1 100 --mu2 1 --edit_layers $l --dataset PROTEINS --results_file "$m"
      echo "完成"
  done
done

#for ft_mode in full partial lora; do
#    for ft_lr in 1e-4 1e-3 1e-2 1e-1; do
#        python main.py --gpu 1 --batch_size 32 --bs 50 --num_edits 100 --use_cache --method ft --ke_alg betaedit --edit_setting batch --edit_layers 7 8 --dataset TRIANGLES --ft_mode $ft_mode --ft_lr $ft_lr --results_file "ft_mode_${ft_mode}_bs50"
#        echo "完成 ft_mode=${ft_mode}, ft_lr=${ft_lr}"
#    done
#done


#for l in 100 1000 1500 2000 3000 5000; do
#    python main.py --pretrain_path add_residual --lamb $l --method ke --dataset PROTEINS --gpu 0 --results_file "lamb_${l}"
#    echo "完成"
#done

#nohup sh  exp.sh > /dev/null 2>&1 &
#for m in "layers.{}.gps_conv.attn.out_proj" "layers.{}.gps_conv.conv.nn.down_proj" "layers.{}.gps_conv.conv.nn.up_proj"; do
