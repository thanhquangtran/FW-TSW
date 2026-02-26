export CUDA_VISIBLE_DEVICES=3

python GradientFlow.py --num_iter 2500 --L 100 --n_lines 4 --lr_sw 0.001 --lr_tsw_sl 0.001 --delta 0.5 --p 2 \
--dataset_name "25gaussians" --std 0.001 --num_seeds 5

python GradientFlow.py --num_iter 2500 --L 100 --n_lines 4 --lr_sw 0.005 --lr_tsw_sl 0.005 --delta 0.5 --p 2 \
--dataset_name "25gaussians" --std 0.001 --num_seeds 5

python GradientFlow.py --num_iter 2500 --L 100 --n_lines 4 --lr_sw 0.01 --lr_tsw_sl 0.01 --delta 0.5 --p 2 \
--dataset_name "25gaussians" --std 0.001 --num_seeds 5

python GradientFlow.py --num_iter 2500 --L 100 --n_lines 4 --lr_sw 0.05 --lr_tsw_sl 0.05 --delta 0.5 --p 2 \
--dataset_name "25gaussians" --std 0.001 --num_seeds 5

python GradientFlow.py --num_iter 2500 --L 100 --n_lines 4 --lr_sw 0.1 --lr_tsw_sl 0.1 --delta 0.5 --p 2 \
--dataset_name "25gaussians" --std 0.001 --num_seeds 5
