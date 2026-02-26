# Code submission for Revisiting Tree-Sliced Wasserstein Distance Through the Lens of the Fermat–Weber Problem
## Topic modeling

Requirements:
- python 3.10
- pytorch 2.8.0 with cuda 12.6
- other requirements are in requirements.txt and requirements_dev.txt

To training with BBC dataset
```
python train.py --datasets BBC  --seeds 12 --beta 5.5 --batch_size 256 --dist dirichlet --dropout 0.05 --loss_type rptsw --num_projections 8000 --n_trees 100 --epochs 100
```
