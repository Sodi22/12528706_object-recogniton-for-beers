# References and where they are used

The numbering is the same as in the README. [1]–[3] come from the Assignment 1 proposal, [4]–[11] were added for the implementation.

1. Z.-Q. Zhao, P. Zheng, S.-T. Xu, and X. Wu, "Object detection with deep learning: A review," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 30, no. 11, pp. 3212–3232, Nov. 2019, doi: 10.1109/TNNLS.2018.2876865.
2. P. Tsirtsakis, G. Zacharis, G. S. Maraslidis, and G. F. Fragulis, "Deep learning for object recognition: A comprehensive review of models and algorithms," *Int. J. Cogn. Comput. Eng.*, vol. 6, pp. 298–312, 2025, doi: 10.1016/j.ijcce.2025.01.004.
3. P. Hohlfeld, T. Ostermeier, and D. Brandl, "Classification of beer bottles using object detection and transfer learning," arXiv:2201.03791 [cs.CV], Jan. 2022. [Online]. Available: https://arxiv.org/abs/2201.03791
4. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.
5. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2009, pp. 248–255.
6. A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2012, pp. 1097–1105.
7. C. Szegedy, W. Liu, Y. Jia, P. Sermanet, S. Reed, D. Anguelov, D. Erhan, V. Vanhoucke, and A. Rabinovich, "Going deeper with convolutions," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 1–9.
8. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 2818–2826.
9. Z. Zhong, L. Zheng, G. Kang, S. Li, and Y. Yang, "Random erasing data augmentation," in *Proc. AAAI Conf. Artif. Intell.*, vol. 34, no. 7, 2020, pp. 13001–13008.
10. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.
11. TorchVision maintainers and contributors, "TorchVision: PyTorch's computer vision library," 2016. [Online]. Available: https://github.com/pytorch/vision

The project structure is based on the Lightning-Hydra-Template (https://github.com/ashleve/lightning-hydra-template), see the README acknowledgement.

## Where each reference is used

| Ref. | Used for | Where in the code |
|---|---|---|
| [1], [2] | Background: deep learning for object recognition | Assignment 1 proposal |
| [3] | Closest related work (beer bottles, transfer learning) | Assignment 1 proposal |
| [4] | ResNet-50 architecture | `src/models/beer_module.py` (`build_resnet50`) |
| [5] | ImageNet pretraining, ImageNet mean/std normalisation | `build_resnet50`, `IMAGENET_MEAN` / `IMAGENET_STD` in `src/data/beer_datamodule.py` |
| [6] | Horizontal flip (baseline) and colour augmentation (`ColorJitter`, improved) | `build_transforms("baseline")`, `build_transforms("improved")` |
| [7] | Random resized crop (baseline augmentation) | `build_transforms("baseline")` |
| [8] | Label smoothing 0.1 | `configs/experiment/beer_improved.yaml` |
| [9] | `RandomErasing` | `build_transforms("improved")` |
| [10] | AdamW optimizer | `configs/model/resnet50.yaml` |
| [11] | Pretrained weights, transforms, ImageNet mean/std values | `src/data/beer_datamodule.py`, `src/models/beer_module.py` |

## Own choices (not from a reference)

- `RandomResizedCrop(scale=(0.6, 1.0))` instead of the default `(0.08, 1.0)`: smaller crops often cut the can, bottle or glass out of the image.
- `ColorJitter(hue=0.02)`, much smaller than brightness/contrast/saturation (0.3): the beer colour is an important cue, especially for `beer_glass` vs. other amber drinks.
- `RandomRotation(15)`: a phone held at an angle, larger angles are unrealistic.
- `RandomErasing(p=0.25)` instead of the default 0.5: milder, because the dataset is small.
- Near-duplicate threshold 8 (mean pixel difference on 32×32 greyscale images), chosen by looking at image pairs.
