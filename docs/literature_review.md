# Literature review: cross-domain transfer from steel defects to plant disease

## Purpose and scope

This short review places the STEEL → LEAF portfolio experiment in context. It
is a focused reading guide, not a systematic review. The project compares
random initialization, ImageNet initialization, and sequential steel-defect
pretraining before fine-tuning ResNet18 on all 38 PlantVillage classes. Its
results are exploratory: a later audit found fallback leaf-ID groups crossing
the original PlantVillage partitions, and the completed runs use one seed.

## Transfer learning and representation reuse

Transfer learning studies when knowledge learned for one task or domain can
help another. The distinction between source and target distributions matters:
successful reuse is an empirical question, not a consequence of using a
pretrained model. Pan and Yang provide a useful taxonomy of transfer learning,
domain adaptation, and related settings [1].

Yosinski et al. experimentally show that CNN features can be more or less
general depending on layer depth and task similarity. Early features often
transfer more readily, while higher-level features can become task-specific;
optimization and co-adaptation also affect transfer [2]. This motivates
comparing complete training pathways and layer-wise representations rather
than assuming that steel pretraining must help because both domains contain
images.

ResNet is the architecture family used here. The original residual-learning
paper provides the architectural background for the ResNet18 backbone [3].
The NEU surface-defect work describes the steel inspection setting and the
six common defect categories used in the source domain [4].

## Plant-disease datasets and domain shift

Hughes and Salathé introduced PlantVillage as an open repository of more than
50,000 curated plant-health images [5]. It offers broad class coverage and a
controlled image benchmark, but controlled images do not represent every
visual condition encountered outside the dataset.

Singh et al. introduced PlantDoc, a smaller collection of internet-sourced
plant images intended to represent less controlled conditions [6]. The
dataset difference makes PlantDoc relevant as a separate external evaluation,
but its size, label coverage, image provenance, and class mapping limit what
can be concluded from any subset. In this project, PlantDoc was not used for
training or model selection, and the audited evaluation contains only 114
images across 15 mapped labels.

The practical implication is that PlantVillage test performance and PlantDoc
performance answer different questions. Neither should be presented as a
field-ready diagnostic result. The current PlantVillage split also has a
documented source-group overlap issue; the associated scores are not
leakage-free estimates.

## Interpreting model behavior and representations

Grad-CAM uses gradients flowing into convolutional feature maps to produce a
coarse class-specific localization map [7]. LIME approximates a model locally
around an individual prediction using interpretable perturbations [8]. SHAP
frames feature attribution using Shapley values and a unified additive
attribution framework [9]. These techniques can help inspect model behavior,
but a plausible heat map is not proof that the explanation is faithful, that
the highlighted region caused the prediction, or that a feature originated
from steel pretraining.

Centered Kernel Alignment (CKA) compares representations using their
similarity structure and is useful for comparing layers across networks [10].
In this project, CKA is descriptive evidence about activation similarity on a
fixed input subset. It does not identify a human-interpretable feature or
establish causal transfer. Parameter cosine similarity likewise measures
weight alignment, not visual feature identity.

## How this literature informs this project

1. Treat steel-to-plant transfer as an empirical comparison against both
   random and ImageNet initialization, not as an assumed benefit.
2. Interpret differences across pathways alongside the adaptation protocol
   and layer-wise evidence; transfer can vary with layer and task distance.
3. Keep controlled PlantVillage results distinct from external PlantDoc
   evaluation, and state dataset-size and mapping limitations.
4. Describe Grad-CAM, SHAP, LIME, and CKA as complementary diagnostic views,
   not proof of steel-feature provenance or causal explanation.
5. Keep the existing results labeled exploratory because the original
   PlantVillage split has unresolved group overlap and the experiments use
   one seed.

## References

1. S. J. Pan and Q. Yang, “A Survey on Transfer Learning,” *IEEE Transactions
   on Knowledge and Data Engineering*, 22(10), 1345–1359, 2010.
   [doi:10.1109/TKDE.2009.191](https://doi.org/10.1109/TKDE.2009.191)
2. J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, “How transferable are
   features in deep neural networks?” *Advances in Neural Information
   Processing Systems 27*, 2014.
   [NeurIPS paper](https://papers.neurips.cc/paper/5347-how-transferable-are-features-in-deep-neural-networks)
3. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image
   Recognition,” *Proceedings of the IEEE Conference on Computer Vision and
   Pattern Recognition*, 2016, pp. 770–778.
   [CVF Open Access](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
4. K. Song and Y. Yan, “A noise robust method based on completed local binary
   patterns for hot-rolled steel strip surface defects,” *Applied Surface
   Science*, 285, 858–864, 2013.
   [doi:10.1016/j.apsusc.2013.09.002](https://doi.org/10.1016/j.apsusc.2013.09.002)
5. D. P. Hughes and M. Salathé, “An open access repository of images on plant
   health to enable the development of mobile disease diagnostics through
   machine learning and crowdsourcing,” 2015.
   [arXiv:1511.08060](https://arxiv.org/abs/1511.08060)
6. D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, and N. Batra, “PlantDoc:
   A Dataset for Visual Plant Disease Detection,” *Proceedings of the ACM
   India Joint International Conference on Data Science and Management of
   Data*, 2020.
   [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196)
7. R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks
   via Gradient-Based Localization,” *Proceedings of the IEEE International
   Conference on Computer Vision*, 2017, pp. 618–626.
   [CVF Open Access](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
8. M. T. Ribeiro, S. Singh, and C. Guestrin, “‘Why Should I Trust You?’:
   Explaining the Predictions of Any Classifier,” *Proceedings of the 22nd
   ACM SIGKDD International Conference on Knowledge Discovery and Data
   Mining*, 2016.
   [doi:10.1145/2939672.2939778](https://doi.org/10.1145/2939672.2939778)
9. S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model
   Predictions,” *Advances in Neural Information Processing Systems 30*,
   2017.
   [NeurIPS paper](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
10. S. Kornblith, M. Norouzi, H. Lee, and G. Hinton, “Similarity of Neural
    Network Representations Revisited,” *Proceedings of the 36th International
    Conference on Machine Learning*, PMLR 97, 3519–3529, 2019.
    [PMLR paper](https://proceedings.mlr.press/v97/kornblith19a.html)
