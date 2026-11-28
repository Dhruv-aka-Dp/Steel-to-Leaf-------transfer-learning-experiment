# Public Post Draft

> Draft only: do not publish this post or repository link until the README
> correction is reviewed and the upload's GitHub author attribution and remote
> history are verified under the project owner's account. Review image and
> dataset rights before attaching any source-image examples.
>
> Use the [all-in-one portfolio posting kit](portfolio_posting_kit.md) for
> verified results, figures, interpretation guidance, and the final checklist.

## LinkedIn

I’ve been building **STEEL → LEAF**, a computer-vision portfolio project
exploring a cross-domain transfer-learning question:

**Can a ResNet18 pretrained on steel-surface defects help classify plant
diseases?**

I compared four pathways on all 38 PlantVillage classes: random
initialization, ImageNet initialization, and each initialization followed by
NEU-CLS steel pretraining. I also ran few-shot comparisons, frozen-feature
and partial fine-tuning experiments, Grad-CAM/SHAP/LIME case studies,
layer-wise CKA analysis, and a small audited PlantDoc external evaluation.

The main result was more nuanced than “domain transfer works”: in my
single-seed run, ImageNet-only initialization had the highest PlantVillage
macro-F1. Steel pretraining improved the random-initialized comparison but
did not improve the ImageNet-initialized comparison. On the limited PlantDoc
candidate set, scores were much lower.

An important lesson came from the data audit: source-derived leaf groups
crossed partitions in the original PlantVillage split. That means these
results are exploratory and may be optimistic—not leakage-free estimates
or evidence of field performance. I documented the issue and deferred
retraining rather than presenting the numbers as definitive.

The project has been a practical exercise in controlled comparisons,
reproducibility, dataset auditing, and communicating limitations—not just
chasing a higher score.

Project repository: [STEEL → LEAF on GitHub](https://github.com/Dhruv-aka-Dp/Steel-to-Leaf-------transfer-learning-experiment)

#ComputerVision #TransferLearning #MachineLearning #ReproducibleResearch
