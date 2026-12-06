# TinyViT-21M supervised contrastive fracture classification

This repository fine-tunes a pretrained TinyViT-21M on SEM fracture images and tests whether the resulting embeddings can classify an unseen image from 1, 2, or 5 labelled references per class.

The classes are brittle, mixed, and ductile. Mixed is not assumed to form one compact cluster.

## Checkpoint

Training starts from:

`checkpoints/tinyvit_21m_best.pth`

That file is a timm `tiny_vit_21m_224.in1k` checkpoint. Its `model_state_dict` still contains a 3-class classifier, `head.fc` with shape `[3, 576]`. The loader builds TinyViT with `num_classes=0`, which removes that classifier, and loads every remaining backbone tensor, including `head.norm`. The image representation is the 576-dimensional pre-logit vector. A new projection MLP is created on top of it and is not taken from this file.

The original `.pth` is opened read-only. Training writes `outputs/checkpoints/best.pt` and `outputs/checkpoints/last.pt` instead.

Change `model.checkpoint_path` in `configs/default.yaml` if the weights move. The replacement file must use the same timm key names.

## Dataset

Place images directly inside:

```text
images/
    brittle/
    mixed/
    ductile/
```

Supported files are png, jpg, jpeg, tif, tiff, bmp, and webp. Files in nested folders, including `images/mixed/augmented/`, are ignored. Nothing in those folders is deleted or edited.

Balancing starts from the smallest real class count. With 822 brittle, 143 mixed, and 996 ductile images directly in the class folders, validation and test stay at that real balanced split. When `data.augment_mixed` is true, the remaining real brittle and ductile images are added to training, and morphology-preserving copies of the mixed training images are written to `images/mixed/augmented/` until the three training classes have the same count. Original files are not edited. Augmentations are not created for validation or test images, and those splits stay real.

The balanced pool is then split 70% / 15% / 15%, stratified by class, with `data.split_seed`. No image is placed in more than one split. The trainer reads only the train and validation rows. Set `data.group_regex` when specimen metadata is available; images that share a group stay in one split. The pattern should expose the group as the named group `group` or as the first capture.

Manifests are written to `outputs/manifests/`.

## Environment

```text
pip install -r requirements.txt
```

CPU training works. CUDA is used when `device: auto` and a GPU is visible. Mixed precision is enabled only on CUDA.

## Notebook

Open `notebooks/contrastive_experiment.ipynb` and run it from the top. The notebook only calls the library. The default config already points at the TinyViT checkpoint above.

A one-step sanity check, which is not a full training run:

```text
python scripts/smoke_test.py
```

## Contrastive training

Each training image is drawn as two morphology-preserving views: flips, a rotation of up to 15 degrees, a crop that keeps at least 80% of the image, mild brightness and contrast changes, and mild Gaussian noise. Validation and test images use a deterministic resize and centre crop. All three use 224 input and ImageNet normalisation.

Batches contain 16 images from each class (batch size 48). The two views are encoded by TinyViT and the projection head. Supervised contrastive loss pulls embeddings with the same label together, including the two views of one image, and pushes different labels apart. Projection vectors are L2-normalised. The loss subtracts the maximum logit before the exponential.

The backbone and the projection head have separate AdamW learning rates. The backbone can be frozen with `model.freeze_backbone`. The default objective is supervised contrastive loss only. A later combined loss can be added as `L_CE + lambda * L_SupCon`; that combination is not the current experiment, and there is no classification head in the training loop.

The best checkpoint is the lowest validation contrastive loss. Early stopping uses `training.early_stopping_patience`.

## Embedding and few-shot evaluation

Evaluation compares three spaces on the same test images:

- the original TinyViT backbone
- the fine-tuned backbone
- the fine-tuned projection

The original file has no contrastive projection, so a randomly initialised projection is not reported as a result. Metrics are silhouette score, intra-class cosine distance, inter-class cosine distance, class-wise spread, and nearest-neighbour accuracy. Neighbours for a test image come from the training embeddings. The scatter plot uses UMAP when `umap-learn` is installed, and t-SNE otherwise. Set `evaluation.tsne: true` and `evaluation.umap: false` to force t-SNE.

Few-shot episodes draw 1, 2, or 5 support images per class from the training split, average their normalised embeddings into a class prototype, and assign every test image to the prototype with the highest cosine similarity. The same episodes are reused for all three embedding spaces. Test images are never used as support. The report gives mean and standard deviation of accuracy and macro F1, per-class precision and recall, and a confusion matrix summed over episodes.

## Unseen images

`FracturePredictor` loads a contrastive checkpoint, embeds the reference images, and compares one new image with the three prototypes. Choose `embedding_type="backbone"` or `embedding_type="projection"`. One, two, or five references per class are the same call with longer lists.

The printed numbers are cosine similarities, not probabilities. The confidence indicator is based on the gap between the best and second-best similarity: high at or above 0.15, medium from 0.05 up to 0.15, and low below 0.05. Distance to the closest prototype is `1 - cosine`.

Rejection is optional. `calibrate_on_validation` sets the threshold to a percentile of the maximum similarity among validation images that were already correctly classified. A query whose best similarity is below that threshold is returned as `Unknown` with confidence `rejected`.

## Tests

```text
pytest
```

The model test loads the supplied TinyViT checkpoint, checks that the backbone width is 576, and checks that a saved training checkpoint reloads. It does not modify the original `.pth`.
