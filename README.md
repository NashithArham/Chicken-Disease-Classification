# Chicken disease classification

Which disease does a chicken have, judging by a photo of its droppings? This project fine-tunes a
ResNet-18 in PyTorch to tell four classes apart: coccidiosis, salmonella, Newcastle disease and healthy.

**[Try it in your browser](https://chicken-disease-classification-pzevsesicgjmkkkkeql5vp.streamlit.app/)**

It extends [Krish Naik's tutorial](https://github.com/krishnaik06/Chicken-Disease-Classification-Projects),
which trains a frozen VGG16 on about 390 photos in two classes.

## Results

![Macro F1: tutorial model after one epoch 0.53, trained longer 0.78, ResNet-18 0.97](reports/model_comparison.png)

| Model | Accuracy | Macro F1 | F1 Newcastle disease |
|---|---|---|---|
| Tutorial model, 1 epoch as in the tutorial | 0.70 | 0.53 | 0.00 |
| Tutorial model, best of 15 epochs | 0.84 | 0.78 | 0.54 |
| **ResNet-18, fine-tuned** | **0.97** | **0.97** | **0.96** |

All three models use the same split. The 1,155 test photos played no part in training or in choosing the
best epoch.

![Confusion matrix of the ResNet-18 on 1,155 test photos](reports/confusion_matrix.png)

The most common mistake is a healthy bird classified as having salmonella (10 of 355). For screening,
that's the safer direction, but 6 of 367 salmonella cases are also called healthy.

## What's different from the tutorial

| | Tutorial | This project |
|---|---|---|
| Classes | 2 | 4 |
| Photos | about 390 | 7,695 after cleaning |
| Model | Frozen VGG16 with a new last layer (Keras) | ResNet-18, all layers fine-tuned (PyTorch) |
| Copies of the same photo | not checked | removed before splitting |
| Evaluation | on 30% of the photos, some of which were also used for training | on a separate test set, with 95% intervals |

**The data needed cleaning first.** The 8,067 public photos contain exact copies and copies that were saved
again. [`src/data.py`](src/data.py) finds both kinds by comparing file and image hashes:

- 334 surplus copies were removed, so that no photo is in both the training and the test set.
- 38 photos were dropped because the same picture appears under two different diagnoses.

**Rare classes count more in training.** Only 560 photos show Newcastle disease. Without extra weight, a
model can score well while ignoring it. The tutorial's setup shows this: after one epoch it never
predicts that class.

## Limits

- **Lab-confirmed photos are harder.** The model gets 99% of the farm-labelled test photos right, but only
  88% of the 180 whose diagnosis was confirmed by a PCR test. Those labels are the more reliable ones, so 97%
  is probably too optimistic for real use.
- **One region, one source.** All photos come from farms in Tanzania. Other breeds, feed or cameras may
  give different results.
- **One training run.** The intervals cover the choice of test photos, not the randomness of training.
- **The comparison isn't perfectly even.** The tutorial's model was trained without augmented photos here.
- This is a learning project and not a veterinary tool.

## Run it yourself

Try the trained model on your own computer:

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

To repeat the training, download the photos from Zenodo
([farm-labelled](https://zenodo.org/records/4628934), [lab-labelled](https://zenodo.org/records/5801834)) and put
all `.jpg` files into `data/images/`. Then:

```bash
python src/data.py       # clean and split
python src/train.py      # about 30 minutes on 2 CPU cores
python src/evaluate.py   # scores and figures
pytest                   # tests
```

`src/baseline.py` repeats the tutorial's model. It needs the
[Keras VGG16 weights](https://github.com/fchollet/deep-learning-models/releases/download/v0.1/vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5).

## Credits

- **Starting point:** the tutorial by Krish Naik and Bappy Ahmed (MIT licence). Its original pipeline is in
  [`tutorial/`](tutorial). Everything in `src/` is new code.
- **Data:** D. Machuve, E. Nwankwo, E. Lyimo, E. Maguo and C. Munisi,
  *Machine Learning Dataset for Poultry Diseases Diagnostics* (CC BY 4.0), described in
  [Poultry diseases diagnostics models using deep learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC9376463/), 2022.
- **Example photos:** the four photos in [`examples/`](examples) come unchanged from that dataset.
- **Pretrained weights:** ResNet-18 from [timm](https://github.com/huggingface/pytorch-image-models).
- The code was written with the help of Claude, an AI assistant.
