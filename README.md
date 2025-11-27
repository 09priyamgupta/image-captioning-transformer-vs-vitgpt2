# Image Captioning: Custom Transformer vs. ViT-GPT2  
### Deep Neural Networks – Assignment 1  
**Author:** Priyam Gupta  

---

## Overview
This repository contains my full implementation of an image captioning system built as part of my Deep Neural Networks course.

I developed and compared two models:

### **1. Custom Image Captioning Model**
- CNN Encoder (ResNet50)
- Transformer Decoder (3 layers)
- Trained from scratch on Flickr8k  
- Evaluated using BLEU-1 to BLEU-4  
- Includes beam search decoding and attention visualizations  

### **2. Pretrained ViT-GPT2 Model (HuggingFace)**
- Vision Transformer (ViT) encoder  
- GPT-2 decoder  
- Fine-tuned caption generation using beam search  
- Significantly higher BLEU scores due to massive pretraining  

---

## Repository Structure

```
assignment1_image_captioning/
│── AS1_Image_Captioning_25_26.ipynb    # Full assignment notebook
│── assignment1_flowchart.png            # Flowchart of model pipeline
│── assignment1_flowchart/               # Editable flowchart assets
│── data/                                # Flickr8k images + captions
│── checkpoints/                         # Saved best model weights
│── ref.py                                # Utility functions
│── README.md
```

---

## Evaluation Results

### **Custom Transformer BLEU Scores**
| BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|-------|--------|--------|--------|
| 0.2941 | 0.1618 | 0.0961 | 0.0558 |

### **ViT-GPT2 BLEU Scores**
| BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|-------|--------|--------|--------|
| 0.6193 | 0.4203 | 0.2721 | 0.1740 |

---

## Key Learnings

- Pretrained models like ViT-GPT2 heavily outperform models trained from scratch, especially on small datasets.
- Language modeling quality plays a huge role in caption fluency.
- Fine-tuning the image encoder could help improve the custom model.
- Possible improvements:  
  - Use CLIP-ViT instead of ResNet50  
  - Add pretrained text embeddings  
  - Use larger transformer decoder  
  - Train on MS-COCO instead of Flickr8k  

---

## How to Run the Notebook

1. Install dependencies  
2. Download Flickr8k dataset  
3. Run the provided Jupyter Notebook  
4. Train the custom model or use checkpoints  
5. Evaluate using BLEU and visualization tools  

---

## Acknowledgements
- Flickr8k Dataset  
- HuggingFace ViT-GPT2  
- PyTorch  
- NLTK BLEU implementation  

---
