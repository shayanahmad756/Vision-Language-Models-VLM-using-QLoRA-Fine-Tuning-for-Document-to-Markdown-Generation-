# 📄 Document Image → Markdown Generator

### AI-Powered Document Understanding with Qwen2-VL and QLoRA

> **Convert document images into clean, structured Markdown using a fine-tuned vision-language model.**

This project fine-tunes **Qwen2-VL-2B-Instruct** using **QLoRA** to transform document images into structured Markdown while preserving important document elements such as **headings, paragraphs, lists, tables, equations, and code blocks**.

The project uses the **Nougat training dataset** and provides a complete pipeline covering dataset preparation, model fine-tuning, evaluation, unseen-document testing, zero-shot comparison, and an interactive **Gradio** application.

---

## ✨ Features

* 🖼️ **Document Image Understanding**

  * Processes document images directly as visual input.
  * Converts visual document content into structured Markdown.

* 🤖 **Qwen2-VL-2B-Instruct**

  * Uses a vision-language model capable of understanding both images and text.

* ⚡ **QLoRA Fine-Tuning**

  * Combines 4-bit NF4 quantization with Low-Rank Adaptation.
  * Enables efficient fine-tuning with significantly reduced GPU memory requirements.

* 📝 **Structured Markdown Generation**

  * Designed to preserve:

    * Headings
    * Paragraphs
    * Lists
    * Tables
    * Mathematical equations
    * Code blocks

* 📊 **Dataset Exploration**

  * Inspects image–Markdown pairs.
  * Calculates dataset statistics.
  * Filters invalid or corrupted images.
  * Creates training/validation splits.

* 🔬 **Multiple Evaluation Scenarios**

  * Validation-set testing
  * Training-set testing
  * Unseen document testing
  * Zero-shot vs. fine-tuned comparison

* 🌐 **Interactive Gradio Demo**

  * Upload a document image.
  * Generate Markdown with one click.
  * View the generated Markdown directly in the interface.

---

## 🧠 Project Overview

Traditional OCR systems generally focus on extracting text from images. However, extracting the text alone is not enough when working with academic papers, technical documents, reports, and other structured documents.

For example, a document may contain:

```text
Title
  ↓
Heading
  ↓
Paragraph
  ↓
List
  ↓
Equation
  ↓
Table
  ↓
Code Block
```

The goal of this project is to go beyond plain text extraction and generate a **structured Markdown representation** of the original document.

### Input

```text
📷 Document Image
```

### Model

```text
Qwen2-VL-2B-Instruct
        │
        ▼
   4-bit Quantization
        │
        ▼
      QLoRA
        │
        ▼
 Fine-Tuned Vision-Language Model
```

### Output

```markdown
# Document Title

## Introduction

This is the extracted document content.

- First item
- Second item

$$
Attention(Q,K,V) =
softmax(QK^T / \sqrt{d_k})V
$$
```

---

# 🏗️ Architecture

The overall pipeline consists of several stages:

```text
                    ┌─────────────────────┐
                    │   Document Image    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Qwen2-VL         │
                    │   Vision Encoder    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Language Model    │
                    │   Qwen2-VL-2B       │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │       QLoRA         │
                    │  Trainable Adapters │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Markdown Generation │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Structured Markdown │
                    └─────────────────────┘
```

---

# 📚 Dataset

The project uses the **Nougat Training Dataset Example**.

The notebook supports multiple dataset layouts and attempts to automatically identify the available format.

Supported formats include:

* `.parquet`
* `.jsonl`
* `.csv`
* Image + Markdown/Text file pairs

The dataset is expected to contain two primary components:

| Component   | Description                            |
| ----------- | -------------------------------------- |
| 🖼️ Image   | Document page/image                    |
| 📝 Markdown | Ground-truth structured representation |

The notebook also validates the images and removes corrupted or inaccessible samples before training.

---

# 🔍 Dataset Exploration

Before training, the notebook performs dataset analysis including:

* Number of samples
* Markdown length statistics
* Minimum Markdown length
* Maximum Markdown length
* Average Markdown length
* Image validation
* Visualization of image–Markdown pairs

Example workflow:

```text
Raw Dataset
     │
     ▼
Locate Dataset Files
     │
     ▼
Load Image + Text Pairs
     │
     ▼
Validate Images
     │
     ▼
Remove Invalid Samples
     │
     ▼
Explore Dataset
     │
     ▼
Train / Validation Split
```

The dataset is divided using an **80/20 train-validation split** with a fixed random seed of `42`.

---

# 🤖 Model

The base model used in this project is:

```text
Qwen/Qwen2-VL-2B-Instruct
```

Qwen2-VL is used because the task requires understanding **visual document content together with natural-language generation**.

Instead of treating the task as traditional OCR, the model receives the document image along with an instruction asking it to produce structured Markdown.

The instruction used in the project is conceptually:

```text
Convert this document image into well-structured Markdown format.

Preserve all headings, paragraphs, lists, tables,
equations, and code blocks.
```

---

# ⚡ Efficient Fine-Tuning with QLoRA

Fine-tuning a large vision-language model directly can require substantial GPU memory.

This project therefore uses **QLoRA**.

QLoRA combines:

1. **4-bit quantization**
2. **LoRA adapters**
3. **Parameter-efficient fine-tuning**

The base model is loaded using:

```text
4-bit NF4 quantization
```

with double quantization enabled.

The original model weights are prepared for k-bit training, after which LoRA adapters are attached to selected projection layers.

### LoRA Configuration

The project uses:

```text
Rank (r):       16
Alpha:          32
Dropout:        0.05
Bias:           none
Task:           CAUSAL_LM
```

LoRA adapters target the following modules:

```text
q_proj
k_proj
v_proj
o_proj

gate_proj
up_proj
down_proj
```

This allows the project to adapt the model without updating the complete set of original model parameters.

---

# 🧪 Training Pipeline

The training pipeline can be summarized as:

```text
Dataset
   │
   ▼
Image + Markdown
   │
   ▼
ChatML Formatting
   │
   ▼
Qwen2-VL Processor
   │
   ▼
4-bit Quantized Model
   │
   ▼
QLoRA Adapters
   │
   ▼
Fine-Tuning
   │
   ▼
Fine-Tuned Qwen2-VL
```

Each training example contains:

* A document image
* A text instruction
* The corresponding Markdown target

This creates an image-to-text generation task where the target output is the structured Markdown representation.

---

# 📊 Evaluation

The project evaluates the model in several ways.

## 1. Validation Samples

The fine-tuned model is tested on samples from the validation set.

The notebook compares:

```text
Document Image
      │
      ├──────────────► Ground Truth Markdown
      │
      └──────────────► Generated Markdown
```

Visual comparisons are generated for multiple validation samples.

---

## 2. Training Samples

The model is also tested on several images from the training set.

This provides an additional view of how well the fine-tuned model reproduces examples it has encountered during training.

---

## 3. Unseen Documents

One of the most important tests is performed using **three artificially generated document images that are not part of the training dataset**.

These examples cover topics such as:

* Neural Networks
* Attention Mechanisms
* QLoRA

The model receives only the generated document image and must reconstruct its content as Markdown.

This provides a simple test of the model's ability to generalize beyond the dataset samples.

---

# 🆚 Zero-Shot vs Fine-Tuned

The project also includes a comparison between:

```text
Ground Truth
     │
     ├──────────────► Base Qwen2-VL
     │                  (Zero-Shot)
     │
     └──────────────► Fine-Tuned Qwen2-VL
                        (QLoRA)
```

The same document image is passed through:

### Base Model

The original Qwen2-VL model without project-specific fine-tuning.

### Fine-Tuned Model

The Qwen2-VL model adapted using the project's QLoRA training process.

This comparison helps demonstrate the effect of task-specific fine-tuning.

---

# 🌐 Interactive Gradio Application

The project includes a simple web interface built with **Gradio**.

The interface allows users to:

1. Upload a document image.
2. Click **Generate Markdown**.
3. Receive the generated Markdown.
4. View the Markdown output.

Conceptually:

```text
┌──────────────────────────────────────────┐
│       📄 Document → Markdown             │
├────────────────────┬─────────────────────┤
│                    │                     │
│  Upload Document   │  Generated Markdown │
│      Image         │                     │
│                    │                     │
│  [Generate]        │  # Heading          │
│                    │  Paragraph...       │
│                    │  - List item        │
│                    │                     │
└────────────────────┴─────────────────────┘
```

The application is defined directly in the notebook and can be launched after the model has been loaded.

---

# 🛠️ Technologies Used

| Technology                | Purpose                            |
| ------------------------- | ---------------------------------- |
| **Python**                | Core programming language          |
| **PyTorch**               | Deep learning framework            |
| **Transformers**          | Model and processor implementation |
| **Qwen2-VL**              | Vision-language foundation model   |
| **PEFT**                  | Parameter-efficient fine-tuning    |
| **QLoRA**                 | Memory-efficient model adaptation  |
| **BitsAndBytes**          | 4-bit quantization                 |
| **Hugging Face Datasets** | Dataset loading and processing     |
| **Qwen-VL Utils**         | Vision input processing            |
| **PIL**                   | Image processing                   |
| **NumPy**                 | Numerical operations               |
| **Matplotlib**            | Visualization                      |
| **Gradio**                | Interactive demo interface         |

---

# 📦 Installation

Install the required Python packages:

```bash
pip install transformers peft accelerate bitsandbytes datasets qwen-vl-utils gradio
```

For the CUDA 11.8 PyTorch environment used in the notebook:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

> **Note:** The notebook is designed around a GPU environment and uses CUDA-enabled PyTorch together with 4-bit quantization.

---

# 🚀 Running the Project

The main implementation is provided as a Jupyter Notebook:

```text
ai-ass05-22f-3816.ipynb
```

Run the notebook sequentially.

### Step 1 — Install Dependencies

Install the required packages.

### Step 2 — Check GPU

The notebook checks:

```text
PyTorch version
CUDA availability
GPU count
GPU device name
```

### Step 3 — Load Dataset

Add the required Nougat dataset to the environment and allow the notebook to automatically locate and load it.

### Step 4 — Explore Dataset

Inspect image/Markdown pairs and generate dataset statistics.

### Step 5 — Split Dataset

The dataset is split into:

```text
80% Training
20% Validation
```

### Step 6 — Load Qwen2-VL

The base model is loaded using 4-bit quantization.

### Step 7 — Attach LoRA

QLoRA adapters are added to the selected model modules.

### Step 8 — Fine-Tune

Train the model using the prepared image-to-Markdown examples.

### Step 9 — Evaluate

Evaluate using:

* Validation images
* Training images
* Unseen document images

### Step 10 — Compare

Compare:

```text
Ground Truth
vs.
Zero-Shot Model
vs.
Fine-Tuned Model
```

### Step 11 — Launch Demo

Launch the Gradio interface and upload your own document images.

---

# 📁 Generated Outputs

During execution, the notebook generates visualization files such as:

```text
dataset_exploration.png
dataset_split.png

validation_sample_*.png
training_sample_*.png

unseen_doc_*.png
unseen_result_*.png

zero_shot_vs_finetuned.png
```

These visualizations make it easier to inspect model behavior and compare generated Markdown with the expected output.

---

# 💡 Why This Project?

Documents contain much more than plain text.

A useful document understanding system should recognize not only **what the words say**, but also **how the information is organized**.

For example:

```text
PDF / Image
     │
     ▼
Visual Understanding
     │
     ▼
Semantic Structure
     │
     ▼
Markdown Representation
```

Markdown provides a lightweight and portable representation that can be used for:

* Documentation
* Knowledge bases
* Search systems
* RAG pipelines
* Dataset creation
* Technical documentation
* Digital document processing

This project explores how a modern vision-language model can learn this transformation through parameter-efficient fine-tuning.

---

# 🎯 Key Learning Outcomes

Through this project, the following concepts are demonstrated:

* Vision-language model usage
* Multimodal prompt construction
* Document image understanding
* Dataset preparation and validation
* Hugging Face dataset processing
* 4-bit model quantization
* LoRA / QLoRA fine-tuning
* Parameter-efficient training
* Model evaluation
* Zero-shot vs fine-tuned comparison
* Generalization testing
* Gradio application development

---

# 🔮 Future Improvements

Possible extensions include:

* 📑 Support for multi-page documents
* 📊 Dedicated table reconstruction evaluation
* ➗ More robust mathematical equation extraction
* 🔤 OCR accuracy benchmarking
* 📈 Automated Markdown quality metrics
* 🧪 Larger and more diverse document datasets
* 🚀 Faster inference optimization
* 💾 Export generated Markdown directly to files
* 🌍 Support for multilingual documents
* 🔗 Integration with RAG and document-search pipelines
* 🖥️ Deployment as a standalone web application

---

# ⚠️ Limitations

The current project is primarily demonstrated through the provided notebook workflow.

The evaluation focuses on visual inspection of generated Markdown rather than a comprehensive set of automated document-structure metrics.

Performance can also vary depending on:

* Document layout
* Image quality
* Font size
* Tables
* Mathematical notation
* Complex formatting
* Content outside the training distribution

The unseen-document examples provide a useful qualitative generalization test, but they should not be interpreted as a comprehensive benchmark.

---

# 📌 Project Highlights

```text
┌──────────────────────────────────────────────┐
│              DOCUMENT AI PIPELINE             │
├──────────────────────────────────────────────┤
│                                              │
│  📷 Document Image                           │
│          ↓                                   │
│  🤖 Qwen2-VL-2B-Instruct                     │
│          ↓                                   │
│  ⚡ 4-bit Quantization                        │
│          ↓                                   │
│  🔧 QLoRA Fine-Tuning                         │
│          ↓                                   │
│  📝 Structured Markdown                       │
│          ↓                                   │
│  🌐 Gradio Demo                               │
│                                              │
└──────────────────────────────────────────────┘
```

---

# 👨‍💻 Project

**AI-Powered Document-to-Markdown Converter**

**Core Model:** Qwen2-VL-2B-Instruct
**Fine-Tuning:** QLoRA
**Dataset:** Nougat Training Dataset Example
**Interface:** Gradio
**Framework:** PyTorch + Hugging Face Transformers

---

## ⭐ Final Note

This project demonstrates how **multimodal AI + parameter-efficient fine-tuning** can be used to transform unstructured document images into machine-readable, structured Markdown.

The combination of **Qwen2-VL**, **4-bit quantization**, and **QLoRA** provides a practical approach for adapting a vision-language model to specialized document-understanding tasks without requiring full-model fine-tuning.

If you find this project useful, consider giving it a ⭐ on GitHub.
