# Document Image to Markdown Generator

## Overview

This project focuses on converting document images into structured Markdown using a vision-language model. The project uses Qwen2-VL-2B-Instruct and fine-tunes it with QLoRA so that it can better understand document layouts and generate Markdown representations of their content.

The main objective is to preserve the structure of a document rather than simply extracting plain text. The generated Markdown is intended to retain elements such as headings, paragraphs, lists, tables, equations, and code blocks.

The project covers the complete workflow, starting from dataset exploration and preparation, followed by model fine-tuning, evaluation, comparison with the base model, and an interactive Gradio application for testing the trained model.

## Project Objectives

The main objectives of this project are:

* Convert document images into structured Markdown.
* Fine-tune Qwen2-VL-2B-Instruct for document-to-Markdown generation.
* Use QLoRA to make fine-tuning more memory efficient.
* Prepare and validate image and Markdown training data.
* Evaluate the model on validation and unseen document samples.
* Compare the fine-tuned model with the original zero-shot model.
* Provide an interactive interface for generating Markdown from document images.

## Model

The project uses:

**Qwen/Qwen2-VL-2B-Instruct**

Qwen2-VL is a vision-language model that can process visual information and generate text. It is suitable for this project because the input is a document image and the required output is a structured textual representation.

The model is prompted to convert the contents of a document image into well-structured Markdown while preserving the document's important formatting and structure.

## Dataset

The project uses the Nougat Training Dataset Example.

The dataset contains document images together with their corresponding Markdown representations. These image and Markdown pairs are used as the training examples for the model.

The notebook includes dataset exploration and validation before training. It checks the available data, examines image and Markdown samples, calculates basic dataset statistics, and removes invalid or corrupted images when necessary.

The dataset is divided into training and validation sets using an 80/20 split with a random seed of 42.

## Fine-Tuning

Instead of fine-tuning all parameters of the Qwen2-VL model, this project uses QLoRA for parameter-efficient fine-tuning.

QLoRA combines low-bit quantization with LoRA adapters. The base model is loaded using 4-bit NF4 quantization, which reduces GPU memory requirements during training.

The LoRA configuration used in the project includes:

* Rank: 16
* Alpha: 32
* Dropout: 0.05
* Bias: None
* Task type: Causal Language Modeling

LoRA adapters are applied to selected projection layers, including:

* q_proj
* k_proj
* v_proj
* o_proj
* gate_proj
* up_proj
* down_proj

This approach allows the model to be adapted to the document-to-Markdown task without updating the entire set of model parameters.

## Training Process

Each training example consists of a document image, an instruction, and the corresponding Markdown output.

The general training process is:

1. Load the dataset.
2. Validate the document images.
3. Explore image and Markdown pairs.
4. Split the dataset into training and validation sets.
5. Load Qwen2-VL-2B-Instruct using 4-bit quantization.
6. Prepare the model for low-bit training.
7. Add LoRA adapters.
8. Process the image and text inputs using the Qwen2-VL processor.
9. Fine-tune the model on the document-to-Markdown task.
10. Evaluate the resulting model.

## Evaluation

The project evaluates the fine-tuned model using several types of examples.

### Validation Samples

The model is tested on samples from the validation set. The generated Markdown is compared with the corresponding ground-truth Markdown to inspect how accurately the model reproduces the document structure and content.

### Training Samples

Some training samples are also used for evaluation. This provides a way to inspect how well the model reproduces examples from the data it was trained on.

### Unseen Documents

The project also tests the model on three artificially generated document images that are not part of the training dataset.

These documents cover topics including:

* Neural Networks
* Attention Mechanisms
* QLoRA

The purpose of this evaluation is to see how well the fine-tuned model can handle document formats and content that it has not directly encountered during training.

## Zero-Shot Comparison

The project compares the original Qwen2-VL model with the fine-tuned version.

The same document images are given to both models, and their generated Markdown is compared with the ground-truth output.

This comparison provides a simple way to observe the effect of task-specific QLoRA fine-tuning.

The comparison includes:

* Ground-truth Markdown
* Zero-shot output from the original model
* Output from the fine-tuned model

## Gradio Application

The project includes a Gradio-based interface for testing the trained model.

The application allows a user to upload a document image and generate its Markdown representation. The generated Markdown is then displayed directly in the interface.

This provides a simple way to test the model without manually running the inference code for every image.

## Technologies Used

* Python
* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* Qwen2-VL
* PEFT
* QLoRA
* BitsAndBytes
* Qwen-VL Utils
* PIL
* NumPy
* Matplotlib
* Gradio

## Installation

Install the required packages using:

```bash
pip install transformers peft accelerate bitsandbytes datasets qwen-vl-utils gradio
```

For a CUDA-enabled PyTorch environment, install the appropriate version of PyTorch for your system.

For example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

The exact PyTorch and CUDA versions may need to be adjusted depending on the available GPU and system configuration.

## Running the Project

The main implementation is provided in the Jupyter Notebook:

```text
ai-ass05-22f-3816.ipynb
```

Run the notebook cells in order.

The notebook performs the following steps:

1. Installs and imports the required libraries.
2. Checks the available GPU and CUDA environment.
3. Loads and explores the dataset.
4. Validates the document images.
5. Creates the training and validation split.
6. Loads the quantized Qwen2-VL model.
7. Configures QLoRA.
8. Fine-tunes the model.
9. Evaluates the model on different types of samples.
10. Compares zero-shot and fine-tuned results.
11. Launches the Gradio interface.

## Project Outputs

The notebook generates several visualizations and evaluation outputs during execution, including dataset exploration results, training and validation examples, unseen-document results, and zero-shot versus fine-tuned comparisons.

These outputs can be used to inspect the quality of the generated Markdown and understand the model's behavior.

## Limitations

The current project mainly evaluates the generated Markdown through qualitative inspection and comparisons between generated and ground-truth outputs.

The quality of the generated Markdown can vary depending on the document layout, image quality, font size, tables, mathematical expressions, and other complex formatting.

The unseen-document evaluation provides an indication of generalization, but the three generated examples are not sufficient to serve as a comprehensive benchmark.

## Future Improvements

Several improvements could be made to the project in the future:

* Support for multi-page documents.
* More extensive evaluation on different document types.
* Automated metrics for Markdown and structure accuracy.
* Better handling of tables and mathematical equations.
* Support for multilingual documents.
* Larger and more diverse training datasets.
* Faster inference and deployment.
* Exporting generated Markdown directly to files.
* Integration with document search and RAG systems.
* Deployment as a standalone web application.

## Conclusion

This project demonstrates how a vision-language model can be adapted for document understanding and structured Markdown generation.

By combining Qwen2-VL-2B-Instruct with 4-bit quantization and QLoRA, the project provides a practical approach to fine-tuning a multimodal model for a specialized document-processing task.

The complete workflow, from dataset preparation and fine-tuning to evaluation and interactive inference, is implemented in the provided notebook.
