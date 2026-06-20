# Multimodal VLM Image Classification & OCR Pipeline

This project is a high-performance data processing pipeline that performs Optical Character Recognition (OCR) and general object classification asynchronously on batch images using Vision-Language Model (VLM) technology.

## Architectural Features

* **Multimodal Analysis:** Using the Qwen-2-VL architecture, images are subjected to both textual scanning (OCR) and semantic classification with a single API call.
* **High Concurrency:** Network latency is optimized and processing speed is increased using ThreadPoolExecutor.

## Adaptability & Customization

This pipeline is built on a flexible and abstracted architecture. Without altering the core business logic of the source code, you can adapt the system to computer vision scenarios in very different vertical sectors such as e-commerce, intelligent document management, or logistics by making minor changes only to the SYSTEM_PROMPT and output schema.

## Installation and Usage

1. Install dependencies:
pip install -r requirements.txt
2. Rename the .env.example file to .env and define your OpenRouter API key.
3. Create a folder named images/ in the project root directory and import the images into it.
4. Trigger the pipeline:
python image-classification-vlm.py
