# Product Recommendation System

## Overview

This project provides a basic framework for running image-based product similarity.
Given a **product ID** and an **image URL**, the script processes the image and searches for similar products using precomputed embeddings.

The current implementation is structured for experimentation and prototyping. Future revisions will focus on improving performance, expanding model support, and optimizing the vector search pipeline.

---

## Project Structure

The current code assumes the following directory structure:

```
root
│
├── core
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   └── script.py
│
└── examples
    └── jewellery_products_subset.json
```

---

## System Specifications

* **Operating System:** Windows
* **Python:** Python 3.x recommended

---

## Running the Project

To run the project, execute the following command **from the root directory**.

### Command

```
python -m core.script --pid <productid> --url <image_url>
```

### Example

```
python -m core.script --pid 9883604582685 --url https://cdn.shopify.com/s/files/1/0944/6123/1389/files/2822CJS_1.jpg?v=1750854334
```

---

## Current Implementation Notes

* The project currently expects the directory structure defined above.
* Data loading logic is implemented in `data_loader.py`.
* Model-related functionality is handled in `model.py`.
* `script.py` serves as the entry point for running the pipeline.

---

## Future Improvements

### 1. Machine Learning Pipeline Optimizations

* Support **batch image inputs** for improved inference performance.
* Add support for additional vision models such as **CLIP**.
* Introduce **foreground segmentation** to improve feature extraction.

### 2. Vector Search Optimization

* Integrate and optimize vector similarity search using **FAISS**.
* Improve indexing and retrieval performance for large-scale datasets.

### 3. System Design Improvements

* Improve modularization of the ML pipeline.
* Introduce configuration management.
* Improve error handling and logging.
* Enable easier integration of additional models and data sources.

---

## Notes

This repository currently focuses on providing a minimal working pipeline.
Further revisions will focus on performance, scalability, and production-readiness.
