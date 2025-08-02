# Мини-GPT на русском языке

## Overview

This is a mini-GPT implementation designed specifically for Russian language text generation. The project features a complete machine learning pipeline including a transformer-based language model, custom tokenizer, training system, and an interactive Streamlit web interface. The system is built to learn from Russian text patterns and generate coherent Russian language responses through a chat-like interface.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Web Interface**: Single-page application with session state management for persistent chat history and model state
- **Interactive Chat System**: Real-time conversation interface with message history preservation
- **Model Management UI**: Integrated training controls and model loading/saving functionality within the web interface

### Backend Architecture
- **Advanced Transformer Model (MiniGPT)**: Enhanced PyTorch implementation with production-ready architecture
  - 6-layer transformer with 8-head multi-head attention
  - 384-dimensional embeddings with 128 max sequence length
  - GELU activation functions and improved dropout regularization (0.1)
  - 5000-token vocabulary for better Russian language coverage
  - Causal masking for autoregressive text generation
  - Top-k and nucleus sampling for improved text quality (top_k=50, top_p=0.9, temperature=0.7)
- **Custom Tokenizer**: Russian-optimized text processing with vocabulary building from training corpus
  - Special token handling (padding, unknown, start, end tokens)
  - Frequency-based vocabulary construction with configurable size limits
- **Training Pipeline**: Complete training loop with dataset management, batching, and optimization
  - Custom PyTorch Dataset class for text preprocessing
  - Configurable training parameters (epochs, learning rate, batch size)
  - Loss tracking and model checkpointing

### Data Storage Solutions
- **Local File System**: Model persistence through PyTorch state dictionaries
- **In-Memory Dataset**: Russian language corpus stored as Python lists for training
- **Vocabulary Serialization**: Text-based vocabulary storage for tokenizer persistence

### Model Persistence
- **State Management**: Automatic model and tokenizer saving/loading with validation
- **Session Persistence**: Streamlit session state maintains model state across interactions
- **Error Handling**: Graceful fallback to new model creation if loading fails

## External Dependencies

### Core ML Framework
- **PyTorch**: Primary deep learning framework for model architecture, training, and inference
- **torch.nn**: Neural network components including attention mechanisms and linear layers
- **torch.optim**: Optimization algorithms for model training

### Web Interface
- **Streamlit**: Complete web application framework providing the user interface, session management, and real-time interaction capabilities

### Data Processing
- **Collections (Counter)**: Frequency analysis for vocabulary building from text corpus
- **Re (Regular Expressions)**: Text preprocessing and tokenization pattern matching
- **Math**: Mathematical operations for attention score calculations

### System Utilities
- **OS**: File system operations for model and vocabulary persistence
- **Random**: Data shuffling and sampling during training process
- **Typing**: Type hints for improved code clarity and IDE support

The system operates entirely offline with no external API dependencies, making it suitable for privacy-sensitive applications or environments with limited internet connectivity.