# Build Your Own AI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/license/MIT)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

> *"What I cannot create, I do not understand."* — Richard Feynman

**A curated collection of tutorials for building modern AI systems from scratch.**

Master AI/ML by recreating the technologies behind ChatGPT, Stable Diffusion, AI Agents, and more — from an empty file to a working system. Inspired by [build-your-own-x](https://github.com/codecrafters-io/build-your-own-x).

---

## Get Started

If you're new here, this is the recommended learning path:

1. **Foundations** — Start with [micrograd](https://github.com/karpathy/micrograd) to understand neural networks and backpropagation from scratch
2. **Transformers** — Work through [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) to understand the architecture behind modern AI
3. **Build a GPT** — Follow [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) by Andrej Karpathy to build a language model end-to-end
4. **Go deeper** — Pick any category below that interests you and build!

---

## Table of Contents

- [Build your own `ChatGPT / LLM`](#build-your-own-chatgpt--llm)
- [Build your own `Tokenizer`](#build-your-own-tokenizer)
- [Build your own `LLM Inference Engine`](#build-your-own-llm-inference-engine)
- [Build your own `Fine-tuning / RLHF Pipeline`](#build-your-own-fine-tuning--rlhf-pipeline)
- [Build your own `Image Generator`](#build-your-own-image-generator)
- [Build your own `World Model`](#build-your-own-world-model)
- [Build your own `Multimodal Model`](#build-your-own-multimodal-model)
- [Build your own `AI Agent`](#build-your-own-ai-agent)
- [Build your own `AI Tool Use / Function Calling`](#build-your-own-ai-tool-use--function-calling)
- [Build your own `Coding Agent / Code Copilot`](#build-your-own-coding-agent--code-copilot)
- [Build your own `RAG System`](#build-your-own-rag-system)
- [Build your own `Embedding Model`](#build-your-own-embedding-model)
- [Build your own `Vector Search / Semantic Search`](#build-your-own-vector-search--semantic-search)
- [Build your own `Voice Assistant`](#build-your-own-voice-assistant)
- [Build your own `Text-to-Speech`](#build-your-own-text-to-speech)
- [Build your own `Neural Network`](#build-your-own-neural-network)
- [Build your own `Transformer`](#build-your-own-transformer)
- [Build your own `Object Detector`](#build-your-own-object-detector)
- [Build your own `3D Reconstruction`](#build-your-own-3d-reconstruction)
- [Build your own `Recommendation Engine`](#build-your-own-recommendation-engine)
- [Build your own `Autonomous Agent (RL)`](#build-your-own-autonomous-agent-rl)
- [Build your own `Robot Policy`](#build-your-own-robot-policy)
- [Build your own `Translator`](#build-your-own-translator)
- [Build your own `OCR`](#build-your-own-ocr)

---

## Tutorials

Most entries are step-by-step tutorials. Some categories end with a few well-known open-source projects whose source code is worth studying.

### Build your own `ChatGPT / LLM`

* [**Let's build GPT: from scratch, in code, spelled out**](https://www.youtube.com/watch?v=kCc8FmEb1nY) - Andrej Karpathy's famous 2-hour tutorial building a Transformer following "Attention Is All You Need" [Python / PyTorch]
* [**Build a Large Language Model (From Scratch)**](https://github.com/rasbt/LLMs-from-scratch) - Implementing a ChatGPT-like LLM from scratch, step by step, based on Sebastian Raschka's book [Python / PyTorch]
* [**Let's reproduce GPT-2 (124M)**](https://www.youtube.com/watch?v=l8pRSuU81PU) - Andrej Karpathy's 4-hour deep dive reproducing GPT-2 from an empty file [Python / PyTorch]
* [**build-nanogpt**](https://github.com/karpathy/build-nanogpt) - Video + code lecture on building nanoGPT from scratch with step-by-step git commits [Python / PyTorch]
* [**nanoGPT**](https://github.com/karpathy/nanoGPT) - Compact repository for training/fine-tuning medium-sized GPTs (~300-line model and training loop); now superseded by nanochat but still a classic to read [Python / PyTorch]
* [**nanochat**](https://github.com/karpathy/nanochat) - The best ChatGPT that $100 can buy — end-to-end pipeline to train a ChatGPT-style LLM from scratch [Python / PyTorch]
* [**llm.c**](https://github.com/karpathy/llm.c) - LLM training in simple, raw C/CUDA — GPT-2 training without PyTorch or any framework [C / CUDA]
* [**picoGPT**](https://github.com/jaymody/picoGPT) - GPT-2 implemented in just 60 lines of NumPy, loads real GPT-2 weights [Python / NumPy]
* [**GPT in 60 Lines of NumPy**](https://jaykmody.com/blog/gpt-from-scratch/) - Blog post walking through the picoGPT implementation, explaining every line [Python / NumPy]
* [**Building LLaMA 3 from Scratch**](https://github.com/FareedKhan-dev/Building-llama3-from-scratch) - Recreating LLaMA 3's architecture in a simpler manner for learning purposes [Python / PyTorch]
* [**microgpt**](https://karpathy.github.io/2026/02/12/microgpt/) - Andrej Karpathy's ~200-line, dependency-free GPT: tokenizer, autograd, Transformer, Adam, training and inference in a single file [Python]
* [**Stanford CS336: Language Modeling from Scratch**](https://cs336.stanford.edu/) - Stanford course with free lecture videos where you build the tokenizer, Transformer, optimizer, FlashAttention kernels, data pipeline, and RL alignment yourself [Python / PyTorch / Triton]
* [**MiniMind**](https://github.com/jingyaogong/minimind) - Train a 64M-parameter LLM from scratch in about 2 hours on one GPU, with pretraining, SFT, LoRA, DPO, GRPO and distillation all written in plain PyTorch [Python / PyTorch]
* [**Qwen3 from Scratch**](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3) - Standalone pure-PyTorch reimplementation of Qwen3 that loads the official weights, with sibling notebooks for Gemma 3 and more [Python / PyTorch]
* [**minGPT**](https://github.com/karpathy/minGPT) - A minimal PyTorch re-implementation of the OpenAI GPT training [Python / PyTorch]

### Build your own `Tokenizer`

* [**Let's build the GPT Tokenizer**](https://www.youtube.com/watch?v=zduSFxRajkE) - Andrej Karpathy's 2-hour lecture building the byte-level BPE tokenizer used by GPT-2/GPT-4 from scratch [Python]
* [**minbpe**](https://github.com/karpathy/minbpe) - Minimal, clean implementation of byte-level BPE training, encoding and decoding, compatible with GPT-4's tokenizer [Python]
* [**Implementing a BPE Tokenizer From Scratch**](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) - Sebastian Raschka's walkthrough training a BPE tokenizer and loading the original GPT-2 merges [Python]

### Build your own `LLM Inference Engine`

* [**tiny-llm**](https://skyzh.github.io/tiny-llm/) - Course building an LLM serving system for Qwen3 with only array ops: KV cache, quantization, custom kernels, batching, then a local coding agent [Python / MLX]
* [**Fast LLM Inference From Scratch**](https://andrewkchan.dev/posts/yalm.html) - Building a library-free LLM inference engine and optimizing it step by step [C++ / CUDA]
* [**Understanding and Coding the KV Cache in LLMs from Scratch**](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) - Sebastian Raschka's hands-on guide adding a KV cache to a GPT model from scratch [Python / PyTorch]
* [**nano-vllm**](https://github.com/GeeeekExplorer/nano-vllm) - A vLLM-style inference engine rebuilt in ~1,200 readable lines with prefix caching, tensor parallelism and CUDA graphs [Python / PyTorch]
* [**llama2.c**](https://github.com/karpathy/llama2.c) - Inference for Llama 2 in one file of pure C — a minimal reference for how LLM inference works [C]

### Build your own `Fine-tuning / RLHF Pipeline`

* [**LoRA from Scratch (LLMs-from-scratch, Appendix E)**](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb) - Sebastian Raschka's notebook implementing LoRA layers from scratch and using them to fine-tune a GPT model [Python / PyTorch]
* [**LoRA from Scratch**](https://github.com/sunildkumar/lora_from_scratch) - Implements Low-Rank Adaptation finetuning from scratch, guided step-by-step by the original LoRA paper [Python / PyTorch]
* [**LLMs-from-scratch: DPO from Scratch**](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb) - Sebastian Raschka's notebook implementing Direct Preference Optimization from scratch [Python / PyTorch]
* [**Direct Preference Optimization from Scratch in PyTorch**](https://github.com/0xallam/Direct-Preference-Optimization) - Clean PyTorch implementation of DPO replacing RLHF's reward model with a simple preference loss [Python / PyTorch]
* [**The N Implementation Details of RLHF with PPO**](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo) - Hugging Face deep dive into OpenAI's RLHF codebase with a minimal reference implementation [Python / PyTorch]
* [**Reinforcement Learning in LLM Tutorial (from scratch)**](https://github.com/tsmatz/reinforcement-learning-in-llm) - Step-by-step notebooks covering RLHF with PPO, DPO, and GRPO from scratch [Python / PyTorch]
* [**Build a Reasoning Model (From Scratch)**](https://github.com/rasbt/reasoning-from-scratch) - Sebastian Raschka's step-by-step code adding reasoning to a base LLM: evaluation, inference-time scaling, GRPO reinforcement learning and distillation [Python / PyTorch]
* [**nanoAhaMoment**](https://github.com/McGill-NLP/nano-aha-moment) - Single-file, single-GPU DeepSeek R1-Zero style RL training from scratch with no RL library, plus video lectures [Python / PyTorch]
* [**LLM-RLHF-Tuning-with-PPO-and-DPO**](https://github.com/raghavc/LLM-RLHF-Tuning-with-PPO-and-DPO) - Comprehensive toolkit covering instruction fine-tuning, reward model training, PPO and DPO for LLaMA models [Python / PyTorch]
* [**OpenRLHF**](https://github.com/OpenRLHF/OpenRLHF) - Scalable RLHF framework built on Ray and vLLM with clean implementations of PPO, GRPO, and REINFORCE++ [Python / PyTorch / Ray]

### Build your own `Image Generator`

* [**The Annotated Diffusion Model**](https://huggingface.co/blog/annotated-diffusion) - Hugging Face's in-depth, line-by-line walkthrough of DDPM with math and code side-by-side [Python / PyTorch]
* [**Stable Diffusion from Scratch**](https://github.com/hkproj/pytorch-stable-diffusion) - Umar Jamil's complete Stable Diffusion using only PyTorch — covers text-to-image, image-to-image, and inpainting [Python / PyTorch]
* [**How Diffusion Models Work**](https://www.deeplearning.ai/short-courses/how-diffusion-models-work/) - DeepLearning.AI's free short course building a diffusion model from scratch with hands-on labs [Python / PyTorch]
* [**Hugging Face Diffusion Models Course**](https://github.com/huggingface/diffusion-models-class) - Free multi-unit course building diffusion models from scratch with Colab notebooks [Python / PyTorch]
* [**Diffusion Models from Scratch**](https://chenyang.co/diffusion.html) - From-first-principles blog post combining rigorous math with working code [Python / PyTorch]
* [**How Diffusion Models Work — The Math from Scratch**](https://theaisummer.com/diffusion-models/) - Thorough blog post covering complete mathematical foundations with Python code [Python / PyTorch]
* [**MIT 6.S184: Introduction to Flow Matching and Diffusion Models**](https://diffusion.csail.mit.edu/2026/) - MIT course with self-contained notes and labs that build flow matching, score matching and a latent Diffusion Transformer from scratch [Python / PyTorch]
* [**fast.ai Part 2: From Deep Learning Foundations to Stable Diffusion**](https://course.fast.ai/Lessons/part2.html) - Free course building a deep learning framework and then DDPM, DDIM and Stable Diffusion from the foundations [Python / PyTorch]
* [**Flow Matching Guide and Code (Meta)**](https://github.com/facebookresearch/flow_matching) - Meta's comprehensive flow matching guide with a standalone pure-PyTorch notebook and continuous/discrete examples [Python / PyTorch]
* [**denoising-diffusion-pytorch**](https://github.com/lucidrains/denoising-diffusion-pytorch) - Most-starred PyTorch implementation of DDPM (Ho et al., 2020) with clean, modular code [Python / PyTorch]
* [**minDiffusion**](https://github.com/cloneofsimo/minDiffusion) - Self-contained, minimalistic implementation of diffusion models designed to be readable in a single sitting [Python / PyTorch]
* [**minRF**](https://github.com/cloneofsimo/minRF) - Minimal rectified flow transformer in the style of SD3, with a beginner-friendly single-file version [Python / PyTorch]
* [**Conditional Diffusion MNIST**](https://github.com/TeaPearce/Conditional_Diffusion_MNIST) - Minimal single-script conditional diffusion model with Classifier-Free Guidance on MNIST [Python / PyTorch]
* [**labml.ai Stable Diffusion**](https://nn.labml.ai/diffusion/stable_diffusion/index.html) - Fully annotated implementation with side-by-side code and explanation of every component [Python / PyTorch]
* [**PyTorch-GAN**](https://github.com/eriklindernoren/PyTorch-GAN) - Collection of GAN implementations: Vanilla GAN, DCGAN, WGAN, CycleGAN, Pix2Pix, StyleGAN, and more [Python / PyTorch]
* [**pytorch-GANs**](https://github.com/gordicaleksa/pytorch-GANs) - Beginner-friendly GAN implementations with clear training scripts and visualizations [Python / PyTorch]

### Build your own `World Model`

* [**tinyworlds**](https://github.com/AlmondGod/tinyworlds) - Minimal implementation of DeepMind's Genie: video tokenizer, latent action model and space-time transformer dynamics, with extensive explanations [Python / PyTorch]
* [**World Models**](https://worldmodels.github.io/) - Ha & Schmidhuber's interactive article on agents that learn inside their own dreams (VAE + MDN-RNN + controller) [Article]
* [**world-models**](https://github.com/ctallec/world-models) - Clean PyTorch reimplementation of the World Models paper: VAE, MDN-RNN and controller [Python / PyTorch]

### Build your own `Multimodal Model`

* [**nanoVLM**](https://github.com/huggingface/nanoVLM) - Hugging Face's simplest repository to train a Vision-Language Model from scratch in ~750 lines of pure PyTorch [Python / PyTorch]
* [**seemore: Vision Language Model from Scratch**](https://github.com/AviSoori1x/seemore) - From-scratch VLM in pure PyTorch — vision encoder, projector, and language decoder all built from the ground up [Python / PyTorch]
* [**MiniMind-V**](https://github.com/jingyaogong/minimind-v) - Train a tiny vision-language model on a single GPU in about two hours, with every training stage in plain PyTorch [Python / PyTorch]
* [**Coding a Multimodal (Vision) Language Model from Scratch**](https://www.youtube.com/watch?v=vAmKB7iPkWw) - Umar Jamil's video coding PaliGemma from scratch in PyTorch with full explanation [Python / PyTorch]
* [**Building CLIP from Scratch**](https://github.com/moein-shariatnia/OpenAI-CLIP) - Simple, educational PyTorch implementation of CLIP with contrastive learning on image-text pairs [Python / PyTorch]
* [**simple-clip**](https://github.com/filipbasara0/simple-clip) - Minimal but effective CLIP implementation designed for readability and learning [Python / PyTorch]
* [**Training a CLIP Model from Scratch**](https://learnopencv.com/clip-model/) - LearnOpenCV tutorial training CLIP end-to-end with contrastive loss and evaluation [Python / PyTorch]
* [**Understanding Multimodal LLMs**](https://magazine.sebastianraschka.com/p/understanding-multimodal-llms) - Sebastian Raschka's deep dive into how vision-language models work with architectural explanations [Article]

### Build your own `AI Agent`

* [**AI Agent from Scratch in Python**](https://www.leoniemonigatti.com/blog/ai-agent-from-scratch-in-python.html) - Build an AI agent using LLM API calls, function calling, and conversation memory — no frameworks [Python]
* [**Build an AI Agent from Scratch (No Frameworks)**](https://alejandro-ao.com/agents-from-scratch/) - Pure Python and API calls, no LangChain or LlamaIndex [Python]
* [**Simple ReAct Agent Implementation**](https://github.com/mattambrogi/agent-implementation) - Basic ReAct agent implementation in Python from scratch [Python]
* [**You Should Write An Agent**](https://fly.io/blog/everyone-write-an-agent/) - Fly.io's hands-on argument that an agent is just an LLM call in a loop with tools, built up in a few dozen lines [Python]
* [**Building a Minimal AI Agent from Scratch**](https://minimal-agent.com/) - The SWE-agent team's tutorial growing a ~60-line agent loop (LM call, action parsing, shell execution) into a robust agent [Python]
* [**AI Agents from Scratch: Single Agents**](https://towardsdatascience.com/ai-agents-from-zero-to-hero-part-1/) - Towards Data Science series on building agents from the ground up [Python]
* [**Multi-Agent System Design Patterns**](https://medium.com/aimonks/multi-agent-system-design-patterns-from-scratch-in-python-react-agents-e4480d099f38) - Building multi-agent systems from scratch with sequential and parallel patterns [Python]
* [**Building ReAct Agents from Scratch with Gemini**](https://github.com/arunpshankar/react-from-scratch) - Collection of ReAct pattern examples optimized for Gemini [Python]
* [**AI Agents for Beginners (Microsoft)**](https://github.com/microsoft/ai-agents-for-beginners) - Microsoft's 18-lesson open-source curriculum from concept to code [Python / Multi-framework]
* [**AutoGPT**](https://github.com/Significant-Gravitas/AutoGPT) - Study the architecture of an autonomous AI agent that breaks down complex objectives into subtasks [Python]

### Build your own `AI Tool Use / Function Calling`

* [**Function Calling Using LLMs (Martin Fowler)**](https://martinfowler.com/articles/function-call-LLM.html) - In-depth article explaining how LLMs interact with external tools, building a Shopping Agent step by step [Python]
* [**AI Agents from Scratch**](https://github.com/pguso/ai-agents-from-scratch) - Progressive lessons from tool calling to ReAct agents with local LLMs — no black boxes [JavaScript / Node.js]
* [**Create a ReAct AI Agent from Scratch**](https://shafiqulai.github.io/blogs/blog_3.html) - Build a complete ReAct agent with tool use from scratch in pure Python [Python]
* [**Integrating with Function Calling (Microsoft)**](https://github.com/microsoft/generative-ai-for-beginners/blob/main/11-integrating-with-function-calling/README.md) - Lesson 11 of Microsoft's 21-lesson course covering function calling from fundamentals to integration [Python]
* [**Build an MCP Server (Official Tutorial)**](https://modelcontextprotocol.io/docs/develop/build-server) - Official Model Context Protocol documentation for building MCP servers from scratch [Python / TypeScript / MCP]
* [**Build an MCP Client (Official Tutorial)**](https://modelcontextprotocol.io/docs/develop/build-client) - Official guide to writing an MCP client that connects an LLM to MCP servers and runs the tool-calling loop [Python / TypeScript / MCP]
* [**How to Build a Custom MCP Server with TypeScript**](https://www.freecodecamp.org/news/how-to-build-a-custom-mcp-server-with-typescript-a-handbook-for-developers/) - freeCodeCamp handbook building an MCP server from scratch [TypeScript / MCP]

### Build your own `Coding Agent / Code Copilot`

* [**Build a Coding Agent from Scratch**](https://sidbharath.com/blog/build-a-coding-agent-python-tutorial/) - Complete Python tutorial building a code-writing agent (~300 lines) step by step [Python]
* [**How to Build an Agent**](https://ampcode.com/notes/how-to-build-an-agent) - Thorsten Ball's walkthrough building a working code-editing agent with read, list and edit tools in under 400 lines [Go]
* [**learn-claude-code**](https://github.com/shareAI-lab/learn-claude-code) - Build a minimal Claude Code-like agent harness in progressive lessons: tools, permissions, subagents, context compaction, memory and MCP [Python]
* [**Training a Code-Generating LLM from Scratch**](https://medium.com/@wasiullah01/training-a-code-generating-llm-from-scratch-aff11c135733) - Specializing GPT-2 on GitHub code to understand code patterns and API usage [Python / PyTorch / Hugging Face]
* [**Build an AI Agent in Python**](https://www.boot.dev/courses/build-ai-agent-python) - Boot.dev course building an AI agent that can write and execute code [Python]
* [**mini-swe-agent**](https://github.com/SWE-agent/mini-swe-agent) - The ~100-line agent from the SWE-agent team that solves real GitHub issues — a readable reference for how coding agents work [Python]
* [**tabby**](https://github.com/TabbyML/tabby) - Self-hosted AI coding assistant — study the architecture of a code completion system [Rust / Python]
* [**Continue**](https://github.com/continuedev/continue) - Open-source AI code assistant — study how an IDE copilot is built [TypeScript / Python]

### Build your own `RAG System`

* [**RAG from Scratch — Learn by Building**](https://learnbybuilding.ai/tutorial/rag-from-scratch/) - Beginner's guide to building a RAG application from scratch [Python]
* [**Code a Simple RAG from Scratch**](https://huggingface.co/blog/ngxson/make-your-own-rag) - Hugging Face blog building a simple RAG system using Python and Ollama [Python]
* [**simple-local-rag**](https://github.com/mrdbourke/simple-local-rag) - Build a RAG pipeline from scratch and have it all run locally [Python]
* [**Learn RAG from Scratch (freeCodeCamp)**](https://www.freecodecamp.org/news/mastering-rag-from-scratch) - In-depth course by a LangChain engineer covering RAG fundamentals [Python]
* [**7 Steps to Build a Simple RAG System from Scratch**](https://www.kdnuggets.com/7-steps-to-build-a-simple-rag-system-from-scratch) - KDnuggets step-by-step guide [Python]
* [**Foundations of RAG Systems**](https://www.dailydoseofds.com/a-crash-course-on-building-rag-systems-part-1-with-implementations/) - Crash course on building RAG systems with implementations [Python]
* [**Building RAG from Scratch (LlamaIndex)**](https://developers.llamaindex.ai/python/examples/low_level/oss_ingestion_retrieval/) - Low-level RAG implementation using open-source components [Python / LlamaIndex]

### Build your own `Embedding Model`

* [**Word2Vec from Scratch**](https://jaketae.github.io/study/word2vec/) - Implementing Skip-gram and CBOW word embeddings from scratch using only NumPy [Python / NumPy]
* [**SimCSE**](https://github.com/princeton-nlp/SimCSE) - Princeton NLP's official implementation — unsupervised and supervised contrastive sentence embeddings from scratch [Python / PyTorch]
* [**simple-simcse**](https://github.com/hppRC/simple-simcse) - Minimal SimCSE implementation with almost no external dependencies, built for learning the internals [Python / PyTorch]
* [**Training Embedding Models with Sentence Transformers v3**](https://huggingface.co/blog/train-sentence-transformers) - Hugging Face's definitive guide to training custom embedding models [Python / Sentence Transformers]
* [**Matryoshka Representation Learning from the Ground Up**](https://aniketrege.github.io/blog/2024/mrl/) - Tutorial implementing Matryoshka embeddings that work at multiple dimensions [Python / PyTorch]
* [**Introduction to Matryoshka Embedding Models**](https://huggingface.co/blog/matryoshka) - Hugging Face guide to training Matryoshka models for flexible-dimension embeddings [Python / Sentence Transformers]

### Build your own `Vector Search / Semantic Search`

* [**Build a Vector Database from Scratch**](https://www.intoai.pub/p/build-a-vector-database-from-scratch) - Understanding RAG in depth by building a vector database [Python]
* [**Hierarchical Navigable Small Worlds (HNSW)**](https://fzliu.github.io/blog/hierarchical-navigable-small-worlds) - Builds the HNSW approximate nearest neighbor index step by step, from skip lists and NSW graphs to a working Python implementation [Python / NumPy]
* [**Build a Vector Search Engine with FAISS**](https://hackernoon.com/build-a-vector-search-engine-in-python-with-faiss-and-sentence-transformers) - Production-grade vector search from embedding generation through FAISS indexing to retrieval [Python / FAISS]
* [**Introduction to FAISS (Pinecone)**](https://www.pinecone.io/learn/series/faiss/faiss-tutorial/) - Deep tutorial series covering IndexFlatL2, IVF, product quantization, and GPU acceleration [Python / FAISS]
* [**Building a Semantic Search Engine**](https://huggingface.co/learn/llm-course/chapter5/6) - Hugging Face LLM Course chapter on building semantic search with embeddings [Python]
* [**Faiss**](https://github.com/facebookresearch/faiss) - Facebook AI Similarity Search — study the source for efficient vector search algorithms [C++ / Python]
* [**txtai**](https://github.com/neuml/txtai) - All-in-one embeddings database for semantic search — study how semantic search is built [Python]
* [**Qdrant**](https://github.com/qdrant/qdrant) - High-performance vector similarity search engine — learn vector DB internals from the source [Rust]

### Build your own `Voice Assistant`

* [**Build Your Own Voice Assistant (Whisper + Ollama + Bark)**](https://medium.com/@vndee.huynh/build-your-own-voice-assistant-and-run-it-locally-whisper-ollama-bark-c80e6f815cba) - End-to-end local voice assistant combining STT, LLM, and TTS [Python / Whisper / Bark / Ollama]
* [**Build Your Own Private Voice Assistant (freeCodeCamp)**](https://www.freecodecamp.org/news/private-voice-assistant-using-open-source-tools/) - Privacy-first voice assistant using entirely open-source tools [Python]
* [**Whisper**](https://github.com/openai/whisper) - OpenAI's open-source speech recognition model — study the architecture to understand modern ASR [Python / PyTorch]
* [**Speech Recognition in Python**](https://thepythoncode.com/article/speech-recognition-in-python) - Comprehensive tutorial on building speech recognition systems from scratch [Python]
* [**speech-to-speech**](https://github.com/huggingface/speech-to-speech) - Hugging Face's modular open-source voice agent pipeline (VAD, STT, LLM, TTS) — study how a real-time voice assistant is wired together [Python / PyTorch]

### Build your own `Text-to-Speech`

* [**Build Text-to-Speech from Scratch**](https://medium.com/@tttzof351/build-text-to-speech-from-scratch-part-1-ba8b313a504f) - Multi-part tutorial building a transformer-based TTS model from scratch using LJSpeech [Python / PyTorch]
* [**Text-to-Speech with Tacotron2 (PyTorch Tutorial)**](https://docs.pytorch.org/audio/stable/tutorials/tacotron2_pipeline_tutorial.html) - Official torchaudio tutorial building the full TTS pipeline: text to spectrogram to waveform [Python / PyTorch]
* [**NVIDIA Tacotron 2**](https://github.com/NVIDIA/tacotron2) - NVIDIA's PyTorch implementation of Tacotron 2 with faster-than-realtime inference [Python / PyTorch]
* [**VITS**](https://github.com/jaywalnut310/vits) - Official implementation of end-to-end TTS combining variational inference, normalizing flows, and adversarial training [Python / PyTorch]
* [**Real-Time Voice Cloning**](https://github.com/CorentinJ/Real-Time-Voice-Cloning) - Clone a voice in 5 seconds — three-stage pipeline: speaker encoder, synthesizer, vocoder [Python / PyTorch]
* [**WaveNet Vocoder**](https://github.com/r9y9/wavenet_vocoder) - PyTorch implementation of WaveNet vocoder for understanding neural audio synthesis from scratch [Python / PyTorch]
* [**Grad-TTS**](https://github.com/huawei-noah/Speech-Backbones/tree/main/Grad-TTS) - Official implementation of diffusion-based TTS that gradually transforms noise into mel-spectrograms [Python / PyTorch]
* [**Coqui TTS**](https://github.com/idiap/coqui-ai-TTS) - Maintained fork of the battle-tested deep learning TTS toolkit supporting Tacotron, Glow-TTS, VITS and multiple vocoders [Python / PyTorch]

### Build your own `Neural Network`

* [**micrograd**](https://github.com/karpathy/micrograd) - Andrej Karpathy's tiny autograd engine and neural net library — the best starting point [Python]
* [**Neural Networks: Zero to Hero**](https://karpathy.ai/zero-to-hero.html) - Karpathy's full video course building neural networks from scratch, from backprop to GPT [Python / PyTorch]
* [**Neural Network from Scratch in Python**](https://victorzhou.com/blog/intro-to-neural-networks/) - Building a complete neural network from scratch with only NumPy [Python / NumPy]
* [**Neural Networks from Scratch in Python**](https://nnfs.io/) - Harrison Kinsley's book and YouTube series building neural nets in pure Python, then NumPy [Python / NumPy]
* [**Neural Networks from Scratch (nnfs_book)**](https://github.com/Sentdex/nnfs_book) - Sample code from the NNFS book, separated by chapter [Python]
* [**3Blue1Brown Neural Networks**](https://www.3blue1brown.com/topics/neural-networks) - Visual explanations of neural networks, backpropagation, and gradient descent [Video]
* [**TinyTorch**](https://mlsysbook.ai/tinytorch/) - Harvard's 20-module curriculum building a PyTorch-like framework from scratch: tensors, autograd, optimizers, CNNs, attention, transformers and quantization [Python]
* [**MiniTorch**](https://minitorch.github.io/) - Cornell's teaching library where you reimplement autodiff, tensors, parallel CPU and CUDA kernels behind a PyTorch-like API [Python]
* [**Deep Learning Systems (CMU)**](https://dlsyscourse.org/) - CMU course building "Needle", a deep learning library with automatic differentiation and CPU/GPU backends, from scratch [Python / C++ / CUDA]
* [**tinygrad**](https://github.com/tinygrad/tinygrad) - A compact deep learning framework with a deliberately small core — study how autograd, tensor ops, and compilation to accelerators work [Python]

### Build your own `Transformer`

* [**The Annotated Transformer**](https://nlp.seas.harvard.edu/annotated-transformer/) - Harvard NLP's line-by-line implementation of "Attention Is All You Need" [Python / PyTorch]
* [**Understanding and Coding Self-Attention**](https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention) - Sebastian Raschka's guide to self-attention, multi-head attention, causal and cross-attention in LLMs [Python / PyTorch]
* [**Modern Attention Variants from Scratch**](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04) - Sebastian Raschka's bonus notebooks implementing KV cache, GQA, MLA, sliding-window attention, MoE and DeltaNet from scratch [Python / PyTorch]
* [**Transformer from Scratch using PyTorch**](https://medium.com/data-science/build-your-own-transformer-from-scratch-using-pytorch-84c850470dcb) - Complete implementation with multi-head attention, positional encoding, and training [Python / PyTorch]
* [**The Attention Mechanism from Scratch**](https://machinelearningmastery.com/the-attention-mechanism-from-scratch/) - Implementing the general attention mechanism with NumPy [Python / NumPy]
* [**Building a Transformer with PyTorch (DataCamp)**](https://www.datacamp.com/tutorial/building-a-transformer-with-py-torch) - Step-by-step tutorial from theory to code [Python / PyTorch]
* [**Building Transformer Models from Scratch (10-Day Mini-Course)**](https://machinelearningmastery.com/building-transformer-models-from-scratch-with-pytorch-10-day-mini-course/) - Each lesson covers a specific transformer component with PyTorch implementation [Python / PyTorch]
* [**Vision Transformer (ViT) from Scratch**](https://github.com/tintn/vision-transformer-from-scratch) - Simplified PyTorch implementation of ViT for image classification [Python / PyTorch]
* [**Build Your Own ViT Model from Scratch (freeCodeCamp)**](https://www.freecodecamp.org/news/build-your-own-vit-model-from-scratch/) - Comprehensive course building a Vision Transformer with PyTorch [Python / PyTorch]
* [**vit-pytorch**](https://github.com/lucidrains/vit-pytorch) - Large collection of Vision Transformer variants in concise, readable PyTorch [Python / PyTorch]

### Build your own `Object Detector`

* [**How to Implement YOLOv3 from Scratch (Paperspace, 5-Part Series)**](https://blog.paperspace.com/how-to-implement-a-yolo-object-detector-in-pytorch/) - The gold-standard tutorial: Darknet-53 backbone, detection layers, NMS, and full inference pipeline [Python / PyTorch]
* [**YOLO from Scratch**](https://github.com/aladdinpersson/Machine-Learning-Collection/tree/master/ML/Pytorch/object_detection) - Implementing YOLOv1, YOLOv3 from scratch in PyTorch with full training pipeline [Python / PyTorch]
* [**Training an Object Detector from Scratch**](https://pyimagesearch.com/2021/11/01/training-an-object-detector-from-scratch-in-pytorch/) - PyImageSearch tutorial building a custom object detector in PyTorch [Python / PyTorch]
* [**Understanding and Building Object Detection from Scratch**](https://www.analyticsvidhya.com/blog/2018/06/understanding-building-object-detection-model-python/) - Covering IoU, region-based approaches, and building detectors [Python]
* [**Building an Object Detector from Scratch with TensorFlow**](https://pub.towardsai.net/building-your-own-object-detector-from-scratch-with-tensorflow-bfeadfaddad8) - Deep learning object detector using plain Python, OpenCV, and TensorFlow [Python / TensorFlow]
* [**ultralytics**](https://github.com/ultralytics/ultralytics) - YOLO26 / YOLO11 / YOLOv8 — study the state-of-the-art object detection implementation [Python / PyTorch]

### Build your own `3D Reconstruction`

* [**3DGS from Scratch (Warp)**](https://github.com/guoriyue/3dgs-warp-scratch) - Minimal 3D Gaussian Splatting with a hand-written forward/backward rasterizer and training loop, with a step-by-step write-up [Python / Warp]
* [**The Annotated NeRF**](https://learnopencv.com/annotated-nerf-pytorch/) - LearnOpenCV's step-by-step annotated NeRF in PyTorch, including training on a custom dataset [Python / PyTorch]
* [**tiny_nerf**](https://github.com/bmild/nerf/blob/master/tiny_nerf.ipynb) - The NeRF authors' minimal notebook implementing positional encoding and volume rendering [Python / TensorFlow]
* [**torch-splatting**](https://github.com/hbb1/torch-splatting) - Pure PyTorch implementation of 3D Gaussian Splatting without custom CUDA kernels [Python / PyTorch]

### Build your own `Recommendation Engine`

* [**Build a Recommendation Engine with Collaborative Filtering (Real Python)**](https://realpython.com/build-recommendation-engine-collaborative-filtering/) - User-based and item-based collaborative filtering, matrix factorization with SVD [Python / NumPy / Surprise]
* [**Recommender Systems in Python (DataCamp)**](https://www.datacamp.com/tutorial/recommender-systems-python) - Content-based and collaborative filtering recommendation engines [Python]
* [**Comprehensive Guide to Recommendation Engine**](https://www.analyticsvidhya.com/blog/2018/06/comprehensive-guide-recommendation-engine-python/) - Build a recommendation engine from scratch in Python [Python]
* [**Neural Collaborative Filtering with PyTorch**](https://www.marktechpost.com/2025/04/11/step-by-step-coding-guide-to-build-a-neural-collaborative-filtering-ncf-recommendation-system-with-pytorch/) - Implementing the NCF paper from scratch combining GMF and MLP [Python / PyTorch]
* [**Semantic IDs: Training an LLM-RecSys Hybrid**](https://eugeneyan.com/writing/semantic-ids) - Eugene Yan builds RQ-VAE semantic IDs, SASRec baselines, and a fine-tuned LLM that chats and recommends items, with full code [Python / PyTorch]
* [**Surprise**](https://github.com/NicolasHug/Surprise) - Python scikit for recommendation systems — study collaborative filtering algorithms [Python]
* [**LightFM**](https://github.com/lyst/lightfm) - Hybrid recommendation algorithm implementation — learn how to combine content and collaborative approaches [Python]
* [**Neural Collaborative Filtering**](https://github.com/hexiangnan/neural_collaborative_filtering) - Neural network-based collaborative filtering implementation [Python / Keras]

### Build your own `Autonomous Agent (RL)`

* [**Spinning Up in Deep RL**](https://github.com/openai/spinningup) - OpenAI's educational resource with clean implementations of VPG, TRPO, PPO, DDPG, TD3, SAC [Python / PyTorch]
* [**Reinforcement Learning (DQN) Tutorial**](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) - Official PyTorch tutorial training a DQN agent on CartPole [Python / PyTorch]
* [**Reinforcement Learning (PPO) with TorchRL**](https://docs.pytorch.org/tutorials/intermediate/reinforcement_ppo.html) - Official PyTorch tutorial implementing PPO for the Inverted Pendulum [Python / PyTorch]
* [**Q-Learning from Scratch in Python**](https://www.learndatasci.com/tutorials/reinforcement-q-learning-scratch-python-openai-gym/) - Tabular Q-learning from scratch, showing every step from state space design to convergence [Python / Gymnasium]
* [**Teach AI to Play Snake — RL with PyTorch**](https://www.youtube.com/watch?v=L8ypSXwyBds) - freeCodeCamp course building a DQN agent that learns to play Snake with Pygame [Python / PyTorch / Pygame]
* [**Deep Reinforcement Learning: Pong from Pixels**](https://karpathy.github.io/2016/05/31/rl/) - Andrej Karpathy trains a policy-gradient Pong agent from raw pixels in 130 lines of NumPy [Python / NumPy]
* [**The 37 Implementation Details of PPO**](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) - Reproduces PPO detail by detail in single-file PyTorch implementations matching OpenAI Baselines [Python / PyTorch]
* [**AlphaZero from Scratch (freeCodeCamp)**](https://www.youtube.com/watch?v=wuSQpLinRB4) - 4-hour course building MCTS, self-play and AlphaZero for Tic-Tac-Toe and Connect Four, with chapter notebooks [Python / PyTorch]
* [**Reinforcement Learning: An Introduction (Python)**](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) - Python re-implementation of the figures and examples in Sutton & Barto's textbook [Python]
* [**CleanRL**](https://github.com/vwxyzjn/cleanrl) - Single-file implementations of RL algorithms with tracked experiments [Python / PyTorch]
* [**Policy Gradient with PyTorch**](https://huggingface.co/blog/deep-rl-pg) - Hugging Face Deep RL Course chapter implementing REINFORCE from scratch [Python / PyTorch]
* [**Deep Reinforcement Learning Course**](https://huggingface.co/learn/deep-rl-course/unit0/introduction) - Hugging Face's free course from fundamentals to advanced RL [Python / PyTorch]
* [**Gymnasium**](https://github.com/Farama-Foundation/Gymnasium) - Standard API for RL environments — build and test your own agents [Python]

### Build your own `Robot Policy`

* [**Robot Learning: A Tutorial**](https://huggingface.co/spaces/lerobot/robot-learning-tutorial) - Hugging Face's tutorial from RL and behavior cloning to generalist VLA policies, with runnable LeRobot examples [Python / PyTorch / LeRobot]
* [**Diffusion Policy**](https://github.com/real-stanford/diffusion_policy) - Official implementation with self-contained Colab notebooks training a visuomotor diffusion policy on Push-T [Python / PyTorch]
* [**LeRobot**](https://github.com/huggingface/lerobot) - Hugging Face's end-to-end robot learning library (ACT, Diffusion Policy, SmolVLA) — study the source and train policies on low-cost arms [Python / PyTorch]

### Build your own `Translator`

* [**NLP From Scratch: Translation with Seq2Seq and Attention**](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html) - Official PyTorch tutorial implementing encoder-decoder with Bahdanau attention for translation [Python / PyTorch]
* [**Sequence to Sequence Learning with Neural Networks**](https://github.com/bentrevett/pytorch-seq2seq) - Notebooks progressing from basic seq2seq to attention-based translation models (CNN and Transformer versions in the legacy folder) [Python / PyTorch]
* [**Neural Machine Translation with Transformer (TensorFlow)**](https://www.tensorflow.org/text/tutorials/transformer) - Full Transformer from scratch for Portuguese-to-English translation [Python / TensorFlow]
* [**Coding a Transformer from Scratch on PyTorch**](https://www.youtube.com/watch?v=ISNdQcPhsts) - Umar Jamil builds and trains a full Transformer for English–Italian translation, with training and inference explained [Python / PyTorch]
* [**Helsinki-NLP/Opus-MT**](https://github.com/Helsinki-NLP/Opus-MT) - Open neural machine translation models — study how production translation systems work [Python]
* [**fairseq**](https://github.com/facebookresearch/fairseq) - Facebook AI Research's sequence-to-sequence toolkit with translation models (archived, still useful as a reference) [Python / PyTorch]

### Build your own `OCR`

* [**CRNN + CTC for OCR**](https://github.com/Holmeyoung/crnn-pytorch) - PyTorch implementation of CRNN with CTC loss for all-language OCR [Python / PyTorch]
* [**PyTorch CRNN: Seq2Seq Digits Recognition with CTC**](https://codingvision.net/pytorch-crnn-seq2seq-digits-recognition-ctc) - Step-by-step tutorial building a CRNN for sequence recognition [Python / PyTorch]
* [**Handwriting Recognition with PyTorch**](https://pylessons.com/handwriting-recognition-pytorch) - Building a handwriting recognition system from scratch [Python / PyTorch]
* [**Building a Handwriting Recognition System with CRNN**](https://medium.com/@pavitharan2020/building-a-handwriting-recognition-system-with-crnn-a-beginners-guide-58a51a46dd15) - Beginner's guide explaining CNN + RNN + CTC architecture [Python / PyTorch]
* [**EasyOCR**](https://github.com/JaidedAI/EasyOCR) - Ready-to-use OCR supporting 80+ languages — study the architecture of a production OCR system [Python / PyTorch]
* [**PaddleOCR**](https://github.com/PaddlePaddle/PaddleOCR) - Multilingual OCR toolkit — study text detection, recognition, and layout analysis pipelines [Python / PaddlePaddle]

---

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on adding tutorials.

If you find this list useful, please give it a star. It helps others discover it too.

## License

[MIT](LICENSE)
