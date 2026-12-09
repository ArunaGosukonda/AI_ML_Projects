# IITM AI & ML Projects

Repository containing machine learning, deep learning, and generative AI projects developed as part of the IIT Madras (IITM) Generative AI & Machine Learning (GAIML) program.

---

## Projects Overview

| # | Project | Description | Tech Stack |
|---|---------|-------------|------------|
| 1 | [BestHousePricePrediction](./BestHousePricePrediction) | House sales price prediction using regression models, feature selection, and exploratory data analysis. | Python, Pandas, Scikit-Learn |
| 2 | [EmployeeAttritionPrediction](./EmployeeAttritionPrediction) | Employee attrition prediction model analyzing workplace factors and turnover risk using supervised learning. | Python, Scikit-Learn, Pandas |
| 3 | [Retail Assistant - Product Recommendation](./Retail_Assistant_Product_Recommendation) | **Intelligent Retail Decision Assistant**: An enterprise-grade retail intelligence platform combining tabular ML (conversion prediction & RFM clustering), RAG with FAISS vector indexing, grounded policy QA, and an inspectable agentic controller. | Python, FastAPI, Scikit-Learn, SentenceTransformers, FAISS, Agentic Controller, Vercel |
| 4 | [FashionMNIST](./FashionMNIST) | **Fashion-MNIST Generative Modelling**: Deep generative models implemented in PyTorch (Denoising Autoencoder, Variational Autoencoder, Conditional GAN, and StyleGAN-lite with AdaIN) for image reconstruction, latent space learning, adversarial generation, and style transfer. | Python, PyTorch, Torchvision, Matplotlib |
| 5 | [RAGApplication](./RAGApplication) | **Conversational RAG over Knowledge Pack**: End-to-end grounded question-answering pipeline with FAISS dense retrieval, multi-turn conversation memory, inline citations, OFAT chunking/embedding/prompt ablations, and automated rubric evaluation. | Python, LangChain, FAISS, SentenceTransformers, OpenAI, Tiktoken |
| 6 | [AgenticPolicyAssistant](./AgenticPolicyAssistant) | **Agentic Policy Assistant**: Stateful ReAct tool-calling agent orchestrated with LangGraph (`plan` → `memory_read` → `agent_answer` → `critic` → `memory_write` → `stop`), featuring FAISS semantic retrieval, AST-sandboxed calculations, soft bad-ID recovery, verified-fact memory, and a Vercel-ready FastAPI + Web UI. | Python, LangGraph, LangChain, FAISS, FastAPI, Vercel |
| 7 | [RAG Architecture Retail Assistant](./RAG_Architecture_Retail_Assistant) | **RAG Architecture Retail Assistant (Text RAG + Multimodal RAG)**: Production-minded dual-mode retail assistant supporting grounded text RAG and vision-to-text multimodal product discovery (`image → query → FAISS retrieval`), with Pydantic schema enforcement, `max_steps` budgets, negative-constraint filtering, observability traces, and an automated evaluation harness. | Python, OpenAI (Text + Vision), FAISS, Pydantic, Pandas |

---

## Directory Structure

```
AI_ML_Projects/
├── AgenticPolicyAssistant/                      # Stateful ReAct policy agent (Vercel FastAPI + Web UI)
│   ├── api/                                     # FastAPI serverless entrypoint (@vercel/python)
│   ├── public/                                  # Static web frontend, diagrams, and PDF report
│   ├── data/                                    # Policy corpus (.jsonl) & verified semantic memory
│   └── tests/                                   # Automated tool, acceptance, and budget PyTests
├── BestHousePricePrediction/                    # House price prediction project
├── EmployeeAttritionPrediction/                 # Employee attrition prediction project
├── FashionMNIST/                                # Fashion-MNIST generative modelling project (DAE, VAE, CGAN, AdaIN)
│   └── Results/                                 # Saved model weights (.pth/.pt) and generated figures
├── RAGApplication/                              # Conversational RAG pipeline & benchmark evaluation
│   ├── MacHelp/                                 # Source PDF knowledge pack
│   └── Results/                                 # Experiment telemetry logs (.jsonl/.csv) & rubric scores
├── RAG_Architecture_Retail_Assistant/           # Dual-mode Text + Multimodal RAG retail assistant
│   ├── data/                                    # 35-item multi-category product catalog (.json)
│   └── demo_outputs/                            # Grounded text/multimodal JSON outputs & observability logs
└── Retail_Assistant_Product_Recommendation/     # Intelligent Retail Decision Assistant Capstone
    ├── data/                                    # Raw & processed interaction datasets
    ├── notebooks/                               # Phase 1 to 5 modular development notebooks
    ├── src/                                     # Production-ready Python modules
    ├── outputs/                                 # Model evaluations & customer personas
    └── submission_Report/                       # Graded capstone submission suite & reports
```
