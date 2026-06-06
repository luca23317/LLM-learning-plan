# 大模型（LLM）基础学习计划

> 导师：冯君（华科）| 方向：AI 安全 | 目标：先打牢大模型基础，再转向安全研究

---

## 一、学习路线总览

```
第1-2周        第3-4周         第5-6周         第7-8周         第9周+
Transformer    预训练 & 微调    对齐 & 推理     RAG & Agent    转向安全
   ↓              ↓               ↓               ↓               ↓
搞透核心架构   了解 Scaling     RLHF/DPO     检索增强生成     Jailbreak
手写mini GPT   HuggingFace实战  CoT推理       LangChain      对齐攻击
```

## 二、每周详细计划

### 第1周：深度学习基础回顾 + Transformer 架构（上）

**目标**：确保 PyTorch 熟练，理解 Transformer 前向传播全过程

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1 | 回顾：线性回归、Softmax、交叉熵、梯度下降 | PyTorch 张量操作练习 | [d2l-zh](https://zh.d2l.ai/) |
| 2 | 回顾：MLP、CNN、RNN/LSTM 原理 | 用 PyTorch 搭一个文本分类器 | [d2l-zh RNN章节](https://zh.d2l.ai/chapter_recurrent-neural-networks/) |
| 3 | Seq2Seq + Attention（Bahdanau） | 实现一个简单的 Seq2Seq 翻译 | - |
| 4 | "Attention Is All You Need" 论文精读 | 手写 Scaled Dot-Product Attention | 论文 + [图解博客](https://jalammar.github.io/illustrated-transformer/) |
| 5 | Multi-Head Attention、FFN、LayerNorm、残差连接 | 完整实现 Transformer Encoder 前向传播 | [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/) |
| 6-7 | 复习+查漏补缺 | 完成一个 mini Encoder-Decoder 小模型 | - |

**B站视频**：
- [Transformer 模型详解 — 卢菁博士](https://www.bilibili.com/video/BV1gY4y1d7nk)（75万播放）
- [注意力机制和 Transformer 详解](https://www.bilibili.com/video/BV1v3411r78R)（58万播放）

---

### 第2周：Transformer 架构（下） + Tokenizer + nanoGPT

**目标**：理解 Decoder-only 架构（GPT），跑通 nanoGPT

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1 | Causal Mask、自回归解码、KV Cache 原理 | 实现 causal self-attention | [nanoGPT](https://github.com/karpathy/build-nanogpt) |
| 2 | BPE / WordPiece / SentencePiece 原理 | 训练一个 mini BPE tokenizer | [minbpe](https://github.com/karpathy/minbpe) |
| 3-4 | GPT-2 完整架构：Embedding → Blocks → LM Head | 从零搭建一个微型 GPT（0.5M 参数级） | [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) |
| 5-6 | 在莎士比亚文本上训练 miniGPT | 用 nanoGPT 完整跑通训练+推理 | [nanoGPT 视频](https://www.bilibili.com/video/BV16cNEeXEer) |
| 7 | 总结 + GPT 系列论文概览（GPT-1/2/3） | 用训练好的模型生成文本 | - |

**GitHub 仓库**：
- ⭐96.6k [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) — 用 PyTorch 从零实现 ChatGPT，配有同名书籍
- ⭐5.2k [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) — Andrej Karpathy 的 nanoGPT 教程（视频+代码）

**B站视频**：
- [Andrej Karpathy 讲解 GPT 大模型](https://www.bilibili.com/video/BV16cNEeXEer)（31万播放，必看！）

---

### 第3周：预训练与 Scaling

**目标**：理解大模型为什么大，预训练的全流程

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1-2 | LLaMA 论文精读：RMS Norm、RoPE、SwiGLU | 对比 GPT 和 LLaMA 架构差异 | [LLaMA 论文](https://arxiv.org/abs/2302.13971) |
| 3 | Scaling Laws（Kaplan / Chinchilla）| 理解计算最优训练的数学关系 | [Scaling Laws 论文](https://arxiv.org/abs/2001.08361) |
| 4 | 混合精度训练（FP16/BF16）、Gradient Checkpointing | 配置混合精度训练环境 | HuggingFace Transformers 文档 |
| 5 | 分布式训练概览：DP、DDP、FSDP、TP、PP | 理解但不要求实战 | [HuggingFace 分布式教程](https://huggingface.co/docs/transformers/perf_train_gpu_many) |
| 6-7 | 数据工程：数据清洗、配比、去重、去污染 | 用 HuggingFace Datasets 处理一个语料集 | - |

**B站视频**：
- [AI大模型全栈通关系列 — 卢菁博士](https://www.bilibili.com/video/BV1MK25BBEaA)（32万播放）

---

### 第4周：微调与高效训练

**目标**：掌握 SFT 和 LoRA 微调，能独立完成一个模型微调

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1-2 | SFT（有监督微调）原理、数据格式（Alpaca/ShareGPT） | 用 HuggingFace `trl` 对 Qwen2-0.5B 做 SFT | [trl 文档](https://huggingface.co/docs/trl/) |
| 3-4 | LoRA 原理（低秩分解的核心思想）| 用 PEFT 库对模型做 LoRA 微调 | [LoRA 论文](https://arxiv.org/abs/2106.09685) |
| 5 | QLoRA（量化+LoRA）、Prefix Tuning、Prompt Tuning | QLoRA 微调实验 | - |
| 6-7 | 完整实战：SFT → LoRA → 评测（跑通全流程） | 在 TruthfulQA/AlpacaEval 上评测微调效果 | [OpenCompass](https://github.com/open-compass/opencompass) |

**GitHub 仓库**：
- ⭐26.8k [HandsOnLLM/Hands-On-Large-Language-Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) — O'Reilly 官方配套代码
- ⭐51.1k [jingyaogong/minimind](https://github.com/jingyaogong/minimind) — 中文版"从零实现大模型"，3小时复现一个小模型
- ⭐12.9k [PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP) — 百度飞桨 NLP 工具库

---

### 第5周：对齐训练（RLHF / DPO）

**目标**：理解对齐的意义，掌握 RLHF 和 DPO

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1-2 | InstructGPT 论文精读：SFT → RM → PPO 三步 | 理解奖励模型训练流程 | [InstructGPT 论文](https://arxiv.org/abs/2203.02155) |
| 3-4 | PPO 算法核心：Policy Gradient、KL penalty | 用 trl 跑一个 RLHF 实验（小规模） | [trl RLHF 文档](https://huggingface.co/docs/trl/ppo_trainer) |
| 5 | DPO 论文精读：为什么能绕开奖励模型 | 用 trl 跑一个 DPO 对齐实验 | [DPO 论文](https://arxiv.org/abs/2305.18290) |
| 6 | RLHF vs DPO 对比、各自的优缺点 | - | - |
| 7 | Constitutional AI（Anthropic）| 阅读 Anthropic 对齐博客 | - |

---

### 第6周：推理策略与优化

**目标**：掌握各种推理方法，理解推理加速

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1 | Greedy / Beam Search / Top-p / Top-k / Temperature | 对比不同采样策略的效果 | - |
| 2 | Chain-of-Thought（CoT） + Few-shot | Prompt Engineering 实验 | [CoT 论文](https://arxiv.org/abs/2201.11903) |
| 3 | Self-Consistency、Tree-of-Thought、ReAct | 实现一个简单的 ReAct Agent | [ReAct 论文](https://arxiv.org/abs/2210.03629) |
| 4 | FlashAttention 论文精读 | 理解 IO-aware 优化思想 | [FlashAttention](https://arxiv.org/abs/2205.14135) |
| 5 | vLLM / PagedAttention | 部署一个 vLLM 推理服务 | [vLLM](https://github.com/vllm-project/vllm) |
| 6 | 模型量化：GPTQ / AWQ / GGUF | 用 llama.cpp 量化一个小模型 | [llama.cpp](https://github.com/ggerganov/llama.cpp) |
| 7 | 复习+总结前6周 | - | - |

---

### 第7周：RAG（检索增强生成）

**目标**：掌握 RAG 全流程

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1-2 | RAG 基础架构：Embedding → Retrieval → Generation | 用 LangChain 搭一个基础 RAG | [LangChain](https://github.com/langchain-ai/langchain) |
| 3 | 向量数据库：FAISS、Chroma、Milvus | 对比不同向量数据库的索引方法 | - |
| 4 | Advanced RAG：Query 重写、HyDE、多路召回 | 实现 Advanced RAG pipeline | - |
| 5 | RAG 评测：Faithfulness、Answer Relevance | 用 RAGAS 评测 RAG 系统 | [RAGAS](https://github.com/explodinggradients/ragas) |
| 6-7 | Graph RAG / Agentic RAG 简介 | - | [Microsoft GraphRAG](https://github.com/microsoft/graphrag) |

---

### 第8周：Agent 与综合实战

**目标**：理解 LLM Agent，完成一个综合项目

| 天 | 理论 | 动手 | 参考资源 |
|----|------|------|---------|
| 1-2 | Agent 架构：Planning、Memory、Tool Use | 用 LangChain 实现一个 Tool-calling Agent | - |
| 3-4 | Multi-Agent 系统、MCP 协议 | - | [AutoGen](https://github.com/microsoft/autogen) |
| 5-7 | 综合项目 | 选题建议：① 做一个 LLM 知识问答系统 ② 复现一篇大模型论文 ③ 搭建一个自动化评测 pipeline | - |

---

## 三、资源汇总

### GitHub 仓库（按优先级）

| 优先级 | 仓库 | 星标 | 用途 |
|--------|------|------|------|
| ⭐⭐⭐ | [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | 96.6k | 系统性从零实现 ChatGPT，最推荐的入门书 |
| ⭐⭐⭐ | [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) | 5.2k | 视频+代码，从零搭建 GPT，必做 |
| ⭐⭐⭐ | [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 51.1k | 中文版从零实现大模型，适合中文环境 |
| ⭐⭐⭐ | [HandsOnLLM/Hands-On-Large-Language-Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) | 26.8k | O'Reilly 书籍配套代码，结构清晰 |
| ⭐⭐ | [Hannibal046/Awesome-LLM](https://github.com/Hannibal046/Awesome-LLM) | 26.9k | 大模型论文、工具精选集合 |
| ⭐⭐ | [AiHubCN/Awesome-Chinese-LLM](https://github.com/AiHubCN/Awesome-Chinese-LLM) | 22.6k | 中文大模型资源大全 |
| ⭐⭐ | [fighting41love/funNLP](https://github.com/fighting41love/funNLP) | 81k | NLP 中文资源大全 |
| ⭐ | [PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP) | 12.9k | 百度的 NLP 工具库，国产方案 |

### B站视频（按推荐顺序）

| 优先级 | 视频 | UP主 | 播放量 | 适合阶段 |
|--------|------|------|--------|---------|
| ⭐⭐⭐ | [Andrej Karpathy 讲解 GPT 大模型](https://www.bilibili.com/video/BV16cNEeXEer) | KrillinAI小光 | 31万 | 第2周 nanoGPT |
| ⭐⭐⭐ | [Transformer 模型详解](https://www.bilibili.com/video/BV1gY4y1d7nk) | 卢菁博士 | 75万 | 第1周 Transformer |
| ⭐⭐⭐ | [注意力机制和 Transformer 详解](https://www.bilibili.com/video/BV1v3411r78R) | Python人工智能大数据 | 58万 | 第1周 Transformer |
| ⭐⭐ | [AI大模型全栈通关系列](https://www.bilibili.com/video/BV1MK25BBEaA) | 卢菁博士 | 32万 | 第3-8周系统学习 |
| ⭐⭐ | [WhynotTV GPT/RL 访谈](https://www.bilibili.com/video/BV1darmBcE4A) | WhynotTV | 111万 | 拓展视野 |
| ⭐ | [大模型微调实战教程](https://www.bilibili.com/video/BV1VL411d7NF) | 卢菁博士 | 32万 | 第4周微调 |
| ⭐ | [Ollama本地大模型部署](https://www.bilibili.com/video/BV1pHCJYkEns) | 程序员大模型教程 | 4万 | 第6周部署 |

> 另外强烈推荐 B站搜索"**跟李沐学AI**"，李沐（Amazon AI 首席科学家）的系列课程质量极高，包括《动手学深度学习》、《论文精读》等。

### 书籍

| 书名 | 说明 |
|------|------|
| 《动手学深度学习》(d2l.ai) | 李沐经典教材，中文版免费：[zh.d2l.ai](https://zh.d2l.ai/) |
| 《Build a Large Language Model (From Scratch)》 | Sebastian Raschka 著，rasbt/LLMs-from-scratch 配套书籍 |
| 《Hands-On Large Language Models》 | Jay Alammar 和 Maarten Grootendorst 著，O'Reilly 出版 |

### 论文阅读清单（按阶段）

| 阶段 | 论文 | 关键内容 |
|------|------|---------|
| 第1周 | "Attention Is All You Need" | Transformer 原始论文 |
| 第2周 | GPT-1 / GPT-2 | 自回归语言模型 |
| 第3周 | LLaMA / Scaling Laws | 高效架构 + 扩展定律 |
| 第4周 | LoRA | 参数高效微调 |
| 第5周 | InstructGPT / DPO | RLHF 对齐训练 |
| 第6周 | Chain-of-Thought / FlashAttention | 推理策略 + 效率优化 |
| 第7周 | RAG 原始论文 | 检索增强生成 |
| 第8周 | ReAct | LLM Agent 推理 |

---

## 四、学习建议

1. **先动手再追问**：每学一个概念，立刻写代码跑通，不要只看不练。
2. **模型从小做起**：先用 0.5B 参数的小模型（Qwen2-0.5B、GPT-2 等），跑通全流程再换大的。
3. **GPU 不够用 Colab/算力平台**：Google Colab（免费 T4）、AutoDL（国产便宜算力）、魔搭社区。
4. **记笔记输出**：建议开一个 GitHub 仓库或博客记录学习笔记，后面找导师沟通时也是很好的材料。
5. **跟导师节奏**：前8周打好基础后，第9周起就可以跟导师要组里论文来读了，边读边补安全方向的知识。

---

> 生成日期：2026年6月4日 | 资源来源：GitHub API + B站搜索