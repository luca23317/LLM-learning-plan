# 大模型（LLM）零基础学习计划

> 导师：冯君（华科）| 方向：AI 安全 | 当前水平：Python 遗忘、PyTorch 零基础
> 总时长：约 16 周（4 个月），日均 2-4 小时

---

## 学习路线总览

```
预备阶段          第一阶段            第二阶段            第三阶段
(第1-4周)        (第5-8周)          (第9-12周)         (第13-16周)
  ↓                ↓                  ↓                  ↓
Python基础       Transformer      微调 + 对齐        RAG + Agent
  ↓            + 预训练原理       + 推理优化         + 转向安全
PyTorch入门   + nanoGPT实战
```

---

## 预备阶段：Python + PyTorch 基础（第1-4周）

> 这是最关键的打地基阶段，不要跳步。LLM 所有代码都是 Python + PyTorch 写的。

### 第1-2周：Python 基础

**目标**：能独立写 Python 脚本处理数据、调用 API。

| 天 | 内容 | 动手练习 | 参考资源 |
|----|------|---------|---------|
| 1-2 | Python 安装、变量、数据类型、条件判断、循环 | 写猜数字游戏、打印九九乘法表 | 小甲鱼视频 P1-P10 |
| 3-4 | 列表、元组、字典、集合、字符串操作 | 学生成绩管理小脚本 | 小甲鱼视频 P11-P20 |
| 5-6 | 函数、lambda、列表推导式、文件读写 | 写一个文本词频统计器 | 小甲鱼视频 P21-P30 |
| 7-8 | 面向对象入门（类、继承）、异常处理 | 写一个简单的图书管理系统 | 小甲鱼视频 P31-P40 |
| 9-10 | pip 安装包、import 导入、虚拟环境 | 用 requests 爬一个网页 | 小甲鱼视频 P41-P50 |
| 11-12 | NumPy 基础（数组操作、矩阵运算、广播） | 实现一个简单的线性回归 | NumPy 官方教程 |
| 13-14 | 复习 + 综合练习 | 完成一个小项目：CSV 数据分析并可视化 | - |

> **不用把所有 Python 语法都记住**，重点是：列表/字典操作、函数、文件读写、NumPy 数组。后面用到不会的再查。

**核心资源**：
- 🎬 [小甲鱼 Python 零基础入门](https://www.bilibili.com/video/BV1xs411Q799)（1790万播放，节奏慢适合零基础）
- 📖 [Python Crash Course (pcc_3e)](https://github.com/ehmatthes/pcc_3e) — 配套练习代码
- 📖 [Python 官方教程中文版](https://docs.python.org/zh-cn/3/tutorial/)

---

### 第3-4周：PyTorch 入门 + 机器学习基础

**目标**：能用 PyTorch 搭建简单神经网络，理解训练流程。

| 天 | 内容 | 动手练习 | 参考资源 |
|----|------|---------|---------|
| 1-2 | PyTorch 张量操作（创建、索引、运算、GPU） | 用 PyTorch 实现 NumPy 中做过的操作 | 土堆视频 P1-P8 |
| 3-4 | 自动求导（autograd）、计算图 | 手动实现梯度下降 | 土堆视频 P9-P12 |
| 5-6 | Dataset、DataLoader、数据加载流程 | 加载 MNIST 数据集 | 土堆视频 P13-P16 |
| 7-8 | nn.Module、线性层、激活函数、损失函数 | 搭一个 MLP 做手写数字识别 | 土堆视频 P17-P22 |
| 9-10 | 训练循环：forward → loss → backward → optimizer.step | 完整训练一个分类器并可视化 loss | 土堆视频 P23-P27 |
| 11-12 | 卷积神经网络 CNN 入门 | 用 CNN 提升 MNIST 准确率 | 土堆视频 P28-P32 |
| 13-14 | 复习 + 综合练习 | 自己从零搭一个文本分类模型 | - |

**核心资源**：
- 🎬 [PyTorch 深度学习快速入门教程 — 我是土堆](https://www.bilibili.com/video/BV1hE411t7RN)（813万播放，公认最好的 PyTorch 中文入门）
- 📖 [动手学深度学习 (d2l-zh)](https://zh.d2l.ai/) — 李沐经典教材，中文免费

> **预备阶段结束时的能力检查**：能独立用 PyTorch 写完"加载数据 → 定义模型 → 训练 → 评估"的完整流程。

---

## 第一阶段：Transformer + 小型 LLM 实战（第5-8周）

### 第5周：Transformer 架构彻底搞懂

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | "Attention Is All You Need" 论文 + 图解博客 | 画 Attention 计算流程图 |
| 3-4 | Self-Attention、Multi-Head Attention 数学推导 | 手写 Scaled Dot-Product Attention 代码 |
| 5-6 | FFN、LayerNorm、残差连接、Positional Encoding | 完整实现 Transformer Encoder Block |
| 7 | Decoder、Causal Mask、Cross-Attention | 实现一个 mini Encoder-Decoder |

**B站视频**：
- [Transformer 详解 — 卢菁博士](https://www.bilibili.com/video/BV1gY4y1d7nk)（75万播放）
- [注意力机制和 Transformer 详解](https://www.bilibili.com/video/BV1v3411r78R)（58万播放）
- 📄 [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

---

### 第6周：Tokenizer + nanoGPT

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | BPE / WordPiece Tokenizer 原理 | 训练一个 mini BPE tokenizer |
| 3-4 | GPT-2 架构：Embedding → Transformer Blocks → LM Head | 从零搭建微型 GPT |
| 5-6 | 用莎士比亚文本训练 nanoGPT | 跑通训练+生成文本 |
| 7 | Andrej Karpathy 视频跟练、复习 | 逐行理解 nanoGPT 代码 |

**核心资源**：
- ⭐96.6k [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) — 从零实现 ChatGPT（主教材）
- ⭐5.2k [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) — 代码+视频
- 🎬 [Andrej Karpathy 讲解 GPT](https://www.bilibili.com/video/BV16cNEeXEer)（31万播放，必看！）

---

### 第7周：预训练与 Scaling

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | GPT-1/2/3 论文概览 | 总结三篇论文核心贡献 |
| 3-4 | LLaMA 论文：RMS Norm、RoPE、SwiGLU | 对比 GPT vs LLaMA 架构 |
| 5 | Scaling Laws（Kaplan / Chinchilla）| 理解计算最优训练 |
| 6-7 | 数据工程：清洗、配比、去重 | 用 HuggingFace Datasets 处理语料 |

---

### 第8周：微调实战（重点动手周）

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | SFT 原理 + Alpaca/ShareGPT 数据格式 | 准备微调数据集 |
| 3-4 | LoRA 原理（低秩分解） | 对 Qwen2-0.5B 做 LoRA 微调 |
| 5 | QLoRA、量化原理 | QLoRA 实验 |
| 6-7 | 完整实战：SFT → LoRA → 评测 | 评测微调效果 |

**资源**：
- ⭐51.1k [jingyaogong/minimind](https://github.com/jingyaogong/minimind) — 中文从零实现大模型
- ⭐26.8k [HandsOnLLM/Hands-On-Large-Language-Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models)

---

## 第二阶段：对齐 + 推理 + 部署（第9-12周）

### 第9周：RLHF / DPO 对齐训练

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | InstructGPT 论文精读 | 理解 SFT→RM→PPO 三步 |
| 3-4 | PPO 算法核心 | 小规模 RLHF 实验 |
| 5-6 | DPO 原理（为什么绕过奖励模型） | DPO 对齐实验 |
| 7 | RLHF vs DPO 对比 | - |

📄 [InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290)

---

### 第10周：推理策略

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | Greedy / Beam Search / Top-p / Temperature | 对比采样效果 |
| 3-4 | Chain-of-Thought + Few-shot Prompting | Prompt Engineering 实验 |
| 5-6 | Self-Consistency、ReAct | 实现简单 ReAct Agent |
| 7 | 复习 | - |

---

### 第11周：推理优化与部署

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | FlashAttention 原理 | 安装使用 FlashAttention |
| 3-4 | vLLM / PagedAttention | 部署 vLLM 推理服务 |
| 5-6 | 模型量化（GPTQ/AWQ/GGUF） | 用 llama.cpp 量化模型 |
| 7 | KV Cache、Speculative Decoding | - |

---

### 第12周：RAG + 内存 + 向量检索

| 天 | 内容 | 动手 |
|----|------|------|
| 1-2 | RAG 基础架构 | 用 LangChain 搭基础 RAG |
| 3-4 | Advanced RAG（HyDE、多路召回） | 实现 Advanced RAG |
| 5-6 | Graph RAG / Agentic RAG | - |
| 7 | RAGAS 评测 | 评测 RAG 系统 |

---

## 第三阶段：Agent + 转向安全（第13-16周）

### 第13周：LLM Agent

| 天 | 内容 | 动手 |
|----|------|------|
| 1-3 | Agent 架构：Planning / Memory / Tool Use | 实现 Tool-calling Agent |
| 4-6 | Multi-Agent 系统 | - |
| 7 | 综合复习 | - |

📄 [ReAct](https://arxiv.org/abs/2210.03629)

---

### 第14-16周：转向 AI 安全

> 基础打牢后，跟导师要组里论文，开始安全方向研究。

| 周 | 内容 |
|----|------|
| 第14周 | LLM 安全全景：Jailbreak、Prompt Injection、对齐失效、幻觉 |
| 第15周 | 安全攻击与防御：GCG 攻击、Red Teaming、安全对齐训练 |
| 第16周 | 深入导师方向：读组里论文 → 复现实验 → 找研究方向 |

---

## 资源汇总

### 🎬 B站视频总表

| 优先级 | 视频 | UP主 | 播放量 | 阶段 |
|--------|------|------|--------|------|
| ⭐⭐⭐ | [小甲鱼 Python 零基础](https://www.bilibili.com/video/BV1xs411Q799) | IT私塾 | 1790万 | 预备·Python |
| ⭐⭐⭐ | [PyTorch 深度学习入门](https://www.bilibili.com/video/BV1hE411t7RN) | 我是土堆 | 813万 | 预备·PyTorch |
| ⭐⭐⭐ | [吴恩达机器学习](https://www.bilibili.com/video/BV164411b7dx) | 吴恩达 | 515万 | 预备·ML |
| ⭐⭐⭐ | [Andrej Karpathy 讲解 GPT](https://www.bilibili.com/video/BV16cNEeXEer) | KrillinAI小光 | 31万 | 第6周 |
| ⭐⭐⭐ | [Transformer 详解](https://www.bilibili.com/video/BV1gY4y1d7nk) | 卢菁博士 | 75万 | 第5周 |
| ⭐⭐ | [注意力机制+Transformer](https://www.bilibili.com/video/BV1v3411r78R) | Python人工智能大数据 | 58万 | 第5周 |
| ⭐⭐ | [AI大模型全栈通关系列](https://www.bilibili.com/video/BV1MK25BBEaA) | 卢菁博士 | 32万 | 第5-13周 |
| ⭐ | [大模型微调实战](https://www.bilibili.com/video/BV1VL411d7NF) | 卢菁博士 | 32万 | 第8周 |
| ⭐ | [2026全套AI课程](https://www.bilibili.com/video/BV1QK41zFETe) | 深度学习教程 | 135万 | 可选参考 |

> 另外推荐 B站搜索「**跟李沐学AI**」和「**同济子豪兄**」，前者有《动手学深度学习》+论文精读系列，后者有大量 AI 科普和入门视频。

### 📦 GitHub 仓库总表

| 优先级 | 仓库 | 星标 | 阶段 | 用途 |
|--------|------|------|------|------|
| ⭐⭐⭐ | [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | 96.6k | 第6-8周 | 主教材：从零实现 LLM |
| ⭐⭐⭐ | [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) | 5.2k | 第6周 | 必做：手写 nanoGPT |
| ⭐⭐⭐ | [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 51.1k | 第8周 | 中文版从零实现 |
| ⭐⭐⭐ | [HandsOnLLM/Hands-On-Large-Language-Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) | 26.8k | 第6-8周 | O'Reilly 配套代码 |
| ⭐⭐ | [ehmatthes/pcc_3e](https://github.com/ehmatthes/pcc_3e) | 2.3k | 预备 | Python Crash Course 代码 |
| ⭐⭐ | [Hannibal046/Awesome-LLM](https://github.com/Hannibal046/Awesome-LLM) | 26.9k | 全阶段 | 论文工具合集 |
| ⭐⭐ | [AiHubCN/Awesome-Chinese-LLM](https://github.com/AiHubCN/Awesome-Chinese-LLM) | 22.6k | 全阶段 | 中文大模型资源 |
| ⭐ | [PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP) | 12.9k | 第8周 | 国产 NLP 工具库 |

### 📖 推荐书籍

| 书名 | 说明 | 阶段 |
|------|------|------|
| 《Python编程：从入门到实践》第3版 | 零基础 Python 首选 | 预备 |
| 《动手学深度学习》(d2l.ai) | 李沐著，中文免费 | 预备-第1阶段 |
| 《Build a Large Language Model (From Scratch)》 | Sebastian Raschka 著 | 第1-2阶段 |
| 《Hands-On Large Language Models》 | O'Reilly 出版 | 第1-2阶段 |

---

## 每日时间建议

| 阶段 | 每日时长 | 节奏 |
|------|---------|------|
| 预备（第1-4周） | **2-3 小时** | 以看视频+写代码为主，压力小 |
| 第一阶段（第5-8周） | **3-4 小时** | 理论+动手各半 |
| 第二阶段（第9-12周） | **3-4 小时** | 动手为主 |
| 第三阶段（第13-16周） | **3-5 小时** | 科研节奏 |

---

## 关键原则

1. **先动手后深究**：看了视频立刻写代码，不要只看不练。Python 基础阶段尤其如此。
2. **模型从小做起**：先用 Qwen2-0.5B / GPT-2 等小模型，跑通了再换大的。
3. **不会的随时查**：Python 函数忘了很正常，搜索引擎和 ChatGPT 是你的助手。
4. **GPU 不够用云平台**：Google Colab（免费 T4）、AutoDL（国产便宜）、魔搭社区。
5. **阶段性总结输出**：每完成一个阶段，整理一篇笔记或博客，方便回顾和与导师沟通。
6. **不要被论文数量吓到**：第一阶段只需要读 3-5 篇核心论文，不是 50 篇。

---

> 生成日期：2026年6月4日 | 数据来源：GitHub API + B站搜索