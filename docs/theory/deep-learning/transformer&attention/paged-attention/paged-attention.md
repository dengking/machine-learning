PagedAttention 是由**加州大学伯克利分校（UC Berkeley）Sky Computing 实验室的 Woosuk Kwon、Zhuohan Li 等研究团队**于 2023 年发明并提出的。

他们将其核心研究成果发表在了经典论文 [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org)（发表于 SOSP 2023）中，并同步开源了大语言模型推理引擎 [vLLM](https://github.com)。

### 论文核心作者团队
*   **第一作者 / 主要发明人：** Woosuk Kwon、Zhuohan Li（两人均为加州大学伯克利分校博士生，也是 vLLM 项目的核心创始人）。
*   **共同作者：** Siyuan Zhuang、Ying Sheng、Lianmin Zheng（郑林敏）、Cody Hao Yu（俞豪）。
*   **指导教授：** Joseph E. Gonzalez、Hao Zhang（张昊）、Ion Stoica。

### 核心贡献简介
PagedAttention 借鉴了操作系统中 **虚拟内存与分页（Paging）** 的经典思想，将大模型推理时的 KV Cache（键值缓存）划分为固定大小的块（Block），允许它们存储在非连续的**物理显存**中，从而几乎消除了显存碎片浪费，大幅提升了 LLM 的推理吞吐量。
