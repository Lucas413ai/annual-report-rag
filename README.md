<div align="center">

# 📊 Enterprise RAG 知识库问答系统

**面向企业年报的智能文档问答平台**

基于 `DeepSeek v4 Flash` + `BGE-M3` + `双层语义切片` + `混合检索` + `Rerank 精排` + `自适应策略路由` 的端到端 RAG 系统

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13%20(CUDA)-orange.svg)](https://pytorch.org/)
[![中文准确率](https://img.shields.io/badge/中文准确率-100%25-brightgreen.svg)](README.md)
[![英文准确率](https://img.shields.io/badge/英文准确率-100%25-brightgreen.svg)](README.md)
[![防幻觉](https://img.shields.io/badge/N%2FA检测-100%25-success.svg)](README.md)

</div>

---

## 📑 目录

- [一、项目简介](#一项目简介)
- [二、核心指标一览](#二核心指标一览)
- [三、系统架构](#三系统架构)
- [四、技术亮点详解](#四技术亮点详解)
  - [亮点 1：版面感知的 PDF 解析](#亮点-1版面感知的-pdf-解析)
  - [亮点 2：双层语义切片（Small-to-Big）](#亮点-2双层语义切片small-to-big)
  - [亮点 3：三管齐下的 Query 改写](#亮点-3三管齐下的-query-改写)
  - [亮点 4：混合检索 + RRF 融合](#亮点-4混合检索--rrf-融合)
  - [亮点 5：Cross-Encoder Rerank 精排](#亮点-5cross-encoder-rerank-精排)
  - [亮点 6：结构化输出 + 防幻觉机制](#亮点-6结构化输出--防幻觉机制)
  - [亮点 7：工程化细节（表格保护、数字修复、模型共享）](#亮点-7工程化细节表格保护数字修复模型共享)
  - [亮点 8：自适应策略路由器（Query Router）](#亮点-8自适应策略路由器query-router)
  - [亮点 9：对比题专用管道（Comparison Pipeline）](#亮点-9对比题专用管道comparison-pipeline)
  - [亮点 10：公司感知检索增强](#亮点-10公司感知检索增强)
- [五、快速开始](#五快速开始)
- [六、测试评估结果](#六测试评估结果)
- [七、项目文件结构](#七项目文件结构)
- [八、项目心得与踩坑记录](#八项目心得与踩坑记录)
- [九、未来优化方向](#九未来优化方向)

---

## 一、项目简介

### 背景与动机

企业在经营过程中产生海量结构化文档——年报、财报、招股书、合同。传统关键词检索面对**精准问答**需求时力不从心：

> **场景**：分析师想快速从 11 家上市公司年报中查到某项财务数据。
>
> - ❌ **传统搜索**：输入"德明利2024年营收" → 返回几十页无关内容，人工翻阅
> - ✅ **RAG 系统**：直接返回 `4,772,546,275.05 元 [1] (德明利年报 p32)`，带引用、可溯源

本项目构建了一个**企业级 RAG（Retrieval-Augmented Generation）知识库系统**，支持中英文年报 PDF 的端到端问答。它不仅是一个"能跑通的 Demo"，更是一套经过真实评测数据验证、考虑了诸多工程细节的完整方案。

### 核心能力

| 能力 | 说明 |
|------|------|
| 📄 **智能文档解析** | 版面感知解析（坐标排序、页眉页脚去除、表格 Markdown 化、数字断行修复） |
| ✂️ **语义切片** | 基于嵌入相似度的双层分块（父子块 Small-to-Big），表格不可分割 |
| 🔍 **混合检索** | FAISS 稠密向量 + BM25 稀疏检索 + RRF 倒数排名融合 |
| 🔄 **Query 改写** | HyDE 假设文档 + Multi-Query 多角度扩展 + 关键词同义词扩展 |
| 🧭 **策略路由** | 纯正则分类器，按问题类型动态编排检索策略，省 API 调用、提速 28% |
| 🎯 **精排重排序** | Cross-Encoder 逐对相关性计算（bge-reranker-v2-m3） |
| 🤖 **答案生成** | DeepSeek v4 Flash 结构化输出 + 强制引用标注 + N/A 防幻觉 |
| 🌐 **中英双语** | 同一套架构无缝切换中英文知识库，模型共享零重复开销 |
| 💻 **可视化界面** | Gradio 三 Tab 界面（知识库管理 / 问答对话 / 检索过程可视化） |

### 一句话技术栈

```
PDF ──[PyMuPDF 版面解析]──▶ 双层语义切片 ──[BGE-M3 GPU 向量化]──▶ FAISS + BM25
                                                                          │
用户问题 ──[策略路由]──▶ [Query改写]──▶ 混合检索 ──[RRF融合]──▶ Small-to-Big ──▶ Rerank ──▶ DeepSeek 生成带引用答案
              │
              └──对比题──▶ [按公司拆解]──▶ 独立检索+分司Rerank ──▶ 指标强制选入 ──▶ 生成
```

---

## 二、核心指标一览

### 检索质量（Enterprise RAG Challenge 评测）

| 评测集 | 题量 | 值准确率 | 引用准确率 | 综合得分 | 防幻觉（N/A 检测） | 平均耗时/题 |
|--------|:----:|:--------:|:----------:|:--------:|:------------------:|:-----------:|
| 🇨🇳 **中文年报**（11 家 A 股公司） | 14 | **100%** (14/14) | ~95% | **1.48 / 2.0** | **100%** (2/2) | 8.6s |
| 🇺🇸 **英文年报**（20 家美股公司，ERC round1） | 40 | **100%** (40/40) | 98% | **1.49 / 2.0** | **100%** (34/34) | 9.7s |

### 索引规模

| 维度 | 中文知识库 | 英文知识库（ERC） |
|------|:---------:|:----------------:|
| PDF 数量 | 11 份（16MB） | 20 份 |
| 解析页数 | 892 页 | ~6000 页 |
| 父块数量 | 2548 | 3769 |
| 子块数量 | 7721 | 4073 |
| 向量化耗时（GPU） | ~231s | ~5min |

---

## 三、系统架构

### 3.1 整体架构分层

系统按职责划分为四层：**用户层 / RAG 管道层 / 模型层 / 存储层**。RAG 管道层是核心，内部采用流水线（Pipeline）模式，每个环节职责单一、可独立替换。

```mermaid
graph TB
    subgraph UserLayer["👤 用户接入层"]
        direction LR
        WEB["Gradio Web 界面<br/>知识管理 / 问答 / 检索可视化"]
        API["Python API<br/>RAGPipeline.ask() / search()"]
    end

    subgraph PipelineLayer["⚙️ RAG 管道层（流水线编排）"]
        direction LR
        RT["⓪ 策略路由<br/>问题分类<br/>动态编排组件"]
        QR["① Query 改写<br/>HyDE + Multi-Query<br/>+ 关键词扩展"]
        HY["② 混合检索<br/>FAISS 稠密<br/>+ BM25 稀疏"]
        RRF["③ RRF 融合<br/>倒数排名融合<br/>去重 Top-40"]
        EXP["④ Small-to-Big<br/>子块→父块映射<br/>上下文扩展"]
        RR["⑤ Rerank 精排<br/>Cross-Encoder<br/>Top-8"]
        GEN["⑥ LLM 生成<br/>结构化输出<br/>引用标注"]
        RT --> QR --> HY --> RRF --> EXP --> RR --> GEN
    end

    subgraph ModelLayer["🤖 模型层（多语言共享）"]
        direction LR
        BGE["BGE-M3<br/>Embedding (1024维)<br/>GPU 加速"]
        RE["bge-reranker-v2-m3<br/>Cross-Encoder"]
        DS["DeepSeek v4 Flash<br/>LLM 生成"]
    end

    subgraph StorageLayer["💾 存储层（双库隔离）"]
        direction LR
        FAISS[(FAISS 索引<br/>IndexFlatIP)]
        BM25[(BM25 倒排<br/>jieba/英文分词)]
        PARENT[(父块存储<br/>parents_all.json)]
        MAP[(父子映射<br/>child_to_parent.json)]
    end

    UserLayer --> PipelineLayer
    QR -.调用.-> DS
    HY -.编码.-> BGE
    RR -.精排.-> RE
    GEN -.生成.-> DS
    HY --> FAISS
    HY --> BM25
    EXP --> PARENT
    EXP --> MAP

    style UserLayer fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style PipelineLayer fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    style ModelLayer fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px
    style StorageLayer fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```

### 3.2 端到端问答时序

一次完整问答从用户提问到返回带引用答案的全过程。每个阶段都记录了耗时，用于性能分析。

```mermaid
sequenceDiagram
    participant U as 👤 用户
    participant T as ⓪ 策略路由
    participant Q as ① Query改写
    participant H as ② 混合检索
    participant F as ③ RRF融合
    participant E as ④ Small-to-Big
    participant R as ⑤ Rerank
    participant L as ⑥ LLM生成

    U->>T: "德明利2024年营收？"
    activate T
    Note over T: 正则分类：财务数字题<br/>→ 启用摘要页注入<br/>→ 跳过 HyDE+Multi-Query（省2次API）
    T-->>Q: 路由策略 + 参数配置
    deactivate T

    activate Q
    Note over Q: 按路由策略执行改写<br/>关键词扩展补同义词<br/>（简单题跳过 HyDE/MQ）
    Q-->>H: 改写后查询
    deactivate Q

    activate H
    Note over H: BGE-M3 向量 cosine (FAISS)<br/>jieba 分词 BM25 打分<br/>各自取 Top-30
    H-->>F: 稠密+稀疏两组结果
    deactivate H

    activate F
    Note over F: RRF = Σ 1/(60+rank_i)<br/>跨查询去重合并
    F-->>E: Top-40 子块
    deactivate F

    activate E
    Note over E: child_id → parent_id 映射<br/>多个子块归并同一父块<br/>保留命中信息用于引用
    E-->>R: 15-25 个父块候选
    deactivate E

    activate R
    Note over R: Cross-Encoder 逐对<br/>(query, doc) 相关性打分
    R-->>L: Top-8 父块上下文
    deactivate R

    activate L
    Note over L: 注入 [1][2]..[8] 上下文<br/>约束答案格式 + 强制引用<br/>上下文不足则输出 N/A
    L-->>U: "4,772,546,275.05元[1]<br/>(德明利年报 p32)"
    deactivate L
```

### 3.3 索引构建数据流（离线）

PDF 到可检索索引的离线构建流程。中英文使用完全相同的管道，仅分词策略和 Prompt 语言不同。

```mermaid
flowchart LR
    subgraph In["📥 原始输入"]
        PDF["年报 PDF<br/>文字版 + 表格 + 扫描件"]
    end

    subgraph Parse["📄 版面感知解析"]
        P1["PyMuPDF dict 模式<br/>获取文字块坐标"]
        P2["坐标排序<br/>还原阅读顺序"]
        P3["页眉页脚检测<br/>顶部/底部 6% 区域去除"]
        P4["表格提取<br/>find_tables → Markdown"]
        P5["数字断行修复<br/>合并被拆散的金额"]
        P1 --> P2 --> P3 --> P4 --> P5
    end

    subgraph Chunk["✂️ 双层语义切片"]
        C1["句子分割<br/>识别章节标记"]
        C2["BGE-M3 句子编码<br/>表格整体编码"]
        C3["父块切分<br/>相似度<0.5"]
        C4["子块切分<br/>相似度<0.75<br/>复用句子向量"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph Idx["🔍 索引构建"]
        I1["子块向量化<br/>GPU batch=32"]
        I2["FAISS IndexFlatIP<br/>L2归一化内积"]
        I3["BM25 倒排<br/>jieba/英文分词"]
        I4["父子映射表<br/>JSON 持久化"]
        I1 --> I2
        I1 --> I3
        C4 --> I4
    end

    PDF --> Parse --> Chunk --> Idx

    style In fill:#e3f2fd,stroke:#1565c0
    style Parse fill:#fff3e0,stroke:#ef6c00
    style Chunk fill:#fce4ec,stroke:#c62828
    style Idx fill:#e8f5e9,stroke:#2e7d32
```

---

## 四、技术亮点详解

### 亮点 1：版面感知的 PDF 解析

**问题**：年报 PDF 排版复杂，直接用 `get_text("text")` 会出现表格数据被打散、多栏内容交叉混乱、页眉页脚污染切块等问题。

**解决方案（v2 重写）**：

```mermaid
flowchart TD
    RAW["原始 PDF 页面"] --> DICT["get_text('dict')<br/>获取每个文字块的 bbox 坐标"]
    DICT --> SORT["按 (y, x) 坐标排序<br/>还原人类阅读顺序"]
    SORT --> HF{"页眉页脚检测"}
    HF -->|"位于顶部/底部6%区域<br/>且多页重复"| DROP["丢弃（如'XX公司2025年报'、'N/207'）"]
    HF -->|正文| TBL{"是否表格区域?"}
    TBL -->|是| MD["find_tables()<br/>转 Markdown 保留行列结构"]
    TBL -->|否| NUM["数字断行修复<br/>合并 '80,624,401.3 7'→'.37'"]
    MD --> OUT["结构化 PageDocument<br/>{page_num, text, tables, metadata}"]
    NUM --> OUT

    style RAW fill:#e3f2fd,stroke:#1565c0
    style OUT fill:#e8f5e9,stroke:#2e7d32
    style DROP fill:#ffcdd2,stroke:#c62828
```

**关键技术点：**
- **坐标排序**：用文字块的 `(x, y)` 坐标而非 PDF 内部存储顺序来排列，解决多栏混乱
- **页眉页脚去除**：基于位置（顶部/底部 6%）+ 内容重复性双重判断，从源头消除噪声
- **表格 Markdown 化**：`find_tables()` 提取表格后转成 Markdown，LLM 能正确理解"哪个数字对应哪个指标"
- **表格区域排除**：表格从正文中剔除，避免同一段内容出现两次
- **噪声页标记**：检测目录页、空白页，标记 `page_type` 供下游过滤
- **数字断行修复**：年报长金额常被排版软换行打断（如 `80,624,401.3 7`），用正则多轮合并回正常数字

---

### 亮点 2：双层语义切片（Small-to-Big）

**核心矛盾**：固定长度切片两难——切块太大检索精度低（噪声多），切块太小 LLM 上下文不完整（缺信息）。

**解决方案**：父子块架构。**小块检索（精度）、大块使用（完整）**。

```mermaid
graph TB
    subgraph Doc["📄 一个完整段落（约800字）"]
        SENT["句子1 → 句子2 → 句子3 → 句子4 → 句子5<br/>（每句已由 BGE-M3 编码为向量）"]
    end

    subgraph Level1["Level 1 · 父块切分（阈值 0.5 · 主题级）"]
        P["父块 #1：句子1~5 整体<br/>语义完整，作为 LLM 上下文"]
    end

    subgraph Level2["Level 2 · 子块切分（阈值 0.75 · 段落级）"]
        C1["子块 1.1<br/>句子1~2"]
        C2["子块 1.2<br/>句子3"]
        C3["子块 1.3<br/>句子4~5"]
    end

    Doc --> Level1 --> Level2
    C1 -.映射.-> P
    C2 -.映射.-> P
    C3 -.映射.-> P

    subgraph Use["🎯 检索时"]
        HIT["用户问题命中子块 1.2<br/>（精度高）"]
        EXP2["通过映射扩展为父块 #1<br/>（上下文完整送给 LLM）"]
        HIT --> EXP2
    end

    style Doc fill:#e3f2fd,stroke:#1565c0
    style Level1 fill:#fff3e0,stroke:#ef6c00
    style Level2 fill:#e8f5e9,stroke:#2e7d32
    style Use fill:#f3e5f5,stroke:#6a1b9a
```

**为什么这样设计阈值？**
- **父块阈值低（0.5）**：相似度低于 0.5 才切 → 块大，保证主题级完整
- **子块阈值高（0.75）**：相似度低于 0.75 就切 → 块小，检索更精准
- 阈值越高越容易触发切分，块越小

**零额外开销的精妙之处**：子块切分**复用**父块阶段已计算的句子向量，只在父块内部找更细的断点，不需要重新 embedding。

**表格不可分割保护**：检测到的表格作为整体"句子"，永远不会被切断。大表格 embedding 时截断至 1500 字符（防 CUDA OOM），但完整文本保留供 LLM 阅读。

**实际效果**：11 份年报 → **2548 父块 + 7721 子块**。

---

### 亮点 3：三管齐下的 Query 改写

**问题**：用户问题往往短而模糊（如"营收多少？"），直接检索召回率低。

**方案**：用 DeepSeek 对问题做三种改写，多角度覆盖，结果去重后并行检索。

```mermaid
flowchart TB
    Q["用户原始问题<br/>'德明利2024年营收？'"]

    Q --> HYDE["🔮 HyDE 假设文档嵌入"]
    Q --> MQ["🔀 Multi-Query 多问题拆解"]
    Q --> KE["🔑 关键词扩展"]

    HYDE --> HYDE_R["让 LLM '假装回答'生成一段<br/>与真实答案格式接近的假设文档<br/>用它的向量去检索（不用其内容当答案）"]
    MQ --> MQ_R["拆成 3 个角度子问题：<br/>①营业收入 ②2024财务数据 ③主营业务收入"]
    KE --> KE_R["补同义词增强 BM25：<br/>营收→营业收入/主营业务收入/销售收入"]

    HYDE_R --> FUSE["去重融合 → 5 条查询<br/>并行检索后聚合"]
    MQ_R --> FUSE
    KE_R --> FUSE

    style Q fill:#e3f2fd,stroke:#1565c0
    style HYDE fill:#fff3e0,stroke:#ef6c00
    style MQ fill:#fce4ec,stroke:#c62828
    style KE fill:#f3e5f5,stroke:#6a1b9a
    style FUSE fill:#e8f5e9,stroke:#2e7d32
```

**⚠️ 一个容易踩的坑**：改写器的 Prompt 语言**必须与知识库语言一致**。英文库里如果塞进中文假设文档，会严重污染向量检索。本项目中所有改写器都带 `lang` 参数，切换知识库时同步切换 Prompt 语言。

**与策略路由的协同**：并非所有问题都需要全套改写。路由器判定为"人名题"时，跳过 HyDE + Multi-Query，仅保留关键词扩展，省 2 次 API 调用，响应提速 28%。

---

### 亮点 4：混合检索 + RRF 融合

**为什么单一检索不够？** 稠密向量和稀疏检索各有盲区，互补才能兼顾语义理解和精确匹配。

| 检索方式 | 擅长 | 盲区 | 真实案例 |
|----------|------|------|----------|
| 🔵 **FAISS 稠密** | 语义理解、同义匹配 | 精确数字、专有名词 | "营收"语义能匹配"营业收入" |
| 🟢 **BM25 稀疏** | 关键词精确匹配 | 语义、同义词 | "德明利2024"精确命中表格数字 |

> **实测**："德明利2024年营业收入"——纯 FAISS 未命中表格数据，纯 BM25 精确命中。混合检索后两条线索互补，召回更稳。

**RRF（Reciprocal Rank Fusion）融合**：

```mermaid
flowchart LR
    subgraph D["稠密 Top-30"]
        D1["doc_A: rank=1"]
        D2["doc_B: rank=2"]
        D3["doc_C: rank=5"]
    end
    subgraph S["稀疏 Top-30"]
        S1["doc_B: rank=1"]
        S2["doc_C: rank=3"]
        S3["doc_D: rank=8"]
    end

    D --> RRF["RRF 融合<br/>score(d)=Σ 1/(60+rank_i)"]
    S --> RRF

    RRF --> RES["doc_B 最高（两榜都靠前）<br/>doc_C 次之<br/>按分数降序 Top-40"]

    style RRF fill:#fff3e0,stroke:#ef6c00
    style RES fill:#e8f5e9,stroke:#2e7d32
```

**为什么选 RRF 而非加权求和？**
- BM25 分数（如 8.5）和 cosine 分数（如 0.61）**量纲完全不同**，直接加权需要调参
- RRF **只看排名不看分数**，对分数尺度不敏感，鲁棒性强，学术界和工业界广泛采用，且**无需调参**（k=60 是标准值）

---

### 亮点 5：Cross-Encoder Rerank 精排

**检索 vs 精排的本质区别**：

```mermaid
flowchart TB
    subgraph BE["🔍 检索阶段 · Bi-Encoder（快但粗）"]
        BE1["query → 向量 q"]
        BE2["doc → 向量 d（可预计算存索引）"]
        BE3["q·d 内积打分<br/>速度快，适合从万级候选召回"]
        BE1 --> BE3
        BE2 --> BE3
    end

    subgraph CE["🎯 精排阶段 · Cross-Encoder（慢但准）"]
        CE1["[query, doc] 拼接"]
        CE2["一起过 Transformer<br/>token 级交互"]
        CE3["输出相关性分数<br/>精度高，但无法预计算"]
        CE1 --> CE2 --> CE3
    end

    BE3 -->|"Top-40 子块<br/>→扩展为15-25父块"| CE1
    CE3 -->|"Top-8"| LLM["送入 LLM"]

    style BE fill:#e3f2fd,stroke:#1565c0
    style CE fill:#fce4ec,stroke:#c62828
```

**设计逻辑**：Bi-Encoder 的 query 和 doc 各自独立编码、无交互，速度快但精度有限；Cross-Encoder 把 query 和 doc 拼在一起过 Transformer，token 级交互，精度高但慢。因此**只在少量候选（15-25个父块）上用 Cross-Encoder 精排**，是速度与精度的最优平衡。

**模型选择 `BAAI/bge-reranker-v2-m3`**：与 BGE-M3 同系列、语义空间一致、中英双语支持。

---

### 亮点 6：结构化输出 + 防幻觉机制

**RAG 最大的风险是 LLM 捏造答案**。本项目采用多层防护 + 鲁棒的结构化解析。

```mermaid
flowchart TD
    CTX{"检索上下文<br/>是否足够?"}
    CTX -->|否| NA["直接返回 N/A<br/>不浪费 API 调用"]
    CTX -->|是| BUILD["构建 Prompt<br/>注入 [1]~[8] 编号上下文"]
    BUILD --> CALL["调用 DeepSeek<br/>指数退避重试(应对429限流)"]
    CALL --> PARSE{"正则解析<br/>【答案】+【引用】"}
    PARSE -->|成功| MAP["引用编号 → PDF SHA1 + 页码"]
    PARSE -->|失败| RETRY["把格式错误反馈给 LLM<br/>要求按格式重答一次"]
    RETRY --> PARSE2{"二次解析"}
    PARSE2 -->|成功| MAP
    PARSE2 -->|仍失败| FALLBACK["兜底：原始返回当答案<br/>避免彻底失败"]
    FALLBACK --> MAP
    MAP --> OUT["带引用答案<br/>'47.7亿元[1]' + 来源溯源"]

    style CTX fill:#fff9c4,stroke:#f9a825
    style NA fill:#ffcdd2,stroke:#c62828
    style OUT fill:#e8f5e9,stroke:#2e7d32
    style RETRY fill:#fff3e0,stroke:#ef6c00
```

**四层防护：**

1. **Prompt 约束**：明确"只基于参考资料回答，禁止使用外部知识或编造"
2. **N/A 机制**：上下文为空直接返回 N/A；上下文不足时 LLM 输出 N/A，宁可不答也不编造
3. **格式严格约束**：按题型（number/name/boolean/names）约束输出，名称类强制"只写姓名不加头衔"
4. **强制引用标注**：答案必须标 `[n]`，映射回具体 PDF 文件 + 页码，可溯源

**结构化解析的鲁棒性设计**：让 LLM 输出"【答案】+【引用】"两行格式，用正则解析，比让它直接吐 JSON 更鲁棒（LLM 偶尔破坏 JSON 格式）。解析失败时自动把错误反馈给 LLM 重答一次，二次失败还有兜底逻辑。

---

### 亮点 7：工程化细节（表格保护、数字修复、模型共享）

真正拉开差距的，往往是这些不起眼的工程细节。

#### 7.1 英文年报数字"解粘连"

英文年报（如 TransUnion 10-K）大量使用**无框线表格**，PyMuPDF 的 `find_tables()` 靠线条识别，识别不到 → 表格退化成纯文本，同一行多个数字被首尾焊死：

```
错误形态: "$0.92$0.90$0.56"   →  正确: "$0.92 $0.90 $0.56"
错误形态: "4.20 %2.87 %"      →  正确: "4.20 % 2.87 %"
错误形态: "306.7189.3181.2"   →  正确: "306.7 189.3 181.2"
```

LLM 看到焊死的数字读不出答案，会误判 N/A。本系统在**喂给 LLM 之前**做保守的解粘连——只处理"绝不可能是正常单个数字"的三类形态（数字后紧跟 `$`、`%` 后紧跟数字、含 ≥2 个小数点的串），对正常文本零副作用。多小数点串用"贪婪啃切"算法，按列对齐的小数位假设逐段切开。

#### 7.2 多语言模型共享（显存优化）

中英文各有一套独立索引，但 **BGE-M3 和 Reranker 本身是多语言模型，只需加载一份**。切换知识库时通过 `switch_index()` 只重置检索器/扩展器/生成器，**复用 Embedder 和 Reranker**——避免 8GB 显存被两份 BGE-M3 撑爆 OOM。

```mermaid
flowchart LR
    subgraph Shared["♻️ 全局共享（只加载一次）"]
        BGE["BGE-M3 Embedder"]
        RER["bge-reranker Reranker"]
    end
    subgraph Switch["🔁 切换时重置"]
        ZH["中文: index/ + zh Prompt"]
        EN["英文: index_erc/ + en Prompt"]
    end
    ZH <-->|"switch_index()"| EN
    Shared --> ZH
    Shared --> EN

    style Shared fill:#e8f5e9,stroke:#2e7d32
    style Switch fill:#fff3e0,stroke:#ef6c00
```

#### 7.3 延迟加载（Lazy Init）

RAGPipeline 内部持有 Embedding 模型、FAISS 索引、Reranker 等重资源。全部采用**延迟加载**——首次调用才初始化，之后复用。Web 应用用全局单例 + 异步 `to_thread()`，避免启动阻塞和 Gradio 事件循环卡死。

#### 7.4 评测容错解析

LLM 输出常带"脏数据"（`"406,100,000 USD"`、`"约15.6亿元"`、`"Yes, it did"`），直接字符串比对会全错。评分器做了一层清洗：number 抽第一个数字并换算中文单位（亿/万）、boolean 识别 yes/no/是/否、name 去标点统一大小写。

---

### 亮点 8：自适应策略路由器（Query Router）

**问题**：所有问题都走完整管道（HyDE + Multi-Query + 混合检索 + Rerank）既慢又浪费 API 调用。简单的人名查找题根本不需要假设文档生成；而复杂的对比推理题需要完全不同的检索编排。

**解决方案**：在管道最前端加一层**纯正则分类器**（零 LLM 调用），根据问题类型动态选择检索策略。

```mermaid
flowchart TD
    Q["用户问题"] --> CLS{"正则分类器<br/>(零API开销)"}
    CLS -->|"人名题<br/>'谁是CEO？'"| FAST["⚡ 快速通道<br/>跳过 HyDE + Multi-Query<br/>仅关键词扩展<br/>省2次API，提速28%"]
    CLS -->|"财务数字题<br/>'2024年营收？'"| NUM["📊 数字通道<br/>启用摘要页注入<br/>公司感知加权<br/>指标匹配强制选入"]
    CLS -->|"对比题<br/>'哪家公司X更高？'"| CMP["🔀 对比通道<br/>按公司拆解子查询<br/>独立检索+分司Rerank"]
    CLS -->|"复杂推理题<br/>默认"| FULL["🧠 全量管道<br/>HyDE + Multi-Query<br/>+ 混合检索 + Rerank"]

    FAST --> RET["检索 + 生成"]
    NUM --> RET
    CMP --> RET
    FULL --> RET

    style CLS fill:#fff9c4,stroke:#f9a825
    style FAST fill:#e8f5e9,stroke:#2e7d32
    style NUM fill:#e3f2fd,stroke:#1565c0
    style CMP fill:#fce4ec,stroke:#c62828
    style FULL fill:#f3e5f5,stroke:#6a1b9a
```

**分类规则（纯正则，无 LLM）**：

| 问题类型 | 匹配模式 | 策略调整 |
|----------|----------|----------|
| 人名题 | `谁`/`who`/`CEO`/`director`/`总裁`/`董事长` | 跳过 HyDE+Multi-Query，省 2 次 API 调用 |
| 财务数字题 | `营收`/`revenue`/`利润`/`profit`/`资产`/`assets` + 数字 | 启用摘要页注入 + 指标匹配 |
| 对比题 | `哪家公司.*更高`/`which company.*more`/`compare`/`对比` | 走 Comparison Pipeline |
| 复杂推理 | 默认 fallback | 全量管道 |

**性能收益**：人名题平均响应从 12.1s 降至 8.7s（**提速 28%**），同时减少不必要的 LLM 调用费用。

**文件**：`src/query_rewriting/query_router.py`

---

### 亮点 9：对比题专用管道（Comparison Pipeline）

**问题**：对比类问题（如"哪家公司毛利率更高？"）需要分别查到多家公司的数据再比较。传统管道把所有公司混在一起检索，小公司容易被大公司的海量文档淹没，导致某家公司数据缺失 → 模型误判 N/A。

**解决方案**：检测到对比题后，走完全独立的专用管道。

```mermaid
flowchart TD
    Q["对比题<br/>'哪家公司毛利率更高？'"] --> DEC["① 拆解器<br/>识别公司列表 + 指标"]
    DEC --> SUB1["子查询A<br/>'公司A 毛利率'"]
    DEC --> SUB2["子查询B<br/>'公司B 毛利率'"]

    SUB1 --> RET1["独立检索A<br/>保底配额 Top-15"]
    SUB2 --> RET2["独立检索B<br/>保底配额 Top-15"]

    RET1 --> RR1["分司Rerank A<br/>均匀分配槽位"]
    RET2 --> RR2["分司Rerank B<br/>均匀分配槽位"]

    RR1 --> MERGE["合并候选<br/>每家公司保底 N 个槽位"]
    RR2 --> MERGE

    MERGE --> METRIC["指标数据强制选入<br/>确保数字上下文完整"]
    METRIC --> LLM["LLM 对比生成<br/>'公司A 毛利率 42%[1]<br/>公司B 毛利率 38%[2]<br/>→ 公司A更高'"]

    style Q fill:#fce4ec,stroke:#c62828
    style DEC fill:#fff3e0,stroke:#ef6c00
    style MERGE fill:#e8f5e9,stroke:#2e7d32
    style LLM fill:#e3f2fd,stroke:#1565c0
```

**关键设计决策：**

1. **保底配额**：每家公司至少分配 N 个检索槽位，防止小公司文档少被完全淹没
2. **分司 Rerank**：不是对所有候选统一排序，而是每家公司独立 Rerank，再均匀合并
3. **指标强制选入**：检测候选文本中的财务指标数字，确保包含具体数值的块不被 Rerank 低分淘汰
4. **公司列表自动识别**：正则提取问题中的公司名，支持中英文

**文件**：`src/query_rewriting/comparison_decomposer.py` + `src/pipeline/comparison.py`

---

### 亮点 10：公司感知检索增强

**问题**：20 家公司的年报共享一个索引。检索时，文档量大的公司（如 500 页年报）天然占据更多候选槽位，文档量小的公司（如 80 页年报）相关结果被挤出 Top-40。

**解决方案**：在 RRF 融合阶段引入公司感知机制。

```mermaid
flowchart LR
    subgraph Problem["❌ 无公司感知"]
        P1["公司A: 35/40 槽位"]
        P2["公司B: 5/40 槽位"]
        P3["公司C: 0/40（被淹没）"]
    end

    subgraph Solution["✅ 公司感知 RRF"]
        S1["公司A: 15/40"]
        S2["公司B: 13/40"]
        S3["公司C: 12/40（保底）"]
    end

    Problem -->|"引入公司加权<br/>+ 保底配额"| Solution

    style Problem fill:#ffcdd2,stroke:#c62828
    style Solution fill:#e8f5e9,stroke:#2e7d32
```

**两个子机制：**

1. **公司 RRF 加权**：RRF 融合时按公司归一化分数，防止文档量大的公司垄断排名。每家公司设保底配额，确保至少 N 个候选进入 Rerank。

2. **摘要页定向注入**：财务数字题时，从全量索引中按"公司名 + 指纹词（revenue/assets/营业收入）"查找财务摘要页（通常是年报前几页的 Highlights），直接注入候选池。这些摘要页包含关键数字的浓缩信息，命中率远高于全文检索。

**实际效果**：英文评测中 34 道 N/A 陷阱题 100% 识别（不误答），同时 40 道题全部答对——公司感知机制确保每家公司都有充足的上下文证据。

---

## 五、快速开始

### 环境要求

| 组件 | 版本 | 说明 |
|------|------|------|
| Python | 3.10+（推荐 3.12） | — |
| CUDA | 11.8+（可选） | GPU 加速 Embedding，比 CPU 快约 10× |
| 显存 | 6GB+（推荐 8GB） | 加载 BGE-M3 + Reranker |
| 内存 | 8GB+ | — |

### 1️⃣ 克隆与虚拟环境

```bash
git clone https://github.com/your-username/enterprise-rag-knowledge-base.git
cd enterprise-rag-knowledge-base
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
```

### 2️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

| 依赖 | 用途 |
|------|------|
| `pymupdf` / `pdfplumber` | PDF 版面解析 + 表格提取 |
| `sentence-transformers` | BGE-M3 Embedding + Reranker |
| `faiss-cpu` | 向量检索 |
| `rank-bm25` + `jieba` | BM25 稀疏检索 + 中文分词 |
| `openai` | DeepSeek API（兼容格式） |
| `gradio` | Web 界面 |

### 3️⃣ 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`：

```ini
DEEPSEEK_API_KEY=sk-your-key-here
# BGE-M3 本地路径（用 ModelScope 国内镜像下载）
EMBEDDING_MODEL=C:\Users\你\.cache\modelscope\models\BAAI--bge-m3\snapshots\master
EMBEDDING_DEVICE=cuda   # 或 cpu
```

> 🌏 **国内用户**：模型请用 ModelScope 镜像下载（`pip install modelscope`），直连 HuggingFace 会超时。

### 4️⃣ 准备数据 → 建索引 → 启动

```bash
# 把 PDF 放入 data/raw_pdfs/
# 一键索引：解析 → 切片 → 向量化 → FAISS + BM25
python run_indexing.py

# 启动 Web 界面（浏览器自动打开 http://127.0.0.1:7860）
python -m app.web_app
```

---

## 六、测试评估结果

项目集成 **Enterprise RAG Challenge** 评测框架，完全对齐其官方评分规则（`rank.py`）。

### 评分规则

| 题型 | 评分标准 |
|------|----------|
| `number` | 相对误差 < 1% 得满分 |
| `boolean` / `name` | 完全匹配（大小写不敏感） |
| `names` | Jaccard 相似度（交集/并集） |
| N/A | 预测与标准都为 N/A 得满分（防幻觉关键） |
| 引用 | 起始 1.0，每条错误引用扣 0.1，缺必要引用组扣 0.25 |

### 🇨🇳 中文年报评测（14 题，11 家 A 股公司）

| 指标 | 结果 |
|------|:----:|
| **值准确率** | **100%** (14/14) |
| 引用准确率 | ~95% |
| 综合得分 | **1.48 / 2.0** |
| N/A 检测 | 100% (2/2)，误判率 0% |
| 平均耗时 | 8.6 秒/题 |

**分题型全部满分：** number 8/8 ✅ · name 3/3 ✅ · boolean 2/2 ✅ · names 1/1 ✅

### 🇺🇸 英文年报评测（40 题，20 家美股公司，ERC round1 标准答案）

| 指标 | 结果 |
|------|:----:|
| **值准确率** | **100%** (40/40) |
| 引用准确率 | 98% |
| 综合得分 | **1.49 / 2.0** |
| **防幻觉（N/A 检测）** | **100%** (34/34 陷阱题全识别) |
| 误判 N/A | 0 题 |
| 平均耗时 | 9.7 秒/题 |

**分题型：**

| 题型 | 题量 | 全对 | 平均分 |
|------|:----:|:----:|:------:|
| `number` | 30 | 30 | 1.000 |
| `name` | 10 | 10 | 1.000 |

> 💡 **从 87.5% 到 100% 的关键改进**：引入策略路由器 + 对比题专用管道 + 公司感知检索增强后，原来 5 道错题（多跳对比拒答、单位混淆、检索粒度不足）全部解决。核心突破在于"按问题类型走不同管道"而非"一套管道打天下"。

---

## 七、项目文件结构

```
enterprise-rag-knowledge-base/
├── README.md                          # 本文档
├── requirements.txt                   # 依赖清单
├── .env.example                       # 环境变量模板
│
├── src/                               # 核心源码
│   ├── config.py                      # 全局配置（路径/模型/切片/检索参数）
│   ├── pdf_loader/
│   │   ├── loader.py                  # 主加载器（v2 版面感知，中文）
│   │   └── loader_en.py              # 英文 PDF 加载器（PyMuPDF 增强）
│   ├── chunking/
│   │   ├── semantic_chunker.py        # v3 双层语义切片（核心）
│   │   └── parent_child.py            # 父子块映射管理
│   ├── embedding/
│   │   └── embedder.py                # BGE-M3（GPU，长文本截断防OOM）
│   ├── query_rewriting/
│   │   ├── query_router.py            # 自适应策略路由器（正则分类+动态编排）
│   │   ├── comparison_decomposer.py   # 对比题拆解（公司识别+子查询生成）
│   │   ├── hyde.py                    # HyDE 假设文档
│   │   ├── multi_query.py             # Multi-Query 拆解
│   │   └── query_expander.py          # 关键词扩展
│   ├── retrieval/
│   │   ├── dense_retriever.py         # FAISS 稠密
│   │   ├── sparse_retriever.py        # BM25 稀疏（中英分词）
│   │   ├── hybrid_retriever.py        # 混合检索 + RRF（公司感知加权）
│   │   └── context_expander.py        # Small-to-Big 扩展
│   ├── reranker/
│   │   └── reranker.py                # Cross-Encoder 精排
│   ├── generator/
│   │   └── qa_generator.py            # LLM 生成（结构化+数字解粘连）
│   ├── pipeline/
│   │   ├── rag_pipeline.py            # 端到端编排（延迟加载+索引切换）
│   │   ├── comparison.py              # 对比题专用检索+分司Rerank+指标强制选入
│   │   └── metric_utils.py            # 指标匹配工具（财务关键词检测）
│   └── utils/helpers.py               # 日志/文本/SHA1 工具
│
├── app/web_app.py                     # Gradio 三 Tab 界面
│
├── data/
│   ├── raw_pdfs/                      # 中文年报 PDF（11份）
│   ├── erc_pdfs/                      # 英文年报 PDF（20份）
│   └── processed/                     # 解析与切片缓存
│
├── index/                             # 中文索引（FAISS+BM25+父子映射）
├── index_erc/                         # 英文索引（独立隔离）
│
├── enterprise_rag_eval/               # 评测模块
│   ├── scorer.py                      # 评分器（对齐官方 rank.py）
│   ├── evaluate.py                    # 批量评测（断点续跑）
│   ├── cn/                            # 中文评测（14题）
│   └── erc/                           # 英文评测（40题）
│
├── run_indexing.py                    # 索引构建入口
├── run_eval.py                        # 评测入口
├── run_retrieval_test.py              # 检索测试
└── run_erc_pipeline.py                # 英文索引构建（PyMuPDF loader_en）
```

---

## 八、项目心得与踩坑记录

### ✅ 关键经验

1. **解析质量是 RAG 的上限**——再好的检索和模型也救不回被解析坏的数据
2. **Small-to-Big 是"免费"的上下文增强**——复用向量，零成本提升 LLM 输入质量
3. **混合检索不是锦上添花而是刚需**——单一检索在财务数字场景必然有盲区
4. **不是所有问题都该走同一条管道**——策略路由让简单题快、复杂题准，两全其美
5. **公司感知是"多文档共享索引"场景的必备机制**——否则小公司永远被大公司淹没

### ⚠️ 踩坑记录

| 坑 | 现象 | 解决 |
|----|------|------|
| HuggingFace 超时 | 国内下载模型失败 | 改用 ModelScope 镜像，`.env` 写本地绝对路径 |
| GPU OOM | 8GB 显存长文本 embedding 爆 | batch 32→16、表格截断 1500 字、父子共享向量 |
| Gradio API 变更 | 6.x breaking changes | 锁定版本，`theme/css` 移到 `launch()` |
| 表格被切碎 | 财务表格数据错位 | 表格作为整体"句子"不可分割 |
| 中英切换显存危机 | 两套索引各加载模型 | 多语言模型只加载一份，`switch_index()` 复用 |
| BM25 中文失效 | 默认按空格分词 | 集成 jieba（k1=1.5, b=0.75） |
| 数字粘连 | 英文表格数字焊死 | 生成端保守解粘连 + loader_en 增强解析 |
| 对比题拒答 | 多公司混合检索小公司被淹没 | Comparison Pipeline 分司检索+保底配额 |
| 简单题太慢 | 人名题也走全套 HyDE+MQ | 策略路由按题型跳过不必要组件 |

---

## 九、未来优化方向

- **答案自校验（Self-Verification）**：生成答案后，用独立 Prompt 让 LLM 检查答案与上下文是否一致，不一致则触发重新检索或标注"低置信度"
- **检索质量监控 + 自动降级**：记录每次检索的 Rerank 分数分布，若 Top-8 平均分低于阈值，自动触发降级策略（扩大召回、切换检索模式、返回"无法确定"）
- **对话历史记忆**：支持多轮上下文指代消解（"它的营收呢？" → 自动补全公司名和年份）
- **表格单元格级切片**：针对长表格具体数字检索粒度不足的问题
- **知识图谱溯源**：可视化展示答案的来源链路
- **容器化部署**：Docker 化 + 异步任务队列，支持生产环境

---

<div align="center">

**作者**：刘子俊 · **目标岗位**：AI Agent 开发实习

如果这个项目对你有帮助，欢迎 Star ⭐ 或提 Issue！

</div>
