# 架构设计文档

## 系统总览

本项目是一个**企业级 RAG（Retrieval-Augmented Generation）知识库问答系统**，面向企业年报 PDF 文档。核心能力：上传 PDF → 自动解析建库 → 自然语言问答 → 带引用标注的精准回答。

## 四层架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        用户层 (User Layer)                        │
│   Gradio Web UI：PDF上传 / 知识库管理 / 问答对话 / 检索可视化       │
├─────────────────────────────────────────────────────────────────┤
│                        管道层 (Pipeline Layer)                    │
│   RAGPipeline：编排 Router → 条件改写 → 检索 → 扩展 → Rerank → 生成│
│   ComparisonPipeline：对比题专用分支（分司检索 + 分司精排）         │
├────────────┬────────────┬──────────────┬────────────────────────┤
│  Query改写  │  混合检索   │  Small-to-Big │  Rerank + LLM生成     │
│  HyDE       │  FAISS     │  子→父映射    │  Cross-Encoder        │
│  MultiQuery │  BM25      │  去重扩展     │  DeepSeek v4 Flash    │
│  Expansion  │  RRF融合   │  摘要页注入   │  引用标注 + N/A防幻觉  │
│  Router     │  公司加权  │              │                        │
├────────────┴────────────┴──────────────┴────────────────────────┤
│                        存储层 (Storage Layer)                     │
│   FAISS IndexFlatIP / BM25 Pickle / 父块JSON / 子块元数据JSON     │
├─────────────────────────────────────────────────────────────────┤
│                        模型层 (Model Layer)                       │
│   BGE-M3 (Embedding, 1024d) / bge-reranker-v2-m3 / DeepSeek API │
└─────────────────────────────────────────────────────────────────┘
```

## 离线建库流程（Indexing Pipeline）

```
PDF 年报文件
    │
    ▼
┌──────────────────┐
│  PDF 解析器       │  中文: PyMuPDF (fitz) — loader.py
│                  │  英文: PyMuPDF (fitz) — loader_en.py
│                  │  版面感知：坐标排序 + 页眉页脚去除
│                  │  表格 → Markdown 格式保留
│                  │  数字断行修复 (_fix_broken_numbers)
└────────┬─────────┘
         │ list[{page_num, text, tables}]
         ▼
┌──────────────────┐
│  语义切片器       │  semantic_chunker.py (v3)
│  双层语义切分     │
│                  │  Level 1: 句子相似度 < 0.5 → 父块（主题级，~800字）
│                  │  Level 2: 句子相似度 < 0.75 → 子块（段落级，~200字）
│                  │  表格：不可分割整体 + 轻量上下文（公司名+标题+行标签）
└────────┬─────────┘
         │ parents[] + children[] + child_to_parent 映射
         ▼
┌──────────────────┐
│  索引构建器       │  run_indexing.py
│                  │
│  ┌────────────┐  │  BGE-M3 对子块编码 → 1024维向量
│  │ FAISS      │  │  L2归一化 → IndexFlatIP（内积 = cosine）
│  │ 7700+向量  │  │
│  ├────────────┤  │
│  │ BM25       │  │  jieba 中文分词 / regex 英文分词
│  │ 7700+语料  │  │  rank_bm25 序列化存储
│  ├────────────┤  │
│  │ 父块 JSON  │  │  parents_all.json（供 Small-to-Big 使用）
│  │ 子块元数据  │  │  children_meta.json（page_num, parent_id...）
│  └────────────┘  │
└──────────────────┘
```

## 在线问答流程（Query Pipeline）

```
用户问题: "德明利2024年营业收入是多少？"
    │
    ▼
┌──────────────────────────────────────────┐
│  Step 0: Query Router（自适应策略路由）     │
│  src/query_rewriting/query_router.py     │
│                                          │
│  纯正则 + 关键词分类，零 API 调用：        │
│  - simple_name（人名题）→ 跳过 HyDE       │
│  - financial_metric → 启用摘要页注入      │
│  - comparison → 走对比题专用分支           │
│  - complex → 全量组件协同                 │
│  - general → 全量管道（向后兼容）          │
│                                          │
│  输出: 策略配置 dict（各组件开关）          │
└──────────────────┬───────────────────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
        ▼                     ▼
┌─────────────────┐  ┌─────────────────────────────────┐
│ 通用管道         │  │ 对比题专用管道                     │
│ (非 comparison)  │  │ (is_comparison=True)             │
└───────┬─────────┘  └───────────┬─────────────────────┘
        │                        │
        ▼                        ▼
┌──────────────────────┐  ┌──────────────────────────────────┐
│ Step 1: 条件 Query改写│  │ Step 1: 按公司拆解子查询          │
│                      │  │ comparison_decomposer.py          │
│ 根据路由策略选择性启用:│  │                                  │
│ - HyDE（假设文档）    │  │ 整句 → "A total assets 2021"     │
│ - Multi-Query（多问） │  │        "B total assets 2021"     │
│ - 关键词扩展          │  │        "C total assets 2021"     │
│                      │  │ 纯规则（正则），零 API 调用        │
│ 人名题跳过 HyDE，     │  └───────────┬──────────────────────┘
│ 省 1 次 API + 减噪声  │              │
└──────────┬───────────┘              │
           ▼                          ▼
┌──────────────────────────────────────────┐
│  Step 2: 混合检索 + RRF 融合              │
│                                          │
│  通用管道:                                │
│    每条 query → FAISS Top-30 (cosine)    │
│    每条 query → BM25 Top-30 (稀疏匹配)   │
│    RRF 融合: score(d) = Σ 1/(60+rank_i) │
│    ★ 公司感知 RRF 加权 (×2.5)           │
│    → 去重 → Top-40 子块                  │
│                                          │
│  对比管道:                                │
│    每家公司独立检索 (Top-150)             │
│    按公司过滤 + 指标关键词优先排序         │
│    每家公司保底配额 (≥8块)               │
│    + 整句补充检索 → 合并去重              │
└──────────────────┬───────────────────────┘
                   ▼
┌──────────────────────────────────────────┐
│  Step 3: Small-to-Big 上下文扩展          │
│                                          │
│  子块 child_id → 映射表 → parent_id      │
│  用父块替换子块（多个子块可能属于同一父块） │
│  去重 → ~15-25 个父块候选                 │
└──────────────────┬───────────────────────┘
                   ▼
┌──────────────────────────────────────────┐
│  Step 3.5: 摘要页定向注入（条件触发）       │
│                                          │
│  仅 financial_metric 题 + 路由策略允许时:  │
│  从全量父块索引中按"公司+摘要页指纹"定向    │
│  查找"主要会计数据"摘要页，注入候选池       │
│  解决摘要页在常规检索中完全不被命中的问题    │
└──────────────────┬───────────────────────┘
                   ▼
┌──────────────────────────────────────────┐
│  Step 4: Cross-Encoder Rerank 精排        │
│                                          │
│  通用管道:                                │
│    bge-reranker-v2-m3 逐对打分            │
│    按分数降序 → Top-8 父块                │
│    + 页面多样性保证（至少2个前部摘要页）    │
│    + 摘要页加权 (+0.08) 确保引用正确       │
│                                          │
│  对比管道:                                │
│    每家公司独立精排                        │
│    槽位A: rerank最高（语义最相关）          │
│    槽位B: rerank次高（补充上下文）          │
│    槽位C: 含指标数据的块（去空格匹配）      │
│    均匀分配，防止某公司霸占所有槽位         │
└──────────────────┬───────────────────────┘
                   ▼
┌──────────────────────────────────────────┐
│  Step 5: LLM 答案生成（DeepSeek）         │
│                                          │
│  System Prompt:                          │
│  - 只用上下文回答，不足则 N/A             │
│  - 引用宁少勿多（1-2个最直接来源）        │
│  - 格式约束（number/name/boolean/names）  │
│                                          │
│  输出: "4,772,546,275.05元[1]"           │
│  引用: 德明利年报 PDF 第14页              │
└──────────────────────────────────────────┘
```

## 数据流总览（一行式）

```
question → router → (conditional) rewrite → retrieval (+company boost)
         → expansion → (conditional) summary injection → rerank → generation
```

对比题专用路径：

```
question → router(comparison) → per-company decomposition
         → per-company retrieval (quota-guaranteed) → expansion
         → per-company rerank (slot-balanced) → generation
```

## 模块依赖关系

```
config.py  ← 所有模块读取配置
    │
    ├── pdf_loader/loader.py          中文 PDF → 页面文本+表格（PyMuPDF）
    ├── pdf_loader/loader_en.py       英文 PDF → 页面文本+表格（PyMuPDF）
    │
    ├── chunking/semantic_chunker.py  文本 → 父块+子块
    ├── chunking/parent_child.py      父子块映射构建
    │
    ├── embedding/embedder.py         文本 → 1024维向量
    │
    ├── retrieval/dense_retriever.py  向量 → FAISS cosine 检索
    ├── retrieval/sparse_retriever.py 关键词 → BM25 检索
    ├── retrieval/hybrid_retriever.py 稠密+稀疏 → RRF 融合
    ├── retrieval/context_expander.py 子块 → 父块（Small-to-Big）
    │
    ├── query_rewriting/query_router.py    自适应策略路由器（纯规则）
    ├── query_rewriting/hyde.py            HyDE 假设文档改写
    ├── query_rewriting/multi_query.py     多问题拆解
    ├── query_rewriting/query_expander.py  关键词扩展
    ├── query_rewriting/comparison_decomposer.py  对比题拆解器（纯规则）
    │
    ├── reranker/reranker.py          Cross-Encoder 精排
    │
    ├── generator/qa_generator.py     LLM 生成带引用答案
    │
    ├── pipeline/rag_pipeline.py      端到端编排（串联以上所有）
    ├── pipeline/comparison.py        对比题专用检索+精排
    └── pipeline/metric_utils.py      指标关键词/公司匹配工具函数
```

## 关键设计决策

### 为什么引入 Query Router（自适应策略路由器）？

- 不同问题类型的最优检索策略完全不同：
  - 人名题（"董事长是谁"）：BM25 精确匹配就够，HyDE 假设文档反而引入噪声
  - 财务数字题（"营业收入是多少"）：需要摘要页定向注入 + HyDE 语义匹配
  - 对比题（"哪家更高"）：需要按公司拆解的专用分支
  - 复杂推理题（"是否超过10%"）：需要全部组件协同
- 全量管道对所有问题启用所有组件 → 浪费 API 调用（多 2-3 秒）+ 引入噪声
- 纯规则实现（正则 + 关键词），零 API 调用、零延迟
- 向后兼容：路由器判断不了时返回 "general"，走原有全量管道

### 为什么对比题需要专用管道？

- 整句检索时，文档短/关键词密集的小公司会霸占 Top-K
- 大公司（200+ 页年报）的关键财务数据被淹没 → LLM 巧妇难为无米之炊
- 解法：按公司拆解子查询 → 每家公司独立检索 → 保底配额 → 分司精排

### 为什么用公司感知 RRF 加权？

- Multi-Query 改写泛化后丢失公司名
- 跨查询 RRF 融合时，块多的大公司天然占优
- 给问题中提到的公司的子块 RRF 分数 ×2.5 → 保证小公司不被淹没
- 安全性：公司不在索引中（N/A 题）→ 加权无效 → 防幻觉正常

### 为什么用 FAISS IndexFlatIP 而不是 IVF？

- 数据量 ~7700 向量，暴力搜索（Flat）耗时 < 1ms
- IVF 需要训练聚类中心，数据量太小反而降低召回率
- IndexFlatIP + L2归一化 = 精确 cosine 相似度，无信息损失

### 为什么子块和父块分开存？

- 子块小（~200字）→ embedding 精度高，适合检索
- 父块大（~800字）→ 信息完整，适合给 LLM 做上下文
- 如果直接用大块检索，embedding 会被稀释（一个向量表达太多主题）
- 如果直接用小块给 LLM，上下文不够完整，答案容易断章取义

### 为什么 Rerank 后还要做页面多样性？

- 年报中同一数据（如营业收入）会出现在多个页面：摘要页、详细报表、审计报告
- Cross-Encoder 偏爱数字密集的详细报表页 → 摘要页被挤出 Top-8
- 但评分标准要求引用"主要会计数据摘要"章节
- 解决：Rerank 多取 4 个候选，确保 Top-N 中至少 2 个来自前部页面（page < 20）

### 中英文双库设计

- 单 BGE-M3 模型（多语言）+ 单 Reranker（多语言）→ 共享，不重复加载
- 切换语言时只替换 FAISS 索引 + BM25 索引 + Prompt 模板
- 避免两份模型撑爆 8GB 显存（RTX 4060 Laptop）

## 数据规模

| 指标 | 中文年报（11份PDF） | 英文年报（20份PDF） |
|------|---------------------|---------------------|
| 父块数量 | ~2,887 | ~4,352 |
| 子块数量 | ~7,756 | ~5,159 |
| FAISS 索引大小 | ~30 MB | ~21 MB |
| BM25 索引大小 | ~9 MB | ~10 MB |
| 全量 Embedding 耗时 | ~4 min (GPU) | ~5 min (GPU) |
| 单次问答延迟 | ~5-12s（路由跳过改写时更快） | ~8-15s |
