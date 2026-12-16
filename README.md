# 面向企业年报问答的 ReAct 检索智能体

小研是一位中文年报研究助手，支持飞书单聊、网页和命令行。系统按公司、报告版本、指标年度和财务口径取数，答复附 PDF 文件名与页码。11 份中文披露文件包括 9 份 2025 年报全文、1 份 2025 年报摘要和 1 份 2024 年更正后年报。

> **你**　小研，晶方科技 2025 年营收同比呢？
>
> **小研**　晶方科技 2025 年营业收入同比增长 30.44%。
>
> **你**　说人话
>
> **小研**　晶方科技 2025 年营业收入同比增长 30.44%。上年是 11.30 亿元，本年是 14.74 亿元。

示例数字来自晶方科技 2025 年报 PDF 第 6 页。飞书里继续问“怎么算的”能看到原始金额和计算过程，问“原文呢”可核对年报表格。问“为什么增长”会另查管理层解释。详见[飞书对话示例](docs/feishu.md)。

**试一次连续追问**　先问「晶方科技 2025 年营收」，再问「上一年呢」「和横店影视对比呢」「两家相差多少」。最后一问使用两份 2025 年报里的 2024 年数据，差额为 841,516,588.18 元，可回查晶方科技 PDF 第 6 页、横店影视 PDF 第 7 页。

| 需求 | 实现与边界 |
| --- | --- |
| 取数、同比、差额、多公司比较 | SQLite 保存 6 项指标和原始证据。Decimal 计算，遇非正基数给出差额，无法确认口径时澄清或回到检索。 |
| 经营与风险分析 | 自研 ReAct 能查询财务表、搜索报告、读取原页、检查来源并在预算内纠正。可选 BGE-M3 和神经重排。 |
| 连续追问 | 飞书按租户、用户、会话隔离，保留最近四轮。同一会话有序执行，独立会话默认四个工作线程。 |
| 可重复评测 | [完整实验与边界](docs/evaluation.md) · [来源约束与检索消融](docs/retrieval-upgrade.md) · [架构](docs/architecture.md) |

## 先试本地问答

使用 Python 3.12，在项目目录下执行。此路径无需模型密钥，也不向外发送问题。首次安装依赖需要网络。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-local.txt
.\.venv\Scripts\python run_finance.py
.\.venv\Scripts\python -m app.local_chat
~~~

进入后可以问「有哪些公司」「天顺股份 2025 年营收同比」「晶方科技 2025 年归母净利润和扣非净利润」。用 `/reset` 清空上下文，`/quit` 结束。查表模式只处理能明确解析的常用指标。已构建全文索引、配置模型后，加 `--react` 可继续问「晶方科技披露了哪些经营风险」。

### 批量更新

项目只处理中文年报。导入时抽查封面和正文，分块前检查整份文档，允许年报中的股票代码、计量单位和技术缩写。仅复用缓存时，原 PDF 仍须保留在语料目录中。旧索引缺少中文标记时请依次执行下方分块、建索引和校验命令。

将原始中文年报放入 `data/raw_pdfs`，按 `公司简称：2025年年度报告.pdf` 命名，保留需要查询的全部文件。执行 `python run_finance.py` 会在同一事务内新增或更新变化的 PDF，移除已删除或校验不通过的记录。可用 `--pdf-dir` 与 `--db` 指定独立目录和数据库。请先检查输出中的 `rejected`。

财务表只解析前 32 页内能核对的三年主要会计数据表，保留原行、单位与口径。当前六项为营业收入、归母净利润、扣非归母净利润、经营现金流净额、总资产及归母净资产。仅问数据年份时优先最新披露，明确指定某年年报时严格限定版本。例「晶方科技 2024 年的营收」可在后一期年报中查得，「晶方科技 2024 年报中的营收」要求单独的 2024 年报。

问“晶方科技 2025 年净利润”时会先确认口径。选择“合并净利润”后，程序按需读取合并利润表的两期净利润，核对年度、单位、归母净利润和少数股东损益，并与 SQLite 已收录的归母净利润交叉核对。金额核对通过后附表格所在页。仅有摘要或无法核对时不提供这个快捷选项。

### 连续分析示例

| 提问 | 助手的处理方式 |
| --- | --- |
| 晶方科技近三年营收趋势 | 按同一版年报的三个连续年度列出金额和两次同比变化。也可写成“2023 至 2025 年”。 |
| 横店影视呢 | 保留刚才的年份和指标，切换到横店影视。 |
| 晶方科技和横店影视哪个更赚钱 | 先确认是比较归母净利润金额还是归母净利率。 |
| 谁的盈利能力更好 | 以归母净利率为一个比较角度，展示公式、各公司输入金额与相差的百分点。 |
| 晶方科技 2025 年营收同比 → 为什么增长 | 根据上一轮的公司、年度和指标重新查找当期年报中管理层披露的原因。 |
| 原文在哪一页 | 在飞书私聊中展开上一条回答的原表和出处，保留业务上下文。 |

三年趋势要求同一份报告提供三列可比数据。前一年为零或负数时显示变动金额。净利率可分别采用归母、扣非归母或合并净利润作分子，按同一公司的同一年度、同一版年报中的收入计算。使用未舍入金额计算比率和百分点差异。当报告中的“营业收入”和“营业总收入”口径不同时，只分列展示。查询缺失年度会提示可用年份，比较时只推荐共同年份。

## 运行环境

完整网页与神经检索依赖使用 Python 3.12 和 Gradio 6。沿用上面的虚拟环境即可。

~~~powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
~~~

默认向量模型为 BGE-M3，重排序模型为 BGE Reranker v2 M3。首次使用时需要下载权重。可将模型设为本地目录。设备设为 auto 时优先使用 PyTorch 可用的 CUDA。CUDA 版依照 PyTorch 官方选择器安装。[PyTorch 安装](https://pytorch.org/get-started/locally/) · [向量模型](https://huggingface.co/BAAI/bge-m3) · [重排序模型](https://huggingface.co/BAAI/bge-reranker-v2-m3)

## 构建并启动

将 .env.example 复制为 .env，按需填写模型目录和生成服务凭据。DeepSeek 默认模型名为 deepseek-flash。兼容端点和模型名可以显式配置。[DeepSeek API 文档](https://api-docs.deepseek.com/)

~~~powershell
.\.venv\Scripts\python run_chunking.py
.\.venv\Scripts\python run_indexing.py
.\.venv\Scripts\python run_indexing.py --verify
.\.venv\Scripts\python -m app.web_app
~~~

前两步构建中文年报索引，便于运行 ReAct 和 RAG 基线。网页默认监听 127.0.0.1:7860。网页中的智能体模式会优先查询可核对的财务表。界面支持调整查询改写和答案校验，并展示证据与工具记录。

请上传带中文文本层的年报 PDF，扫描件需先做 OCR。上传或替换语料后，依次重跑分块和索引命令，再重启网页。索引构建按当前目录中合格 PDF 的 SHA-1 选择切片，已迁出的报告不会因旧缓存被重新索引。默认文件名建议采用 `公司简称：年份年年度报告.pdf`，便于识别公司和报告期。

索引记录嵌入模型、向量维度、报告指纹、文件名中的报告年度及父子映射。解析缓存随解析器版本更新。启用续表修复时，依次运行分块和索引命令即可重建，直接使用旧缓存的 `--cache-only` 不会重解析 PDF。RAG_WORK_DIR 可以将索引、解析缓存和日志放到项目目录之外。

## 无模型服务的本地验证

以下配置用于验证真实中文 PDF 的解析、索引、检索及界面。确定性字符特征向量和关闭重排序属于离线验证配置，使用独立目录。

~~~powershell
$env:RAG_WORK_DIR = ".rag-smoke"
$env:EMBEDDING_MODEL = "hashing-char-ngram-v1"
$env:RERANKER_MODEL = "none"
.\.venv\Scripts\python run_chunking.py
.\.venv\Scripts\python run_indexing.py
.\.venv\Scripts\python -m app.web_app
~~~

在「检索可视化」中保持查询改写关闭即可查看候选。切换 `RAG_WORK_DIR` 后需在同一工作目录重新执行 `run_finance.py`。分别指定两家公司的报告年份时，全文检索会尽量按各自的报告范围查找。复合分析和开放式聊天需配置模型服务。

## 评测

运行 `python run_assistant_eval.py` 可离线复现查表、追问、缓存和并发实验。运行 `python -m pip install -r requirements.txt -r requirements-feishu.txt pytest` 后用 `python -m pytest -q` 做回归验证。[复评分与在线复测命令](docs/evaluation.md)

~~~powershell
.\.venv\Scripts\python run_agent_eval.py audit
.\.venv\Scripts\python run_agent_eval.py retrieval --top-k 8
.\.venv\Scripts\python run_agent_eval.py comparison --top-k 8
.\.venv\Scripts\python run_agent_eval.py comparison --top-k 8 --metric-probe
.\.venv\Scripts\python run_agent_eval.py --help
~~~

60 道专项题覆盖单报告取数、两期计算、跨公司比较、会话续问、股票代码查询及报告范围不足。语料审计核对 PDF SHA-1、证据页、原始标注和预期答案。页级 BM25 与父块检索分别测量证据覆盖，后者检查中文跨公司分支。在线实验以相同题目与索引比较基线、ReAct 与关闭答案校验的 ReAct，结果可导出为 JSONL 并离线计分。完整评测口径见[专项评测数据说明](enterprise_rag_eval/cn/README.agent.md)。

## 飞书聊天入口

发送“菜单”，可依次点选公司完成单家业绩速览、两家对比、深度解读或经营风险查询。输入“对比 603005 和 603103”也能直接生成四项指标对照卡片。六位股票代码通过本地 PDF 中的公司简称和代码共同核对，保留前导零。多处原文引用支持折叠和展开。

深度解读使用同一版年报中可核对的财务数字概括业绩，再通过 ReAct 检索主业变化、利润与现金流及风险。未取得可核实的定性解释时，返回财务概览并说明限制。只有摘要的公司仍可查询表内数字。

现有飞书企业自建应用可以通过长连接接入项目。单聊发送“晶方科技 2025 年营收”，卡片先显示金额，再给出年报原表节选和 PDF 页码。点“看同比”或回复 `1`，即可查看两期数据。问“横店影视业绩怎么样”会一起展示营收、归母净利润和经营现金流。管理层解释、风险等问题由 ReAct 检索原文。

已能收发单聊的应用，在「事件与回调 → 回调配置」选择长连接并添加「卡片回传交互」`card.action.trigger`。详见[飞书接入说明](docs/feishu.md)和[方形头像](docs/assets/年报助手头像.png)。

本机运行时需要保持电脑唤醒、联网和进程存活。请勿用同一应用同时启动本机和容器两个监听实例。只有处于应用可用范围内的成员能直接使用。会话和去重数据保存在内存中，重启后清空。

## 本机 Docker 选项

在安装 Docker Compose 的电脑上，`docker compose build demo` 构建轻量镜像，`docker compose run --rm demo` 用只读 PDF 目录和独立数据卷进行离线对话。演示与建索引的容器关闭网络，镜像不内置 PDF、索引或凭据。若需要容器接收飞书消息，先停止原监听实例，然后运行以下命令。

~~~sh
docker compose run --rm index
docker compose --env-file /path/to/private.env up -d bot
docker compose logs --tail 50 bot
docker compose stop bot
~~~

配置模板见 [.env.example](.env.example)。仅机器人容器需要飞书和模型凭据。本机 Windows 加密凭据不能自动移入容器。禁用调试输出，避免分享环境变量、原始日志或展开后的 Compose 配置。项目默认没有开放公网端口。Docker 配置已做静态校验，仍需在装有 Docker 的环境里验证构建和运行。

## 代码入口

| 路径 | 职责 |
| --- | --- |
| src/pdf_loader 和 src/chunking | PDF 解析、版面文本与表格、父子文本块 |
| src/embedding、src/retrieval 和 src/reranker | 向量化、FAISS、BM25、排名融合和重排 |
| src/pipeline 和 src/generator | RAG 基线与引用问答 |
| src/agent | ReAct 工具循环、原页证据、Decimal 计算和校验 |
| src/finance、run_finance.py | 中文年报财务表抽取、SQLite 增量同步 |
| src/agent/assistant.py | 问候、澄清、多轮财务问答与 ReAct 分流 |
| app/local_chat.py、app/feishu_bot.py | 本地终端和飞书私聊 |
| app/web_app.py | Gradio 问答、索引概览及检索展示 |
| run_agent_eval.py | 语料审计、检索诊断和问答对照评测 |
| run_assistant_eval.py | 财务表、固定历史、缓存与并发实验 |


本地实测数据保存在[中文年报离线验证记录](docs/experiments/offline-validation-2026-12-01-zh.json)。原页算例和首次补充指标对照见[补充验证记录](docs/experiments/supplemental-validation-2026-12-01.json)。重建后的索引规模、续表回归与复测结果见[续表修复复测](docs/experiments/parser-revision-validation-2026-12-01.json)。[报告年度复测](docs/experiments/report-year-probe-2026-12-01.json)记录了历史列题目的问题、原页和修复前后的候选。
