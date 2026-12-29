# MemoryFlow 论文冲刺分工任务书（给师妹们的协作指南）

> **论文定稿标题**：*MemoryFlow: Tracing How Information Flows and Transforms in Agent Harnesses*  
> **投稿目标**：ACL ARR（目标在**元旦假期前**整理出一版零缺引、格式规范、配图齐全的干净 LaTeX 稿给新科师兄审核）  
> **文档说明**：这份文档只包含需要大家协作完成的 **4 项独立收尾任务**（Intro / Method / Experiment 主体改写、Fancy 信息流 Case Study、主框架图 Figure 1/2 及补跑实验由师兄们亲自负责）。

---

## 一、开始前必读：4 条红线 & 资料获取方式

### 1. 4 条操作红线（务必严格遵守）
1. **不动核心论断**：请只修改各自任务对应的文件，**不要改写 `1_Introduction.tex`、`4_Method.tex`、`5_Experiment.tex` 中的方法公式与核心实验结论**（除非是任务 4 里明确列出的字词替换/格式修正）。
2. **严禁 AI 默写 BibTeX**：参考文献必须**人工逐条去 Google Scholar（或 ACL Anthology / OpenReview / arXiv）复制真实 BibTeX**，严禁让大模型直接生成引用，防止出现幻觉和张冠李戴。
3. **全局禁用内部代号 `GenMem`**：正文、表格、图注、附录里都**不要出现 `GenMem` 这个词**（这是我们内部代号），统一改称 **`QA`** 或 **`Multi-Hop QA`**；底层公开数据集（HotpotQA、2WikiMultiHopQA、MuSiQue、Natural Questions、PopQA、HealthBench）正常引用即可。
4. **严格双盲匿名**：稿件中不得出现任何个人姓名、实验室 GitHub 链接或服务器本地路径；引用课题组已有工作（如 `DFAMS`、`Model Shapley`）一律保持中性第三人称（`Yang et al., 2026`、`Chu et al., 2025`），绝不写 `our prior work`。

### 2. 资料与代码怎么拿？（不需要拉取服务器实验代码！）
- **论文写作仓库 / Overleaf**：大家只需要访问共享的 **LaTeX 源码项目**（对应 `ARRJAN27_MemoryFlow`）即可完成任务 1、2、4。
- **画图数据包（`plot_data/`，仅约 1–2 MB）**：画图任务（任务 3）**不需要连 GPU 服务器，也不需要同步庞大的实验推理代码**；我们会直接从服务器打包出绘图所需的几个轻量 `.json` 和 `.npz` 数据文件放进共享目录，大家在自己电脑上用 Python `matplotlib` 直接出高清矢量 `.pdf` 即可。
- **重点参考的 4 篇组内高分 Few-Shot 范文**（随任务书一并放在群文件夹里，写/画之前务必先翻对应页面）：
  - **`ScaffoldAgent`**（arXiv:2606.20122）：参考 **Section 2 Related Work 的篇幅与写法**，以及全文 **`\paragraph{\ding{182} ...}`** 排版风格；
  - **`DFAMS`**（ACL 2026 Main）：参考 **Figure 3（层×神经元 Shapley 热力图）** 的构图与色标；
  - **`Model Shapley`**（NeurIPS 2025）：参考 **Figure 1（层×投影矩阵热力图）** 的排布；
  - **`GitHarness`**：参考 **Figure 3（效率-精度帕累托泡泡图）** 的布局及**全文统一的柔和学术配色**。

---

## 二、4 项具体任务说明（可按人拆领，每项含验收标准）

---

### 任务 1【最高优、零容错】：人工核验 20 条缺失引用 & 重建干净 `custom.bib`

- **涉及文件**：`custom.bib`（以及核对各 `.tex` 中对应 `\citep{...}` key）
- **当前问题**：
  1. 当前全文共引用了 **29 个 cite key**，但 `custom.bib` 只命中了 9 个，导致 PDF 里满屏 **`(?)`**（缺失 20 条）；
  2. 现有 `custom.bib` 里混杂了 **1,164 条历史旧项目的无关条目**，不仅臃肿，而且容易出现同名作者张冠李戴。
- **具体做法**：
  1. 新建一份**干净的 `custom.bib`**，只保留本文实际用到的条目（先保留现有能正常编译的 9 条，再补齐下面 20 条）；
  2. 对下面 **20 条缺失引用**，**逐条去 Google Scholar 搜索论文全称 → 点“引用 / Cite” → 复制 BibTeX**，粘贴进 `custom.bib`，并把 BibTeX 的第一行 key 改成下表第二列里**与 `.tex` 源码完全一致的 Cite Key**；
  3. **重点核验**：如果某篇论文后来已正式发表在顶会（如 NeurIPS / ICML / ICLR / ACL / EMNLP / TACL），优先贴**顶会正式版 BibTeX**（不要只贴早期 arXiv 预印本），并人工核对 **标题 + 第一作者 + 年份 + 会议名** 完全一致。

#### 必须逐条补齐的 20 条缺失引用清单

| # | `.tex` 中使用的 Cite Key（保持完全一致） | 目标论文名称与会议参考（请在 Google Scholar 核实） |
|---:|---|---|
| 1 | `wu2024autogen` | AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation (Wu et al.) |
| 2 | `cohenwang2024contextcite` | ContextCite: Attributing Model Generation to Context (Cohen-Wang et al., NeurIPS 2024) |
| 3 | `cohenwang2025attention` | Learning to Attribute with Attention / AT2 (Cohen-Wang et al., ICML 2025) |
| 4 | `pan2026flashtrace` | FlashTrace (Pan et al., ICML 2026 / arXiv 2026) |
| 5 | `tang2024minicheck` | MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents (Tang et al., EMNLP 2024) |
| 6 | `xu2025modelshapley` | Model Shapley: Find Your Ideal Parameter Player via One Gradient Backpropagation (Chu et al., NeurIPS 2025) |
| 7 | `zhang2025whowhen` | Who&When: Which Agent Causes Task Failures and When? (Zhang et al., ICML 2025) |
| 8 | `chen2026traceelephant` | TraceElephant (Chen et al., 2026) |
| 9 | `qi2026trajdebug` | TrajDebug / TrajErrBench (Qi et al., 2026) |
| 10 | `robertson1995okapi` | Okapi at TREC-3 / BM25 (Robertson et al., 1995) |
| 11 | `yang2018hotpotqa` | HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering (Yang et al., EMNLP 2018) |
| 12 | `ho2020constructing` | Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps / 2WikiMultiHopQA (Ho et al., COLING 2020) |
| 13 | `kwiatkowski2019natural` | Natural Questions: A Benchmark for Question Answering Research (Kwiatkowski et al., TACL 2019) |
| 14 | `mallen2023trust` | When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories / PopQA (Mallen et al., ACL 2023) |
| 15 | `arora2025healthbench` | HealthBench (Arora et al. / OpenAI, 2025) |
| 16 | `yang2024sweagent` | SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (Yang et al., NeurIPS 2024) |
| 17 | `deng2025swebenchpro` | SWE-bench Pro (Deng et al., 2025) |
| 18 | `barres2025tau2bench` | $\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment (Barres et al., 2025) |
| 19 | `xu2024theagentcompany` | TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks (Xu et al., 2024/2025) |
| 20 | `chen2025browsecompplus` | BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent (Chen et al., 2025) |

- **顺手核查的 2 项加分核验**：
  - 检查已有的 9 条引用里，`todd2023function`（Function Vectors，应已录用 ICLR 2024）和 `wu2024retrieval`（Retrieval Head，应已录用 ICLR 2025）是否可以更新为顶会正式版；
  - 提前准备好文中涉及的主流基座模型官方报告 BibTeX（`Qwen2.5`、`Qwen3`、`Llama-3.1`、`Gemma-3`、`Mistral-Nemo`）放进 `custom.bib` 备用。
- **验收标准**：Overleaf 重新编译后，**`0 undefined citations`、`0 duplicate entries`**，在生成的 PDF 里 `Ctrl+F` 搜索 `(?` 结果为 **0**。

---

### 任务 2：精简正文 `2_Relatedwork.tex` + 扩展详细版到附录

- **涉及文件**：`2_Relatedwork.tex`、`7_Appendix.tex`
- **参考标杆**：**`ScaffoldAgent` Section 2**（极度紧凑干练，绝不凑字数）
- **当前问题**：当前 `2_Relatedwork.tex` 约 342 词，在双栏里占了约 1.2 栏，略偏长，挤占了正文 8 页空间。
- **具体做法**：
  1. **压缩正文 `2_Relatedwork.tex` 至 `0.7–0.8 栏`（约 220–250 词）**：
     - 严格保留 **2 个小节**：
       - `2.1 Information Provenance and Context Attribution`（涵盖 ContextCite / AT2 / FlashTrace / MiniCheck / Retrieval Head / Model Shapley / DFAMS）
       - `2.2 Failure Attribution in Agent Trajectories`（涵盖 Who&When / TraceElephant / TrajDebug）
     - 每小节固定采用“**2–3 句按方法脉络紧凑归类 → 最后 1 句一句话点破共性局限、顺滑引出 MemoryFlow**”的写法（不要逐篇平铺写“某论文做了 A，另一篇做了 B”）。
  2. **在 `7_Appendix.tex` 末尾新增一节 `Extended Related Work`**：
     - 把被精简掉的细节扩写成完整的四脉络综述：① 上下文归因与跨轮溯源；② 注意力头机理与参数归因；③ 智能体轨迹错误归因；④ 长上下文事实核查与拒标。
- **验收标准**：编译后正文 Section 2 不超过 0.8 栏，文风简练、无明显 AI 味套话，所有引用 key 与任务 1 的 `custom.bib` 100% 匹配。

---

### 任务 3：绘制 3 组高清实验矢量图（配色统一参考 GitHarness）

- **涉及文件**：`fig/` 目录下生成新的 `.pdf` 矢量图（不要动 `fig/fig_provenance_problem.pdf` 和 `fig/frame.pdf`，那两张主图由师兄把关）
- **数据来源**：直接使用共享的 `plot_data/`（1–2 MB，含各模型的 `.npz` 矩阵与 `.json` 汇总表），本地 Python `matplotlib` 即可运行，无需服务器。
- **需要产出的 3 张矢量图**：
  1. **图 A：跨家族层×头 Shapley 热力图（`fig/fig_shapley_heatmap.pdf`）**
     - **参考 Few-Shot**：`DFAMS` Fig 3 / `Model Shapley` Fig 1。
     - **内容**：2×2 子图，分别画 **`Qwen2.5-7B`**、**`Llama-3.1-8B`**、**`Qwen3-8B`**、**`Gemma-3-12B`** 的 `Layer × Head` 差分二阶 Shapley 热力图（在图上用细框/星标圈出每个模型最终选中的 Top-5 跨角色检索头），一眼呈现“检索头高度稀疏且集中在中层、Gemma-3 富集在全局注意力层”的机理。
  2. **图 B：效率-精度帕累托泡泡图（`fig/fig_pareto_bubble.pdf`）**
     - **参考 Few-Shot**：`GitHarness` Fig 3（柔和半透明圆圈、清爽网格、左上/右下引导标注）。
     - **内容**：横轴 = 650 条 GPU 总耗时（分钟，可用对数刻度，越靠左越快），纵轴 = 6 库均 Macro F1（%，越靠上越准），泡泡面积 = 峰值显存（GiB），标注出 `MemoryFlow (Qwen2.5-1.5B / Qwen2.5-7B / Llama-3.1-8B / Qwen3-8B)` 以及 `AT2+Forest`、`FlashTrace+Forest`、`DFAMS`、`MiniCheck`、`ContextCite`，直观展示 **MemoryFlow 牢牢占领左上角帕累托前沿**！
  3. **图 C：效率与敏感性三联图（替换当前有重叠 bug 的 `fig/fig_system_diagnostics.pdf`）**
     - **当前问题**：原图 `(a)` 柱顶数字 `523.1` 与标题 `49 trajectories / 124 targets` 重叠，且 `(b)` 只画了两根干瘪的柱子。
     - **改进内容**：统一柔和学术配色，三联子图排成单行双栏（`width=\textwidth`）：
       - `(a)` 固定负载递进加速柱状图：`Full 784H (523.1s)` → `5H + Early Exit (171.1s, 3.1×)` → `+ Shared Prefill (88.7s, 5.9×)` → `+ Cached History Replay (56.7s, 9.2×)`；
       - `(b)` DR2 长报告多目标摊销**折线图**：横轴 `M = 1, 5, 10, 20` 条断言，画两条对比折线——`Full 784H No-Reuse`（`27.8s → 141.6s → 284.6s → 576.7s`）vs **`MemoryFlow Reuse`**（`21.8s → 21.9s → 22.4s → 22.9s`，几乎是一条水平贴地线，`25.2×` 加速！）；
       - `(c)` 选头数 $K$ 敏感性**倒 U 折线图**（`K = 1, 2, 3, 5, 8, 12, 16` 对应 `56.68 → 56.31 → 56.98 → 57.41 [★峰值] → 56.65 → 55.81 → 54.79`），或者保留 Gemma-3 全局层对比（`12.93% → 57.77%`）做第 4 子图。
- **验收标准**：
  - 全部导出**矢量 PDF**（`bbox_inches='tight'`），无位图锯齿；
  - 所有图配色与 `GitHarness` 柔和色系保持一致；
  - 放大 200% 逐词肉眼检查：**0 拼写错误、0 文字重叠、放进 ACL 双栏后字号清晰不发虚**。

---

### 任务 4：全文 LaTeX 格式规范对齐 + 清理残留与过期数字

- **涉及文件**：`memoryflow.tex`、`arxiv.tex`、`0_Abstract.tex`、`7_Appendix.tex` 及各表排版
- **参考标杆**：`ScaffoldAgent`、`DFAMS`、`GitHarness`（表格配色与 `\ding` 风格）
- **逐条执行的 7 项具体检查**：
  1. **修复 `\M` 宏词粘连（必改）**：在 `memoryflow.tex`（以及 `arxiv.tex`）导言区加入 `\usepackage{xspace}`，把 `\newcommand{\M}{\textsc{MemoryFlow}}` 改为 `\newcommand{\M}{\textsc{MemoryFlow}\xspace}`，编译确认 Abstract 里 `MEMORYFLOWcombines` 和 `MEMORYFLOWachieves` 已恢复正常空格。
  2. **统一论文标题（必改）**：把 `memoryflow.tex` 和 `arxiv.tex` 里的 `\title{...}` 统一为 **`MemoryFlow: Tracing How Information Flows and Transforms in Agent Harnesses`**（确保不含 `Multi-`）。
  3. **全局替换内部代号 `GenMem`（必改）**：在所有 `.tex` 文件中全文搜索 `GenMem`（含表格表头、脚注、Appendix A/D/F），统一改称为 **`QA`**（或首次出现时写 `Multi-Hop QA`），绝对不要保留 `GenMem` 字样。
  4. **统一 `\ding` 段落编号样式**：排查正文和附录中所有并列说明段落（特别是截图里发现纯段落堆砌的 **Appendix F** 以及 **Appendix E.3 / E.4**），按 `ScaffoldAgent` 规范统一改为 `\paragraph{\ding{182} ...}`、`\paragraph{\ding{183} ...}`，并确保标点与粗体风格全篇一致。
  5. **统一表格配色与标记规范**：
     - 给所有实验表（Table 1、Table 2、Table 4 及附录 Table 11/12/13）的 `MemoryFlow` 行加上统一的柔和底纹（参考 `GitHarness` 配色，如 `\rowcolor{blue!6}` 或 `\rowcolor{gray!12}`）；
     - 核对每张表每列是否严格满足“**第一名 `\textbf{}`、第二名 `\underline{}`**”。
  6. **修正附录 Table 12（`tab:cross-model-full`）三行过期的子列数字**：把下面 3 行的 `Wide / DCC / Dialogue / Hop F1` 替换为最新权威评测值：
     - `Qwen2.5-1.5B-Instruct`：`Wide=68.08`、`DCC=33.96`、`Dialogue=68.10`、`Macro F1=54.73`、`Hop F1=26.86`
     - `Qwen3-4B`：`Wide=65.45`、`DCC=33.30`、`Dialogue=61.66`、`Macro F1=52.24`、`Hop F1=25.59`
     - `Qwen3-14B`：`Wide=63.12`、`DCC=34.61`、`Dialogue=66.11`、`Macro F1=54.18`、`Hop F1=25.60`
  7. **清理历史残留 & 附录规范化**：
     - 删除 `memoryflow.tex` 中注释掉的 `ScaffoldAgent` / `ScopeTree` 旧标题注释；
     - 删除项目压缩包里多余的历史旧文件（`ChatGPT Image May 17, 2026...png`、`fig/outline_tree_statistics.pdf`、`NotUse/`）；
     - 把 `7_Appendix.tex` 里 Appendix E.4 的纯文本算法步骤封装进规范的 `algorithm + algpseudocode` 伪代码框，并在 Appendix E.1 末尾补一个 5 行的软硬件环境小表（GPU：NVIDIA A800-80GB、精度 BF16、PyTorch / Transformers / vLLM 版本）。*(注：按志邦师兄意见，Prompt 展示盒不用补。)*

- **验收标准**：Overleaf 零 Error 编译通过，全局搜索 `GenMem` 为 0、搜索 `MEMORYFLOW` 粘连为 0、所有表格底纹和 `\ding` 编号全篇统一、无旧项目残留文件。

---

## 三、建议分工方式与交稿节奏

- **如果 2 位师妹协作**：
  - **同学 1** 负责：**任务 1（20 条人工 BibTeX 核验）+ 任务 2（精简 Related Work & 扩写附录）**（偏文献与写作）；
  - **同学 2** 负责：**任务 3（3 组高清矢量图绘制）+ 任务 4（全文 LaTeX 格式规范对齐与残留清理）**（偏可视化与排版）。
- **交稿方式**：直接在共享 Overleaf / Git 分支修改，完成后在群里同步已完成的勾选清单即可；遇到任何数据口径或格式不确定的地方随时在群里问政兴师兄！
