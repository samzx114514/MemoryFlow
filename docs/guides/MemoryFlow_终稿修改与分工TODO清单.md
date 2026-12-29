# MemoryFlow 初稿全量体检与终稿修改分工 TODO 清单

> **审查对象**：志邦师兄基于写作 Skill 生成的首版 LaTeX 稿件（`ARRJAN27_MemoryFlow.zip`，当前编译 18 页：8 页正文 + 飘到第 9 页的 Fig 3 + 9 页附录）  
> **对标标杆（组内高分 Few-Shot）**：`DFAMS`（ACL'26）、`Model Shapley`（NeurIPS'25）、`HARNESS-RL`、`ScaffoldAgent`、`AgenticRAG-R1`（重点参考 `ScaffoldAgent` 的 Related Work 篇幅与 `\ding` 排版、`AgenticRAG-R1` 的短小精悍实验写法与 Case Study 模板）  
> **总评**：初稿骨架非常完整、公式与附录工程细节极扎实，但目前存在 **5 处必须修复的硬伤（缺 20 条引用满屏 `(?)`、`\M` 粘连、Table 1 漏填 6 列已有数据且口径与摘要脱节、Fig 2 下标错误/Fig 3 文字重叠且越出 8 页正文限制）**，以及**篇幅精简、视觉升级与格式统一**工作。

---

## 模块 0：须先与志邦师兄、新科师兄确认的 5 个决策点（不动笔前先拍板）

> 按志邦师兄要求：**Intro 和 Method 的实质修改需先与两位师兄讨论定调后再改**。

1. **Intro 贡献重排与 Benchmark 正文占比**：
   - 目前初稿 `1_Introduction.tex` 的挑战 C1/C2 已经用上了新科师兄认可的“人话版”，但文末 **3 条 Contributions** 还没按新科师兄最新批注调整（新科建议：① Benchmark 与场景价值放第 1 条；② 定位+森林溯源放第 2 条；③ 高效+支持小模型回放放第 3 条）。
   - 同时目前整套 650 条 Benchmark 全部压在了 Appendix A，正文 4.1 仅 7 行带过——需确认是否将贡献按新科版改写，并在正文补一张极精简的 Benchmark 概览小表或半栏介绍。
2. **Table 1（主表）口径统一**：
   - 目前 Abstract 写的是“6 子集 `Qwen2.5-7B` Macro F1 = **57.25**”，但正文 Table 1 把 `DCC` 踢进附录 Table 11、拆成了 9 个任务列且**没有 `Avg / Macro F1`、没有 `Time / VRAM`**，导致读者在正文找不到 `57.25`！
   - 建议拍板：正文 Table 1 直接采用 **6 子集（含 DCC）+ `Macro F1` + `Hop F1` + `Time` + `VRAM`**（把 9 子任务细表留给附录），或者 9 任务列右侧加 `6-DS Avg / Time`——确保摘要数字在正文 Table 1 一眼可见。
3. **Table 2（选头消融）与 Table 3（森林消融）去留**：
   - 确认是否按志邦师兄组会建议**删除 Table 2 最后一行 `Gold-attention reference (58.50)`**，避免审稿人歧义；
   - 确认是否按两位师兄意见把 **Table 3（仅 4 行的森林消融）移入附录**、在 Method 3.3 中将“叶子自适应剪枝”弱化为一句话工程 trick，腾出正文宝贵版面放 **Table 12（5 大家族 8 模型跨家族泛化表）** 或 **帕累托效率泡泡图**。
4. **“小模型回放”实验展示形式**：
   - 确认新科师兄点名的“回放实验”是否直接用我们已有 650 条预测按 **“生成模型（Qwen2.5-7B / Qwen3-32B / DeepSeek / 闭源模型）× 小模型回放（1.5B–14B）”** 拆表展示，还是需要额外在 `Qwen3-32B` 生成的子集上补跑 30 分钟 `Qwen3-32B` 自回放对照。
5. **标题微调统一**：
   - 编译版 PDF 标题为 `... in Multi-Agent Harnesses`，但 `memoryflow.tex` 源码里写的是 `... in Agent Harnesses`，确认最终统一版本。

---

## 模块 1：可直接分给师妹的 4 项独立任务（附精确清单与 Few-Shot 要求）

### 任务 A【P0 最高优】：人工核验 20 条缺失引用 + 重建干净 `custom.bib`
- **现状问题**：当前正文与附录共引用 **29 个 key**，但 `custom.bib` 里只匹配到 9 个，**有 20 个引用全显示 `(?)`**；同时 `custom.bib` 混杂了 **1,164 条历史无关旧条目**，极易引发张冠李戴（此前组内论文曾踩过同类错引坑）。
- **操作铁律**：**严禁让大模型默写 BibTeX！** 必须由人工逐条上 **Google Scholar**（或官方 ACL Anthology / OpenReview / arXiv 页面）复制真实 BibTeX，核对“标题 + 第一作者 + 年份 + 会议/期刊”后，新建一份**只保留本文实际引用的干净 `custom.bib`**。
- **全部 20 个缺失 Key 核验清单（直接按此表逐条补齐）**：

| # | 源码中的 Cite Key | 对应论文（请去 Google Scholar 核对官方会议/arXiv 版本） |
|---:|---|---|
| 1 | `wu2024autogen` | AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation (Wu et al.) |
| 2 | `cohenwang2024contextcite` | ContextCite: Attributing Model Generation to Context (Cohen-Wang et al., NeurIPS 2024) |
| 3 | `cohenwang2025attention` | Learning to Attribute with Attention / AT2 (Cohen-Wang et al., ICML 2025) |
| 4 | `pan2026flashtrace` | FlashTrace (Pan et al., ICML 2026 / arXiv 2026) |
| 5 | `tang2024minicheck` | MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents (Tang et al., EMNLP 2024) |
| 6 | `xu2025modelshapley` | Model Shapley: Find Your Ideal Parameter Player via One Gradient Backpropagation (Chu/Xu/Jiang et al., NeurIPS 2025) |
| 7 | `zhang2025whowhen` | Who&When: Which Agent Causes Task Failures and When? (Zhang et al., ICML 2025) |
| 8 | `chen2026traceelephant` | TraceElephant (Chen et al., 2026) |
| 9 | `qi2026trajdebug` | TrajDebug / TrajErrBench (Qi et al., 2026) |
| 10 | `robertson1995okapi` | Okapi at TREC-3 / BM25 (Robertson et al., 1995) |
| 11 | `yang2018hotpotqa` | HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering (Yang et al., EMNLP 2018) |
| 12 | `ho2020constructing` | Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps / 2WikiMultiHopQA (Ho et al., COLING 2020) |
| 13 | `kwiatkowski2019natural` | Natural Questions: A Benchmark for Question Answering Research (Kwiatkowski et al., TACL 2019) |
| 14 | `mallen2023trust` | When Not to Trust Language Models / PopQA (Mallen et al., ACL 2023) |
| 15 | `arora2025healthbench` | HealthBench (OpenAI / Arora et al., 2025) |
| 16 | `yang2024sweagent` | SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (Yang et al., NeurIPS 2024) |
| 17 | `deng2025swebenchpro` | SWE-bench Pro (Deng et al., 2025) |
| 18 | `barres2025tau2bench` | $\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment (Barres et al., 2025) |
| 19 | `xu2024theagentcompany` | TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks (Xu et al., 2024/2025) |
| 20 | `chen2025browsecompplus` | BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent (Chen et al., 2025) |

- **顺手核查是否需补录的基础模型引用**（正文提到但尚未加 `\citep`）：`Qwen2.5`、`Qwen3`、`Llama-3.1`、`Gemma-3`、`Mistral-Nemo`、`WideSearch`（如正文引用需一并手贴 BibTeX）；同时检查已有的 9 条引用（如 `todd2023function` 应核实是否为 ICLR 2024 正式版、`wu2024retrieval` 应核实是否为 ICLR 2025 正式版）。

### 任务 B【P1】：压缩正文 `2_Relatedwork.tex` + 扩写详细版进附录
- **现状问题**：当前 Related Work 占了约 1.2 栏，偏长且部分句子泛泛而谈。
- **Few-Shot 标杆**：严格参照组内 **`ScaffoldAgent` Section 2** 的紧凑篇幅与写法：
  - 正文压至 **0.7–0.8 栏**，严格保留 **2 小节**（`2.1 Information Provenance and Context Attribution` 与 `2.2 Failure Attribution in Agent Trajectories`）；
  - 每小节结构统一为：**分类简述代表工作（2–3 句）→ 末句一句话点破共性局限、引出 MemoryFlow**；
  - 将更完整的四脉络文献综述（补充检索头机理、事实核查与多智能体记忆管理）整理为 **Appendix H: Extended Related Work**。

### 任务 C【P1】：常规高颜值矢量图绘制与现有坏图修复（数据均已就绪）
- **现状问题**：当前 Figure 3 不仅**越页飘到第 9 页**，样式也很简陋，且 `(a)` 柱顶数字 `523.1` 与子标题 `49 trajectories / 124 targets` **发生文字重叠**！
- **需产出的 3 组矢量 PDF 图（直接读取 243/244 现成 `.json` / `.npz`，高清矢量无位图模糊）**：
  1. **机理热力图（仿 `DFAMS` Fig 3 / `Model Shapley` Fig 1 风格）**：读取 `Qwen2.5-7B`、`Llama-3.1-8B`、`Qwen3-8B`、`Gemma-3-12B` 的 `L × H` 差分二阶 Shapley `.npz` 矩阵，画 2×2 跨家族热力图（直观呈现中层稀疏检索带 + Gemma-3 全局层富集 + 对比 FV 第 27 层范数劫持）。
  2. **效率-精度帕累托泡泡图（仿 `GitHarness` Fig 3 风格）**：横轴 = 650 条 GPU 耗时（对数轴），纵轴 = 6 库均 Macro F1，泡泡面积 = 峰值显存，MemoryFlow（`1.5B / 7B / Llama-8B`）稳占左上角帕累托前沿，一眼碾压 `FlashTrace / AT2 / ContextCite`。
  3. **效率与敏感性组合图（升级替换现有 Figure 3）**：修掉重叠问题，整合 `(a)` 固定负载递进加速（`523.1s → 171.1s → 88.7s → 56.7s`）、`(b)` DR2 20-claim 摊销曲线（`M = 1, 5, 10, 20` 四个实测点连线，比只画两根柱子直观得多！）、`(c)` $K \in \{1,2,3,5,8,12,16\}$ 倒 U 敏感性曲线（或 Gemma-3 滑窗对比）。

### 任务 D【P1】：全文 LaTeX 格式规范统一 + 附录标准件补齐
- **格式对齐清单（参照 `ScaffoldAgent` / `DFAMS` / `AgenticRAG-R1`）**：
  1. **修复 `\M` 宏词粘连**：在 `memoryflow.tex` 加入 `\usepackage{xspace}` 并改为 `\newcommand{\M}{\textsc{MemoryFlow}\xspace}`，消除全文所有 `MEMORYFLOWcombines`、`MEMORYFLOWachieves` 等粘连词；
  2. **统一 `\ding` 编号样式**：排查正文和附录（如 Appendix F、Appendix E.3 等纯文字堆砌处），按组内统一习惯用 `\paragraph{\ding{182} ...}`、`\paragraph{\ding{183} ...}` 切分并行小段，保持视觉节奏统一；
  3. **美化表格视觉**：给所有主表/消融表的 `MemoryFlow` 行统一加上浅灰/浅蓝底纹（`\rowcolor{gray!12}` 或 `\rowcolor{blue!6}`），检查每一张表的粗体（第 1 名）和下划线（第 2 名）是否严格一致；
  4. **清理双盲与历史残留**：删除 `memoryflow.tex` 里注释掉的 `ScaffoldAgent` / `ScopeTree` 历史标题注释，删掉 zip 中多余的 `ChatGPT Image...png`、`fig/outline_tree_statistics.pdf` 等旧项目垃圾文件；
  5. **补齐附录“防审稿人追杀”3 件套**：① **Algorithm 1 伪代码框**（`algorithm + algpseudocode` 宏包已加载，把 Appendix E.4 的纯文本步骤转为规范伪代码）；② **Prompt 展示盒**（`tcolorbox` 灰头圆角框，展示标注协议核心规则与 Table 4b `Qwen3-14B` Judge 评测 Prompt）；③ **计算环境与软件版本表**（A800-80GB、PyTorch/Transformers/vLLM 版本、单次校准与在线耗时）。

---

## 模块 2：由我们亲自攻克的 3 项硬核核心任务（不外包）

### 任务 E【P0】：重构精简 `5_Experiment.tex`（对标 `AgenticRAG-R1`）+ 填满 Table 1 漏数 & 严守 8 页硬限
1. **立刻填补 Table 1 `Qwen3-8B` 面板漏掉的 6 列实测数据**：
   - 当前 Table 1 里 `Qwen3-8B` 的 `FlashTrace` 和 `FlashTrace + Forest` 在 `DRBench / BC-Plus / SWE-agent / SWE-Pro / τ² / TAC` 全打了 `–`，而我们已经在 `244` 上跑完了全部 650 条（`panelb_flashtrace_q3_650_scoreboard.json` 现成可拆出精确子任务分！），直接填满！
   - 删掉 `Qwen3-8B` 面板中与上块完全重复的 `BM25 / MiniCheck` 行以及 3 行全 `–` 的空行（仅保留 `AT2: N/A` 脚注或单行），瞬间省出近半栏高度！
2. **重写 4.2–4.5 文字（学习 `AgenticRAG-R1` 短小精悍写法）**：
   - 当前实验分析段落冗长平铺、重复读表格数字，且反复出现过于保守的“免责套话”（如 4.4 节 `The measurement is conditional...`、4.5 节大段防御式转折）。
   - 改写原则：**每小节压缩 30%–40% 字数**，用 `\ding{182}\ding{183}\ding{184}` 直击核心规律与对比增量（`+X.XX pp`、`X.X×`），把细节留给附录，**把飘在第 9 页的 Figure 3 稳稳压回严格 8 页正文之内！**
3. **跨表数字终审**：核查文中提到的 `57.25` vs `57.41`（Table 1 650 条标准运行 vs Table 2a 同机单趟对比口径）给出一句极其自然的脚注说明，杜绝审稿人困惑。

### 任务 F【P0】：亲手设计制作 Fancy 跨轮信息流 Case Study（志邦师兄重点推荐）
- **设计目标**：参考 `AgenticRAG-R1` Table 12 的彩色角色/步骤高亮布局，并升级成志邦师兄提出的 **“左文高亮 + 右信息流矩阵 / 河流桑基图”双栏联动设计**：
  - **左侧**：精选 1 条真实 2–3 跳多源轨迹（从 `DR2` 或 `ModD` 挑选），用清晰色块标出 `Tool Source A`、`Tool Source B`、`Intermediate Note M`、`Final Claim c` 之间关键信息的浓缩与演变；
  - **右侧**：上方放对应的**跨轮注意力归因矩阵热图**（文字与矩阵一一对应），下方用**河流/桑基流向图**动态刻画多源证据如何汇聚进中间笔记并流向最终断言，同时标出单轮方法在哪里发生“溯源断链”。

### 任务 G【P1】：修复 Figure 2 硬伤 + 精修 Figure 1 + 产出“小模型回放”分析表
1. **修复 Figure 2（第 4 页）的两处硬伤（必改！）**：
   - 左下角 `Selected Heads + Weights` 框内标签错写成了 `h₃ h₂ h₃ h₄ h₃` → 必须修正为 **`h₁ h₂ h₃ h₄ h₅`**；
   - 右下角 `Early Termination` 框内 `Lₖ⁺` 与正文符号 $\ell_\star$ 不一致 → 统一为 **`L_1 ... L_{\ell_\star}`**，并放大框内偏小字号。
2. **升级 Figure 1（第 1 页）**：对比当前极简线框版与此前精绘彩色版，统一配色体系（与 Figure 2 / Figure 3 保持同色系学术风格），确保首页第一印象过硬。
3. **产出“小模型/跨模型回放（Generator × Replay Tracer）”分析表**：写 1 分钟脚本从已有 650 条预测按生成模型（`Qwen2.5-7B` / `Qwen3-32B` / `DeepSeek` / 闭源大模型）× 回放模型（`1.5B / 4B / 7B / 8B / 12B / 14B`）直接拆出回放对照表（如新科师兄确认需要，再补跑 30 分钟 `Qwen3-32B` 自回放）。

---

## 模块 3：投稿前终极质检 Checklist（对标组内 6 大避坑铁律）

- [ ] **零缺失引用**：编译日志 `0 undefined citations`，全文 `0` 个 `(?)`，每条 BibTeX 人工核验无张冠李戴、无重复条目。
- [ ] **零排版粘连与拼写错**：`\M` 加 `\xspace` 后全局扫描 `0` 粘连词；所有插图文字放大 200% 逐词终检，无重叠文字、无下标错位。
- [ ] **严格 8 页正文**：Conclusion 结束于第 8 页内，所有正文图表不溢出至第 9 页（Limitations / Ethics / References 从第 9 页起）。
- [ ] **图-表-文数字 100% 勾稽**：Abstract、Intro、Table 1、Table 2/3/4、Figure 3 与 Appendix 每一处数字逐项对账无矛盾。
- [ ] **双盲匿名彻底干净**：无个人/课题组 GitHub 链接、无本地路径或姓名、引用组内前序工作（`DFAMS` / `Model Shapley`）保持中性第三人称、删除 zip 内多余旧项目文件。
- [ ] **风格一致**：正文与附录 `\ding{182}...`、表格底纹与粗体/下划线、Related Work 紧凑度与 Experiments 节奏全部对齐组内高分标杆。
