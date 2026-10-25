# CLAUDE.md — 医学幻觉检测项目（Yiyan Fang / ANU MedicalAIAgent / S3）

> 给新会话的 Claude：先完整读完本文件。用户是 Yiyan Fang（Jira 显示名），**用中文交流**。
> 最后更新：2026-10-13（LIME 排队中；v5 第 1 步已提交，见第 6 节“v5 进度”）。

---

## 0. 必须遵守的规则（最重要）

### 文件与权限
1. **只能修改 Gadi 上用户自己的项目文件夹 `/scratch/pp62/yf1199/`**。不要在家目录、`/tmp`、其他组员目录写任何东西。
   - 临时文件放 `/scratch/pp62/yf1199/tmp/`。
   - 运行任何会导入 matplotlib / shap / numba 的代码前，**必须**设置缓存目录，否则会写进家目录：
     ```bash
     export MPLCONFIGDIR=/scratch/pp62/yf1199/tmp/mplconfig XDG_CACHE_HOME=/scratch/pp62/yf1199/tmp/xdg_cache NUMBA_CACHE_DIR=/scratch/pp62/yf1199/tmp/xdg_cache/numba
     ```
   - pip 一律加 `--no-cache-dir`。
2. **共享环境 `/scratch/pp62/envs/medical-ai-py311`**：用户只授权过一次（2026-10-13）安装 shap 0.51.0 和 lime 0.2.0.1（及 22 个依赖，已核实没有改动任何已有包；安装前后包列表在 `tmp/shared_env_before.txt` / `shared_env_after.txt`）。**之后不要再改动共享环境**，除非用户再次明确授权。
3. 只读的外部路径：`/scratch/pp62/models/Qwen3-8B`（模型）、共享环境（只读使用）。
4. 历史违规（已修复，引以为戒）：曾往 Gadi `/tmp` 写过临时文件；曾因导入 matplotlib 在 `~/.cache`、`~/.config` 生成字体缓存。都已删除。

### SSH / Gadi
5. 登录：`ssh -i ~/.ssh/id_ed25519 yf1199@gadi.nci.org.au`（密钥已配置，无需密码）。
6. **只用一个持久连接（ControlMaster），不要频繁新建 SSH 连接轮询**。**这个连接会断**（10/14 断过两次，导致作业 19:45 完成却到次日 01:00 才发现）：后台轮询脚本必须检测 ssh 失败并自动重连（失败时用下面的命令重建 socket），不能只是静默重试——曾因每 30–45 秒连一次被登录节点限流约 20 分钟。
   ```bash
   ssh -f -N -M -S /tmp/gm.sock -o BatchMode=yes -o ServerAliveInterval=30 -i ~/.ssh/id_ed25519 yf1199@gadi.nci.org.au
   ssh -S /tmp/gm.sock x '<命令>'      # 之后都复用这个连接
   ```
   （`/tmp/gm.sock` 是用户 Mac 本地的 socket，不在 Gadi 上。）
7. 监控作业用低频轮询（≥90 秒）或 PBS 依赖（`qsub -W depend=afterok:<id>`）。
8. **绝不替用户输入密码或凭据**（NCI、Atlassian、GitHub 等），需要登录时请用户自己操作。

### Jira / GitHub / 对外操作
9. 改 Jira 前先给出草稿让用户确认（用户已同意的格式见第 6 节）。Jira 网址：https://anu-medicalaiagent.atlassian.net ，项目 MED，用户的 Epic 是 **MED-8 "S3 Citation & Hallucination"**，当前 Sprint 2（id=2），Sprint 3 从 10/10 开始。
10. GitHub 私有仓库：https://github.com/fengfangshuoyi-wq/medhallu-hallucination-detection 。Gadi 项目文件夹就是这个 git 仓库（分支 main），已配置 `core.sshCommand` 使用 `~/.ssh/id_github`。提交信息末尾加：
    `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
11. 用户 Mac 上的 PowerPoint：不要操作用户已打开的文档（用 AppleScript 导出 PDF 时曾报 -9074 错误）；检查 PPT 排版用文字溢出估算即可。

### 汇报风格
12. 如实汇报，**不要夸大**：例如 Week 9 在 HaluBench 上的提升主要来自非医学子集（DROP、FinanceBench），在医学子集上并未超过 v4。
13. 区分"同领域（训练过）"和"没见过的数据"上的成绩；AUC 作为主要比较指标，同时报告校准后的准确率。

---

## 1. 项目概述

- **任务**：医学问答的幻觉检测——给定问题、资料（knowledge/evidence）、答案，判断答案是否有幻觉。
- **团队框架**（组长）：Reasoning f(Q,E)→(R,A)（组长）；**Hallucination (E,R,A)→H（用户）**；Confidence g(Q,E,R,A,S)→C（Chajie，决定交付/转人工）；Retrieval（Mark）。用户的输出 H 是 Confidence 的输入信号，因此应输出**校准后的概率**。
- **评估范围（用户 2026-10-15 确定）**：只为 medical AI agent 服务，**只看医学数据**：MedHallu、HaluBench 的 CovidQA 和 PubMedQA 子集（以及将来 agent 自己的答案）。RAGTruth（MS MARCO 通用问答）、HaluBench 的 DROP / FinanceBench 不再作为决策依据，只作参考。
- **幻觉定义（用户 2026-10-13 确定）**：假设给的证据一定正确；幻觉 = 说法与证据**矛盾**或证据**没提到**（只看 Faithfulness，不评判事实本身对错）。因此打分用 P(不支持) = P(矛盾)+P(没提到) = 1−P(支持)；矛盾/没提到的三分类只为与零样本 prompt 一致和可解释，不影响打分。事实性（Factuality）不在本模块范围内。
- **计算资源**：NCI Gadi，项目 pp62，队列 gpuhopper（每作业 1 张 **H200 141GB**——不是 H100，作业日志 nvidia-smi 已确认；约 90 SU / GPU 小时）。Qwen3-8B 基座。

## 2. 目录结构（`/scratch/pp62/yf1199/`）

```
README.md          项目说明、结果表、复现命令
CLAUDE.md          本文件
code/              数据处理、训练、评测、三元组流程（paths.py 统一路径，可用 MEDHALLU_ROOT / MEDHALLU_MODEL 覆盖）
analysis/          分析脚本 + FINDINGS.md / FINDINGS_WEEK9.md / GADI_USAGE.md / 结果 JSON / figs/
jobs/              所有 PBS 脚本（在项目根目录 qsub jobs/xxx.pbs）
logs/              PBS 日志（不入 git）
data/ data_v2/ data_v3/ data_v3b/ data_v3full/ data_v4/ data_v4rt/ data_ragtruth/ data_halubench/ data_claimver/   数据（不入 git）
output/            LoRA adapter、评测 JSON、output/claims/ 三元组结果、output/claimver/ 5 折核对模型（不入 git）
tmp/               临时文件和缓存
```

## 3. 时间线与已完成工作

### Week 7（MED-40）：v1 基线
- MedHallu（pqa_artificial 训练 / pqa_labeled 测试），Qwen3-8B + LoRA（r=16, α=32, 2 epoch, bf16）→ 测试集 **99.4%**（基座 71.5%）。

### Week 8（MED-41~44）：发现并修复捷径
- **诊断**：无数据泄漏；但 MedHallu 正确答案是论文作者写的结论、幻觉答案由 Qwen2.5-14B 生成 → 只看答案的朴素贝叶斯探针 91%。v1 不给资料仍 88%；对"别题的真实答案"只识别 63.5%（基座 100%）。
- **v2**：加入"借来的别题真实答案"作为幻觉负样本。**v3**：用 Qwen3-8B 改写两类答案，作者与标签解耦（3 个种子，clean 切片 97.1%±0.3）。**v3b**（对抗过滤）、**v3-full**（4 倍数据）均放弃。**v4**：v3 数据 + RAGTruth 训练集。
- 测试切片（test_v3，每题 5 种答案）：clean（para_gt vs para_hall）、hard（gt vs swapped_gt）、original（gt vs hallucinated，50/50）。ALL 是 60% 幻觉，汇报时用切片。
- 跨数据集：RAGTruth QA（875，18% 幻觉）、HaluBench（2000，四个子集 DROP/FinanceBench/CovidQA/PubMedQA，已剔除 234 条与 MedHallu 重叠的 PubMedQA）。
- 关键结论：v1 在 RAGTruth 上 AUC 0.730 ≈ 基座 0.719；修复后 v2/v3 约 0.80（bootstrap 显著）；没见过的 HaluBench 上 v2–v4 都约 0.78。

### Week 9（MED-45, MED-64~68）：三元组逐条核对 + 概率输出
- **流程**（`code/claims_common.py`, `code/claims_run.py`）：
  1. 拆解：只给问题+答案（不给资料），输出 JSON：claim、triple、qual（population/comparison/value/unit/time）、neg、hedged；容错解析，最多 12 条。
  2. 回头核对：问题+答案是否陈述该说法，P<0.5 丢弃。
  3. 核对资料：读取 A/B/C（支持/矛盾/没提到）三个 token 的概率（一次前向，Qwen3 token id 32/33/34）。
  4. 数字说法：先生成≤6 行计算过程，再读 "Verdict:" 后的 A/B/C 概率；与直接判断取平均。
  5. 事实性（不给资料，A 真/B 假/C 不确定）单独输出，不参与打分。按 2026-10-13 的幻觉定义已不需要，部署时可以去掉这一步（省一次前向）。
  6. 可选证据聚焦（`--focus`）：最相关 5 句放在前面。
  7. 汇总 + 校准（`analysis/claims_eval.py`）：11 个特征 → 逻辑回归，5 折分组交叉验证（按问题/资料分组）。
- **大模型不微调**；只训练 12 参数的校准器（多特征 Platt scaling / stacking）。
- 5 折交叉验证微调核对模型（MED-64，RAGTruth 23,264 条说法级标签）：同领域说法级 AUC 0.738→0.878，但没见过的数据上变差（HaluBench −0.05），**未采用**。
- **最终结果（AUC）**：

| | MedHallu | RAGTruth | HaluBench（没见过） |
|---|---|---|---|
| 基座（答案级） | 0.925 | 0.719 | 0.715 |
| v4（Week 8） | 0.997（训练过） | 0.936（训练过） | 0.775 |
| 三元组零样本 | 0.869 | 0.779（focus） | **0.827**（focus） |
| 三元组 + 基座融合（无标签） | **0.929** | **0.791** | 0.809 |
| 融合 + 5 折校准 | 0.941 | 0.786 | 0.863 |

- 准确率（HaluBench）：v4 66.7% → 三元组 77.0%（校准后 70.0% → 80.3%）。DROP 0.50→0.77。校准误差 ECE 0.16–0.29 → ≈0.02。
- **医学子集不如 v4**：CovidQA 0.931 vs 0.980，PubMedQA 0.893 vs 0.902。CovidQA 原因：数据集捷径（正确答案 100% 是原文摘抄，幻觉 24%，单此规则 AUC 0.882）+ 列表式答案拆解错误（把问题里的"最"套到每一项）。
- 精确率（判为幻觉时真是幻觉的比例）：RAGTruth 仅 33–36%（幻觉少见），HaluBench 77–79%，MedHallu 校准后 88%。→ 应作为 Confidence 模块的初筛信号。
- 局限：不检查答案是否回答了问题（MedHallu 76% 幻觉属"误解问题"），所以与答案级判断融合有帮助。

### 11 个校准特征（`claims_eval.FEATURES`）
`max_lo_unsup, mean_lo_unsup, max_lo_con, max_lo_nm, max_lo_risk, nor_unsup, nor_risk, max_lo_false, n_claims, max_lo_unsup_direct, max_lo_unsup_reasoned`
（lo = 对数几率；nor = noisy-OR；risk = P(矛盾)+P(没提到)×P(事实错误)；数字说法默认用直接+推理平均。）构造原则：5 种说法级信号 × 汇总方式（max/mean/noisy-OR）+ 说法数量。先例：SummaC、AlignScore、FActScore、RAGTruth 定义、Platt scaling、Wolpert stacking；factuality/两视图/说法数量为自行设计 → 用 SHAP 验证。

## 4. 已完成：SHAP 特征选择（2026-10-13）

- 脚本 `analysis/shap_features.py`，结论 `analysis/FINDINGS_SHAP.md`，结果 `analysis/shap_results.json`，图 `analysis/figs/shap_*.png`。
- 结论：①11 个说法特征高度冗余（MedHallu 1 个特征就达到全集 AUC）；②核心 3 个信号在每个数据集每一折都入选前 5：base_margin（答案级）、mean_lo_unsup、max_lo_unsup_reasoned；③事实性特征贡献小（且按现定义不应使用：max_lo_false、max_lo_risk、nor_risk 依赖事实性）；④**校准器存在长度捷径**：answer_words 在三个数据集都是前 3，单独 AUC 0.66/0.69/0.50，部署时不应使用表面特征；⑤不同数据集特征排序一致性仅 0.66–0.68，需在目标领域重新校准。
- 推荐部署 core-3 校准器（AUC：MedHallu 0.940、RAGTruth 0.783、HaluBench 0.854，与 12 特征相差 ≤0.009）。
- 注意：用 `pgrep -f <脚本名>` 检查进程时会匹配到 ssh 命令本身，曾因此误报"仍在运行"；改用 `ps -u yf1199 -o pid,etime,cmd | grep <脚本> | grep -v grep` 并检查输出文件时间。

## 5. 已完成：LIME 分析（2026-10-14 跑完）

- **结论（`analysis/FINDINGS_LIME.md`）：预期没有出现，如实报告为阴性结果。** 资料归因占比 base 77.2% / v1 75.5% / v4 76.7%；每词答案/资料权重比 2.03 / 2.26 / 2.10；文风词占答案归因 1–2%；R² 0.82–0.88（拟合可靠）。占比被资料词数（约为答案的 6–7 倍）主导；逐词删除测不出整体文风捷径。Week 8 的行为测试仍是文风捷径的证据。三个模型都把引用样式词（Smith、2020）推向幻觉——按现定义，资料里没有的引用本来就算不支持。
- 以下为原计划（保留备查）：

- **为什么做**：导师建议用 LIME / SHAP；用来直观展示"模型看的是答案文风还是资料"。
- 脚本：`code/lime_explain.py`（主程序）、`analysis/lime_report.py`（汇总 + 出图）、作业 `jobs/lime_answerlevel.pbs`。
- **作业号 181136829**（gpuhopper），提交于 2026-10-13 19:15。截至 20:09 仍在排队：原因是 Gadi 所有 GPU 队列都满（gpuhopper 排队 428 / 运行 42），不是代码问题。
- **双队列排队（用户 2026-10-14 00:40 同意换板子）**：在 dgxa100（A100 80GB，16 CPU/GPU，**每个项目同时只能跑 1 个作业**）提交了副本 `jobs/lime_answerlevel_dgx.pbs`（**181156451**）和 `jobs/v5_counterfactual_dgx.pbs`（**181156450**）。副本开头有保护：若 gpuhopper 上的原作业仍在排队就 qdel 原作业后自己运行，否则立即退出；反过来 gpuhopper 原作业先开始时，要手动 qdel 对应的 dgxa100 副本。gpuvolta（V100）排队 2000+ 且不支持 bf16，不要用。
- 设置：MedHallu test_v3 原始切片随机 50 个问题 × {正确, 幻觉} = 100 条；模型 = 原版基座 / v1 / v4（同一基座 + PEFT 多 adapter，基座用 `disable_adapter()`）；打分 = 最后位置 logit("Hall"=71845) − logit("Not"=2623)；LIME 用 `lime.lime_base.LimeBase`，特征 = 答案词 + 资料词，每条 500 次扰动，核函数 sqrt(exp(−d²/25²))。作业先跑 1 题 × 20 次的冒烟测试。
- 输出：`output/lime/answerlevel.jsonl`、`analysis/lime_results.json`、`analysis/figs/lime_evidence_share.png`、`lime_example.png`。
- 检查是否完成：`qstat 181136829`（返回非 0 = 已结束）；日志 `lime_answer.o181136829` / `.e181136829`（结束后移到 `logs/`）。
- **LIME 完成后要做的事**：
  1. 读 `lime_answer.o181136829` 末尾的汇总表：每个模型的"资料归因占比"、"答案/资料每词贡献比"、"文风词占答案归因比例"、LIME R²，以及把答案推向"幻觉"最多的词。
  2. 预期：v1 资料归因占比最低、文风词占比最高（Week 8 文风捷径的直观证据）；v4 和基座更多看资料。如果结果不符合预期，如实报告，并检查 LIME R²（太低说明局部线性拟合不可靠）。
  3. 写 `analysis/FINDINGS_LIME.md`，把图 `lime_evidence_share.png` 和 `lime_example.png` 给用户看；结论更新到本文件；`git add` 结果和图并推送。
  4. 之后用同一套 LIME 脚本检查 **v5**（见下节），确认微调后的核对模型主要看资料、不看说法措辞。

## 6. 下一步：v5（多来源 + 反事实数据微调的说法核对模型）

- **背景**：导师要求方法中必须包含微调，不能只用原版基座。三元组框架保留，**只微调"逐条核对"这一步**（输入资料 + 一条说法，输出 A 支持 / B 矛盾 / C 没提到）；拆解等其他步骤仍用原版 Qwen3-8B。
- **命名**：v1–v4 = 答案级微调模型；MED-64 的核对模型（只用 RAGTruth、5 折交叉验证，换数据集变差，未采用）；新的叫 **v5**（不要叫"核对模型 v2"）。
- **训练数据（用户已确认）**：
  1. RAGTruth 说法级标签（已有，`data_claimver/all.jsonl`，23,264 条）；
  2. **自建医学反事实数据**：从 MedHallu **训练集**（pqa_artificial，不能用测试集 pqa_labeled）的 PubMed 摘要中选事实句 → 用 Qwen3-8B 改写成说法（标 A 支持）；改掉关键事实（数字、方向如 increased↔decreased、人群、否定）→ 标 B 矛盾；配另一篇摘要 → 标 C 没提到。同一条说法配不同证据，迫使模型看证据。**两个版本都要经过同样的改写**，生成后用"只看说法"的探针检查有没有改动痕迹之类的捷径，并抽样人工检查。
- **不用的数据集（用户已决定）**：SciFact（已删除；太旧、说法是人写的）、HealthVer（无许可证、太旧）、Med-HEAL（需 MIMIC-IV / PhysioNet 资格，标签主要由 GPT-4o 判定，只有 BioMistral 一个生成模型，成本高收益低）。
- **评估**："留一个数据集"交叉验证——每次留出一整个数据集不参与训练，在留出的数据集上测试（MedHallu、HaluBench 医学子集、RAGTruth 轮流）；最终把原版核对结果和 v5 核对结果都作为校准器的输入（core-3 特征思路），由校准器决定权重；用 LIME 检查 v5。
- 算力估计：反事实生成约 1 GPU 小时；留一数据集训练约 4–6 GPU 小时；重新核对测试集约 2 GPU 小时；LIME 约 1 GPU 小时。
- **注意**：GPU 队列很忙时作业可能排队数小时，提前提交；所有缓存指定到 `tmp/`。

### v5 进度（2026-10-15 01:20 更新）
- **第 1 步已完成**（10/14 19:42，23 分钟，35 SU）：3300 篇 → 3175 条可解析 → `data_v5/cf_gen.jsonl`。
- **第 2 步已跑**（`code/v5_prepare.py`）：过滤后保留 2313（73%）；样本 `analysis/v5_cf_sample.md`，探针 `analysis/v5_cf_probe.json`，训练混合已生成（full 13,845 = RAGTruth 7,590 + 反事实 6,255；cf 6,255）。
- **探针发现两个问题，训练前要修**：①“没提到”样本太容易：说法与资料的词重叠单特征 AUC 0.997（A vs C、B vs C）——配另一篇摘要几乎没有共同词；拟改为“同一摘要删掉来源句”作为困难负例（同主题、高重叠）。②只看说法 A vs B AUC 0.646（准确率 60.5%）：改动本身留下词汇痕迹（not、causally、completely 等，类似 NLI 的 annotation artifacts）。词重叠 A vs B 0.53、缺失数字 0.55、长度 0.50 正常。
- **10/15 修复（用户同意先修再训练）**：
  - 词汇平衡 `balance_cues`：删掉“只有假说法带否定词/夸大词”的摘要直到两类频率相等（删 465 篇）→ 只看说法 A vs B AUC 0.646→0.581（夸大 0.82→0.61，否定 0.69→0.63）。
  - “没提到”改用**同一摘要删掉来源句**（剩余句与说法/来源句词重叠 ≥0.6 或数字仍出现则改用相关摘要）：难样本 1148 / 相关 700；词重叠 AUC 0.997→0.953（难样本 0.927）。参照：RAGTruth 真实标注 A vs C 词重叠 AUC 0.81、A vs B 0.61。
  - **人工抽查 3 条难样本有 2 条标签可疑**（剩余句换说法复述了结论，如 PBL 例）→ 新增 `code/v5_filter_c.py`：训练作业开头用原版核对模型给每条 C 打分，P(支持) 或 P(矛盾) ≥0.5 就删掉整篇摘要，再重建混合数据并重跑探针（`analysis/v5_cf_filter.json`）。代价：偏向原版已能判对的样本。
- **v5 已完成（10/15 12:56，dgxa100 2h12m，158 SU）→ `analysis/FINDINGS_V5.md`**：过滤删掉 501/1848 条可疑“没提到”（难样本的 44%）。核对模型单独（同条件：直接判断、无聚焦）AUC：零样本 0.919/0.715/0.742（MedHallu/RAGTruth/HaluBench）；MED-64 0.886/0.842/0.690；**v5full 0.913/0.846/0.743**；v5cf 0.870/**0.792**/0.692。校准后 core3 0.941/0.783/0.855；+v5full 0.942/0.884/0.854；+v5cf 0.941/**0.835（+0.052，CI [0.026,0.079]，RAGTruth 未见过）**/0.858。结论：①反事实数据消除了 MED-64 的泛化损失（HaluBench 0.690→0.743）同时保留同领域提升；②在没见过的数据上微调不超过零样本，唯一例外是 v5cf→RAGTruth；③部署默认仍是零样本 core3，v5full 是“不伤泛化”的微调组件。未做：v5 的 LIME 检查。
- 训练作业（10/15 02:00 提交）：`jobs/v5_train.pbs` = 过滤 + 训练 full + 训练 cf + 两个模型各重新核对三个测试集（输出 `output/v5/{full,cf}_{halubench,ragtruth,test_v3}.jsonl`），**作业号 181269903**（gpuhopper，3h）；dgxa100 副本 **181269904**（`jobs/v5_train_dgx.pbs`，带保护）。预计运行约 1h40m（MED-64 7,590 条训练 28 分钟）。

#### 原计划（2026-10-13 20:40）
- **第 1 步 生成反事实数据**：`code/v5_counterfactual.py`，作业 `jobs/v5_counterfactual.pbs`，**作业号 181143360**（gpuhopper，排队中；dgxa100 副本 181156450，见第 5 节“双队列排队”；先跑 20 条冒烟测试再跑全量）。3000 篇训练摘要 + 300 篇验证摘要（data/train、data/val = pqa_artificial；已核对与所有测试集无重叠）。每篇挑一句结果句 → 说法 + 只改一处事实的假说法（改动类型 number/direction/population/negation/strength，number/direction 权重 ×2）→ 两者用 v3 同一改写 prompt 改写 → 存与标签无关的蕴含检查分数。输出 `data_v5/cf_gen.jsonl`。
- **第 2 步（CPU，登录节点）**：`python3 code/v5_prepare.py` → 过滤、配“没提到”（一半相关摘要 rank 3–20、一半随机）、每篇 A/B/C 各 1 条；捷径探针（只看说法 TF-IDF、词重叠、缺失数字、长度）写入 `analysis/v5_cf_probe.json`；人工抽查样本 `analysis/v5_cf_sample.md`（给用户看）；训练混合 `data_v5/full`（RAGTruth 全部 + 反事实）和 `data_v5/cf`（只反事实 = 留出 RAGTruth）。“留出 MedHallu”= 已有的 MED-64 RAGTruth-only 5 折集成，不再重训。
- **第 3 步**：探针和抽查通过后再提交 `jobs/v5_train_full.pbs`、`jobs/v5_train_cf.pbs`（训练 + 对三个测试集重新核对，输出 `output/v5/`）。超参与 MED-64 相同（1 epoch，4×4，lr 1e-4，r16）。
- **第 4 步**：校准器同时输入原版核对和 v5 核对特征（core-3 思路），比较留一数据集结果；用 LIME 检查 v5。

## 6b. 已完成：三元组抽取对比（BERT vs LLM，2026-10-15）→ `analysis/FINDINGS_TRIPLES.md`

- **结论**：NLI 判三元组与原句矛盾 Qwen（新规则）2.8% vs OpenIE6 10.3%；丢否定后真正反义：Qwen 3/142（2%）、OpenIE6 26/333（8%）。覆盖：OpenIE6 98% 单元、3.7 条/单元；Qwen 82%、1.4 条/单元（证据句 21% 为空）。速度：Qwen 605 s（1 H200），OpenIE6 ≈1200 s（8 CPU 核）。→ 按用户“可丢细节、不能矛盾”的标准 Qwen+极性规则更安全；BERT 并不明显更快，且环境脆弱。知识图谱若做，应作为校准器的额外信号，并对每个三元组做蕴含检查。
- OpenIE6 venv 已打包为 `tools/openie6/venv.tar` 并删除原目录（还约 2.1 万 inode），恢复：`cd tools/openie6 && tar -xf venv.tar`。

### 原记录

- **背景**：用户设想“证据拆三元组建知识图谱 → 答案三元组与图谱比对做快速结构检查 → 第二步再用完整证据让模型核对”。用户要求：**三元组可以丢细节，但绝不能与原句矛盾**（如丢掉 don't / not / may）。
- **已发现**：现有抽取（Week 9）三元组文字丢否定 63–77%、丢保留语气 56–62%（否定放在单独的 neg 标记里，且该标记漏标 24–75%，关键词粗估）。三元组字段从未被下游使用，核对用的是“原子说法句 + 限定条件”（`render_claim`）。不要再把 Week 9 流程说成“基于三元组核对”。
- **对比实验** `code/triples_compare.py`：100 道 MedHallu 题（正确/幻觉答案各 1 = 200 答案 + 903 句证据）。
  - Qwen3-8B 新规则（否定/保留语气必须写进关系）：作业 `jobs/triples_qwen.pbs`，**181270069**。
  - OpenIE6（BERT-base，CPU）：环境在 `tools/openie6/venv`（Python 3.7.4，torch 1.4 CPU，transformers 2.6.0；**约 2.1 万个文件，实验后删除**以还 inode），nltk 数据 `tools/nltk_data`，`run.py` 已改为懒加载 rescoring。模型下载：第一次 copyq 作业 181270117 因 Zenodo 很慢（约 270 KB/s，2 小时只下 1.96/6.6 GB）超时；已改为 `wget -c` 断点续传、时限 9 小时、只解压 oie_model 和 conj_model，**作业 181273414**；预测作业 **181273415**（依赖下载）。tar 包是未压缩 tar，顺序：warmup_oie_model → rescore_model → oie_model → conj_model …
  - 评分（CPU）：`python3 code/triples_compare.py score` → `analysis/triples_compare.json`：否定/保留语气保留率、独立 NLI 裁判（DeBERTa-v3-base-mnli-fever-anli，已下载到 hf_cache）判 原句→三元组 蕴含/中立/矛盾、覆盖率、速度。
- Qwen 第一版 prompt 因“Return [] if no fact”过严，58% 证据句为空，已改（结果存 `tmp/triples/qwen_prompt1.jsonl`）；第二版 1,543 条三元组（证据句空 21%），用时 605 s（1 GPU）。OpenIE6 4,100 条（几乎全覆盖），约 1,200 s（8 CPU 核，含加载）。OpenIE6 需要离线缓存 bert-base-cased / bert-large-cased（已下载到 `tools/openie6/data/pretrained_cache` 和 `tmp/xdg_cache`）。评分作业 **181294422**。
- v5 评估脚本 `analysis/v5_eval.py`（已用 MED-64 验证：core-3 复现 0.941/0.783/0.855；MED-64 在没见过的数据上单独很差，加入 core-3 仅 +0.001/+0.005，RAGTruth（见过）+0.106）。v5 结果出来后直接运行。

## 6c. 进行中（2026-10-15 下午，用户要求“按下一个方向来 v5 和知识图谱”）

- **v5 检查已完成**（25 分钟）：换证据后三个模型 100% 改判“没提到”→都在读证据；反事实验证集“矛盾”准确率 64%→91%/95%；真实 MedHallu 说法 v5 判“支持”49%→35%/18%（更严）；LIME 最匹配句权重 ≈ 随机（0.16 vs 0.155）→ LIME 不可用于定位，行为测试才是证据。见 FINDINGS_V5.md。
- 原计划：`code/v5_lime.py`，作业 181303865：①换证据测试：反事实验证集（未训练过）三分类准确率 + 把 A/B 的证据换成别篇摘要应变 C；真实 MedHallu 测试说法换证据后 P(支持) 应下降；②LIME（60 条真实说法，300 次扰动）：证据占比、说法/证据每词权重、证据权重落在“最匹配句”上的比例（附随机基线）。输出 `analysis/v5_lime.json`。
- **v5 为何没提升（`analysis/v5_strictness.py`，MedHallu 正确+原始幻觉 1,998 个答案）**：至少一条说法被判不支持的比例，正确答案 31%→59%（v5full）/84%（v5cf），幻觉答案 84%→93%/98%；误报增加远多于多抓到的幻觉，单独 AUC 0.885→0.876/0.813，进校准器后权重低、整体不变。
- **第一步（答案级判断）用微调版 v4 替换原版**（`analysis/answer_level_ft.py` → `analysis/answer_level_ft.json`）：core3 MedHallu 0.941→0.997（v4 训练过同来源，不算数）、CovidQA 0.952→0.982（+0.030，CI [0.017,0.045]，但 CovidQA 有“正确答案=原文摘抄”捷径，v1 也有 0.965）、PubMedQA 0.935→0.934（core3+v4 四特征 0.941，n.s.）。v4 单独 PubMedQA 0.901 < 原版 0.918。若报告需要“微调带来提升”，core3+v4 比 v5 更有说服力，最终需在 agent 标注数据上实测。
- **外部知识图谱（PrimeKG）覆盖率检查**（`analysis/kg_coverage.py`，数据 `data_kg/primekg/kg.csv` 982 MB，已 gitignore）：医学数据里答案三元组能在 PrimeKG 找到对应边的只有 0.3–3%（两端能链接 4.5–15%），且多数边与说法无关 → 外部图谱（单独或与证据图合并）对 H 不可行；最多用于实体名统一。药物安全信号可在 agent 自己的用药问题上再评估。
- **知识图谱 v2（三项改进：去掉假设/目的句的边、整条三元组用 S-PubMedBert 匹配、答案三元组直接对比前 3 句证据）也无改善**：ΔAUC MedHallu +0.002~+0.003、RAGTruth 句子匹配 +0.017 [+0.001,+0.036]（勉强）、HaluBench 0；有三元组的子集上也一样。结论：图谱与 core3 的 LLM 逐条核对高度重复，**不再作为检测信号发展，不训练 BERT/T5 抽取器**；如保留只用于解释（展示冲突的边/句子）。
- **知识图谱已完成 → `analysis/FINDINGS_KG.md`**：core3+KG ΔAUC MedHallu +0.004 [+0.002,+0.006]（显著但很小）、RAGTruth +0.014（不显著）、HaluBench −0.001；KG 单独 0.70/0.47/0.57。原因：只有 12–15% 答案三元组在图谱里有接近的边；摘要里的假设/目的句被当成事实边，导致正确答案被判矛盾；短答案/网页段落覆盖低（无可用三元组 21%/45%/70%）。结论：暂不值得训练 BERT/T5 提速；若继续，先只用结果/结论句建图。
- 原计划：知识图谱信号 `code/kg_build.py`（证据句+答案用 Qwen 极性规则抽三元组 → DeBERTa NLI 只保留原句蕴含的 → SapBERT 匹配答案三元组到同题证据边 → NLI(证据边→答案三元组)），作业 **181303866**（MedHallu，14,317 单元）、**181303867**（RAGTruth+HaluBench，20,748 单元）及 dgxa100 副本 **181303889**。评估 `analysis/kg_eval.py`（core3 vs core3+kg，ΔAUC 自助法区间）→ `analysis/kg_results.json`。图谱只作为校准器额外信号。
- 教训：用 sed 生成作业脚本时，替换内容含 `|` 会出错并提交空脚本（已删除 181303868）；改用 Python 生成。

## 6d. 进行中：优化第一步（答案级判断）+ 探索提高准确率（用户 2026-10-25 授权：不休眠、持续优化、可探索其他方法）

- **当前最好配置 = core3 + v4**（原版 + v4 两个答案级分数 + 两个说法特征，LR 校准；`analysis/step1_ft.py` → `step1_ft.json`）：MedHallu 0.997（v4 训练过同来源，不算泛化）、**CovidQA 0.979（+0.027 [0.016,0.039]）**、**PubMedQA 0.941（+0.006 [0.0002,0.011]）**；校准后准确率 0.976 / 0.926 / 0.868。
- CovidQA 捷径检查：正确答案 100% 原文摘抄、幻觉 10%，“是否摘抄”单规则 AUC 0.948；只看摘抄组（276 条，26 幻觉）v4 单独 0.98 vs 原版 0.87 → v4 的 CovidQA 能力部分真实。
- 各答案级微调模型作为 core3 额外特征（`analysis/adapters_med.py`）：CovidQA 靠 RAGTruth 数据（v4rt 0.976），PubMedQA 无单模型超过原版（v1 加入最高 0.951 但 v1 有文风捷径，不可信）。HaluBench PubMedQA 幻觉 = 作者结论被反转/改数字（与 MedHallu 训练幻觉类型不同）。
- 梯度提升校准器不优于 LR（PubMedQA 0.921 vs 0.941）→ 保留 LR。
- **预先登记的比较（避免在测试集上挑结果）**：core3、core3+v4、core3+v6、core3+reasoned；其余为探索性。统一评估 `analysis/step1_eval.py` → `step1_eval.json`。
- **v6**（`code/v6_answer_cf.py`，`jobs/v6.pbs` **182198133** + dgxa100 副本 **182198134**）：MedHallu 训练集作者结论做最小编辑（70% 改一个事实，30% 加一个证据没有的细节），原版=不幻觉、编辑版=幻觉（同作者文风，无文风捷径），提示词平衡 + 只看答案探针；与 data_v4 混合训练（v6 与 v4 唯一差别是这批数据）；评估 test_v3 / halubench / ragtruth + 行为测试。
- **推理式答案级判断**（`code/reasoned_judge.py`，`jobs/reasoned_judge.pbs` **182198135**）：原版先写 ≤8 行检查再读 A/B 判断，零样本，MedHallu + HaluBench 医学子集。
- **10/25 上午结果**：推理式答案级判断（预先登记）**不显著**：CovidQA core3+reasoned 0.955（Δ [-0.003,+0.009]），PubMedQA 0.940（[-0.002,+0.013]）；单独 0.885 / 0.887（原版 0.865 / 0.919）。探索性：所有已训练答案级 adapter（v1,v2,v3,v3full,v4,v4rt）一起进校准器 → PubMedQA 0.949（vs core3+v4 +0.008 [0.001,0.015]），CovidQA 0.980，MedHallu 0.998。最差说法（max）等额外说法特征、v5full/v5cf/med64 微调核对特征叠加在 core3+v4 上均无增益（说法层已饱和）。
- **PubMedQA 误差分析**：误报中约一半是作者观点/推测（证据确实没有，按用户定义判幻觉是对的，与 HaluBench 标注冲突）；漏报多为一个关键词被替换（VCAM-1→ICAM-1、left→right、stromal→tumor、multiple→single、dependent→independent、diagnostic→prognostic），核对模型常判"支持"；39% 漏报里有一个说法被核对模型拒绝但被平均稀释。HaluBench PubMedQA 每题只出现一次，无法与原结论配对算标注噪声。
- 新作业：**zs2 182198373**（`code/zs_round2.py`：4 个直接 chat 格式答案级提示，预先登记 direct4 = 平均；数字推理提示 v2：四舍五入算匹配、证据没给的数字判 C）；**revise 182198717**（`code/revise_check.py`：原版按证据最小修改答案，特征 = 替换词比例 / 删除词比例 / Yes-No 翻转；预先登记 core3+revise、core3+v4+revise）。
- **10/25 中午结果（详见 `analysis/FINDINGS_STEP1.md`）**：
  - 新评估协议：除每数据集 5 折 CV 外，加 **留一数据集（LODO）**：校准器只用另两个医学集拟合、不用目标集标签（= 部署到 agent 前的真实情况）。`step1_eval.py` 已输出 LODO。
  - **direct4**（原版，4 个 chat 格式单字母提示平均，预先登记）显著：MedHallu 0.954 [+0.010,+0.017]、CovidQA 0.964 [+0.005,+0.020]、PubMedQA 0.938 不显著；LODO 三集都不降。单独：CovidQA 0.947 vs 原 0.865。**最便宜的稳健提升。**
  - reasoned：MedHallu 显著 +0.009，HaluBench 不显著；direct4+reasoned（探索）0.956/0.962/0.941。num2（数字提示 v2）、revise（最小修改检查）无增益（revise 单独很强但与说法核对重叠）。
  - **v4 / 叠加所有 adapter 在 LODO 下 PubMedQA 变差**（准确率 0.780 / 0.726）→ 每集 CV 高估了叠加。
  - 标注量（`analysis/label_budget.py`）：目标集 25–100 条标注即可修复校准（core3+v4 PubMedQA 0.780→0.858→0.861）→ **约 100 条 agent 标注答案足够拟合校准器**。
  - 无标签按目标集标准化：50% 幻觉率时有效，但 10% 幻觉率时误报升到 0.35–0.42 → 不可用（`analysis/lodo_norm.py`）。
  - v6 数据捷径：fabricate 编辑只看答案即可识别（探针 0.967，多出的一句话）→ **v6b**（182199058）：正确侧也加一句证据支持的话，两侧新增句都用核对模型检查。
  - **v7**（182202105，`code/v7_chat_data.py`）：v4 数据改成 chat 格式 + 单字母（dqswap 占一半，字母不带标签），评估用同 4 个提示平均；预先登记 core3+v7。
- **10/25 下午结果（新最好 = core3 + v6b / v6）**：
  - **v6**（答案级反事实，预先登记）：CovidQA 0.983 [+0.020,+0.045]，**PubMedQA 0.963/0.906 [+0.017,+0.040]**；LODO PubMedQA 0.963/0.908（v4 0.928/0.780）。单独 PubMedQA 0.961（v4 0.905，原版 0.919）。
  - **v6b**（长度捷径修复版，预先登记）：PubMedQA 0.965/0.918 [+0.018,+0.044]，LODO 0.992/0.980/0.967（准确率 0.937/0.924/0.918）。v6b 仍有措辞差异（fabricate 只看答案探针 0.921），长度线索已无（0.486）。
  - **行为测试 AUC**（`code/behaviour_auc.py`，HaluBench 医学子集）：v6/v6b 去掉证据 → ~0.44–0.58，换别题证据 → 标 95–98% 为幻觉 → **确实读证据**，PubMedQA 提升不是只看答案的捷径。注意：v6 编辑方式与 HaluBench 造 PubMedQA 幻觉的方式相似（部分可能是构造匹配）。
  - v7（v4 数据 + chat 格式）无帮助（PubMedQA LODO 0.909/0.692）→ 起作用的是数据不是格式。reasoned 自一致（4 次采样）与贪心相同，4 倍成本，无用。在 v6b 上再加 direct4/reasoned 无增益。
  - **确认集**：`data_halubench/holdout.jsonl`（`code/prepare_halubench_holdout.py`：HaluBench 中未进 test 的 CovidQA 500 + PubMedQA 266，从未分析过）。`analysis/holdout_eval.py` 已在出分前提交（52c4be7，14:03）预先登记：core3 / +v4 / +v6 / +v6b（主）/ zero-shot；transfer（用三个现有测试集拟合校准器）+ in-set CV。作业 **holdout 182207524**。
- **确认集结果（15:30，预先登记，`analysis/holdout_eval.json`）**：校准器用三个现有测试集拟合、不用确认集标签。CovidQA：core3 0.938/0.852，+v4 0.977/0.918，+v6 0.983/0.932，**+v6b 0.982/0.930**；PubMedQA：core3 0.929/0.838，+v4 0.945/0.853，+v6 0.980/0.921，**+v6b 0.985/0.940**（vs v4 [+0.022,+0.060]）。→ **core3 + v6b 确认为最好配置**。注意：校准器训练集含同来源（CovidQA/PubMedQA test），检验的是同来源新问题。
- **v8 结果（17:50）**：`--variant c`（+swap 编辑、结果句式添加句、addition 线索平衡，2756 训练对），数据更干净（只看答案探针 0.660，v6b 0.736）。确认集 CovidQA 0.981/0.934、PubMedQA 0.986/0.947，**与 v6b 无差异**（Δ [−0.004,+0.002] / [−0.005,+0.008]）；LODO 0.992/0.985/0.968。更少依赖答案文字（MedHallu 去证据准确率 0.797 vs v6b 0.843）→ **推荐 v8 作默认答案级判断**（或 v6b，精度相同）。
- **有了 v6b/v8 后说法步骤对检测几乎无增益**（`analysis/claims_value.py`）：只用 adapter + 校准器 ≈ 完整流程；说法步骤保留用于解释/引用。
- 10/25 SU：约 1.45 KSU（v6 220, v6b 241, v7 168, v8 299, rjudge 54, rjsc 184, holdout 101, zs2 65, revise 52, behav 67）；pp62 本季度共用 6.61 / 106 KSU。
- **用户决定（10/25）：不要新模型**——不下载 Qwen3-14B/32B 等更大模型，继续只用 Qwen3-8B 优化；不要再询问。
- 注意：pp62 inode 197.5K/202K（10/25），磁盘 467 GB（其他组员增长）。

## 7. 其他待办

1. 把 SHAP 结论（core-3 校准器、长度捷径）和 LIME 结论写进汇报 / PPT。
2. 修复列表式答案的拆解规则（整体保留，不套用问题里的"最"），先在 CovidQA 500 条上验证。
3. 最有价值的医学测试集是用户团队 agent 自己的输出（200–300 条人工标注，也用于校准）——需要用户和组长 / 导师商量。
4. 其他想法：（更大模型：用户 10/25 决定不用）；（知识图谱用于 Factuality 层：按现定义不在范围内）；与 Chajie 对齐接口并画风险-覆盖率曲线。
5. 用户已放弃 LoRA 秩研究课题（ReLoRA/SRLoRA），不要再推进。
6. 未决小事：Week 8 / Week 9 的 PPT 只在本地会话文件夹（建议上传到 Gadi `docs/` 并推送）；Jira MED-43 / MED-45 的 "FinanceBench near chance" 措辞是否修正。

## 8. Jira 记录规则（已完成的任务）

- 格式：Objective / Work / Result / Done when + 末尾 Contribution 段，英文。
- Contribution 公式（仿照 Chajie）：
  ```
  Contribution = A×B×C points = A (a) × B (b) × C (c)
  A - Working time: a/10. Estimated active human effort: h hours (plausible range: x–y hours). ...
  B - Difficulty: b/10. ...
  C - Value: c/10. ...
  Scoring: A = min(10, estimated active hours at 1 point per hour). B and C each range from 0 to 10; maximum contribution is 1,000 points.
  Basis: Retrospective estimate ... Unattended GPU training/generation time ... excluded. Difficulty and value are subjective assessments.
  ```
  用户要求分数"比正常略高一点，但站得住"；记录工时与 A 一致。
- 已有任务：MED-40（W7, 504）、MED-41（480）、MED-42（576）、MED-43（648）、MED-44（200）、MED-45（W9 设计+试跑, 360）、MED-64（5 折核对模型, 576）、MED-65（最终评测与接口, 441）、MED-66（迭代1, 280）、MED-67（迭代2 数字, 288）、MED-68（迭代3 聚焦, 196）。均为"已完成"，Sprint 2。
- **2026-10-21 更新（用户：上周 10/13–10/16 是 Week 10）**：MED-78/79/80 标题改为 "Week 10:"；MED-79 LIME 已完成（210 = 5×6×7，5h，阴性结果）；MED-80 v5 已完成（720 = 10×9×8，12h）；新建 **MED-94** 三元组抽取对比（343 = 7×7×7，7h）、**MED-95** 知识图谱（448 = 8×8×7，8h），均为已完成、Sprint 3。注意：MED-78/79/80 已被 DAQI YANG 于 10/14 19:28 从 Sprint 3 挪到 Sprint 2，未改回（等用户与 DAQI 确认）。
- 2026-10-14 新建（标题都写 "Week 9:"，用户要求；Sprint 3 = sprint id 1，Sprint 2 = id 2）：MED-78 SHAP（已完成，336，7h）、MED-79 LIME（待办，Planned 240，预估 5h）、MED-80 v5（待办，Planned 720，预估 12h）。LIME / v5 完成后改为 Result + Contribution（Retrospective）并记录工时。
- **2026-10-25 新建（Week 11，Sprint 3，已完成，挂 MED-8，High）**：**MED-97** Step-1 零样本变体与迁移评估（560 = 10×7×8，11h）；**MED-98** Step-1 答案级反事实微调 v6/v6b/v8 + 确认集（810 = 10×9×9，13h）。Sprint 3 截止 2026-10-28。
- 写 Jira 的方式：在内置浏览器登录后用 REST API（/rest/api/3/issue，描述用 ADF：加粗段落标题 + 项目符号列表，仿 MED-65）；待办卡仿 MED-72 / MED-27 写 "Week N plan" + "Planned Contribution"，Basis 用 Prospective estimate。
- 已知 Jira 文本问题：MED-43/MED-45 曾写 "FinanceBench near chance"（实际 0.69–0.70），用户尚未决定是否修正。

## 9. 其他产出与位置

- **代码评审（Sprint 3 复盘，组长 Todd = Daqi Yang，GitHub ToddYang0614）**：评审流程为 Todd 代建分支、先在分支审改评分，Todd 建 PR，懿清同学最终批准。2026-10-25 已邀请 ToddYang0614 为本仓库协作者（个人仓库 = 整库读写，待接受）。评审包 `review_triples_kg.zip`（三元组对比 + 知识图谱代码、作业、结果、README；不含模型/数据）在本地会话文件夹，Gadi 上 `tmp/review_triples_kg/`。

- **PPT**：`Week8-YiyanFang.pptx`、`Week9-YiyanFang.pptx`（8 页，含 CovidQA 解释页和精确率页）只保存在本地会话文件夹里，**删除会话会一起删除**，建议用户另存；尚未上传到 Gadi / GitHub。
- 报告：`analysis/FINDINGS.md`（Week 7–8）、`analysis/FINDINGS_WEEK9.md`（含 2026-10-07 附录：准确率、医学证据、CovidQA）、`analysis/GADI_USAGE.md`（资源预估）。
- 关键脚本：`analysis/final_report.py`、`claims_final.py`、`accuracy_table.py`、`bootstrap_ci.py`、`style_check.py`、`slice_analysis.py`、`answer_only_probe.py`、`code/nb_probe.py`。
- SU 用量：项目 pp62 季度额度 106 KSU；用户累计约 3.5 KSU（截至 W9）。

## 10. 常用命令

```bash
# 激活环境（Gadi）
module load python3/3.11.7 && source /scratch/pp62/envs/medical-ai-py311/bin/activate
# 汇总表
python3 analysis/final_report.py ; python3 analysis/claims_final.py ; python3 analysis/accuracy_table.py
# 三元组流程（GPU 作业中）
python3 code/claims_run.py --test data_halubench/test.jsonl --numeric-reasoning --focus --out output/claims/xxx.jsonl
python3 analysis/claims_eval.py <name> <test.jsonl> <claims.jsonl> [v4_eval.json] [exclude_pilot.jsonl]
# 提交
git add -A && git commit -m "...\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push
```
