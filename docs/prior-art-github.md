# Prior-Art 调研：开源排班/rostering 生态（GitHub）

调研日期：2026-12-09。方法：英文 + 日文检索，逐个打开仓库主页核实（stars、许可证、活跃度均以打开页面为准）；只看了搜索摘要、没打开本体的条目标，stars 未核实的标「未核实」。

先说结论：**求解器层是商品化的（OR-Tools / Timefold 都很强），但「日本医生 + 医局派遣 + 働き方改革规则」这一层在开源世界里不存在。** 最接近的三个项目分别做的是台湾护士（j3soon）、日本护士病栋（LLMkinmuhyo）、美国住院医（AAPM）——人群和法域都不同。G4 不是在重造一个已有的库；它要造的是别人没造过的那一层。详见文末分析。

---

## 一、求解器引擎（通用，不是排班产品）

### 1. Google OR-Tools（含官方排班示例）

- URL：https://github.com/google/or-tools ；官方教程 https://developers.google.com/optimization/scheduling/employee_scheduling
- Stars：14,529（2026-12-09 打开核实）；许可证：Apache-2.0；C++ 核心 + Python/C#/Java 封装；17,486 commits，持续活跃，Google 官方维护。
- 算法：CP-SAT（约束编程/SAT 混合）、LP/MIP 封装（GLOP、PDLP、SCIP、CBC 等）。
- 与排班的关系：仓库 `examples/` 里有官方 `shift_scheduling_sat.py`——一个相当完整的员工排班模型：软序列约束（连续同班种的天数上下限，硬/软界 + 罚分）、软总量约束（周班数上下限）、班种转换罚分、带权重的个人请求、按星期给定的覆盖需求。教程页另有简化版护士排班例（4 名护士 × 3 天）。
- 定位：**引擎 + 官方范例**，不是领域产品。它证明的是：G4 选 CP-SAT 做主线求解器是行业默认选项；但 OR-Tools 本身不含任何医疗或日本法规语义。

### 2. Timefold Solver（Java/Kotlin）+ Python 版

- URL：https://github.com/TimefoldAI/timefold-solver ；Python 版 https://github.com/TimefoldAI/timefold-solver-python
- Stars：1,897（打开核实）；许可证：Apache-2.0（Community Edition；另有闭源 Enterprise 版）；10,745 commits，活跃。由原 OptaPlanner 团队 2023 年从 OptaPlanner fork 而来。
- 算法：构造启发式 + 局部搜索（禁忌搜索/模拟退火类元启发式），**不证明最优性**（其第三方评测页亦明确指出这一点）。
- 值得注意的能力：Constraint Streams 写约束；**score justification**（对每条约束的得分给出理由说明，接近「解释」）；pinning（锁定部分分配再重排，与最小改动再排班同思路）；官方 Benchmarker 做方案对比。
- 定位：维护中的通用求解器库。若 G4 是 Java 栈，它是首选之一；但局部搜索给不出最优性 gap，也给不出不可行的证明——与 G4「排满或证明不可行」的口径冲突（见分析 4）。

### 3. Timefold Quickstarts（含 Employee Scheduling）

- URL：https://github.com/TimefoldAI/timefold-quickstarts
- Stars：613（打开核实）；许可证：Apache-2.0；Java/Kotlin + Quarkus/Spring；547 commits，活跃。
- 内容：十余个开箱示例，其中 Employee Scheduling 演示可用性 + 技能匹配 + 负载均衡（Load Balancing）；另有 Bed Allocation（医院床位）、Flight Crew 等。其网站还提供闭源的现成 Employee Shift Scheduling 模型（更多约束：技能、配对、公平等）。
- 定位：**quickstart/示例集**，是 LIU「去年在 GitHub 上搜到过这类库」最可能的候选之一（与 OR-Tools 示例、j3soon 并列）。

### 4. OptaPlanner（Apache KIE）及其 Nurse Rostering 示例

- URL：现主仓 https://github.com/apache/incubator-kie （含 Drools/OptaPlanner 等）；旧仓已归档并迁入 KIE 单体仓（据 Apache 镜像页说明）。
- Stars：未核实（旧 kiegroup 仓的历史星数无法从本次打开的页面确认）。
- 算法/定位：Timefold 的前身，Java 约束求解器的老牌实现。其 examples 中的 **nurserostering** 是教科书级的护士排班示例：基于 INRC-I 风格的约束集（合同类型、班次序列、覆盖、请求），带自定义 move（如 EmployeeMultipleChangeMove）。研究或学习元启发式排班建模时仍是经典参考，但新项目应看 Timefold 而非已归档的旧仓。

---

## 二、医疗排班专用项目（与 G4 人群最接近）

### 5. j3soon/nurse-scheduling（Nurse Scheduling System）

- URL：https://github.com/j3soon/nurse-scheduling ；站点 https://nursescheduling.org
- Stars：15（打开核实——星数很低，但工程完成度是本清单里最高的之一）；许可证：**AGPL-3.0**；Python（FastAPI 后端）+ Web 前端；2,170 commits，2023-12 创建，当前仍在活跃开发（dev 分支）。
- 算法：多后端可插拔——OR-Tools CP-SAT（默认推荐）、OR-Tools/SCIP、CBC、PuLP 封装，实验性 NVIDIA cuOpt GPU 后端。
- 领域：**护士**（台湾病栋场景，繁中文档）。核心设计是声明式 **Schedule Spec（YAML）**：人员、日期、班种、约束、偏好、导出设置全在一份 spec 里，求解器只认 spec。
- 约束与工程实践：真实病栋验证（2025 年末进入 3 个复杂多病栋场景、约 100 名护士，生成的表经微调即投入使用）；CI 里有真实场景回归语料（87 人病栋实例每周重放、校验确切分数与全部分配）；免费公共求解服务；隐私设计（提交求解前自动匿名化人员 ID）；实验性 AI 助手（编辑 spec 的聊天界面，非 NL 求解）。
- 定位：**维护中的真实产品级框架**。它证明了「声明式 spec + CP-SAT + 回归语料」这条路线能撑起真实病栋；但它做的是护士、台湾法域，且作者明确把审计轨迹、换班、发布流程划在范围之外（README 的 Project Scope 一节写得很清楚）。

### 6. moo-go-blind/LLMkinmuhyo（日本，护士病栋，LLM 技能形态）

- URL：https://github.com/moo-go-blind/LLMkinmuhyo
- Stars：0（打开核实）；许可证：MIT；2026-11-30 创建（非常新），22 commits。形态特殊：它是一个给 Claude/ChatGPT 等 AI 用的 **SKILL.md 技能包**，本体是 Python 脚本（`kinmuhyo/scripts/`，含取り込み・最適化・チェック・出力模块）。
- 算法：LLM 只负责把人话翻成小的操作 JSON；排班本体是 **scipy/HiGHS 的 MILP**，硬规则作为不可破约束求解。
- 领域：**日本医院病栋的护士月表**。功能与 G4 多处神似，必须如实记录：
- 日语自然语言交互改表（「青木さんの12日を休みに」），改动处锁定、其余最小限调整（等同 pinning + 最小改动再排班）；
- **不可行时拒绝出表**，用数字说明原因（「延べ529人日必要なのに470人日しかない」），并逐个试算给出「改这一条就能作れる」的方案——这与 G4 的不可行诊断 + 最小放宽提议是同一种产品思想；
- 区分「用户确认过的规则」（绝不违反）与「从前月表推定的设置」（要確認，违反时出表但标红提示）；
- 从前月 Excel/CSV/PDF/照片读取人员与模式。
- 局限：单病栋、护士、病栋级规则（配置人数・公休・連勤・夜勤→明け→休み），**不含**医師の働き方改革的 A/B/C 水準上限、兼业通算、宿日直許可等医生法规；无多院派遣、无职级/报酬概念；检查是其自身管线内的模块（チェック），不是与求解模型独立的审计器；无公开基准套件。
- 定位：一次性的个人项目形态（技能包），但**设计完成度高，是 G4 在「日语 NL 输入 + 不可行解释」两点上最近的先行者**。G4 在这两点上不能再宣称首创，只能宣称「医生派遣 + 日本医生法规」语境下的实现（见分析 2）。

### 7. arthurjyong/rostermonster（Roster Monster，医生，新加坡）

- URL：https://github.com/arthurjyong/rostermonster ；论文见 Intelligent Medicine 2025（DOI: 10.1016/j.imed.2025.12.007）
- Stars：0（打开核实）；许可证：MIT；R 语言；39 commits，2024-02 创建，小规模学术仓库。
- 算法：**Monte Carlo 采样**——在满足全部硬规则的可行解空间里随机生成大量排班（论文称生成了约 200 万个夜班可行表），再让人按指标挑，而不是优化一个目标函数。
- 领域：**初级医生（junior doctors）**，新加坡某三级医院心脏科真实试用一个月。规则用临床医生可编辑的电子表格输入（最低覆盖、call 后休息、受保护的培训门诊、休假、个人请求），刻意做成「临床医生可配置的决策支持，而非黑箱优化器」。
- 指标：公平 = 每人总负担（夜班 call 点数加权 + 日间任务）的标准差；连续性 = AMOC（每周覆盖每个团队的不同医生平均数，越低团队越稳定）——与 G4 的负担加权公平、连续性偏好是同一组关切。
- 定位：学术原型/一次性仓库，但**方法论值得学**：当利益相关者不信任优化器时，「生成大量可行解 + 透明指标 + 人来挑」是一条被真实科室接受过的路线；其公平/连续性指标定义也可借鉴。

### 8. Euda1mon1a/Autonomous-Assignment-Program-Manager（美国住院医，ACGME）

- URL：https://github.com/Euda1mon1a/Autonomous-Assignment-Program-Manager
- Stars：未核实（打开了仓库页，但抓取文本未含星数）；许可证：未核实。Python（FastAPI）+ Next.js 全栈，体量很大（含 97+ 个 MCP 工具、大量代理技能文档）。
- 算法：CP-SAT + 贪心，含求解器 kill-switch 与进度监控。
- 领域：**美国军队医疗体系的住院医（residency）排班**。最大特点是把 **ACGME 法规做成内置规则集**：80 小时/周（4 周滚动平均）、1-in-7 休假、PGY 分级监督比，实时合规校验 + 违规分级告警；另有排班验证脚本（12 项检查）与「韧性框架」（N-1/N-2 应急分析、后备表）。
- 定位：**「法规即代码」在美国法域的对应物**——证明了「把行医工时法规做成内置规则集 + 合规审计」这条产品路线有人走通了，但走的是 ACGME，不是日本の医師の働き方改革；且为单一 residency 项目、无跨院派遣与报酬概念。工程上文档与代理基建占比极高，核心求解部分反而朴素。

### 9. niceschedule/ai-call-scheduler（PostCallMD 教学示例，医生值班）

- URL：https://github.com/niceschedule/ai-call-scheduler （求解器源码：https://raw.githubusercontent.com/niceschedule/ai-call-scheduler/main/solver.py ）
- Stars：未核实；许可证：未核实。Python + CP-SAT，CSV 输入输出。作者 Nice Schedule, LLC 是商业产品 PostCallMD（美国医生值班排班 SaaS，带 Claude MCP 连接器）的厂商，此仓库是其 AI 教程用的**教学示例**，代码注释明说 "teaching example, not a production scheduler"。
- 规则设计有可借鉴处：班种标志位驱动硬规则（weekend_block = 周六周日同一人、next_day_off、post_call_ok）、假期前后不排 call 的软规则、历史月份衔接（月初规则读上月末数日）、按人 target/max 班数与周末班数、最小间隔天数。
- 定位：一次性教学仓库。价值在 CSV schema 与规则参数化的简洁表达，不在规模。

---

## 三、学术基准与竞赛代码（基准实践的标杆）

### 10. INRC-II 竞赛生态 + legraina/nurse-scheduler

- 竞赛：Second International Nurse Rostering Competition（2015，问题定义见 arXiv:1501.04177）。多阶段（逐周）护士排班，官方提供**统一实例格式、模拟器（Simulator）和独立验证器（validator.jar）**——验证器与参赛求解器完全独立，按官方权重核算成本并判定合法性；决赛成绩公开发表。
- 代表开源求解器：legraina/nurse-scheduler（C++；说明见 https://hub.docker.com/r/legraina/nurse-scheduler ，代码另有 Zenodo 存档 DOI: 10.5281/zenodo.3460633 / 3460634；stars 未核实）。方法：静态问题用 rotation-based branch-and-price（Legrain, Omer & Rosat, INFORMS Journal on Computing 2024）——其改进版可证明最优地解出全部 4 周 INRC-II 实例和 40% 的 8 周实例；动态问题用在线随机算法。仓库自带 INRC-II 全部基准实例。
- 对 G4 的意义：这是「可复现基准」的天花板——**固定实例 + 独立验证器 + 公开成绩**三件套。G4 的基准套件设计（Tier-3 的 INRC 接入）若能跑通，应同时学它的验证器独立性：审计器不与求解器共享代码路径，才有资格叫审计。

### 11. MiniZinc Physician Scheduling 基准（MiniZinc Challenge 2021）

- URL：https://benchmarks.minizinc.org/problems/physician-scheduling/
- 出处：TU Wien 团队的模型，出自 Geibinger et al., "Physician Scheduling During a Pandemic", CPAIOR 2021；5 个实例，模型文件 `physician-scheduling.mzn` 公开。
- 模型特点（已打开基准页核实）：决策是 **班次 × 科室（station）× 技能（skill）三维联合分配**；约束含连续工作 ≤6 天、周工时上限、夜班序列与历史衔接、禁止日、需求精确覆盖（含班次互相包含的 subsumption 规则）、**科室连续性**（每人全程至多出现在两个不同科室部门内，换科室计入目标罚分）、高风险人员的风险加权目标。
- 对 G4 的意义：这是本次调研找到的**唯一一个医生专属的公开基准**（护士基准则有 INRC-I/II 两代）。它的多站点 × 技能联合建模与科室连续性约束，对 G4 的多院派遣建模有直接参考价值；但它建模的是单院内多科室（疫情期奥地利医院），没有跨法人派遣、职级、报酬与日本法规。

### 12. AutoShiftPlanner（通用员工排班桌面应用）

- URL：项目站 https://betaiotazeta.github.io/AutoShiftPlanner/ （源码在 GitHub 同名仓库）
- Stars：未核实；许可证：GPL-3.0（项目站核实）；Java + OptaPlanner，Maven 桌面应用。
- 特点：半小时粒度的时间轴（而非班种粒度）、规则 + 偏好驱动、跨平台免安装；面向零售等连续营业场景，非医疗。
- 定位：一次性个人项目。作为「OptaPlanner 教学级用法」的例子存在，领域与规模都与 G4 无关，仅作生态完整性记录。

---

## 四、分析

### 1. 最好的那批做对了什么（G4 应学/应达到）

1. **声明式 spec 作为唯一事实源**（j3soon）：人员、约束、偏好全部收敛到一份可版本化的 YAML spec，求解器只是 spec 的消费者。这让「规则审计」和「回归测试」有了挂载点。G4 的 TOML 单配置 + 规则库设计与此同构，应明确对标。
2. **软约束的「硬界/软界 + 罚分」建模惯用法**（OR-Tools 官方 shift_scheduling_sat）：连续段长度、周期总量都用 (hard_min, soft_min, min_penalty, soft_max, hard_max, max_penalty) 六元组表达——G4 的连勤、当直回数、间隔类规则应统一用这个惯用法，而不是每条规则各写一套。
3. **真实场景回归语料进 CI**（j3soon）：87 人真实病栋实例每周重放、断言确切分数。G4 的基准套件（多种子 × 多规模）应再进一步：不只断言分数，还断言 100% 排满或不可行证明的状态。
4. **基准三件套：固定实例 + 独立验证器 + 公开成绩**（INRC-II）：这是可复现性的定义。G4 的独立检查器若想被称作「审计」，必须满足 INRC validator 的标准——与求解器零共享代码、按公开规则逐条判定、输出可被第三方复算。
5. **不可行时「拒绝出表 + 数字解释 + 可行化提案」**（LLMkinmuhyo）：它把「作れません」做成了产品功能而非报错。G4 的诊断 + 最小放宽与它是同一思想，应学它的表达方式（用人员日缺口等具体数字说话、提案逐个试算验证后再呈现）。
6. **法规即代码 + 分级告警**（AAPM 的 ACGME 实现）：法规条文逐条落成带 ID 的规则、违规按严重度分级。G4 的规则 ID 体系（28H/9H/CAP 系列）应同样做到「每条法规一个可单独开关、可单独审计的规则对象」。
7. **透明指标优先于黑箱最优**（Roster Monster）：公平用负担标准差、连续性用 AMOC 这类临床可理解的指标，并把指标定义写进文档。G4 的同级收入 spread、负担 spread 应同样给出临床/运营能读懂的定义与单位。
8. **pinning / 最小改动再排班是一等公民**（Timefold 的 pinning、LLMkinmuhyo 的锁定改动处、j3soon 的再优化定位）：真实运用中排班是反复修订的，初始生成反而是小头。G4 的紧急再排班（变更处数最小化）正踩在这条主线上，方向正确。

### 2. 没有人做的事（逐项核查结果）

| G4 的目标能力 | 生态现状 | 判定 |
|---|---|---|
| 医師の働き方改革内置规则集（A/B/C 水準 960/1860h 上限、月 100h、28h 连续、9h 间隔、代償休息） | 无任何仓库实现。AAPM 做的是美国 ACGME（80h/1-in-7/监督比）；j3soon、LLMkinmuhyo 是通用病栋规则 | **空白，G4 独有** |
| 副業・兼業の労働時間通算（跨雇主合并计入上限） | 未见任何实现——所有项目都假设单一雇主 | **空白，G4 独有** |
| 宿日直許可的工时会计开关（有许可剔除、无许可全额计入） | 未见任何实现 | **空白，G4 独有** |
| 医局派遣：大学基点 × 30–40 家关联医院、职级 tier、premium 枠的年功优先/公平政策、同级收入均等 | 未见。MiniZinc 模型有单院多科室 × 技能，但无跨院派遣、无职级、无报酬 | **空白，G4 独有** |
| 日语 NL 输入约束 | **有先行者**：LLMkinmuhyo（护士病栋，LLM 技能 + MILP）；另有 LLM 代理 + CP-SAT 的护士排班演示 | 部分已有——G4 的差异在语境（医生派遣 + 本业固定模式的周期句 + 解析精度测定），不能宣称 NL 本身首创 |
| 独立审计检查器 | INRC-II 的官方 validator 是独立验证器的先例（但只服务竞赛格式）；AAPM 有验证脚本、j3soon 有回归测试，均为自家管线内。跨求解器、按日本法规逐条审计的独立检查器未见 | 近空白（有先例思想，无对应实现） |
| 不可行诊断 + 最小放宽提案 | LLMkinmuhyo 已实现同思想（数字解释 + 逐个试算的单条变更提案，护士病栋语境）；Timefold 有 score justification（解释得分，非放宽搜索） | 部分已有——G4 的差异在求解器级不可行核心（assumption-based）+ 多院派遣模型，不能宣称思想首创 |
| 医生排班的可复现公开基准套件 | 仅有 MiniZinc physician 基准（5 实例，疫情期单院模型）；INRC 是护士的。日本医生派遣基准不存在 | **空白（医生领域仅一个小基准），G4 可立** |

### 3. 重复造轮子风险判定

**结论：不存在现成的可替代品，重复风险低；但「新颖性」的表述必须收窄到正确的层。**

- 求解器层：完全商品化。G4 用 OR-Tools CP-SAT 是站在轮子上，不算造轮子；若改用 Timefold 也是同理。这一层不要宣称任何原创。
- 通用排班框架层：j3soon（护士/台湾）、AAPM（住院医/美国）证明了「声明式 spec + CP-SAT + 法规规则集」的工程形态可行，但两者的领域模型都无法平移到日本医生派遣：前者无法域是病栋护士且 AGPL，后者是 ACGME。直接 fork 任何一个，省下的只是脚手架，要重写的恰是最难的领域层。
- 日本国内层：LLMkinmuhyo 是唯一同语境（日语、日本医院）的先行者，但它解决的是单病栋护士月表，与医局派遣是两个问题；它在 NL 交互与不可行解释上的设计应被致敬和学习，而不是被假装不存在。
- 因此 G4 的正当定位是：**在商品化求解器之上，补建「日本医生法规 + 医局派遣结构」这个开源生态里缺失的领域层，并附带该领域第一个可复现基准。** 这个定位经得起逐项核查；任何超出这个范围的「首创」表述（比如「首个 NL 排班」「首个不可行诊断」）都会被 LLMkinmuhyo 的存在证伪。

### 4. 若要借用现成库：借什么、改变什么、不改变什么

- **OR-Tools CP-SAT（Apache-2.0）——推荐且已是事实选择。** 借它改变的是：不用自研求解器，获得最优性 gap 与不可行证明能力（Timefold 的局部搜索给不了这两样，而 G4 的「排满或证明不可行」口径正依赖它们）。它不覆盖的：全部日本法规语义、派遣网络、职级与报酬模型、NL 层、审计器——即 G4 的全部价值层。
- **Timefold Solver（Apache-2.0）——不推荐切换。** 它的强项（Constraint Streams 的可读性、justification、Java 生态）对一个 Python 项目帮助有限，且换用它会失去最优性证明与不可行证明，直接削弱 G4 的核心口径。仅当未来做 Java 服务化时再考虑。
- **j3soon/nurse-scheduling（AGPL-3.0）——只学设计，不借代码。** 其 Schedule Spec 的字段设计、回归语料进 CI 的做法值得逐项参考；但 AGPL 的 copyleft 会传染 G4 的分发，且其护士病栋数据模型与派遣问题不匹配，代码复用的实际收益低。
- **LLMkinmuhyo（MIT）——设计参考，非代码基础。** 它的「确认规则 vs 推定设置」二分、不可行时的数字解释话术、最小改动修复流程，是 G4 的 NL 层与诊断层应直接对标的产品设计；但其实现是依附 LLM 技能宿主的单病栋脚本，无法承载多院派遣模型。
- **INRC-II 实例与 validator 思想——借格式，不借领域。** G4 的 Tier-3 INRC 接入（把求解器跑上 INRC 实例与文献最优值同表）是给自己的求解质量找外部锚点；同时应把「验证器独立」这一竞赛级标准移植到 G4 自己的基准套件上。

---

## 附：LIU「去年搜到过这类库」的可能对象

无法确知，仅按时间与知名度推测：OR-Tools 官方排班示例（长期存在）、Timefold Quickstarts（2023 年起活跃推广）、j3soon/nurse-scheduling（2023-12 创建，2025 年进入真实病栋）三者最可能。LLMkinmuhyo 创建于 2026-11-30，不在「去年」的范围内，是本次调研新发现的同语境先行者。

*本文件为内部定位参照：结论用于 G4 的 README 口径与设计取舍；对外表述遵循「公开资料未见提及」的分寸，不点名贬损任何项目。*
