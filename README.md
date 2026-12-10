# qqchatbot_chisa
2026.11制作，一个好用的群聊bot，本体部署在USTCvlab上，我制作了：1.自主学习记忆库，可以在监听群友怪话时学习群友的口癖，让bot越来越像人。2.表情包记录库：自主记录出现频率较高的表情包，并通过上下文将其分类，会在合适的场合运用。3.独立记忆库，对每个群友都有独立的记忆，bot会像人一样越来越了解你。4.主人权限，可以设置主人权限，主人可通过在群聊中“/帮助”获取指令种类，再写指令直接改llm的提示词，限制（回答概率...)感兴趣的话可以试试哦

---

# QQ 机器人（OneBot v11 + 大模型）

一个跑在自己电脑或服务器上的 QQ 聊天机器人：有独立人设、长期记忆、群内黑话学习、表情包理解与发送、
联网搜索、多轮短句发言，并且带一个网页控制台，改配置不用动代码。

> 项目性质：个人自托管项目，依赖第三方 QQ 协议端 [NapCat](https://github.com/NapNeko/NapCatQQ)。
> 使用前请自行确认符合 QQ 用户协议与当地法规；因使用本项目导致的账号风险由使用者自负。

---

## 目录

1. [它能做什么](#1-它能做什么)
2. [工作原理](#2-工作原理)
3. [环境要求](#3-环境要求)
4. [安装步骤（从零开始）](#4-安装步骤从零开始)
5. [首次配置](#5-首次配置)
6. [群聊触发规则](#6-群聊触发规则)
7. [指令手册](#7-指令手册)
8. [配置项参考](#8-配置项参考)
9. [可选功能](#9-可选功能)
10. [部署成后台服务](#10-部署成后台服务)
11. [备份、升级与排错](#11-备份升级与排错)
12. [常见问题](#12-常见问题)
13. [项目结构](#13-项目结构)
14. [测试](#14-测试)

---

## 1. 它能做什么

| 能力 | 说明 |
|---|---|
| 人设对话 | 人设、身份、语气、背景都存在数据库里，支持多套人设并绑定到不同群/个人 |
| 长期记忆 | 自动提炼对话要点、相处偏好、待续事项；可按会话隔离，也能单独删除 |
| 群聊理解 | 记录群内最近对话作为上下文；引用回复时能找回被引用的原话 |
| 黑话学习 | 旁路统计群里反复出现的说法，判断"按字面讲不通"才收录，并给出意思与用法 |
| 表情包 | 自动下载群里的图片、按频率收藏、用视觉模型描述并打标签，回复时按语境挑选发送 |
| 多轮发言 | 闲聊时把回复拆成 2–3 条短消息、带自然间隔；技术问答整条发 |
| 联网搜索 | 配了搜索 API 才会出网；查不到就老实说不知道，不编造 |
| 定时与主动关心 | 支持定时提醒、免打扰时段、主动问候（可关） |
| 网页控制台 | 改模型、主人、概率、人设、成长笔记、主动发消息，都在浏览器里点 |
| 主人指令 | 在 QQ 里用 `/` 开头改本群的触发概率、限制、提示词、记忆 |

---

## 2. 工作原理

```
┌──────────┐   QQ 协议    ┌─────────────┐  反向 WebSocket   ┌──────────────────┐
│ 你的 QQ  │ ◄──────────► │   NapCat    │ ───────────────► │  本项目（Python） │
└──────────┘              └─────────────┘  127.0.0.1:8080  └────────┬─────────┘
                                                                    │
                          ┌─────────────────────────────────────────┴────────────┐
                          │   brain.py      主模型调用、拼提示词、记忆提炼       │
                          │   qq_adapter/   OneBot 事件解析、是否回复、发送      │
                          │   database.py   SQLite：记忆/人设/配置/群历史        │
                          │   learning.py   群内黑话学习库                       │
                          │   memes.py      表情包采集/理解/挑选                 │
                          │   search.py     可选联网搜索                         │
                          │   action_*.py   定时任务、主动关心、免打扰           │
                          │   main.py       FastAPI + 网页控制台（:8000）        │
                          └──────────────────────────────────────────────────────┘
```

要点：

- **本项目不直接登录 QQ**，它只跟 NapCat 说话。NapCat 负责真正的 QQ 登录。
- 通信协议是 **OneBot v11 反向 WebSocket**：本项目开一个 WS 服务端（默认 `127.0.0.1:8080`），NapCat 连上来。
- 模型接口按 **OpenAI 兼容格式**（`POST /chat/completions`）调用，所以 DeepSeek、通义、GLM、自建网关都能用。

---

## 3. 环境要求

| 项目 | 要求 |
|---|---|
| 系统 | Linux（Ubuntu 22.04/24.04 已验证）或 Windows 10/11 |
| Python | 3.10 – 3.12（推荐 3.12） |
| 内存 | ≥ 1 GB（用 NapCat 时建议 2 GB 以上） |
| 磁盘 | ≥ 2 GB（表情包会逐渐变大） |
| 网络 | 能访问你选的模型 API；NapCat 需要能登录 QQ |
| 其他 | NapCat + QQ NT 客户端（见 4.2） |

---

## 4. 安装步骤（从零开始）

### 4.1 获取代码与依赖

```bash
git clone <你的仓库地址> qqbot
cd qqbot
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` 内容很少：FastAPI、uvicorn、websockets、requests、pydantic、Pillow。

### 4.2 安装 NapCat（关键一步）

NapCat 是把 QQ 转成 OneBot 协议的中转程序。**它需要先装好 QQ NT 客户端。**

#### 方案 A：Windows（新手推荐）

1. 安装 [QQ NT 客户端](https://im.qq.com/)（Windows 版）。
2. 下载 NapCat 的 **Shell 安装包**：到 [NapCat Release](https://github.com/NapNeko/NapCatQQ/releases) 下载
   `NapCat.Shell.zip`。
3. 解压到任意目录，运行 `launcher.bat`（或 `napcat.bat`）启动。
4. 按提示扫码登录你的 **机器人 QQ 号**（建议用小号，不要用主号）。

#### 方案 B：Linux（Ubuntu，无桌面环境）

Linux 下 QQ 需要图形环境，通常用 Xvfb 虚拟屏幕。仓库里的 `linux-amd64/prepare-qq.sh` 做了自动化，
但需要你先把两个文件放进 `linux-amd64/`：

```
linux-amd64/
├── QQ_<版本>_amd64_01.deb      # 从 im.qq.com 下载的 Linux 版 QQ 安装包
├── NapCat.Shell.zip            # 从 NapCat Release 下载
├── SHA256SUMS                  # 可选：校验用
└── prepare-qq.sh
```

然后：

```bash
bash linux-amd64/prepare-qq.sh      # 解包 QQ、把 NapCat 注入进去，生成 ~/.local/share/qqbot-runtime
```

安装 Xvfb（如果没有桌面）：

```bash
sudo apt install -y xvfb
Xvfb :99 -screen 0 1280x800x24 &
export DISPLAY=:99
```

启动 QQ + NapCat：

```bash
cd ~/.local/share/qqbot-runtime/opt/QQ
DISPLAY=:99 ./qq --no-sandbox
```

> 版本不匹配会失败。脚本里写死了校验的 QQ 版本号，如果 `prepare-qq.sh` 报版本错误，
> 就改成你下载的那个版本，或者直接用官方 NapCat 的 Docker 方案。

#### 配置 NapCat 连接本项目

NapCat 启动后打开它的 WebUI（默认 `http://127.0.0.1:6099`，首次启动日志里会给 token），
进入 **网络配置**，新增一个 **WebSocket 客户端**（反向 WS）：

| 配置项 | 填什么 |
|---|---|
| 名称 | `qqbot`（随意） |
| URL | `ws://127.0.0.1:8080` |
| 消息格式 | `array`（推荐）或 `string`，本项目两种都支持 |
| Token | 留空即可（本项目默认不校验；要加校验见 8 节） |
| 启用 | ✅ |

保存后 NapCat 会自动连上本项目。连接成功的标志：本项目日志出现
`QQ 客户端已成功连接到反向 WebSocket`。

> 本项目和 NapCat 在同一台机器时用 `127.0.0.1`；如果分开部署，把 URL 改成项目所在机器的 IP，
> 并把项目监听的 `QQBOT_WS_HOST` 设成 `0.0.0.0`（**务必配合防火墙或 Token**）。

### 4.3 启动本项目

```bash
source .venv/bin/activate
python main.py
```

看到这两行就正常：

```
OneBot listening on 127.0.0.1:8080
QQ 客户端已成功连接到反向 WebSocket: ('127.0.0.1', xxxxx)
```

浏览器打开 <http://127.0.0.1:8000> 就是控制台。

### 4.4 验证是否真的在服务

```bash
curl -s http://127.0.0.1:8000/api/status
```

```json
{"qq_connected": true, "owner_qq": "", "owners": [], "group_reply_probability": 0.05, ...}
```

`qq_connected: true` 表示 NapCat 已连上。这时用手机 QQ 给机器人**私聊**发一句话，它应该会回。

---

## 5. 首次配置

刚装好时数据库是空的：**没有主人、没有人设、没有模型**。按下面顺序配。

### 5.1 填模型 API（必须）

控制台 → **🔑 模型 API**：

| 字段 | 说明 | 示例 |
|---|---|---|
| Base URL | OpenAI 兼容地址（不要带 `/chat/completions`） | `https://api.deepseek.com` |
| API Key | 你的密钥 | `sk-...` |
| 模型名 | 对话模型 | `deepseek-chat` |

也支持环境变量代替界面填写：

```bash
export QQBOT_OWNER_QQ=你的QQ号
```

填完点保存，再在 QQ 里私聊发一句话测试。

> 任何 OpenAI 兼容网关都可以：把 Base URL 换成网关地址、模型名换成网关上的模型名即可。
> 如果某个模型对 JSON 输出不友好（学习库/表情包打标签要用），可以把「判断模型」单独设成另一个模型。

### 5.2 设主人（必须）

控制台 → **👑 权限与群聊策略** → **主人 QQ**，填你自己的 QQ 号。

- 可以填多个（逗号或空格分隔），都有管理权限。
- 「称呼上的唯一主人」默认是第一个填的号；想让机器人叫你别的称呼，可改 `primary_owner_name`（见 8 节）。
- **没设主人时，`/` 指令谁都不能用**，这是有意的安全默认值。

### 5.3 写人设（必须）

控制台 → **🏷️ 全局人设**：

| 字段 | 作用 |
|---|---|
| 名字 | 机器人自称的名字；**在群里被叫这个名字就会触发回复** |
| 身份 | 一句话说明她是谁 |
| 语气 | 说话风格 |
| 认知/备注 | 背景、原则、口癖 |

想给不同群不同角色：**🎭 独立人设库** 新建人设 → 绑定到对应群号。

> 想看效果最快的方法：名字填一个你在群里会喊的称呼，语气写"简短、口语、别像客服"，
> 身份写"群里的一员"。人设写得越具体，回复越像人。

### 5.4 调群聊策略（建议）

同一页面：

| 字段 | 建议值 | 说明 |
|---|---|---|
| 回复概率 | `0.05`（5%） | 他人闲聊时被随机搭话的概率 |
| 回复问句 | 开 | 群里有人提问是否直接回答 |
| 上下文条数 | `12` | 每次带多少条群聊记录给模型 |

这些**每个群都能单独覆盖**，用 `/` 指令改（见 7 节），不会互相影响。

### 5.5 配完自检清单

- [ ] `/api/status` 里 `qq_connected` 为 `true`
- [ ] 私聊发一句话能收到回复
- [ ] 群里 @ 机器人能回复
- [ ] 用主人号在群里发 `/帮助` 能看到指令列表（回执会发到**私聊**，群里不刷屏）

---

## 6. 群聊触发规则

群里是否说话，由**四条通道**决定。每条消息只会落进其中一个通道，用该通道的概率判定：

```
① @ 她              → 必回（不受任何概率影响）
② 主人 / 指令        → 必执行（回执走私聊，群里静默）
③ 名字通道 p_name    → 默认 100%；但会先判断"是在叫她还是在说她"
④ 提问通道 p_question → 默认 100%（关闭提问开关则 0%）
⑤ 闲聊通道 p_ambient  → 默认 5%（对应界面上的「回复概率」）
```

判定顺序是 ①→②→③→④→⑤，**命中前面的通道就不再往下走**。所以：

- 把「提问概率」设成 0，问句就是真不回（不会偷偷按闲聊概率回）。
- 被 @ 或喊名字时，闲聊概率完全不参与。

**名字通道的"叫她还是说她"判定**（避免别人第三人称提一句就抢话）：

| 会回复 | 不回复 |
|---|---|
| `小千在吗`、`小千？`、`小千，帮我看看` | `小千昨天说的那个配置` |
| 只有名字两个字 | `你们跟小千似的`、`她说过小千会来` |

三种一键预设（用指令切换）：

| 预设 | 效果 |
|---|---|
| `/添加限制 严格@` | 名字/提问/闲聊都是 0，只有 @ 会回 |
| `/添加限制 称呼模式` | @ 和喊名字都回，提问回，闲聊不接 |
| `/添加限制 参与模式` | 回到默认：名字 100% / 提问 100% / 闲聊按全局概率 |

> 严格模式下主人仍然能用 `/` 指令（否则没法管理），回执走私聊。

---

## 7. 指令手册

只有**主人 QQ**、且消息**以 `/` 开头**才生效。群里的回执会私发给你，不打扰群。

### 触发与限制

| 指令 | 作用 |
|---|---|
| `/添加限制 严格@` | 只回复 @ |
| `/添加限制 称呼模式` | @ 和名字都回，闲聊不接 |
| `/添加限制 参与模式` | 恢复默认 |
| `/添加限制 名字概率30%` | 名字通道概率 |
| `/添加限制 提问概率50%` | 提问通道概率 |
| `/添加限制 概率5%` | 闲聊通道概率 |
| `/添加限制 不许提别的群` | 纯文字内容会写进本群强制规则 |
| `/删除限制 [内容]` | 删一条；不带内容=清空全部 |
| `/显示限制` | 查看四条通道当前值 |

### 提示词（临时微调模型行为）

| 指令 | 作用 |
|---|---|
| `/添加提示词 群里别用英文` | 追加一条本群专属要求 |
| `/删除提示词 [内容]` | 删一条；不带内容=清空 |
| `/显示提示词` | 查看当前补充提示词 |

### 记忆与学习库

| 指令 | 作用 |
|---|---|
| `/查看记忆库` | 本群记忆 + 最近对话 |
| `/删除记忆 内容` | 删一条记忆 |
| `/清除记忆` | 清空笔记和对话记录 |
| `/查看学习库` | 黑话学习情况 |
| `/删除学习 说法` | 从学习库删掉并拉黑 |

### 其它

| 指令 | 作用 |
|---|---|
| `/切换到对话 QQ号` | 让后续管理指令作用于该 QQ 的私聊 |
| `/当前对话`、`/返回当前对话` | 查看/退出切换 |
| `/查看定时任务`、`/取消定时任务 ID或全部` | 管理提醒 |
| `/主动聊天 开或关` | 自动关心开关 |
| `/免打扰 23-8` | 安静时段（北京时间） |
| `/帮助` | 指令列表 |

特殊标记：模型输出里只写 `[静默]` 时，这条不会发出去（用于"不该接话"的场合）。

---

## 8. 配置项参考

配置都在数据库 `system_config` 表里，三种改法任选：**网页控制台** / **`/` 指令** / **HTTP API**。

### 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `QQBOT_DATA_DIR` | `./data` | 数据目录（数据库、学习库、表情包都在这） |
| `QQBOT_OWNER_QQ` | 空 | 初始主人 QQ，逗号分隔可多个 |
| `QQBOT_PRIMARY_OWNER` | 同主人 | 称呼上的唯一主人 |
| `QQBOT_WS_HOST` | `127.0.0.1` | OneBot WS 监听地址（跨机部署改 `0.0.0.0`） |
| `QQBOT_BACKUP_KEEP` | `7` | 备份脚本保留份数 |

### 常用配置键

| 键 | 默认 | 说明 |
|---|---|---|
| `owner_qq` | 空 | 主人列表；**留空则无人有管理权** |
| `primary_owner` | 同 owner | 称呼上的唯一主人 |
| `primary_owner_name` | `主人` | 怎么称呼这位主人 |
| `name_keywords` | 人设名字 | 哪些称呼算"在叫她" |
| `group_reply_probability` | `0.05` | 全局闲聊概率 |
| `group_question_reply` | `true` | 全局是否回复问句 |
| `group_at_only` | `false` | 全局严格 @ 模式 |
| `group_context_limit` | `12` | 群聊上下文条数 |
| `multiturn_enabled` | `true` | 是否分条发言 |
| `multiturn_max_lines` | `3` | 最多分几条 |
| `multiturn_min_gap_ms` / `max_gap_ms` | 600 / 1200 | 分条间隔 |
| `vision_model` / `vision_base_url` / `vision_api_key` | 空 | 视觉模型（看图、理解表情包） |
| `judge_model` | 空 | 学习库/表情包判断用的模型，空=跟随主模型 |
| `search_api_url` / `search_api_key` | 空 | 联网搜索（Tavily 风格） |
| `learning_enabled` | `true` | 群内黑话学习 |
| `memes_enabled` | `true` | 表情包总开关 |
| `meme_min_count` | `1` | 同一张图出现几次后开始理解 |
| `meme_only_prob` | `0.2` | 直接只发表情的概率 |
| `meme_after_reply_prob` | `0.3` | 文字回复后再补一张的概率 |
| `meme_cooldown_seconds` | `900` | 同一会话内同张图的冷却 |
| `growth_enabled` | `true` | 成长笔记（自动提炼） |
| `growth_interval` | `12` | 每多少次对话提炼一次 |

### HTTP API 速查

| 接口 | 作用 |
|---|---|
| `GET /api/status` | 是否在线、统计 |
| `GET/POST /api/config` | 模型 API |
| `GET/POST /api/config/general` | 主人、概率、名字、判断模型等 |
| `GET/POST /api/persona/global` | 全局人设 |
| `GET/POST /api/personas` | 独立人设库 |
| `POST /api/personas/assign` | 把人设绑定到群/个人 |
| `GET /api/learning` / `GET /api/memes` | 学习库 / 表情包统计 |
| `POST /api/qq/send` | 主动发消息（`target_type` = `private`/`group`） |

例：改主人和称呼名

```bash
curl -X POST http://127.0.0.1:8000/api/config/general \
  -H 'Content-Type: application/json' \
  -d '{"owner_qq":"123456789","primary_owner_name":"老板"}'
```

### 给 WS 加 Token（可选，跨机部署建议）

NapCat 里填了 Token 后，本项目需要校验同一 Token。目前适配器默认不校验；
如果要暴露到公网，建议通过反向代理加 IP 白名单或认证，别直接把 8080 端口暴露出去。

---

## 9. 可选功能

这些不配也能用，配了更强。

### 9.1 视觉模型（看图 / 理解表情包）

```bash
curl -X POST http://127.0.0.1:8000/api/config/general \
  -H 'Content-Type: application/json' \
  -d '{"owner_qq":"123456789"}'
```

然后在控制台或数据库设 `vision_model`、`vision_base_url`、`vision_api_key`（可与主模型不同）。
配好后：群里发图她能看懂；表情包会自动描述并打标签（无语/笑/生气/疑惑/赞同/尴尬/招呼/卖萌/嘲讽/震惊）。

> 视觉模型必须支持 `image_url` 的 data URL；**GIF/WebP 会被自动转成首帧 PNG** 再送。

### 9.2 联网搜索

用 Tavily 风格接口（`POST {"api_key","query"}` → `{"results":[{"title","content"}]}`）：

```bash
curl -X POST http://127.0.0.1:8000/api/config/general \
  -H 'Content-Type: application/json' \
  -d '{"search_api_url":"https://api.tavily.com/search","search_api_key":"tvly-xxxx"}'
```

留空则完全不出网，问时效性问题她会说不知道。

### 9.3 群内黑话学习

默认开启，全自动：

1. 旁路统计群里反复出现的中文片段（**不调用模型、不影响回复速度**）。
2. 按"出现次数 + 邻接多样性 + 是否有解释性上下文 + 生僻度"加权，够分才进候选。
3. 让模型按**字面词义**判断：字面讲得通（如"一直烦"）→ 丢弃；讲不通（如"串不串"）→ 收录。
4. 模型说不清就用搜索兜底；仍不懂就标 `unknown`，**不会来问你**。
5. 已收录的说法再次出现时，核对旧解释是否还成立：成立就加固，不成立就更新，留修订记录。
6. 14 天不出现权重衰减，低于阈值自动清理。

查看：`/查看学习库` 或 `GET /api/learning`。删掉并拉黑：`/删除学习 说法`。

### 9.4 表情包

1. 群里/私聊出现图片 → 下载、按内容哈希去重、累加频率。
2. 达到 `meme_min_count` → 视觉模型描述 + 分类打标签（分析用缩略图，原图保留用于发送）。
3. 失败会指数退避重试；只有真正解码不了的图才永久隔离。
4. 发送：回复前 20% 直接只发表情；文字回复后 30% 补一张。按当前语境标签匹配，同会话有冷却。

查看：`GET /api/memes`。总量上限 300 张，超出按最久未使用淘汰。

---

## 10. 部署成后台服务

Linux（systemd），把 `/home/你/qqbot` 换成实际路径：

```ini
# /etc/systemd/system/qqbot.service
[Unit]
Description=QQ Bot
After=network-online.target

[Service]
Type=simple
User=你的用户名
WorkingDirectory=/home/你/qqbot
Environment="QQBOT_DATA_DIR=/home/你/qqbot/data"
ExecStart=/home/你/qqbot/.venv/bin/python main.py
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now qqbot
journalctl -u qqbot -f          # 看日志
```

> 顺序很重要：先让 NapCat 跑起来，再启动本项目。本项目重启时 NapCat 会自动重连，
> 期间收到的消息会丢，尽量别频繁重启。

---

## 11. 备份、升级与排错

### 备份

```bash
bash scripts/backup_db.sh                 # 在线一致备份到 data/backups/
QQBOT_BACKUP_KEEP=14 bash scripts/backup_db.sh   # 保留 14 份
```

建议加进 crontab，每天一次：

```cron
0 4 * * * cd /home/你/qqbot && bash scripts/backup_db.sh >/dev/null 2>&1
```

**不要直接复制运行中的 `memory_nexus.db`**（有 WAL），用上面脚本或 `sqlite3 .backup`。

### 升级

```bash
cd qqbot
cp -a data /path/to/data-backup     # 先备份数据
git pull
pip install -r requirements.txt
sudo systemctl restart qqbot
```

数据库结构升级是自动的（启动时迁移），但**回滚代码时要一起回滚数据库备份**。

### 排错顺序

| 现象 | 先看这里 |
|---|---|
| 私聊完全没反应 | `GET /api/status` 的 `qq_connected` 是否为 true；NapCat 是否连上 |
| 有回复但报错 | `journalctl -u qqbot` 里 `LLM timeout` / `模型无有效输出` |
| 群里 @ 也不回 | `/显示限制` 看通道；是否设了 `group_at_only`；主人 QQ 填了没 |
| 回复很慢/超时 | 模型网关高峰期排队；换模型或调大超时（`LLM_TIMEOUT`） |
| 指令没反应 | 是不是主人号；是否以 `/` 开头；回执在**私聊**里 |
| 看不到图 | 有没有配视觉模型；模型是否支持 data URL |
| 表情包不发 | `GET /api/memes` 看 `analyzed` 数量；没配视觉模型就永远只有少数可用 |

日志关键字：

```
QQ 客户端已成功连接到反向 WebSocket     ← 连上了
群 xxx 触发回复（at / name-call / question / random）  ← 为什么回
群 xxx 不回复（skip / at-only / question-miss / media-no-text） ← 为什么不回
LLM metrics {...}                       ← 每次模型调用的耗时与结果
```

---

## 12. 常见问题

**Q：一定要用 DeepSeek 吗？**
不。任何 OpenAI 兼容的 `/chat/completions` 都行，改 Base URL 和模型名即可。

**Q：会不会封号？**
用第三方协议端本身有风险。建议用**小号**、别群发、别高频主动私聊陌生人。

**Q：能同时管多个群吗？**
能。每个群可以单独设概率、限制、提示词、人设；数据按会话隔离。

**Q：数据存在哪？会上传吗？**
全在本机 `data/`：SQLite 数据库、`learned_slang.json`、`memes/`。
除了模型 API 和你配置的搜索 API，不会外发。**别把 `data/` 提交到 Git**（`.gitignore` 已排除）。

**Q：能不用 NapCat 吗？**
只要是 OneBot v11 反向 WS 实现都行（如 Lagrange、LLOneBot），URL 指过来即可。

**Q：如何只让她 @ 才说话？**
`/添加限制 严格@`。想恢复：`/添加限制 参与模式`。

**Q：怎么让她说话更活跃？**
`/添加限制 概率20%`，或在控制台把回复概率调高。注意 100% 会让每条消息都回。

---

## 13. 项目结构

```
qqbot/
├── main.py              FastAPI 入口 + 网页控制台路由（默认 127.0.0.1:8000）
├── dashboard.py         控制台 HTML
├── qq_adapter/
│   └── adapter.py       OneBot v11 事件、触发判定、发送、表情包与学习调度
├── brain.py             提示词拼装、模型调用、记忆提炼、静默与纠错
├── conversation.py      角色示例检索、待续事项
├── database.py          SQLite 全部读写、配置默认值、迁移
├── learning.py          群内黑话学习库
├── memes.py             表情包采集 / 理解 / 挑选
├── search.py            可选联网搜索
├── speech.py            分条发言
├── media_tools.py       图片下载与预览（限制来源与体积）
├── action_store.py      定时任务、免打扰、主动关心的存储
├── action_runtime.py    定时任务执行器
├── scripts/
│   └── backup_db.sh     SQLite 在线备份
├── linux-amd64/
│   └── prepare-qq.sh    Linux 下准备 QQ + NapCat（需自行放入 deb 与 zip）
├── test_*.py            单元测试
├── requirements.txt
└── data/                运行时生成（不入库）
    ├── memory_nexus.db      记忆/人设/配置/群历史
    ├── learned_slang.json   学习库
    ├── memes/               表情包原图 + 索引
    └── backups/             数据库备份
```

---

## 14. 测试

```bash
pip install -r requirements.txt
QQBOT_DATA_DIR="$(mktemp -d)" python -m unittest discover -q
```

测试用临时数据目录，不会碰到你的真实数据；不需要 QQ 在线，也不会调用付费模型。

---

## 致谢

- [NapCat](https://github.com/NapNeko/NapCatQQ)：QQ ↔ OneBot 协议转换
- [OneBot v11](https://github.com/botuniverse/onebot-11)：机器人协议标准
- 各家 OpenAI 兼容模型服务

## 许可

仓库未附带许可证文件。若要公开分发，请自行补充（如 MIT / Apache-2.0），
并确认所使用的第三方组件（NapCat、QQ 客户端）的许可与使用条款。
