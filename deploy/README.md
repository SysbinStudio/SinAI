# SinAI 前后端分离部署指南

## 目标拓扑

按你的部署选择：**前端全放 PHP 服务器 + 共享账号文件 + 浏览器 HTTPS / 服务器间 HTTP**。

```
                        HTTPS（同域，无 CORS / 无 mixed-content）
   浏览器 ──────────────────────────────────────────► PHP 服务器（Nginx）
                                                          │
                          ┌───────────────────────────────┤
                          │ 静态页/文档                    │ /api/* /v1/* /health
                          ▼                               ▼ 反代（服务器间 HTTP）
                   PHP-FPM: api.php/index.php        AI 服务器 <AI服务器IP>:8765
                          │                               │
                          └──────────► 共享账号文件 ◄──────┘
                                   api_users.json（NFS 挂载）
```

- **AI 服务器**（`<AI服务器IP>`）：只跑 Python API（端口 8765），负责问答/推理/v1 接口。
- **PHP 服务器**：跑 Nginx(HTTPS) + PHP-FPM，提供控制台、文档站、文档 API，并把 AI 请求反代过去。
- **账号文件共享**：两台机器挂载同一份 `api_users.json`（NFS），登录会话互通。

> 为什么用反向代理而不是浏览器直连 AI？
> 浏览器是 HTTPS 页面，直连 HTTP 的 AI 会触发 mixed-content 被拦截；走 Nginx 反代则浏览器全程 HTTPS 同域，最省事、最安全。

---

## 前置条件

- AI 服务器：Python 3.10+（项目用 3.13），已 `pip install numpy`（GPU 可选 cupy）。
- PHP 服务器：Nginx、PHP 8.x + php-fpm + mbstring、rsync（仅同步方案用）。
- 两台机器之间网络互通（PHP 服务器能访问 `<AI服务器IP>:8765`）。
- 一个域名 + TLS 证书（Let's Encrypt 或自有证书）。

---

## 第 1 步：共享账号文件（NFS，推荐）

目标：两台机器上的 `data/api_users.json` 是**同一个文件**，任一端登录/注册，另一端立刻可见。

**AI 服务器（作为 NFS 服务端，共享 data 目录）：**

```bash
sudo apt install -y nfs-kernel-server
sudo mkdir -p /opt/sinai/data
echo '/opt/sinai/data  <PHP服务器IP>(rw,sync,no_subtree_check)' | sudo tee -a /etc/exports
sudo exportfs -a
sudo systemctl restart nfs-kernel-server
```

把现有账号文件放进去（首次）：
```bash
cp /path/to/SinAI/data/api_users.json /opt/sinai/data/api_users.json
```

**PHP 服务器（客户端，挂载到项目 data 目录）：**

```bash
sudo apt install -y nfs-common
sudo mkdir -p /var/www/SinAI/data
sudo mount <AI服务器IP>:/opt/sinai/data /var/www/SinAI/data
# 开机自动挂载：写入 /etc/fstab
echo '<AI服务器IP>:/opt/sinai/data  /var/www/SinAI/data  nfs  defaults,_netdev  0  0' | sudo tee -a /etc/fstab
```

> 不能用 NFS 时用 `deploy/sync-users.sh` 做单向定时同步，但注意会有短暂延迟和覆盖风险，仅作降级方案。

---

## 第 2 步：AI 服务器启动 Python API

```bash
cd /opt/SinAI
# --host 0.0.0.0 让反向代理能访问；--shared-users 开启共享文件检测
python api_server.py \
  --model checkpoints/chat_balanced.npz \
  --host 0.0.0.0 --port 8765 \
  --token "你的主token" \
  --users-file /opt/sinai/data/api_users.json \
  --shared-users
```

关键参数：
- `--shared-users`：校验会话前检测账号文件变动并重载。**共享文件部署必须加**，否则 PHP 端登录写入的会话 Python 内存看不到。
- `--users-file`：显式指向共享挂载点的账号文件（也可用环境变量 `SINAI_USERS_FILE`）。
- `--token`：主 token，建议保留（AI 端口不对公网开放，仅 PHP 服务器可达）。

用 systemd 常驻（可选，`/etc/systemd/system/sinai-api.service`）：
```ini
[Unit]
Description=SinAI API
After=network.target
[Service]
WorkingDirectory=/opt/SinAI
ExecStart=/usr/bin/python3 api_server.py --model checkpoints/chat_balanced.npz --host 0.0.0.0 --port 8765 --token 你的主token --users-file /opt/sinai/data/api_users.json --shared-users
Restart=always
[Install]
WantedBy=multi-user.target
```
```bash
sudo systemctl daemon-reload && sudo systemctl enable --now sinai-api
```

> 防火墙：AI 服务器的 8765 **只允许 PHP 服务器 IP 访问**，不要对全网开放。

---

## 第 3 步：PHP 服务器部署前端与文档

把文件放到 Nginx 根目录（示例 `/var/www/sinai`）：

```bash
sudo mkdir -p /var/www/sinai
# 控制台页面 + 配置 + 静态库
cp web/console.html web/config.js  /var/www/sinai/
cp -r web/vendor                   /var/www/sinai/vendor
# 文档站（index.php / api.php / vendor / data）
cp -r docs-php/.                   /var/www/sinai/
```

编辑 `/var/www/sinai/config.js` —— 反向代理模式下**保持默认即可**（apiBase 留空 = 同域）：

```js
window.SINAI_CONFIG = {
  apiBase: '',      // 走 Nginx 反代，留空
  docApi: '/api.php'  // 文档 API 与页面同源
};
```

设置文档 API 环境变量（让 `api.php` 读共享账号文件）：
```bash
# php-fpm 的环境变量（/etc/php/8.4/fpm/pool.d/www.conf 末尾）：
env[SINAI_USERS_FILE] = /var/www/sinai/data/api_users.json
```
```bash
sudo systemctl restart php8.4-fpm
```

> `data/` 目录需要 php-fpm 用户（www-data）可写：`sudo chown -R www-data:www-data /var/www/sinai/data`

首次导入内置文档（22 篇，已有内容不覆盖）：
```bash
cd /var/www/sinai && php seed.php
```

---

## 第 4 步：Nginx 反代 + HTTPS

用 `deploy/nginx-sinai.conf` 作为模板，按注释改 `server_name`、`root`、证书路径、PHP-FPM socket。关键已配好：
- `/api/*` `/v1/*` `/health` → 反代到 `<AI服务器IP>:8765`（服务器间 HTTP）
- `/v1/chat/completions` 关闭 `proxy_buffering`，保证 SSE 流式正常
- `/api.php` `/index.php` 交给 PHP-FPM（排除在反代之外）

```bash
sudo nginx -t && sudo systemctl reload nginx
```

---

## 第 5 步：验证

1. 浏览器打开 `https://你的域名/console` → 应能登录、看用量、调用问答。
2. 浏览器打开 `https://你的域名/` → 文档站首页，管理员可编辑。
3. 命令行验证反代与流式：
   ```bash
   curl https://你的域名/health
   curl -N https://你的域名/v1/chat/completions -H 'Content-Type: application/json' \
     -H 'Authorization: Bearer 你的会话token' \
     -d '{"model":"sinai-chat","stream":true,"messages":[{"role":"user","content":"你好"}]}'
   ```
4. 账号互通验证：在 PHP 服务器文档站登录 → AI 服务器 `/api/me` 带同一 token 应返回登录态（共享文件 + shared 模式生效）。

---

## 常见问题

**Q：浏览器控制台报 `Mixed Content`？**
A：说明前端直连了 HTTP 的 AI。确认 `config.js` 的 `apiBase` 留空（走同域反代），且 Nginx 反代配置生效。

**Q：一端登录，另一端不认？**
A：确认 (1) NFS 挂载的是同一份文件；(2) AI 启动加了 `--shared-users`；(3) php-fpm 的 `SINAI_USERS_FILE` 指向共享文件；(4) 文件权限可写。

**Q：SSE 不流式，一次性返回？**
A：Nginx 反代 `/v1/chat/completions` 需 `proxy_buffering off`（模板已配置）。

**Q：文档编辑按钮不显示？**
A：仅管理员可见（产品规则）。管理员账号见你本地 `data/api_users.json` 中 `is_admin:true` 的用户。

**Q：换机器后管理员账号丢了？**
A：账号文件是本地数据（gitignore），部署时要把 `api_users.json` 放进共享目录。若丢失，重新注册的首个用户自动成为管理员。

---

## 改动清单（本次为分离部署做的功能改造）

| 文件 | 改动 |
|------|------|
| `sinai_nn/chat/users.py` | 新增共享账号文件支持：环境变量 `SINAI_USERS_FILE` 指定路径、`SINAI_USERS_SHARED=1` 开启文件变动自动重载 |
| `api_server.py` | 新增 `--users-file` / `--shared-users` 参数；CORS 支持逗号分隔多来源与 `*` 回显；新增 `/config.js` 提供前端配置 |
| `web/config.js`（新增） | 前端部署配置：`apiBase`（AI 地址）、`docApi`（文档 API 地址） |
| `web/console.html` | 所有 AI 请求经 `API_BASE` 前缀；`DOC_API` 支持配置覆盖；加载 `/config.js` |
| `docs-php/api.php` | `SINAI_USERS_FILE` / `SINAI_CORS_ORIGINS` 环境变量支持；CORS 通配符 |
| `docs-php/index.php` | 控制台链接改为相对 `/console` |
| `deploy/`（新增） | 本指南、Nginx 模板、账号同步脚本 |
