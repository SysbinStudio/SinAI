<?php
/**
 * SinAI API 客户端（移动端适配版）
 * 支持：对话 / 图片识别 / 文件分析
 * 作者：SysbinStudio
 */

// ============ 配置 ============
const SinAI_API_URL = 'http://101.42.0.116:8000/v1';
const STORAGE_DIR = __DIR__ . '/uploads/';

if (!is_dir(STORAGE_DIR)) mkdir(STORAGE_DIR, 0755, true);

// ============ 后端 API 处理 ============
if ($_SERVER['REQUEST_METHOD'] === 'POST') {
    header('Content-Type: application/json; charset=utf-8');

    $input = json_decode(file_get_contents('php://input'), true);
    $apiKey   = $input['apiKey']   ?? '';
    $model    = $input['model']    ?? 'SinAI-chat';
    $messages = $input['messages'] ?? [];
    $images   = $input['images']   ?? [];   // base64 数组
    $files    = $input['files']    ?? [];   // {name, content} 数组

    if (empty($apiKey)) {
        echo json_encode(['error' => '请填写 API Key'], JSON_UNESCAPED_UNICODE);
        exit;
    }

    // 处理图片：追加到 messages（需要视觉模型）
    if (!empty($images)) {
        $lastIdx = count($messages) - 1;
        $content = [];
        $lastText = $messages[$lastIdx]['content'] ?? '';
        $content[] = ['type' => 'text', 'text' => $lastText];
        foreach ($images as $img) {
            $content[] = [
                'type' => 'image_url',
                'image_url' => ['url' => $img]
            ];
        }
        $messages[$lastIdx]['content'] = $content;
        if ($model === 'SinAI-chat' || $model === 'SinAI-coder') {
            $model = 'SinAI-vl';
        }
    }

    // 处理文件：注入 system 提示词
    if (!empty($files)) {
        $fileContext = "## 用户上传的文件内容\n\n";
        foreach ($files as $file) {
            $fileContext .= "### 文件：{$file['name']}\n```\n{$file['content']}\n```\n\n";
        }
        array_unshift($messages, [
            'role' => 'system',
            'content' => $fileContext . "请基于以上文件内容回答用户的问题。"
        ]);
    }

    $ch = curl_init(SinAI_API_URL);
    curl_setopt_array($ch, [
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_POST => true,
        CURLOPT_HTTPHEADER => [
            'Content-Type: application/json',
            'Authorization: Bearer ' . $apiKey,
        ],
        CURLOPT_POSTFIELDS => json_encode([
            'model'    => $model,
            'messages' => $messages,
            'stream'   => false,
        ]),
        CURLOPT_TIMEOUT => 120,
        // HTTP 后端无有效证书链时关闭校验；有 HTTPS 时建议改回 true
        CURLOPT_SSL_VERIFYPEER => false,
        CURLOPT_SSL_VERIFYHOST => 0,
    ]);

    $response = curl_exec($ch);
    $httpCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);
    $err = curl_error($ch);
    curl_close($ch);

    if ($err) {
        echo json_encode(['error' => 'cURL 错误：' . $err], JSON_UNESCAPED_UNICODE);
    } else {
        $data = json_decode($response, true);
        if ($httpCode !== 200) {
            echo json_encode([
                'error' => 'API 错误 (' . $httpCode . ')：' .
                    ($data['error']['message'] ?? $response)
            ], JSON_UNESCAPED_UNICODE);
        } else {
            echo json_encode([
                'reply' => $data['choices'][0]['message']['content'] ?? '',
                'reasoning' => $data['choices'][0]['message']['reasoning_content'] ?? '',
                'usage' => $data['usage'] ?? null,
            ], JSON_UNESCAPED_UNICODE);
        }
    }
    exit;
}
?>
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<!-- 移动端适配关键：viewport + viewport-fit=cover（刘海屏安全区） -->
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
<meta name="format-detection" content="telephone=no">
<meta name="theme-color" content="#161b22">
<title>SinAI API 客户端</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
html, body { height: 100%; }
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: #0d1117; color: #c9d1d9;
    /* dvh 会让地址栏收起/键盘弹起时高度自适应；旧浏览器回退 vh */
    height: 100vh;
    height: 100dvh;
    display: flex; flex-direction: column;
    overscroll-behavior: none;
}
header {
    flex: none;
    background: #161b22;
    padding: 10px 12px;
    padding-top: calc(10px + env(safe-area-inset-top));
    border-bottom: 1px solid #30363d;
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
}
header h1 { font-size: 15px; color: #58a6ff; white-space: nowrap; }
header input, header select {
    background: #0d1117; color: #c9d1d9;
    border: 1px solid #30363d; border-radius: 8px;
    /* 16px 是 iOS Safari 不自动放大页面的最小字号 */
    font-size: 16px;
    min-height: 40px;
    padding: 8px 10px;
    -webkit-appearance: none; appearance: none;
}
header input { flex: 1 1 200px; width: auto; min-width: 0; }
header select { flex: 0 0 auto; width: 130px; padding-right: 26px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%238b949e' d='M2 4l4 4 4-4z'/%3E%3C/svg%3E");
    background-repeat: no-repeat; background-position: right 8px center;
}

#chat {
    flex: 1; min-height: 0;
    overflow-y: auto; -webkit-overflow-scrolling: touch;
    overscroll-behavior: contain;
    padding: 16px 12px;
    display: flex; flex-direction: column; gap: 14px;
}
.msg {
    max-width: 88%; padding: 10px 14px;
    border-radius: 14px; line-height: 1.6;
    white-space: pre-wrap; word-break: break-word;
    font-size: 15px;
}
.msg.user {
    align-self: flex-end;
    background: #1f6feb; color: #fff;
    border-bottom-right-radius: 4px;
}
.msg.assistant {
    align-self: flex-start;
    background: #21262d; color: #c9d1d9;
    border: 1px solid #30363d;
    border-bottom-left-radius: 4px;
}
.msg.error {
    align-self: center;
    background: #da3633; color: #fff;
    max-width: 94%;
}
.msg img {
    display: block; max-width: 100%; height: auto;
    border-radius: 8px; margin-top: 8px;
}
.msg .file-tag {
    display: inline-block; background: rgba(255,255,255,0.15);
    padding: 2px 8px; border-radius: 4px; font-size: 12px;
    margin-top: 6px;
}
.msg .reasoning {
    display: block; margin-bottom: 8px; padding: 8px 10px;
    background: rgba(88,166,255,0.08); border-left: 3px solid #58a6ff;
    border-radius: 4px; font-size: 13px; color: #8b949e;
    white-space: pre-wrap;
}

#inputArea {
    flex: none;
    background: #161b22; border-top: 1px solid #30363d;
    padding: 10px 12px calc(10px + env(safe-area-inset-bottom));
    display: flex; gap: 8px; align-items: flex-end;
}
#inputArea textarea {
    flex: 1; min-width: 0;
    background: #0d1117; color: #c9d1d9;
    border: 1px solid #30363d; border-radius: 10px;
    padding: 10px 12px;
    font-size: 16px; /* 防 iOS 聚焦缩放 */
    font-family: inherit;
    line-height: 1.4;
    resize: none;
    min-height: 44px; max-height: 140px;
    -webkit-appearance: none; appearance: none;
}
#inputArea textarea:focus { outline: none; border-color: #58a6ff; }

.btn {
    background: #21262d; color: #c9d1d9;
    border: 1px solid #30363d; border-radius: 10px;
    min-height: 44px; min-width: 44px;
    padding: 0 14px;
    cursor: pointer; font-size: 14px;
    display: inline-flex; align-items: center; justify-content: center;
    gap: 4px; white-space: nowrap;
    transition: background 0.2s;
    user-select: none;
}
.btn:hover { background: #30363d; }
.btn.primary { background: #1f6feb; border-color: #1f6feb; color: #fff; }
.btn.primary:hover { background: #388bfd; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }

#preview {
    flex: none;
    display: flex; gap: 8px; flex-wrap: wrap;
    padding: 0 12px 8px; background: #161b22;
}
#preview .thumb {
    position: relative; width: 56px; height: 56px;
    border-radius: 6px; overflow: hidden;
    border: 1px solid #30363d;
}
#preview .thumb img { width: 100%; height: 100%; object-fit: cover; }
#preview .thumb .remove, #preview .file-item .remove {
    position: absolute; top: 0; right: 0;
    background: rgba(0,0,0,0.75); color: #fff;
    width: 24px; height: 24px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    cursor: pointer; font-size: 14px; line-height: 1;
}
#preview .file-item {
    position: relative;
    background: #21262d; padding: 6px 26px 6px 10px;
    border-radius: 6px; font-size: 12px;
    border: 1px solid #30363d;
    display: flex; align-items: center; max-width: 160px;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}

#status {
    flex: none;
    font-size: 12px; color: #8b949e;
    padding: 4px 12px; background: #161b22;
}
.hidden { display: none !important; }

/* 窄屏：header 标题独占一行，输入框/模型/按钮分行排布 */
@media (max-width: 600px) {
    header { gap: 8px; }
    header h1 { width: 100%; font-size: 14px; }
    header input { flex: 1 1 100%; order: 2; }
    header select { flex: 1 1 auto; order: 3; width: auto; }
    header .btn { order: 4; }
    #inputArea { gap: 6px; }
    #inputArea .btn { padding: 0 10px; font-size: 13px; }
    .msg { max-width: 90%; font-size: 15px; }
}
/* 超窄屏（如 iPhone SE）：图片/文件按钮只留图标 */
@media (max-width: 360px) {
    #inputArea .btn .label-text { display: none; }
    #inputArea .btn { padding: 0 10px; }
}

/* 横屏矮屏：压缩纵向留白 */
@media (max-height: 500px) and (orientation: landscape) {
    #chat { padding: 8px 12px; gap: 8px; }
    header { padding-top: 6px; padding-bottom: 6px; }
    header h1 { width: auto; }
}
</style>
</head>
<body>

<header>
    <h1>🐬 SinAI API 客户端</h1>
    <input type="password" id="apiKey" placeholder="输入 API Key (sk-...)" autocomplete="off" autocapitalize="off" spellcheck="false" />
    <select id="model">
        <option value="sinai-deep">思考</option>
    </select>
    <button class="btn" onclick="clearChat()">清空</button>
</header>

<div id="chat"></div>
<div id="preview"></div>
<div id="status">就绪</div>

<div id="inputArea">
    <label class="btn" title="上传图片">
        🖼️<span class="label-text"> 图片</span>
        <input type="file" accept="image/*" multiple class="hidden" onchange="handleImages(this)">
    </label>
    <label class="btn" title="上传文件">
        📎<span class="label-text"> 文件</span>
        <input type="file" multiple class="hidden" onchange="handleFiles(this)">
    </label>
    <textarea id="msgInput" placeholder="输入消息..." rows="1" enterkeyhint="send"></textarea>
    <button class="btn primary" id="sendBtn" onclick="send()">发送</button>
</div>

<script>
const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('msgInput');
const previewEl = document.getElementById('preview');
const statusEl = document.getElementById('status');
const sendBtn = document.getElementById('sendBtn');

let images = [];   // {dataUrl, name}
let files = [];    // {name, content}
let chatHistory = [];  // 对话历史（避免与 window.history 冲突）

/* ---- 虚拟键盘 / 地址栏高度自适应 ---- */
// iOS/Android 键盘弹起时 visualViewport.height 变小，用它同步页面高度，
// 保证输入框始终贴在键盘上方，不被遮挡。
function fitViewport() {
    const vv = window.visualViewport;
    const h = vv ? vv.height : window.innerHeight;
    document.body.style.height = h + 'px';
    if (vv && vv.offsetTop) document.body.style.transform = 'translateY(' + vv.offsetTop + 'px)';
    else document.body.style.transform = '';
}
if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', fitViewport);
    window.visualViewport.addEventListener('scroll', fitViewport);
    fitViewport();
}
window.addEventListener('orientationchange', () => setTimeout(fitViewport, 200));

// textarea 自动增高
inputEl.addEventListener('input', () => {
    inputEl.style.height = 'auto';
    inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + 'px';
});

// 移动端软键盘的「发送」键 = 发送；桌面 Enter 发送、Shift+Enter 换行
inputEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        send();
    }
});

function handleImages(input) {
    Array.from(input.files).forEach(file => {
        const reader = new FileReader();
        reader.onload = (e) => {
            images.push({ dataUrl: e.target.result, name: file.name });
            renderPreview();
        };
        reader.readAsDataURL(file);
    });
    input.value = '';
}

function handleFiles(input) {
    Array.from(input.files).forEach(file => {
        const reader = new FileReader();
        reader.onload = (e) => {
            files.push({ name: file.name, content: e.target.result });
            renderPreview();
        };
        // 文本文件读文本，其他读 base64
        if (file.type.startsWith('text/') ||
            file.name.match(/\.(txt|md|json|js|py|php|html|css|c|cpp|java|xml|yaml|yml|toml|ini|cfg|log|csv|sql|sh|bat|ps1)$/i)) {
            reader.readAsText(file, 'UTF-8');
        } else {
            reader.readAsDataURL(file);
        }
    });
    input.value = '';
}

function renderPreview() {
    previewEl.innerHTML = '';
    images.forEach((img, i) => {
        const div = document.createElement('div');
        div.className = 'thumb';
        div.innerHTML = `<img src="${img.dataUrl}" alt="${img.name}"><span class="remove" onclick="removeImage(${i})">×</span>`;
        previewEl.appendChild(div);
    });
    files.forEach((f, i) => {
        const div = document.createElement('div');
        div.className = 'file-item';
        div.innerHTML = `📄 ${f.name} <span class="remove" onclick="removeFile(${i})">×</span>`;
        previewEl.appendChild(div);
    });
}

function removeImage(i) { images.splice(i, 1); renderPreview(); }
function removeFile(i)  { files.splice(i, 1);  renderPreview(); }

function addMsg(role, content, extra = '') {
    const div = document.createElement('div');
    div.className = 'msg ' + role;
    div.textContent = content;
    if (extra) div.innerHTML += extra;
    chatEl.appendChild(div);
    chatEl.scrollTop = chatEl.scrollHeight;
    return div;
}

function clearChat() {
    chatEl.innerHTML = '';
    chatHistory = [];
}

function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c =>
        ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function send() {
    const apiKey = document.getElementById('apiKey').value.trim();
    const model  = document.getElementById('model').value;
    const text   = inputEl.value.trim();

    if (!apiKey) { alert('请先填写 API Key'); return; }
    if (!text && images.length === 0 && files.length === 0) {
        alert('请输入内容或上传图片/文件'); return;
    }

    // 显示用户消息
    let userHtml = escapeHtml(text).replace(/\n/g, '<br>');
    if (images.length) {
        images.forEach(img => { userHtml += `<br><img src="${img.dataUrl}" alt="${escapeHtml(img.name)}">`; });
    }
    files.forEach(f => { userHtml += `<div class="file-tag">📄 ${escapeHtml(f.name)}</div>`; });
    addMsg('user', '', userHtml);

    chatHistory.push({ role: 'user', content: text || '请分析这张图片/文件' });

    inputEl.value = '';
    inputEl.style.height = 'auto';
    sendBtn.disabled = true;
    statusEl.textContent = '思考中...';

    try {
        const resp = await fetch('', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                apiKey, model,
                messages: [...chatHistory],
                images: images.map(i => i.dataUrl),
                files
            })
        });
        const data = await resp.json();

        if (data.error) {
            addMsg('error', data.error);
        } else {
            let extra = '';
            if (data.reasoning) {
                extra = `<span class="reasoning">💭 ${escapeHtml(data.reasoning)}</span>`;
            }
            addMsg('assistant', data.reply || '', extra);
            chatHistory.push({ role: 'assistant', content: data.reply || '' });
            if (data.usage) {
                statusEl.textContent =
                    `Tokens: 输入 ${data.usage.prompt_tokens} / 输出 ${data.usage.completion_tokens} / 总计 ${data.usage.total_tokens}`;
            }
        }
    } catch (e) {
        addMsg('error', '请求失败：' + e.message);
    } finally {
        sendBtn.disabled = false;
        images = [];
        files = [];
        renderPreview();
        setTimeout(() => { chatEl.scrollTop = chatEl.scrollHeight; }, 50);
    }
}
</script>
</body>
</html>
