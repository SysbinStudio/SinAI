<?php
/**
 * SinAI API Key 自助创建页（单文件，放到任意 PHP 服务器目录即可）。
 *
 * 用法：
 *   1. 把本文件放到 PHP 可访问的目录（例如你本机跑着的 PHP 站）。
 *   2. 修改下面的 $SINAI_API，指向 SinAI API 服务地址：
 *      $SINAI_API = 'http://127.0.0.1:8765';
 *      若 PHP 与 API 不在同一台机器，把 127.0.0.1 换成 API 服务的 IP。
 *   3. 浏览器打开本页，填名称创建 Key。
 *
 * 为什么在服务端调用：Key 创建接口刻意不鉴权（让用户能自助领取），
 * 由 PHP 后端转发可以把 API 地址限制在服务器侧，并统一做输入校验。
 * 生产环境仍应给本页加登录/验证码，再放到网关之后。
 */

declare(strict_types=1);

// ==== 配置 ====
$SINAI_API = getenv('SINAI_API') ?: 'http://127.0.0.1:8765'; // 末尾不要带斜杠
$TIMEOUT   = 15; // 秒

$error   = '';
$keyInfo = null; // 创建成功后：['key'=>..., 'name'=>..., ...]

if ($_SERVER['REQUEST_METHOD'] === 'POST') {
    $name = trim((string)($_POST['name'] ?? ''));
    $note = trim((string)($_POST['note'] ?? ''));

    if ($name === '' || mb_strlen($name) > 40) {
        $error = '名称需为 1~40 个字符';
    } else {
        $payload = json_encode(
            ['name' => $name, 'note' => $note],
            JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES
        );

        $ch = curl_init($SINAI_API . '/api/newkey');
        curl_setopt_array($ch, [
            CURLOPT_POST           => true,
            CURLOPT_POSTFIELDS     => $payload,
            CURLOPT_HTTPHEADER     => ['Content-Type: application/json', 'Accept: application/json'],
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_CONNECTTIMEOUT => 5,
            CURLOPT_TIMEOUT        => $TIMEOUT,
        ]);
        $raw      = curl_exec($ch);
        $httpCode = (int)curl_getinfo($ch, CURLINFO_HTTP_CODE);
        $curlErr  = curl_error($ch);
        curl_close($ch);

        if ($raw === false) {
            $error = '无法连接 API 服务（' . $SINAI_API . '）：' . $curlErr;
        } else {
            $data = json_decode($raw, true);
            if ($httpCode >= 200 && $httpCode < 300 && is_array($data) && !empty($data['key'])) {
                $keyInfo = $data;
            } else {
                $msg = is_array($data) && isset($data['error']['message'])
                    ? $data['error']['message']
                    : ('HTTP ' . $httpCode . ' ' . mb_substr((string)$raw, 0, 120));
                $error = '创建失败：' . $msg;
            }
        }
    }
}

function h(string $s): string {
    return htmlspecialchars($s, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
}
?><!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>创建 API Key · SinAI</title>
<style>
  :root{--brand:#4d6bfe;--brand-hover:#3b57e0;--ink:#1d2129;--muted:#86909c;--line:#e5e6eb;--bg:#f7f8fa;--soft:#eef1ff}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
       background:var(--bg);color:var(--ink);font-size:14px;line-height:1.6;display:flex;align-items:center;justify-content:center;min-height:100vh;padding:24px}
  .card{background:#fff;border:1px solid var(--line);border-radius:14px;box-shadow:0 8px 32px rgba(0,0,0,.06);width:100%;max-width:520px;padding:36px}
  .logo{width:38px;height:38px;border-radius:10px;background:linear-gradient(135deg,#6b86ff,#3b57e0);color:#fff;display:grid;place-items:center;font-weight:700;font-size:18px;margin-bottom:20px}
  h1{font-size:22px;font-weight:600;margin-bottom:6px}
  .sub{color:var(--muted);margin-bottom:26px}
  label{display:block;font-size:13px;font-weight:600;margin-bottom:8px}
  input[type=text]{width:100%;height:42px;border:1px solid var(--line);border-radius:8px;padding:0 12px;font-size:14px;font-family:inherit;outline:none;margin-bottom:16px}
  input[type=text]:focus{border-color:var(--brand);box-shadow:0 0 0 3px var(--soft)}
  button{width:100%;height:42px;border:none;border-radius:8px;background:var(--brand);color:#fff;font-size:14px;font-weight:600;cursor:pointer;font-family:inherit}
  button:hover{background:var(--brand-hover)}
  .err{background:#fff2f0;border:1px solid #ffccc7;color:var(--danger,#f53f3f);padding:12px 14px;border-radius:8px;font-size:13px;margin-bottom:18px}
  .ok{background:#f4f8ff;border:1px solid #b7d6ff;border-radius:10px;padding:18px;margin-bottom:18px}
  .ok .t{color:#1a5fc9;font-size:13px;margin-bottom:10px}
  .keybox{display:flex;align-items:center;gap:8px;background:#fff;border:1px solid #d6e2ff;border-radius:8px;padding:10px 12px}
  .keybox code{flex:1;font-family:ui-monospace,Consolas,monospace;font-size:13px;word-break:break-all;user-select:all}
  .keybox button{width:auto;height:30px;padding:0 14px;font-size:12px;flex-shrink:0}
  .meta{color:var(--muted);font-size:12px;margin-top:12px}
  .note{color:var(--muted);font-size:11px;margin-top:22px;text-align:center}
  .note code{background:#f2f3f5;padding:2px 5px;border-radius:4px}
</style>
</head>
<body>
<div class="card">
  <div class="logo">S</div>
  <h1>创建 API Key</h1>
  <p class="sub">SinAI 开放平台 · 填写名称即可领取调用凭证</p>

  <?php if ($error !== ''): ?>
    <div class="err"><?= h($error) ?></div>
  <?php endif; ?>

  <?php if ($keyInfo !== null): ?>
    <div class="ok">
      <div class="t">✅ 创建成功，请立即复制保存——完整 Key 只显示这一次</div>
      <div class="keybox">
        <code id="k"><?= h($keyInfo['key']) ?></code>
        <button type="button" onclick="copyKey()">复制</button>
      </div>
      <div class="meta">名称：<?= h($keyInfo['name']) ?> · 创建时间：<?= date('Y-m-d H:i:s', (int)($keyInfo['created'] ?? time())) ?></div>
    </div>
  <?php endif; ?>

  <form method="post" autocomplete="off">
    <label for="name">Key 名称</label>
    <input type="text" id="name" name="name" maxlength="40" required
           placeholder="例如：我的网站 / 测试脚本"
           value="<?= h((string)($_POST['name'] ?? '')) ?>">
    <label for="note">备注（可选）</label>
    <input type="text" id="note" name="note" maxlength="100"
           placeholder="用途说明"
           value="<?= h((string)($_POST['note'] ?? '')) ?>">
    <button type="submit">创建 Key</button>
  </form>

  <div class="note">服务端地址：<code><?= h($SINAI_API) ?></code>（可通过环境变量 SINAI_API 覆盖）</div>
</div>
<script>
function copyKey(){
  var t=document.getElementById('k').textContent;
  if(navigator.clipboard){navigator.clipboard.writeText(t).then(function(){alert('已复制');});}
  else{var ta=document.createElement('textarea');ta.value=t;document.body.appendChild(ta);ta.select();document.execCommand('copy');document.body.removeChild(ta);alert('已复制');}
}
</script>
</body>
</html>
