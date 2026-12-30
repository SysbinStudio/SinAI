<?php
/** 上传 wheel：口令来自环境变量 PYPAK_TOKEN，未设置时禁用。 */
declare(strict_types=1);
require_once __DIR__ . '/lib.php';

header('Cache-Control: no-cache, no-store, must-revalidate');
header('Pragma: no-cache');

$msg = '';
$ok = false;
if ($_SERVER['REQUEST_METHOD'] === 'POST') {
    if ($PYPAK_TOKEN === '') {
        $msg = '上传未启用：请先在服务器设置环境变量 PYPAK_TOKEN。';
    } elseif (!hash_equals($PYPAK_TOKEN, (string) ($_POST['token'] ?? ''))) {
        http_response_code(403);
        $msg = '口令错误。';
    } elseif (!isset($_FILES['wheel']) || $_FILES['wheel']['error'] !== UPLOAD_ERR_OK) {
        $msg = '请选择要上传的 .whl 文件。';
    } elseif ((int) $_FILES['wheel']['size'] > $PYPAK_MAX_UPLOAD) {
        $msg = '文件超过大小上限（' . pypak_human_size($PYPAK_MAX_UPLOAD) . '）。';
    } else {
        $name = basename((string) $_FILES['wheel']['name']);
        if (pypak_parse_wheel($name) === null) {
            $msg = '文件名不是标准 wheel 格式，已拒绝。';
        } elseif (move_uploaded_file($_FILES['wheel']['tmp_name'], $PYPAK_PACKAGES_DIR . '/' . $name)) {
            $ok = true;
            $msg = '已上传 ' . $name . '，索引已自动更新。';
        } else {
            $msg = '保存失败，请检查 packages/ 目录写入权限。';
        }
    }
}
$origin = rtrim($PYPAK_PUBLIC_ORIGIN, '/');
$indexUrl = $origin . pypak_base_url() . '/simple';
?>
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>上传 wheel — SysbinPyPak</title>
<script>try{document.documentElement.dataset.theme=localStorage.getItem('pypak_theme')||'light';}catch(e){}</script>
<link rel="stylesheet" href="style.css">
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark">P</div>
      <div class="brand-text"><strong>SysbinPyPak</strong><span>Sysbin 的 Python 包源</span></div>
    </div>
    <nav class="nav">
      <div class="nav-group">
        <div class="nav-group-title">站点入口</div>
        <a class="nav-item" href="index.php"><span class="nav-dot"></span><span>包列表</span></a>
        <a class="nav-item active" href="upload.php"><span class="nav-dot"></span><span>上传 wheel</span></a>
        <a class="nav-item" href="simple/"><span class="nav-dot"></span><span>Simple 索引</span></a>
      </div>
    </nav>
    <div class="side-footer">
      <div class="auth-row"><span class="dot"></span><span><?= $PYPAK_TOKEN !== '' ? '上传已启用' : '上传未启用' ?></span></div>
      <div class="side-url"><?= htmlspecialchars($indexUrl, ENT_QUOTES) ?></div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="breadcrumb"><span>包源</span><span class="sep">/</span><strong>上传 wheel</strong></div>
      <div class="top-actions">
        <button id="themeBtn" class="btn btn-ghost theme-btn" title="切换主题" aria-label="切换主题">🌙</button>
      </div>
    </header>

    <div class="view">
      <article class="markdown-body" style="max-width:560px">
        <h1>上传 wheel</h1>
        <?php if ($msg !== ''): ?><div class="msg <?= $ok ? 'ok' : '' ?>"><?= htmlspecialchars($msg) ?></div><?php endif; ?>
        <?php if ($PYPAK_TOKEN === ''): ?>
          <blockquote><p>上传未启用：在服务器设置环境变量 <code>PYPAK_TOKEN</code> 后重启 PHP 服务，例如：<br>
            <code>PYPAK_TOKEN=你的口令 php -S 127.0.0.1:8765 -t www</code></p></blockquote>
        <?php endif; ?>
        <form method="post" enctype="multipart/form-data">
          <label class="field"><span>上传口令</span>
            <input class="input" name="token" type="password" autocomplete="off" required></label>
          <label class="field"><span>wheel 文件（.whl，最大 <?= pypak_human_size($PYPAK_MAX_UPLOAD) ?>）</span>
            <input class="input" name="wheel" type="file" accept=".whl" required></label>
          <button class="btn btn-primary" type="submit">上传</button>
          <a class="btn btn-ghost" href="index.php" style="color:var(--muted)">返回包列表</a>
        </form>
      </article>
    </div>
  </main>
</div>
<script>
const root = document.documentElement;
const themeBtn = document.getElementById('themeBtn');
function syncTheme() { themeBtn.textContent = root.dataset.theme === 'dark' ? '☀' : '🌙'; }
syncTheme();
themeBtn.addEventListener('click', () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('pypak_theme', root.dataset.theme); } catch (e) {}
  syncTheme();
});
</script>
</body>
</html>
