<?php
/** 上传 wheel：口令来自环境变量 PYPAK_TOKEN，未设置时禁用。 */
declare(strict_types=1);
require_once __DIR__ . '/lib.php';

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
?>
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>上传 wheel — PyPak</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 32px 20px; background: #0d1220; color: #e8edf7;
         font-family: system-ui, "Segoe UI", "Microsoft YaHei", sans-serif; line-height: 1.6; }
  .wrap { max-width: 560px; margin: 0 auto; }
  h1 { font-size: 22px; margin: 0 0 16px; }
  form { background: #111827; border: 1px solid #263149; border-radius: 10px; padding: 20px; }
  label { display: block; font-size: 13px; color: #b6c0d2; margin: 0 0 6px; }
  input { width: 100%; margin-bottom: 16px; background: #0d1220; color: #e8edf7;
          border: 1px solid #3a4b6b; border-radius: 7px; padding: 9px 11px; font-size: 13px; }
  button { background: #2c4d8f; color: #fff; border: 1px solid #4b74c4; border-radius: 7px;
           padding: 8px 18px; font-size: 13px; cursor: pointer; }
  .msg { margin: 14px 0; padding: 10px 12px; border-radius: 7px; font-size: 13px;
         background: #3a2028; border: 1px solid #7a3a48; color: #ffc2cd; }
  .msg.ok { background: #16342a; border-color: #2e6b52; color: #9be8c5; }
  .links a { color: #7fa8ff; text-decoration: none; font-size: 13px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>上传 wheel</h1>
  <?php if ($msg !== ''): ?><div class="msg <?= $ok ? 'ok' : '' ?>"><?= htmlspecialchars($msg) ?></div><?php endif; ?>
  <?php if (!$PYPAK_TOKEN): ?>
    <div class="msg">上传未启用：在服务器设置环境变量 <code>PYPAK_TOKEN</code> 后重启 PHP 服务，例如：<br>
      <code>PYPAK_TOKEN=你的口令 php -S 127.0.0.1:8000 -t www</code></div>
  <?php endif; ?>
  <form method="post" enctype="multipart/form-data">
    <label for="token">上传口令</label>
    <input id="token" name="token" type="password" autocomplete="off" required>
    <label for="wheel">wheel 文件（.whl）</label>
    <input id="wheel" name="wheel" type="file" accept=".whl" required>
    <button type="submit">上传</button>
  </form>
  <div class="links" style="margin-top:16px"><a href="index.php">← 返回包列表</a></div>
</div>
</body>
</html>
