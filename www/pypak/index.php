<?php
/** PyPak 首页：包列表、安装命令与 PEP 503 索引入口。 */
declare(strict_types=1);
require_once __DIR__ . '/lib.php';

$scheme = (!empty($_SERVER['HTTPS']) && $_SERVER['HTTPS'] !== 'off') ? 'https' : 'http';
$host = $_SERVER['HTTP_HOST'] ?? 'localhost:8000';
$indexUrl = $scheme . '://' . $host . pypak_base_url() . '/simple';
$packages = pypak_packages();
$wheels = pypak_wheels();
$installCmd = 'pip install -i ' . $indexUrl . ' sinai';
$upgradeCmd = 'pip install --upgrade -i ' . $indexUrl . ' sinai';
$configCmd = 'pip config set global.index-url ' . $indexUrl;
$uploadEnabled = $PYPAK_TOKEN !== '';
?>
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SinAI PyPak — 私有 Python 包源</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 32px 20px 50px; background: #0d1220; color: #e8edf7;
         font-family: system-ui, "Segoe UI", "Microsoft YaHei", sans-serif; line-height: 1.6; }
  .wrap { max-width: 1080px; margin: 0 auto; }
  h1 { margin: 0 0 6px; font-size: 25px; letter-spacing: .3px; }
  .sub { color: #8996ad; font-size: 13px; margin-bottom: 24px; }
  .badge { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px;
           background: #1c2b47; color: #7fa8ff; border: 1px solid #2d4570; vertical-align: middle; }
  h2 { font-size: 16px; margin: 28px 0 12px; color: #cfd9ec; }
  .cmd { display: flex; align-items: center; gap: 10px; background: #111827; border: 1px solid #263149;
         border-radius: 9px; padding: 10px 12px; margin-bottom: 10px; font-size: 13px; }
  .cmd code { flex: 1; color: #8fe3b8; font-family: ui-monospace, Consolas, monospace; word-break: break-all; }
  button { background: #23304a; color: #dce5f5; border: 1px solid #3a4b6b; border-radius: 7px;
           padding: 5px 11px; font-size: 12px; cursor: pointer; white-space: nowrap; }
  button:hover { background: #2e3e5e; }
  table { width: 100%; border-collapse: collapse; background: #111827; border: 1px solid #263149;
          border-radius: 10px; overflow: hidden; font-size: 13px; }
  th, td { padding: 11px 13px; text-align: left; border-bottom: 1px solid #1e2940; }
  th { color: #8996ad; font-weight: 500; font-size: 12px; background: #151d2e; }
  tr:last-child td { border-bottom: none; }
  td code { font-family: ui-monospace, Consolas, monospace; color: #7fa8ff; }
  .hash { color: #77839a; font-family: ui-monospace, Consolas, monospace; font-size: 11px; }
  .links { margin-top: 22px; font-size: 13px; }
  .links a { color: #7fa8ff; text-decoration: none; margin-right: 18px; }
  .links a:hover { text-decoration: underline; }
  .foot { color: #66728a; font-size: 12px; margin-top: 18px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>SinAI PyPak <span class="badge">PEP 503</span></h1>
  <div class="sub">自建 Python 包源 · 索引地址 <code><?= htmlspecialchars($indexUrl, ENT_QUOTES) ?></code> · 共 <?= count($packages) ?> 个包 / <?= count($wheels) ?> 个 wheel</div>

  <h2>安装与升级</h2>
  <div class="cmd"><code><?= htmlspecialchars($installCmd, ENT_QUOTES) ?></code><button data-copy="<?= htmlspecialchars($installCmd, ENT_QUOTES) ?>">复制</button></div>
  <div class="cmd"><code><?= htmlspecialchars($upgradeCmd, ENT_QUOTES) ?></code><button data-copy="<?= htmlspecialchars($upgradeCmd, ENT_QUOTES) ?>">复制</button></div>
  <div class="cmd"><code><?= htmlspecialchars($configCmd, ENT_QUOTES) ?></code><button data-copy="<?= htmlspecialchars($configCmd, ENT_QUOTES) ?>">复制</button></div>

  <h2>包列表</h2>
  <table>
    <thead><tr><th>包名</th><th>版本</th><th>文件</th><th>大小</th><th>SHA256</th></tr></thead>
    <tbody>
    <?php foreach ($wheels as $w): ?>
      <tr>
        <td><strong><?= htmlspecialchars($w['name']) ?></strong></td>
        <td><?= htmlspecialchars($w['version']) ?></td>
        <td><a href="packages/<?= rawurlencode($w['file']) ?>" style="color:#7fa8ff;text-decoration:none"><code><?= htmlspecialchars($w['file']) ?></code></a></td>
        <td><?= pypak_human_size($w['size']) ?></td>
        <td class="hash" title="<?= htmlspecialchars($w['sha256']) ?>"><?= htmlspecialchars(substr($w['sha256'], 0, 16)) ?>…</td>
      </tr>
    <?php endforeach; ?>
    </tbody>
  </table>

  <div class="links">
    <a href="simple/">Simple 索引</a>
    <a href="simple/sinai/">sinai 包索引</a>
    <a href="upload.php">上传 wheel <?= $uploadEnabled ? '' : '（未启用）' ?></a>
  </div>
  <div class="foot">把新的 <code>.whl</code> 放进 <code>packages/</code> 目录即可自动出现在索引中；链接自带 #sha256，pip 会校验完整性。</div>
</div>
<script>
document.querySelectorAll('button[data-copy]').forEach(btn => {
  btn.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(btn.dataset.copy); }
    catch (e) {
      const ta = document.createElement('textarea');
      ta.value = btn.dataset.copy; document.body.appendChild(ta);
      ta.select(); document.execCommand('copy'); ta.remove();
    }
    const old = btn.textContent; btn.textContent = '已复制';
    setTimeout(() => btn.textContent = old, 1200);
  });
});
</script>
</body>
</html>
