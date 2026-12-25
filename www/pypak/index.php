<?php
/** PyPak 首页：WebWiki 风格，包列表、安装命令与 PEP 503 索引入口。 */
declare(strict_types=1);
require_once __DIR__ . '/lib.php';

$origin = rtrim($PYPAK_PUBLIC_ORIGIN, '/');
$indexUrl = $origin . pypak_base_url() . '/simple';
$packages = pypak_packages();
$wheels = pypak_wheels();
$installCmd = 'pip install -i ' . $indexUrl . ' sinai';
$upgradeCmd = 'pip install --upgrade -i ' . $indexUrl . ' sinai';
$uploadEnabled = $PYPAK_TOKEN !== '';
?>
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyPak · 私有 Python 包源</title>
<script>try{document.documentElement.dataset.theme=localStorage.getItem('pypak_theme')||'light';}catch(e){}</script>
<link rel="stylesheet" href="style.css">
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark">P</div>
      <div class="brand-text">
        <strong>PyPak</strong>
        <span>私有 Python 包源</span>
      </div>
    </div>

    <div class="search-wrap">
      <svg class="search-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 21l-4.35-4.35m2.35-6.65a7 7 0 11-14 0 7 7 0 0114 0z"/></svg>
      <input id="searchInput" type="search" placeholder="搜索包名或文件..." autocomplete="off" aria-label="搜索包">
    </div>

    <nav class="nav" aria-label="包导航">
      <div class="nav-group">
        <div class="nav-group-title">包列表</div>
        <?php foreach ($packages as $norm => $pkg): ?>
          <a class="nav-item" href="#pkg-<?= htmlspecialchars($norm, ENT_QUOTES) ?>" data-filter-item="<?= htmlspecialchars($norm, ENT_QUOTES) ?>">
            <span class="nav-dot"></span><span><?= htmlspecialchars($norm) ?></span>
            <span class="nav-count"><?= count($pkg['versions']) ?></span>
          </a>
        <?php endforeach; ?>
      </div>
      <div class="nav-group">
        <div class="nav-group-title">站点入口</div>
        <a class="nav-item" href="simple/"><span class="nav-dot"></span><span>Simple 索引</span></a>
        <a class="nav-item" href="upload.php"><span class="nav-dot"></span><span>上传 wheel</span></a>
      </div>
    </nav>

    <div class="side-footer">
      <div class="auth-row"><span class="dot"></span><span>源已就绪</span></div>
      <div class="side-url"><?= htmlspecialchars($indexUrl, ENT_QUOTES) ?></div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="breadcrumb">
        <span>包源</span><span class="sep">/</span><strong>PyPak</strong>
      </div>
      <div class="top-actions">
        <button id="themeBtn" class="btn btn-ghost theme-btn" title="切换主题" aria-label="切换主题">🌙</button>
      </div>
    </header>

    <div class="view">
      <article class="markdown-body">
        <h1>SinAI PyPak <span class="tag">PEP 503</span></h1>
        <p>自建 Python 包源，直接通过 <code>pip -i</code> 安装。共 <?= count($packages) ?> 个包 / <?= count($wheels) ?> 个 wheel，索引地址 <code><?= htmlspecialchars($indexUrl, ENT_QUOTES) ?></code>。</p>

        <h2>安装与升级</h2>
        <div class="code-wrap">
          <span class="code-lang">bash</span>
          <button class="copy-btn" data-copy="<?= htmlspecialchars($installCmd, ENT_QUOTES) ?>">复制</button>
          <pre class="md-code"><code><?= htmlspecialchars($installCmd, ENT_QUOTES) ?></code></pre>
        </div>
        <div class="code-wrap">
          <span class="code-lang">bash</span>
          <button class="copy-btn" data-copy="<?= htmlspecialchars($upgradeCmd, ENT_QUOTES) ?>">复制</button>
          <pre class="md-code"><code><?= htmlspecialchars($upgradeCmd, ENT_QUOTES) ?></code></pre>
        </div>

        <blockquote>
          <p><strong>只对 sinai 单次指定 <code>-i</code></strong>，不要设置全局 <code>index-url</code>——那会让所有 pip 安装都指向本站，既装不到其他包，也会把流量全压到你的服务器。</p>
        </blockquote>

        <h2>包列表</h2>
        <table id="pkgTable">
          <thead><tr><th>包名</th><th>版本</th><th>文件</th><th>大小</th><th>SHA256</th></tr></thead>
          <tbody>
          <?php foreach ($wheels as $w): ?>
            <tr id="pkg-<?= htmlspecialchars($w['norm'], ENT_QUOTES) ?>" data-filter="<?= htmlspecialchars($w['norm'] . ' ' . $w['file'], ENT_QUOTES) ?>">
              <td><strong><?= htmlspecialchars($w['name']) ?></strong></td>
              <td><?= htmlspecialchars($w['version']) ?></td>
              <td><a href="packages/<?= rawurlencode($w['file']) ?>"><code><?= htmlspecialchars($w['file']) ?></code></a></td>
              <td><?= pypak_human_size($w['size']) ?></td>
              <td class="hash" title="<?= htmlspecialchars($w['sha256']) ?>"><?= htmlspecialchars(substr($w['sha256'], 0, 16)) ?>…</td>
            </tr>
          <?php endforeach; ?>
          </tbody>
        </table>

        <h2>维护</h2>
        <p>把新的 <code>.whl</code> 放进 <code>packages/</code> 目录即可自动出现在索引中；链接自带 <code>#sha256</code>，pip 会校验完整性。<?= $uploadEnabled ? '也可通过左侧「上传 wheel」页面发布。' : '上传页需设置环境变量 <code>PYPAK_TOKEN</code> 后启用。' ?></p>

        <div class="article-meta">
          <span class="tag">PEP 503</span>
          <span class="tag">wheel</span>
          <span class="tag">sha256</span>
          <a href="simple/">Simple 索引</a>
          <a href="upload.php">上传 wheel</a>
        </div>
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
document.querySelectorAll('.copy-btn').forEach(btn => {
  btn.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(btn.dataset.copy); }
    catch (e) {
      const ta = document.createElement('textarea');
      ta.value = btn.dataset.copy; document.body.appendChild(ta);
      ta.select(); document.execCommand('copy'); ta.remove();
    }
    const old = btn.textContent; btn.textContent = '已复制';
    btn.classList.add('copied');
    setTimeout(() => { btn.textContent = old; btn.classList.remove('copied'); }, 1200);
  });
});
const q = document.getElementById('searchInput');
q.addEventListener('input', () => {
  const kw = q.value.trim().toLowerCase();
  document.querySelectorAll('#pkgTable tbody tr').forEach(tr => {
    tr.classList.toggle('hidden', kw !== '' && !tr.dataset.filter.toLowerCase().includes(kw));
  });
  document.querySelectorAll('[data-filter-item]').forEach(a => {
    a.classList.toggle('hidden', kw !== '' && !a.dataset.filterItem.toLowerCase().includes(kw));
  });
});
</script>
</body>
</html>
