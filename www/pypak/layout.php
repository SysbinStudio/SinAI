<?php
/** SysbinPyPak 统一页面布局：侧边栏、顶栏、主题与复制脚本。 */
declare(strict_types=1);
require_once __DIR__ . '/lib.php';

function pypak_layout_open(string $title, string $active = '', string $crumb = ''): void
{
    global $PYPAK_PUBLIC_ORIGIN, $indexUrl, $packages;
    $origin = rtrim($PYPAK_PUBLIC_ORIGIN, '/');
    $indexUrl = $origin . pypak_base_url() . '/simple';
    $packages = pypak_packages();

    header('Cache-Control: no-cache, no-store, must-revalidate');
    header('Pragma: no-cache');

    $docLinks = [
        'home'      => ['index.php', '首页'],
        'intro'     => ['intro.php', 'SinAI 介绍'],
        'framework' => ['framework.php', '框架用法'],
        'commands'  => ['commands.php', '所有命令'],
    ];
    ?>
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title><?= htmlspecialchars($title) ?> · SysbinPyPak</title>
<script>try{document.documentElement.dataset.theme=localStorage.getItem('pypak_theme')||'light';}catch(e){}</script>
<link rel="stylesheet" href="style.css?v=20261230-3">
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <a class="brand-link" href="index.php">
        <div class="brand-mark">P</div>
        <div class="brand-text">
          <strong>SysbinPyPak</strong>
          <span>Sysbin 的 Python 包源</span>
        </div>
      </a>
    </div>

    <div class="search-wrap">
      <svg class="search-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 21l-4.35-4.35m2.35-6.65a7 7 0 11-14 0 7 7 0 0114 0z"/></svg>
      <input id="searchInput" type="search" placeholder="搜索包名或文件..." autocomplete="off" aria-label="搜索包">
    </div>

    <nav class="nav" aria-label="站点导航">
      <div class="nav-group">
        <div class="nav-group-title">文档</div>
        <?php foreach ($docLinks as $key => $link): ?>
          <a class="nav-item<?= $active === $key ? ' active' : '' ?>" href="<?= $link[0] ?>">
            <span class="nav-dot"></span><span><?= htmlspecialchars($link[1]) ?></span>
          </a>
        <?php endforeach; ?>
      </div>
      <div class="nav-group">
        <div class="nav-group-title">包列表</div>
        <?php foreach ($packages as $norm => $pkg): ?>
          <a class="nav-item" href="index.php#pkg-<?= htmlspecialchars($norm, ENT_QUOTES) ?>" data-filter-item="<?= htmlspecialchars($norm, ENT_QUOTES) ?>">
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
        <span>包源</span><span class="sep">/</span><a href="index.php">SysbinPyPak</a>
        <?php if ($crumb !== ''): ?><span class="sep">/</span><strong><?= htmlspecialchars($crumb) ?></strong><?php endif; ?>
      </div>
      <div class="top-actions">
        <button id="themeBtn" class="btn btn-ghost theme-btn" title="切换主题" aria-label="切换主题">🌙</button>
      </div>
    </header>

    <div class="view">
      <article class="markdown-body">
    <?php
}

function pypak_layout_close(): void
{
    ?>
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
    <?php
}

/** 渲染配套安装 / 卸载脚本命令与下载入口（首页与命令页共用）。 */
function pypak_render_scripts(): void
{
    global $PYPAK_SCRIPTS;
    foreach ($PYPAK_SCRIPTS as $s): ?>
      <h3><?= htmlspecialchars($s['label']) ?></h3>
      <p>安装（在当前目录创建 <code>.venv</code>，装好 <code>sinai</code> 及依赖，并写入 <code>.sinai-install.json</code> 安装清单）：</p>
      <div class="code-wrap">
        <span class="code-lang"><?= htmlspecialchars($s['lang']) ?></span>
        <button class="copy-btn" data-copy="<?= htmlspecialchars($s['install'], ENT_QUOTES) ?>">复制</button>
        <pre class="md-code"><code><?= pypak_highlight_bash($s['install']) ?></code></pre>
      </div>
      <p>卸载（严格按安装清单删除 <code>.venv</code> 与安装生成的文件）：</p>
      <div class="code-wrap">
        <span class="code-lang"><?= htmlspecialchars($s['lang']) ?></span>
        <button class="copy-btn" data-copy="<?= htmlspecialchars($s['uninstall'], ENT_QUOTES) ?>">复制</button>
        <pre class="md-code"><code><?= pypak_highlight_bash($s['uninstall']) ?></code></pre>
      </div>
      <p>脚本文件下载：<?php foreach ($s['files'] as $i => $f): ?><?= $i > 0 ? ' · ' : '' ?><a href="<?= htmlspecialchars($f, ENT_QUOTES) ?>"><code><?= htmlspecialchars(basename($f)) ?></code></a><?php endforeach; ?></p>
    <?php endforeach; ?>
    <blockquote>
      <p><strong>卸载范围：</strong>脚本只删除安装清单里记录的环境和文件（<code>.venv</code>、<code>.sinai-install.json</code> 及清单中的其他条目），不会动 <code>checkpoints/</code>、<code>data/</code> 里的权重与数据。若你是手动用 <code>pip install</code> 装的，直接用 <code>python -m pip uninstall -y sinai numpy</code> 卸载即可；若 numpy 原本就在环境里，请酌情保留。</p>
    </blockquote>
    <?php
}
