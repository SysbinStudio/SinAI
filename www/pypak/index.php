<?php
/** SysbinPyPak 首页：WebWiki 风格，自动列出所有包的安装命令与 wheel。 */
declare(strict_types=1);
require_once __DIR__ . '/lib.php';

header('Cache-Control: no-cache, no-store, must-revalidate');
header('Pragma: no-cache');

$origin = rtrim($PYPAK_PUBLIC_ORIGIN, '/');
$indexUrl = $origin . pypak_base_url() . '/simple';
$packages = pypak_packages();
$wheels = pypak_wheels();
$uploadEnabled = $PYPAK_TOKEN !== '';
?>
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SysbinPyPak · Sysbin 的 Python 包源</title>
<script>try{document.documentElement.dataset.theme=localStorage.getItem('pypak_theme')||'light';}catch(e){}</script>
<link rel="stylesheet" href="style.css?v=20261230">
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark">P</div>
      <div class="brand-text">
        <strong>SysbinPyPak</strong>
        <span>Sysbin 的 Python 包源</span>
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
        <span>包源</span><span class="sep">/</span><strong>SysbinPyPak</strong>
      </div>
      <div class="top-actions">
        <button id="themeBtn" class="btn btn-ghost theme-btn" title="切换主题" aria-label="切换主题">🌙</button>
      </div>
    </header>

    <div class="view">
      <article class="markdown-body">
        <h1>SysbinPyPak <span class="tag">PEP 503</span></h1>
        <p>Sysbin 的私有 Python 包源，所有自打包集中在这里，通过 <code>pip -i</code> 单次指定源安装。当前收录 <?= count($packages) ?> 个包 / <?= count($wheels) ?> 个 wheel，索引地址 <code><?= htmlspecialchars($indexUrl, ENT_QUOTES) ?></code>。</p>

        <h2>安装</h2>
        <p>本站已镜像自打包 wheel 及其常用依赖（如 <code>numpy</code>），单条命令即可装完，无需访问外部源：</p>
        <?php
            $upgradeHint = 'pip install --upgrade -i ' . $indexUrl . ' <包名>';
        ?>
        <?php foreach (array_keys($packages) as $norm):
            if ($norm === 'numpy') continue;
            $cmd = 'pip install -i ' . $indexUrl . ' ' . $norm; ?>
          <h3><?= htmlspecialchars($norm) ?></h3>
          <div class="code-wrap">
            <span class="code-lang">bash</span>
            <button class="copy-btn" data-copy="<?= htmlspecialchars($cmd, ENT_QUOTES) ?>">复制</button>
            <pre class="md-code"><code><?= pypak_highlight_bash($cmd) ?></code></pre>
          </div>
          <?php if (!empty($PYPAK_CODE_EXAMPLES[$norm])): ?>
            <?php foreach ($PYPAK_CODE_EXAMPLES[$norm] as $ex):
                $codePath = __DIR__ . '/' . ltrim($ex['file'], '/');
                $code = is_file($codePath) ? (string) file_get_contents($codePath) : '';
                if ($code === '') continue; ?>
              <h3><?= htmlspecialchars($ex['title']) ?></h3>
              <div class="code-wrap">
                <span class="code-lang"><?= htmlspecialchars($ex['lang']) ?></span>
                <button class="copy-btn" data-copy="<?= htmlspecialchars($code, ENT_QUOTES) ?>">复制</button>
                <pre class="md-code"><code><?= $ex['lang'] === 'python' ? pypak_highlight_python($code) : htmlspecialchars($code, ENT_QUOTES) ?></code></pre>
              </div>
              <?php if (!empty($ex['note'])): ?><p><?= $ex['note'] ?></p><?php endif; ?>
            <?php endforeach; ?>
          <?php endif; ?>
          <?php if (!empty($PYPAK_USAGE[$norm])): ?>
            <h3>命令行与 API 示例</h3>
            <p>模型权重不随包分发，把 <code>chat.npz</code> 放到运行目录的 <code>checkpoints/</code>：</p>
            <?php foreach ($PYPAK_USAGE[$norm] as $example): ?>
              <div class="code-wrap">
                <span class="code-lang">bash</span>
                <button class="copy-btn" data-copy="<?= htmlspecialchars($example, ENT_QUOTES) ?>">复制</button>
                <pre class="md-code"><code><?= pypak_highlight_bash($example) ?></code></pre>
              </div>
            <?php endforeach; ?>
            <?php if (!empty($PYPAK_USAGE_NOTES[$norm])): ?>
              <p><?= $PYPAK_USAGE_NOTES[$norm] ?></p>
            <?php endif; ?>
          <?php endif; ?>
        <?php endforeach; ?>
        <p>升级任意包：<code><?= htmlspecialchars($upgradeHint, ENT_QUOTES) ?></code></p>

        <blockquote>
          <p><strong>只用单次 <code>-i</code>，不要设全局源。</strong><code>-i</code> 会替换默认索引；本站已包含 <code>sinai</code> 所需依赖，因此不会因找不到 <code>numpy</code> 而失败，也不会误装 PyPI 上的同名包。但不要执行 <code>pip config set global.index-url</code>，否则装其他包时也都只会打向本站。</p>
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
