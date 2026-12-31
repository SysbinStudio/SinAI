<?php
/** SysbinPyPak 首页：包源概览、安装命令与 wheel 列表。 */
declare(strict_types=1);
require_once __DIR__ . '/layout.php';

pypak_layout_open('Sysbin 的 Python 包源', 'home');

$wheels = pypak_wheels();
$uploadEnabled = $PYPAK_TOKEN !== '';
$upgradeHint = 'pip install --upgrade -i ' . $indexUrl . ' <包名>';
?>
        <h1>SysbinPyPak <span class="tag">PEP 503</span></h1>
        <p>Sysbin 的私有 Python 包源，所有自打包集中在这里，通过 <code>pip -i</code> 单次指定源安装。当前收录 <?= count($packages) ?> 个包 / <?= count($wheels) ?> 个 wheel，索引地址 <code><?= htmlspecialchars($indexUrl, ENT_QUOTES) ?></code>。</p>
        <p>左侧「文档」里有 <a href="intro.php">SinAI 介绍</a>、<a href="framework.php">框架用法</a>与<a href="commands.php">所有命令一览</a>。</p>

        <h2>安装</h2>
        <p>本站已镜像自打包 wheel 及其常用依赖（如 <code>numpy</code>），单条命令即可装完，无需访问外部源：</p>
        <?php foreach (array_keys($packages) as $norm):
            if ($norm === 'numpy') continue;
            $cmd = 'pip install -i ' . $indexUrl . ' ' . $norm; ?>
          <h3><?= htmlspecialchars($norm) ?></h3>
          <div class="code-wrap">
            <span class="code-lang">bash</span>
            <button class="copy-btn" data-copy="<?= htmlspecialchars($cmd, ENT_QUOTES) ?>">复制</button>
            <pre class="md-code"><code><?= pypak_highlight_bash($cmd) ?></code></pre>
          </div>
        <?php endforeach; ?>
        <p>升级任意包：<code><?= htmlspecialchars($upgradeHint, ENT_QUOTES) ?></code></p>

        <blockquote>
          <p><strong>只用单次 <code>-i</code>，不要设全局源。</strong><code>-i</code> 会替换默认索引；本站已包含 <code>sinai</code> 所需依赖，因此不会因找不到 <code>numpy</code> 而失败，也不会误装 PyPI 上的同名包。但不要执行 <code>pip config set global.index-url</code>，否则装其他包时也都只会打向本站。</p>
        </blockquote>

        <h2>脚本安装与卸载</h2>
        <p>想要一键部署、之后能连环境一起删干净？用下面的配套脚本，安装与卸载严格对称：</p>
        <?php pypak_render_scripts(); ?>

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
          <a href="intro.php">介绍</a>
          <a href="framework.php">框架用法</a>
          <a href="commands.php">所有命令</a>
          <a href="simple/">Simple 索引</a>
          <a href="upload.php">上传 wheel</a>
        </div>
<?php
pypak_layout_close();
