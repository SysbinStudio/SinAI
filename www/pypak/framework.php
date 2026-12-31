<?php
/** SysbinPyPak 子页面：框架用法示例代码。 */
declare(strict_types=1);
require_once __DIR__ . '/layout.php';

pypak_layout_open('框架用法', 'framework', '框架用法');
?>
        <h1>框架用法</h1>
        <p>SinAI 像 PyTorch 一样组织网络：定义 <code>Sequential</code>、手写 <code>forward</code> / <code>backward</code> / <code>zero_grad</code>，用 <code>Adam</code> 更新参数。整个框架只依赖 NumPy，可选 CuPy 切 GPU。</p>

        <h2>先安装（运行示例前必做）</h2>
        <?php $installCmd = 'pip install -i ' . $indexUrl . ' sinai'; ?>
        <div class="code-wrap">
          <span class="code-lang">bash</span>
          <button class="copy-btn" data-copy="<?= htmlspecialchars($installCmd, ENT_QUOTES) ?>">复制</button>
          <pre class="md-code"><code><?= pypak_highlight_bash($installCmd) ?></code></pre>
        </div>
        <p>建议用 <code>python -m pip install -i <?= htmlspecialchars($indexUrl, ENT_QUOTES) ?> sinai</code>，确保装进 VS Code 当前选中的解释器；装完再复制下面代码运行。若仍报 <code>ModuleNotFoundError: No module named 'numpy'</code>，说明运行代码的解释器不是装包的那个，在 VS Code 右下角切换 Python 解释器即可。想用独立虚拟环境、卸载时连环境一起清理，见 <a href="index.php">首页</a> 的「脚本安装与卸载」。</p>
        <blockquote>
          <p><strong>Python 版本注意：</strong>本站镜像的 <code>numpy 2.2.6</code> 覆盖 Python 3.10–3.13（<code>cp310</code>–<code>cp313</code>）。如果你用 3.14 / 3.15，请先从 PyPI 装 <code>numpy</code>，再执行 <code>pip install --no-deps -i <?= htmlspecialchars($indexUrl, ENT_QUOTES) ?> sinai</code>。</p>
        </blockquote>

        <?php foreach ($PYPAK_CODE_EXAMPLES as $norm => $examples):
            foreach ($examples as $ex):
                $codePath = __DIR__ . '/' . ltrim($ex['file'], '/');
                $code = is_file($codePath) ? (string) file_get_contents($codePath) : '';
                if ($code === '') continue; ?>
          <h2><?= htmlspecialchars($ex['title']) ?></h2>
          <div class="code-wrap">
            <span class="code-lang"><?= htmlspecialchars($ex['lang']) ?></span>
            <button class="copy-btn" data-copy="<?= htmlspecialchars($code, ENT_QUOTES) ?>">复制</button>
            <pre class="md-code"><code><?= $ex['lang'] === 'python' ? pypak_highlight_python($code) : htmlspecialchars($code, ENT_QUOTES) ?></code></pre>
          </div>
          <?php if (!empty($ex['note'])): ?><p><?= $ex['note'] ?></p><?php endif; ?>
          <p>完整示例文件可直接下载：<a href="<?= htmlspecialchars($ex['file'], ENT_QUOTES) ?>"><code><?= htmlspecialchars(basename($ex['file'])) ?></code></a></p>
        <?php endforeach; endforeach; ?>

        <blockquote>
          <p>更多 API 见 <a href="intro.php">介绍</a>；命令行工具与 HTTP 服务见 <a href="commands.php">所有命令一览</a>。</p>
        </blockquote>

        <div class="article-meta">
          <span class="tag">python</span>
          <span class="tag">Sequential</span>
          <span class="tag">Adam</span>
          <a href="intro.php">介绍</a>
          <a href="commands.php">所有命令</a>
          <a href="index.php">返回首页</a>
        </div>
<?php
pypak_layout_close();
