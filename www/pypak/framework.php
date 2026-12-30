<?php
/** SysbinPyPak 子页面：框架用法示例代码。 */
declare(strict_types=1);
require_once __DIR__ . '/layout.php';

pypak_layout_open('框架用法', 'framework', '框架用法');
?>
        <h1>框架用法</h1>
        <p>SinAI 像 PyTorch 一样组织网络：定义 <code>Sequential</code>、手写 <code>forward</code> / <code>backward</code> / <code>zero_grad</code>，用 <code>Adam</code> 更新参数。整个框架只依赖 NumPy，可选 CuPy 切 GPU。</p>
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
