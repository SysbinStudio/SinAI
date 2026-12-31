<?php
/** SysbinPyPak 子页面：所有命令一览。 */
declare(strict_types=1);
require_once __DIR__ . '/layout.php';

pypak_layout_open('所有命令一览', 'commands', '所有命令');
?>
        <h1>所有命令一览</h1>
        <p>安装后共有 8 个控制台命令，覆盖框架训练、对话推理、数据蒸馏、曲线绘制与 HTTP 服务；原有 <code>python chat.py ...</code> 等仓库脚本写法同样兼容。</p>

        <h2>控制台命令</h2>
        <?php foreach ($PYPAK_COMMANDS as $norm => $rows): ?>
          <table class="cmd-table cmd-overview">
            <thead><tr><th>命令</th><th>对应脚本</th><th>子命令 / 常用参数</th><th>用途</th></tr></thead>
            <tbody>
            <?php foreach ($rows as $r): ?>
              <tr>
                <td><code><?= htmlspecialchars($r['cmd']) ?></code></td>
                <td><code><?= htmlspecialchars($r['source']) ?></code></td>
                <td><code><?= htmlspecialchars($r['usage']) ?></code></td>
                <td><?= htmlspecialchars($r['desc']) ?></td>
              </tr>
            <?php endforeach; ?>
            </tbody>
          </table>
        <?php endforeach; ?>

        <?php if (!empty($PYPAK_COMMAND_DETAILS['sinai'])): ?>
          <h2>子命令与参数速查</h2>
          <table class="cmd-table kv-table">
            <thead><tr><th>命令</th><th>常用参数</th></tr></thead>
            <tbody>
            <?php foreach ($PYPAK_COMMAND_DETAILS['sinai'] as $usage => $args): ?>
              <tr><td><code><?= htmlspecialchars($usage) ?></code></td><td><code><?= htmlspecialchars($args) ?></code></td></tr>
            <?php endforeach; ?>
            </tbody>
          </table>
        <?php endif; ?>

        <?php if (!empty($PYPAK_USAGE['sinai'])): ?>
          <h2>快速上手</h2>
          <p>模型权重不随包分发，把 <code>chat.npz</code> 放到运行目录的 <code>checkpoints/</code>：</p>
          <?php foreach ($PYPAK_USAGE['sinai'] as $example): ?>
            <div class="code-wrap">
              <span class="code-lang">bash</span>
              <button class="copy-btn" data-copy="<?= htmlspecialchars($example, ENT_QUOTES) ?>">复制</button>
              <pre class="md-code"><code><?= pypak_highlight_bash($example) ?></code></pre>
            </div>
          <?php endforeach; ?>
          <?php if (!empty($PYPAK_USAGE_NOTES['sinai'])): ?>
            <p><?= $PYPAK_USAGE_NOTES['sinai'] ?></p>
          <?php endif; ?>
        <?php endif; ?>

        <?php if (!empty($PYPAK_COMMAND_DETAILS['slash'])): ?>
          <h2>交互窗口斜杠命令（<code>sinai-gui</code> / <code>sinai window</code>）</h2>
          <table class="cmd-table kv-table">
            <thead><tr><th>命令</th><th>说明</th></tr></thead>
            <tbody>
            <?php foreach ($PYPAK_COMMAND_DETAILS['slash'] as $usage => $desc): ?>
              <tr><td><code><?= htmlspecialchars($usage) ?></code></td><td><?= htmlspecialchars($desc) ?></td></tr>
            <?php endforeach; ?>
            </tbody>
          </table>
        <?php endif; ?>

        <?php if (!empty($PYPAK_COMMAND_DETAILS['http'])): ?>
          <h2>HTTP API 路由（<code>sinai-api</code>）</h2>
          <table class="cmd-table kv-table">
            <thead><tr><th>方法与路径</th><th>说明</th></tr></thead>
            <tbody>
            <?php foreach ($PYPAK_COMMAND_DETAILS['http'] as $usage => $desc): ?>
              <tr><td><code><?= htmlspecialchars($usage) ?></code></td><td><?= htmlspecialchars($desc) ?></td></tr>
            <?php endforeach; ?>
            </tbody>
          </table>
        <?php endif; ?>

        <h2>安装与卸载脚本</h2>
        <?php pypak_render_scripts(); ?>

        <div class="article-meta">
          <span class="tag">CLI</span>
          <span class="tag">API</span>
          <a href="intro.php">介绍</a>
          <a href="framework.php">框架用法</a>
          <a href="index.php">返回首页</a>
        </div>
<?php
pypak_layout_close();
