<?php
/** SysbinPyPak 子页面：SinAI 框架介绍。 */
declare(strict_types=1);
require_once __DIR__ . '/layout.php';

pypak_layout_open('介绍', 'intro', '介绍');
?>
        <h1>介绍</h1>
        <?php foreach ($PYPAK_INTRO as $norm => $intro): ?>
          <h2><?= $intro['title'] ?></h2>
          <p><?= $intro['summary'] ?></p>
          <h3>核心特性</h3>
          <ul>
            <?php foreach ($intro['highlights'] as $point): ?>
              <li><?= $point ?></li>
            <?php endforeach; ?>
          </ul>
          <?php if (!empty($intro['api_table'])):
              $head = array_shift($intro['api_table']); ?>
            <h3>框架 API 一览</h3>
            <table class="cmd-table">
              <thead><tr><?php foreach ($head as $h): ?><th><?= htmlspecialchars($h) ?></th><?php endforeach; ?></tr></thead>
              <tbody>
              <?php foreach ($intro['api_table'] as $row): ?>
                <tr><?php foreach ($row as $i => $cell): ?>
                  <td><?= $i === 1 ? '<code>' . htmlspecialchars($cell) . '</code>' : htmlspecialchars($cell) ?></td>
                <?php endforeach; ?></tr>
              <?php endforeach; ?>
              </tbody>
            </table>
          <?php endif; ?>
        <?php endforeach; ?>

        <blockquote>
          <p>想直接上手？看 <a href="framework.php">框架用法</a>（可复制的完整 Python 示例），或 <a href="commands.php">所有命令一览</a>。安装命令在 <a href="index.php">首页</a>。</p>
        </blockquote>

        <div class="article-meta">
          <span class="tag">sinai</span>
          <span class="tag">NumPy</span>
          <span class="tag">PyTorch-style</span>
          <a href="framework.php">框架用法</a>
          <a href="commands.php">所有命令</a>
          <a href="index.php">返回首页</a>
        </div>
<?php
pypak_layout_close();
