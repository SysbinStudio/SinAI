<?php
/** PEP 503 根索引：GET /pypak/simple/ */
declare(strict_types=1);
require_once __DIR__ . '/../lib.php';

header('Content-Type: text/html; charset=utf-8');
header('Cache-Control: no-cache, no-store, must-revalidate');
header('Pragma: no-cache');

echo '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
    . '<title>Simple index — SysbinPyPak</title></head><body>' . "\n";
foreach (array_keys(pypak_packages()) as $norm) {
    $esc = htmlspecialchars($norm, ENT_QUOTES, 'UTF-8');
    echo '<a href="' . $esc . '/">' . $esc . '</a><br>' . "\n";
}
echo '</body></html>' . "\n";
