<?php
/** PEP 503 包索引：GET /pypak/simple/<package>/，或 ?name=<package> */
declare(strict_types=1);
require_once __DIR__ . '/../lib.php';

$norm = pypak_normalize($packageName ?? ($_GET['name'] ?? ''));
$links = [];
if ($norm !== '') {
    foreach (pypak_wheels() as $w) {
        if ($w['norm'] === $norm) {
            $links[] = '<a href="' . htmlspecialchars(pypak_wheel_url($w), ENT_QUOTES, 'UTF-8')
                . '">' . htmlspecialchars($w['file'], ENT_QUOTES, 'UTF-8') . '</a><br>';
        }
    }
}
if (!$links) {
    http_response_code(404);
    header('Content-Type: text/plain; charset=utf-8');
    exit("Package not found: $norm\n");
}

header('Content-Type: text/html; charset=utf-8');
header('Cache-Control: no-cache, no-store, must-revalidate');
header('Pragma: no-cache');
echo '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
    . '<title>Links for ' . htmlspecialchars($norm, ENT_QUOTES, 'UTF-8') . '</title>'
    . '</head><body>' . "\n" . implode("\n", $links) . "\n" . '</body></html>' . "\n";
